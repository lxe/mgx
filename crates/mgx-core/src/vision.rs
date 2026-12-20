//! Pure-Rust Muse-Glimmer-1.5 Vision Preprocessing & Geometry Precomputation.
//!
//! Matches HuggingFace `MuseGlimmerImageProcessor` and `MuseGlimmerVisionModel` bit-for-bit:
//! - PNG/JPEG/WebP/GIF/BMP decoding via `image` crate
//! - Aspect-ratio-preserving `smart_resize` (`patch_size * merge_size = 28`, `max_image_tokens = 4096`)
//! - Lanczos3 resize + `(px / 255.0 - 0.5) / 0.5` normalization + `[N_pad, 608]` BF16 patchify
//!   (folded for `temporal_patch_size = 2` since still images duplicate the 588-dim patch)
//! - Exact non-square `(w, h)`-swapped bilinear `pos_embed` 4-tap indices & weights (`align_corners=false`, `padding=zeros`)
//! - Exact `window_size = 32` patch permutation, inverse permutation, ragged `cu_win` tiles, and
//!   1-indexed `(w + 1, h + 1)` axial 2D RoPE `(cos, sin)` tables (`head_dim = 96`, `theta = 10000.0`).

use anyhow::{Context, Result};
use half::bf16;
use image::imageops::FilterType;

pub const VIS_HIDDEN: usize = 1536;
pub const VIS_HEADS: usize = 16;
pub const VIS_HEAD_DIM: usize = 96;
pub const VIS_INTER: usize = 8960;
pub const VIS_LAYERS: usize = 50;
pub const VIS_PATCH: usize = 14;
pub const VIS_MERGE: usize = 2;
pub const VIS_POS_SIDE: usize = 32;
pub const VIS_PATCH_K_LIVE: usize = 3 * VIS_PATCH * VIS_PATCH; // 588
pub const VIS_PATCH_K_PAD: usize = 608; // 19 * 32 for NAX
pub const VIS_OUT_HIDDEN: usize = 6144;
pub const VIS_PROJ_HIDDEN: usize = 4096;
pub const VIS_MAX_IMAGE_TOKENS: usize = 4096;

#[derive(Debug, Clone)]
pub struct ImageInput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
}

#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub n_tokens: usize,
    /// Row-major `[n_tokens, text_hidden_size]` BF16 embeddings ready to inject at `<|patch|>`.
    pub embeds_bf16: Vec<u16>,
    /// Elapsed GPU vision encode time in milliseconds.
    pub encode_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisAttnTile {
    pub q_start: u32,
    pub seg_start: u32,
    pub seg_end: u32,
    pub pad: u32,
}

#[derive(Debug, Clone)]
pub struct VisionGeometry {
    pub grid_h: usize,
    pub grid_w: usize,
    pub n_patches: usize,
    pub n_pad: usize,
    pub n_tokens: usize,
    pub interp_idx: Vec<i32>,   // [n_patches * 4]
    pub interp_wt: Vec<f32>,    // [n_patches * 4]
    pub win_idx: Vec<i32>,      // [n_patches]
    pub rev_idx: Vec<i32>,      // [n_patches]
    pub cos_sin: Vec<f32>,      // [n_patches * 192] (cos[96], sin[96]) in window order
    pub win_tiles: Vec<VisAttnTile>,
    pub full_tiles: Vec<VisAttnTile>,
}

/// FNV-1a 64-bit content hash for image LRU cache & collision-free multimodal KV prefix keys.
pub fn hash_image_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Synthetic high-bit token tag (`0x8000_0000 | hash31`) for collision-free KV prefix caching.
pub fn image_prefix_tag(bytes: &[u8]) -> u32 {
    let h = hash_image_bytes(bytes);
    0x8000_0000u32 | (((h as u32) ^ ((h >> 32) as u32)) & 0x7fff_ffffu32)
}

/// Exact match to `MuseGlimmerImageProcessor::smart_resize`.
pub fn smart_resize(height: usize, width: usize, patch_size: usize, max_tokens: usize) -> (usize, usize) {
    let h_f = height as f64;
    let w_f = width as f64;
    let ps = patch_size as f64;
    let mut ideal_h = h_f / ps;
    let mut ideal_w = w_f / ps;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let hs = [ideal_h.floor() as isize, ideal_h.ceil() as isize];
    let ws = [ideal_w.floor() as isize, ideal_w.ceil() as isize];
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for &ch in &hs {
        for &cw in &ws {
            if ch >= 1 && cw >= 1 {
                let (uh, uw) = (ch as usize, cw as usize);
                if uh * uw <= max_tokens && !cands.contains(&(uh, uw)) {
                    cands.push((uh, uw));
                }
            }
        }
    }
    if cands.is_empty() {
        cands.push((
            (ideal_h.round() as isize).max(1) as usize,
            (ideal_w.round() as isize).max(1) as usize,
        ));
    }
    let orig_ratio = h_f / w_f.max(1.0);
    let &(best_h, best_w) = cands
        .iter()
        .min_by(|&&(ah, aw), &&(bh, bw)| {
            let da = ((ah as f64) / (aw as f64) - orig_ratio).abs();
            let db = ((bh as f64) / (bw as f64) - orig_ratio).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    (best_h * patch_size, best_w * patch_size)
}

/// Decode encoded image bytes (PNG/JPEG/WebP/GIF/BMP), apply `smart_resize` + Lanczos3,
/// normalize to `[-1, 1]`, and patchify into `[N_pad, 608]` BF16 (`grid_h`, `grid_w`).
pub fn preprocess_image_bytes(raw_bytes: &[u8], max_image_tokens: usize) -> Result<(Vec<u16>, usize, usize)> {
    let img = image::load_from_memory(raw_bytes).context("decode image bytes")?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (target_h, target_w) = smart_resize(h, w, VIS_PATCH * VIS_MERGE, max_image_tokens);
    let resized = if target_h == h && target_w == w {
        rgb
    } else {
        image::imageops::resize(&rgb, target_w as u32, target_h as u32, FilterType::Lanczos3)
    };
    let grid_h = target_h / VIS_PATCH;
    let grid_w = target_w / VIS_PATCH;
    let patches = patchify_rgb_u8(resized.as_raw(), target_h, target_w);
    Ok((patches, grid_h, grid_w))
}

/// Patchify raw RGB8 `[H, W, 3]` (where `H = grid_h * 14`, `W = grid_w * 14`) into
/// `[N_pad, 608]` BF16 with `(px / 255.0 - 0.5) / 0.5` normalization and channel-first `(3, 14, 14)` layout.
pub fn patchify_rgb_u8(rgb: &[u8], height: usize, width: usize) -> Vec<u16> {
    let grid_h = height / VIS_PATCH;
    let grid_w = width / VIS_PATCH;
    let n = grid_h * grid_w;
    let n_pad = (n + 127) & !127;
    let mut out = vec![0u16; n_pad * VIS_PATCH_K_PAD];

    let mut lut = [0u16; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let f = (v as f32 / 255.0 - 0.5) / 0.5;
        *slot = bf16::from_f32(f).to_bits();
    }

    for ph in 0..grid_h {
        for pw in 0..grid_w {
            let row_off = (ph * grid_w + pw) * VIS_PATCH_K_PAD;
            for c in 0..3 {
                let c_off = row_off + c * (VIS_PATCH * VIS_PATCH);
                for dy in 0..VIS_PATCH {
                    let y = ph * VIS_PATCH + dy;
                    let src_row = (y * width + pw * VIS_PATCH) * 3 + c;
                    let dst_row = c_off + dy * VIS_PATCH;
                    for dx in 0..VIS_PATCH {
                        out[dst_row + dx] = lut[rgb[src_row + dx * 3] as usize];
                    }
                }
            }
        }
    }
    out
}

/// Precompute all grid-dependent Muse-Glimmer vision tables (pos_embed interp, window indices,
/// 2D axial RoPE cos/sin, and NAX FlashAttention tile descriptors).
pub fn compute_vision_geometry(grid_h: usize, grid_w: usize) -> VisionGeometry {
    let n = grid_h * grid_w;
    let n_pad = (n + 127) & !127;
    let n_tokens = (grid_h / VIS_MERGE) * (grid_w / VIS_MERGE);
    let side = VIS_POS_SIDE as i32;
    let side_f = VIS_POS_SIDE as f32;

    // 1. Bilinear pos_embed interpolation with exact Muse-Glimmer (w, h) swap!
    //    `modeling_muse_glimmer.py`: `grid_thw[:, [0, 2, 1]]`, align_corners=False, padding="zeros".
    let h_swapped = grid_w;
    let w_swapped = grid_h;
    let mut h_grid = vec![0.0f32; h_swapped];
    let mut w_grid = vec![0.0f32; w_swapped];
    for i in 0..h_swapped {
        h_grid[i] = (i as f32 + 0.5) * (side_f / h_swapped as f32) - 0.5;
    }
    for j in 0..w_swapped {
        w_grid[j] = (j as f32 + 0.5) * (side_f / w_swapped as f32) - 0.5;
    }

    let mut interp_idx = vec![0i32; n * 4];
    let mut interp_wt = vec![0.0f32; n * 4];
    for i in 0..h_swapped {
        let hg = h_grid[i];
        let h0 = hg.floor() as i32;
        let h1 = h0 + 1;
        let dh = hg - h0 as f32;
        let vh0 = h0 >= 0 && h0 < side;
        let vh1 = h1 >= 0 && h1 < side;
        let h0c = h0.clamp(0, side - 1);
        let h1c = h1.clamp(0, side - 1);
        for j in 0..w_swapped {
            let wg = w_grid[j];
            let w0 = wg.floor() as i32;
            let w1 = w0 + 1;
            let dw = wg - w0 as f32;
            let vw0 = w0 >= 0 && w0 < side;
            let vw1 = w1 >= 0 && w1 < side;
            let w0c = w0.clamp(0, side - 1);
            let w1c = w1.clamp(0, side - 1);

            let flat = (i * w_swapped + j) * 4;
            interp_idx[flat + 0] = h0c * side + w0c;
            interp_idx[flat + 1] = h0c * side + w1c;
            interp_idx[flat + 2] = h1c * side + w0c;
            interp_idx[flat + 3] = h1c * side + w1c;
            interp_wt[flat + 0] = if vh0 && vw0 { (1.0 - dh) * (1.0 - dw) } else { 0.0 };
            interp_wt[flat + 1] = if vh0 && vw1 { (1.0 - dh) * dw } else { 0.0 };
            interp_wt[flat + 2] = if vh1 && vw0 { dh * (1.0 - dw) } else { 0.0 };
            interp_wt[flat + 3] = if vh1 && vw1 { dh * dw } else { 0.0 };
        }
    }

    // 2. Window permutation (window_size = 32 patches per side) & cumulative window lengths
    let wside = VIS_POS_SIDE;
    let nh = (grid_h + wside - 1) / wside;
    let nw = (grid_w + wside - 1) / wside;
    let mut win_idx = Vec::with_capacity(n);
    let mut cu_win = vec![0usize];
    for wh in 0..nh {
        let r0 = wh * wside;
        let r1 = (r0 + wside).min(grid_h);
        for ww in 0..nw {
            let c0 = ww * wside;
            let c1 = (c0 + wside).min(grid_w);
            let mut count = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    win_idx.push((r * grid_w + c) as i32);
                    count += 1;
                }
            }
            if count > 0 {
                cu_win.push(cu_win.last().copied().unwrap() + count);
            }
        }
    }
    let mut rev_idx = vec![0i32; n];
    for (win_pos, &raster) in win_idx.iter().enumerate() {
        rev_idx[raster as usize] = win_pos as i32;
    }

    // 3. 1-indexed (w + 1, h + 1) 2D Axial RoPE (head_dim = 96 -> 24 inv_freq pairs per axis)
    let mut inv_freq = [0.0f64; 24];
    for k in 0..24 {
        inv_freq[k] = 1.0 / 10000.0f64.powf((2 * k) as f64 / 48.0);
    }
    let mut cos_sin = vec![0.0f32; n * 192];
    for (win_pos, &raster) in win_idx.iter().enumerate() {
        let r = (raster as usize) / grid_w;
        let c = (raster as usize) % grid_w;
        let wf = (c + 1) as f64;
        let hf = (r + 1) as f64;
        let base = win_pos * 192;
        for k in 0..24 {
            let aw = wf * inv_freq[k];
            let ah = hf * inv_freq[k];
            let (sw, cw) = aw.sin_cos();
            let (sh, ch) = ah.sin_cos();
            // Layout: [freq_w(24), freq_h(24), freq_w(24), freq_h(24)]
            cos_sin[base + k] = cw as f32;
            cos_sin[base + 24 + k] = ch as f32;
            cos_sin[base + 48 + k] = cw as f32;
            cos_sin[base + 72 + k] = ch as f32;
            cos_sin[base + 96 + k] = sw as f32;
            cos_sin[base + 96 + 24 + k] = sh as f32;
            cos_sin[base + 96 + 48 + k] = sw as f32;
            cos_sin[base + 96 + 72 + k] = sh as f32;
        }
    }

    // 4. NAX FlashAttention tile descriptors (M_TILE = 64)
    let mut win_tiles = Vec::new();
    for pair in cu_win.windows(2) {
        let (s0, s1) = (pair[0], pair[1]);
        let mut q = s0;
        while q < s1 {
            win_tiles.push(VisAttnTile {
                q_start: q as u32,
                seg_start: s0 as u32,
                seg_end: s1 as u32,
                pad: 0,
            });
            q += 64;
        }
    }
    let mut full_tiles = Vec::new();
    let mut q = 0usize;
    while q < n {
        full_tiles.push(VisAttnTile {
            q_start: q as u32,
            seg_start: 0,
            seg_end: n as u32,
            pad: 0,
        });
        q += 64;
    }

    VisionGeometry {
        grid_h,
        grid_w,
        n_patches: n,
        n_pad,
        n_tokens,
        interp_idx,
        interp_wt,
        win_idx,
        rev_idx,
        cos_sin,
        win_tiles,
        full_tiles,
    }
}
