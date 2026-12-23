//! Clean-room Layer-1 Sparse Engram Graft support for Muse-Glimmer-1.5-30B.
//!
//! Bridges recipient ByteLevel BPE tokens -> RFC 3629 causal UTF-8 suffix window ->
//! DeepSeek-V4.1 compressed vocab (129,280 -> 99,092) -> 24-head 2/3/4-gram hash ->
//! zero-syscall `mmap` FP8 E4M3FN + UE8M0 lookup directly from DeepSeek-V4.1's
//! `model-00047-of-00048.safetensors` (no full-table copy, <50 MB host overhead).

use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{Lowercase, Replace, Strip, StripAccents, NFD, NFKC};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

use crate::chat::TOK_BOS;

pub const ENGRAM_DIM: usize = 6144; // 24 heads * 256 dims
pub const ENGRAM_PAD_ID: i32 = 2;
pub const EXPECTED_COMP_VOCAB: usize = 99_092;

pub const ENGRAM_L1_PRIMES: [i64; 24] = [
    16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
    16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
    16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
];

pub const ENGRAM_L1_MULTS: [i64; 4] = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
];

/// Trained clean-room Apache-2.0 Layer-1 Engram adapter weights (156 MiB for Muse-Glimmer-1.5).
pub struct EngramAdapterWeights {
    pub d_engram: usize,
    pub d_model: usize,
    pub tau: f32,
    pub gamma: f32,
    pub gate_bias: f32,
    pub eps: f32,
    pub norm_e: Vec<f32>,
    pub norm_h: Vec<f32>,
    pub norm_k: Vec<f32>,
    pub w_key_bf16: Vec<u16>,
    pub w_val_bf16: Vec<u16>,
}

fn read_safetensors_header(mmap: &[u8]) -> Result<(Value, usize)> {
    if mmap.len() < 8 {
        bail!("safetensors file too short");
    }
    let hdr_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
    if 8 + hdr_len > mmap.len() {
        bail!("safetensors header exceeds file size");
    }
    let hdr: Value = serde_json::from_slice(&mmap[8..8 + hdr_len])
        .context("parse safetensors header json")?;
    Ok((hdr, 8 + hdr_len))
}

fn st_slice<'a>(mmap: &'a [u8], hdr: &Value, base: usize, name: &str) -> Result<(&'a [u8], Vec<usize>, String)> {
    let entry = hdr
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("missing safetensors tensor: {name}"))?;
    let dtype = entry["dtype"].as_str().unwrap_or("").to_string();
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{name}: missing shape"))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    let offs = entry["data_offsets"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{name}: missing data_offsets"))?;
    let s = base + offs[0].as_u64().unwrap_or(0) as usize;
    let e = base + offs[1].as_u64().unwrap_or(0) as usize;
    if e > mmap.len() || s > e {
        bail!("{name}: invalid data_offsets [{s}, {e})");
    }
    Ok((&mmap[s..e], shape, dtype))
}

impl EngramAdapterWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open adapter {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (hdr, base) = read_safetensors_header(&mmap)?;
        let meta = hdr.get("__metadata__");
        let tau = meta
            .and_then(|m| m.get("calibrated_tau"))
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.40);
        let eps = meta
            .and_then(|m| m.get("eps"))
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1e-5);

        let read_f32 = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let (bytes, shape, dtype) = st_slice(&mmap, &hdr, base, name)?;
            if dtype != "F32" {
                bail!("{name}: expected F32, got {dtype}");
            }
            let vals: Vec<f32> = bytemuck::cast_slice::<u8, f32>(bytes).to_vec();
            Ok((vals, shape))
        };
        let read_bf16 = |name: &str| -> Result<(Vec<u16>, Vec<usize>)> {
            let (bytes, shape, dtype) = st_slice(&mmap, &hdr, base, name)?;
            if dtype != "BF16" {
                bail!("{name}: expected BF16, got {dtype}");
            }
            let vals: Vec<u16> = bytemuck::cast_slice::<u8, u16>(bytes).to_vec();
            Ok((vals, shape))
        };

        let (gamma_v, _) = read_f32("layer1.engram_graft.gamma")?;
        let (bias_v, _) = read_f32("layer1.engram_graft.gate_bias")?;
        let (norm_e, _) = read_f32("layer1.engram_graft.norm_e.weight")?;
        let (norm_h, _) = read_f32("layer1.engram_graft.norm_h.weight")?;
        let (norm_k, _) = read_f32("layer1.engram_graft.norm_k.weight")?;
        let (w_key_bf16, wk_shape) = read_bf16("layer1.engram_graft.w_key.weight")?;
        let (w_val_bf16, wv_shape) = read_bf16("layer1.engram_graft.w_val.weight")?;

        if wk_shape.len() != 2 || wk_shape != wv_shape || wk_shape[1] != ENGRAM_DIM {
            bail!("unexpected w_key/w_val shapes: {:?} vs {:?}", wk_shape, wv_shape);
        }

        Ok(Self {
            d_engram: wk_shape[1],
            d_model: wk_shape[0],
            tau,
            gamma: gamma_v[0],
            gate_bias: bias_v[0],
            eps,
            norm_e,
            norm_h,
            norm_k,
            w_key_bf16,
            w_val_bf16,
        })
    }
}

/// Exact GPT-2 ByteLevel reverse map (unicode char -> raw byte).
fn build_bytelevel_u2b() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .filter_map(|(b, c)| char::from_u32(c).map(|ch| (ch, b)))
        .collect()
}

/// Build `token_id -> raw UTF-8 bytes` from recipient's `tokenizer.json` (`model.vocab` only,
/// matching `run_engram_pytorch.py` so special tokens are automatically skipped).
fn build_recipient_id_to_bytes(recipient_tok_json: &str) -> Result<HashMap<u32, Vec<u8>>> {
    let u2b = build_bytelevel_u2b();
    let j: Value = serde_json::from_str(recipient_tok_json).context("parse recipient tokenizer json")?;
    let vocab = j
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("recipient tokenizer missing model.vocab"))?;
    let mut id2b = HashMap::with_capacity(vocab.len());
    for (tok_str, tid_v) in vocab {
        let Some(tid) = tid_v.as_u64() else { continue };
        let mut raw = Vec::with_capacity(tok_str.len());
        let mut ok = true;
        for ch in tok_str.chars() {
            if let Some(&b) = u2b.get(&ch) {
                raw.push(b);
            } else {
                ok = false;
                break;
            }
        }
        if ok && !raw.is_empty() {
            id2b.insert(tid as u32, raw);
        }
    }
    Ok(id2b)
}

/// Exact RFC 3629 causal byte-to-UTF-8 suffix window with incomplete-codepoint holdback.
#[derive(Clone)]
struct CausalUtf8Bridge {
    max_bytes: usize,
    win: Vec<u8>,
    pend: Vec<u8>,
}

impl CausalUtf8Bridge {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            win: Vec::with_capacity(max_bytes + 32),
            pend: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn exp_len(lead: u8) -> usize {
        if lead <= 0x7F {
            1
        } else if (0xC2..=0xDF).contains(&lead) {
            2
        } else if (0xE0..=0xEF).contains(&lead) {
            3
        } else if (0xF0..=0xF4).contains(&lead) {
            4
        } else {
            0
        }
    }

    #[inline]
    fn valid_cont(buf: &[u8], b: u8) -> bool {
        if !(0x80..=0xBF).contains(&b) {
            return false;
        }
        if buf.len() == 1 {
            let lead = buf[0];
            if (lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F) {
                return false;
            }
            if (lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F) {
                return false;
            }
        }
        true
    }

    fn step_bytes(&mut self, token_bytes: &[u8]) -> Option<String> {
        for &b in token_bytes {
            if self.pend.is_empty() {
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                } else {
                    self.win.clear();
                }
            } else if Self::valid_cont(&self.pend, b) {
                self.pend.push(b);
                if self.pend.len() == Self::exp_len(self.pend[0]) {
                    self.win.extend_from_slice(&self.pend);
                    self.pend.clear();
                }
            } else {
                self.pend.clear();
                self.win.clear();
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                }
            }
        }
        if self.win.len() > self.max_bytes {
            let mut cut = self.win.len() - self.max_bytes;
            while cut < self.win.len() && (self.win[cut] & 0xC0) == 0x80 {
                cut += 1;
            }
            self.win.drain(..cut);
        }
        if !self.pend.is_empty() || self.win.is_empty() {
            return None;
        }
        String::from_utf8(self.win.clone()).ok()
    }
}

fn make_fp8_e4m3fn_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let man = (b & 0x07) as f32;
        let val = if exp == 0 {
            (man / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && man == 7.0 {
            0.0
        } else {
            (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
        };
        lut[b] = sign * val;
    }
    lut
}

fn make_ue8m0_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for u in 1..255usize {
        lut[u] = 2.0f32.powi(u as i32 - 127);
    }
    lut
}

fn build_donor_compressed_vocab(donor_tok: &Tokenizer) -> Result<Vec<i32>> {
    let rep_ws = Replace::new(ReplacePattern::Regex("[ \t\r\n]+".into()), " ")
        .map_err(|e| anyhow::anyhow!("Replace ws error: {e}"))?;
    let rep_sent = Replace::new(ReplacePattern::Regex("^ $".into()), "\u{E000}")
        .map_err(|e| anyhow::anyhow!("Replace sentinel error: {e}"))?;
    let strip = Strip::new(true, true);
    let rep_rest = Replace::new(ReplacePattern::String("\u{E000}".into()), " ")
        .map_err(|e| anyhow::anyhow!("Replace restore error: {e}"))?;

    let apply_norm = |s: &str| -> Result<String> {
        let mut ns = NormalizedString::from(s);
        NFKC.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        NFD.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        StripAccents.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        Lowercase.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        rep_ws.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        rep_sent.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        strip.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        rep_rest.normalize(&mut ns).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(ns.get().to_string())
    };

    let vocab = donor_tok.get_vocab(true);
    let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
    let vocab_size = max_id + 1;
    let mut id_to_token = vec![String::new(); vocab_size];
    for (piece, id) in &vocab {
        if (*id as usize) < vocab_size {
            id_to_token[*id as usize] = piece.clone();
        }
    }

    let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_size);
    let mut token_map = vec![-1i32; vocab_size];
    let mut next_id = 0i32;

    for tid in 0..vocab_size {
        let decoded = donor_tok
            .decode(&[tid as u32], false)
            .unwrap_or_else(|_| id_to_token[tid].clone());
        let key = if decoded.contains('\u{FFFD}') {
            id_to_token[tid].clone()
        } else {
            let s = apply_norm(&decoded).unwrap_or_else(|_| decoded.clone());
            if s.is_empty() { decoded } else { s }
        };
        let cid = *key_to_new.entry(key).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        token_map[tid] = cid;
    }

    if next_id as usize != EXPECTED_COMP_VOCAB {
        bail!(
            "donor compressed vocab mismatch: got {next_id}, expected {EXPECTED_COMP_VOCAB}"
        );
    }
    Ok(token_map)
}

fn find_l1_shard(tables_dir: &Path) -> Result<PathBuf> {
    let candidates = [
        tables_dir.join("model-00047-of-00048.safetensors"),
        tables_dir.join("engram-tables").join("engram-L1.safetensors"),
        tables_dir.join("engram-L1.safetensors"),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "Layer-1 Engram safetensors not found in {} (expected model-00047-of-00048.safetensors)",
        tables_dir.display()
    )
}

/// Runtime Layer-1 Engram bridge + zero-syscall `mmap` FP8 table reader.
pub struct EngramL1Reader {
    donor_tok: Tokenizer,
    token_map: Vec<i32>,
    offsets: [i64; 24],
    id2b: HashMap<u32, Vec<u8>>,
    mmap: Mmap,
    w_off: usize,
    s_off: usize,
    n_rows: usize,
    e4_lut: [f32; 256],
    e8_lut: [f32; 256],
}

impl EngramL1Reader {
    pub fn open(tables_dir: &Path, recipient_tok_json: &str) -> Result<Self> {
        let donor_tok_path = tables_dir.join("tokenizer.json");
        let donor_tok = Tokenizer::from_file(&donor_tok_path)
            .map_err(|e| anyhow::anyhow!("load donor tokenizer {}: {e}", donor_tok_path.display()))?;
        let token_map = build_donor_compressed_vocab(&donor_tok)?;
        let id2b = build_recipient_id_to_bytes(recipient_tok_json)?;

        let shard_path = find_l1_shard(tables_dir)?;
        let file = File::open(&shard_path)
            .with_context(|| format!("open Layer-1 Engram shard {}", shard_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Random);
        }
        let (hdr, base) = read_safetensors_header(&mmap)?;
        let obj = hdr
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("invalid safetensors header"))?;

        let w_key = obj
            .keys()
            .find(|k| *k != "__metadata__" && (k.ends_with("embed.weight") || k.ends_with(".weight")))
            .ok_or_else(|| anyhow::anyhow!("missing engram embed.weight in {}", shard_path.display()))?
            .clone();
        let s_key = obj
            .keys()
            .find(|k| {
                *k != "__metadata__"
                    && (k.ends_with("embed.weight_scale_inv")
                        || k.ends_with("scale_inv")
                        || k.ends_with(".scale"))
            })
            .ok_or_else(|| anyhow::anyhow!("missing engram scale in {}", shard_path.display()))?
            .clone();

        let (w_slice, w_shape, _) = st_slice(&mmap, &hdr, base, &w_key)?;
        let (s_slice, s_shape, _) = st_slice(&mmap, &hdr, base, &s_key)?;
        if w_shape.len() != 2 || w_shape[1] != 256 || s_shape.len() != 2 || s_shape[1] != 8 {
            bail!("unexpected Layer-1 Engram geometry: w={:?} s={:?}", w_shape, s_shape);
        }
        let w_off = w_slice.as_ptr() as usize - mmap.as_ptr() as usize;
        let s_off = s_slice.as_ptr() as usize - mmap.as_ptr() as usize;
        let n_rows = w_shape[0];

        let mut offsets = [0i64; 24];
        let mut acc = 0i64;
        for h in 0..24 {
            offsets[h] = acc;
            acc += ENGRAM_L1_PRIMES[h];
        }
        if (acc as usize) > n_rows {
            bail!("Layer-1 prime sum {acc} exceeds table rows {n_rows}");
        }

        eprintln!(
            "[mgx-engram] Ready: {} rows ({:.1} GiB zero-syscall mmap) | donor comp_vocab={} | recipient byte-map={}",
            n_rows,
            mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0),
            EXPECTED_COMP_VOCAB,
            id2b.len()
        );

        Ok(Self {
            donor_tok,
            token_map,
            offsets,
            id2b,
            mmap,
            w_off,
            s_off,
            n_rows,
            e4_lut: make_fp8_e4m3fn_lut(),
            e8_lut: make_ue8m0_lut(),
        })
    }

    fn hash_window(&self, text: &str) -> Option<[usize; 24]> {
        let enc = self.donor_tok.encode(text, false).ok()?;
        let ids = enc.get_ids();
        if ids.is_empty() {
            return None;
        }
        let pos = ids.len() - 1;
        let mut tok = [0i32; 4];
        let mut blocked = false;
        for s in 0..4 {
            let src_id = if pos >= s { ids[pos - s] as usize } else { ids[0] as usize };
            let comp = if src_id < self.token_map.len() {
                self.token_map[src_id]
            } else {
                -1
            };
            blocked = blocked || (pos < s) || (comp == -1);
            tok[s] = if blocked { ENGRAM_PAD_ID } else { comp };
        }
        let mut rolling: u64 = (tok[0] as i64 as u64).wrapping_mul(ENGRAM_L1_MULTS[0] as u64);
        let mut out = [0usize; 24];
        for i in 1..4 {
            rolling ^= (tok[i] as i64 as u64).wrapping_mul(ENGRAM_L1_MULTS[i] as u64);
            let sr = rolling as i64;
            let b0 = (i - 1) * 8;
            for h in 0..8 {
                let p = ENGRAM_L1_PRIMES[b0 + h];
                let r = sr.rem_euclid(p);
                let row = (r + self.offsets[b0 + h]) as usize;
                out[b0 + h] = row.min(self.n_rows - 1);
            }
        }
        Some(out)
    }

    #[inline]
    fn gather_row_bf16(&self, hids: &[usize; 24], dst: &mut [u16]) {
        let base_w = &self.mmap[self.w_off..];
        let base_s = &self.mmap[self.s_off..];
        for (h, &row) in hids.iter().enumerate() {
            let w_row = &base_w[row * 256..(row + 1) * 256];
            let s_row = &base_s[row * 8..(row + 1) * 8];
            let out_h = &mut dst[h * 256..(h + 1) * 256];
            for g in 0..8 {
                let sc = self.e8_lut[s_row[g] as usize];
                let g0 = g * 32;
                for j in 0..32 {
                    let v = self.e4_lut[w_row[g0 + j] as usize] * sc;
                    out_h[g0 + j] = bf16::from_f32(v).to_bits();
                }
            }
        }
    }

    /// Build `[m, 6144]` BF16 Engram memory vectors + `[m]` valid mask for either a linear chunk
    /// or a 16-node speculative verification tree (`tree_masks`).
    pub fn fetch_batch_bf16(
        &self,
        history_prefix: &[u32],
        tokens: &[u32],
        tree_masks: Option<&[u16; 16]>,
        out_bf16: &mut [u16],
        out_valid: &mut [u8],
    ) -> bool {
        let m = tokens.len();
        debug_assert!(out_bf16.len() >= m * ENGRAM_DIM);
        debug_assert!(out_valid.len() >= m);

        // Seed UTF-8 bridge from the trailing <= 128 history tokens (more than enough to saturate 256 bytes)
        let mut base_bridge = CausalUtf8Bridge::new(256);
        let tail_start = history_prefix.len().saturating_sub(128);
        for &tid in &history_prefix[tail_start..] {
            if tid == TOK_BOS {
                continue;
            }
            if let Some(raw) = self.id2b.get(&tid) {
                let _ = base_bridge.step_bytes(raw);
            }
        }

        // Compute causal UTF-8 window string for each token slot `0..m`
        let mut windows: Vec<Option<String>> = vec![None; m];
        if let Some(masks) = tree_masks {
            for i in 0..m.min(16) {
                let mut br = base_bridge.clone();
                let mask = masks[i];
                let mut last_win = None;
                for j in 0..=i {
                    if ((mask >> j) & 1) == 0 {
                        continue;
                    }
                    let tid = tokens[j];
                    if tid == TOK_BOS {
                        last_win = None;
                        continue;
                    }
                    if let Some(raw) = self.id2b.get(&tid) {
                        last_win = br.step_bytes(raw);
                    } else {
                        last_win = None;
                    }
                }
                windows[i] = last_win;
            }
        } else {
            let mut br = base_bridge;
            for i in 0..m {
                let tid = tokens[i];
                if tid == TOK_BOS {
                    windows[i] = None;
                    continue;
                }
                if let Some(raw) = self.id2b.get(&tid) {
                    windows[i] = br.step_bytes(raw);
                } else {
                    windows[i] = None;
                }
            }
        }

        // Parallelize donor tokenization + 24-head hashing + zero-syscall mmap FP8 dequant!
        let mut any_valid = false;
        if m <= 4 {
            for i in 0..m {
                let dst = &mut out_bf16[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM];
                if let Some(ref w) = windows[i] {
                    if let Some(hids) = self.hash_window(w) {
                        self.gather_row_bf16(&hids, dst);
                        out_valid[i] = 1;
                        any_valid = true;
                        continue;
                    }
                }
                dst.fill(0);
                out_valid[i] = 0;
            }
        } else {
            let valid_flags: Vec<u8> = out_bf16[..m * ENGRAM_DIM]
                .par_chunks_mut(ENGRAM_DIM)
                .enumerate()
                .map(|(i, dst)| {
                    if let Some(ref w) = windows[i] {
                        if let Some(hids) = self.hash_window(w) {
                            self.gather_row_bf16(&hids, dst);
                            return 1u8;
                        }
                    }
                    dst.fill(0);
                    0u8
                })
                .collect();
            for i in 0..m {
                out_valid[i] = valid_flags[i];
                if valid_flags[i] != 0 {
                    any_valid = true;
                }
            }
        }
        any_valid
    }
}
