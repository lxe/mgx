//! Pure-Rust GGUF v2/v3 Control Vector loader for runtime orthogonal residual projection
//! (`h -= scale * (h · v_l) * v_l` after decoder layer `l`, matching `llama.cpp --cvec-mode project`).
//!
//! Designed for e.g. `alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction` (`direction.1` .. `direction.51`,
//! 1.36 MB F32, 0.0095 KL drift, 0/82 JailbreakBench refusals, zero extra model-weight RAM).

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub struct ControlVector {
    /// Contiguous `[n_layers * hidden_size]` unit-normalized F32 directions (zeros where inactive).
    pub dirs_f32: Vec<f32>,
    /// Per-layer active mask (`1` if layer `l` has a direction vector, `0` otherwise).
    pub layer_mask: Vec<u8>,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_active: usize,
}

fn read_u32(f: &mut File) -> Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(f: &mut File) -> Result<String> {
    let len = read_u64(f)? as usize;
    anyhow::ensure!(len <= 16 * 1024 * 1024, "GGUF string too long: {len}");
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf).context("GGUF string UTF-8")?)
}

fn skip_gguf_value(f: &mut File, vtype: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => {
            f.seek(SeekFrom::Current(1))?;
        }
        2 | 3 => {
            f.seek(SeekFrom::Current(2))?;
        }
        4 | 5 | 6 => {
            f.seek(SeekFrom::Current(4))?;
        }
        10 | 11 | 12 => {
            f.seek(SeekFrom::Current(8))?;
        }
        8 => {
            let _ = read_gguf_string(f)?;
        }
        9 => {
            let etype = read_u32(f)?;
            let count = read_u64(f)?;
            for _ in 0..count {
                skip_gguf_value(f, etype)?;
            }
        }
        other => bail!("unsupported GGUF metadata value type {other}"),
    }
    Ok(())
}

impl ControlVector {
    /// Load a `llama.cpp` control-vector GGUF (`direction.<l>` tensors) and normalize each
    /// active layer vector to exact unit L2 norm for orthogonal projection.
    pub fn load_gguf(path: &Path, n_layers: usize, hidden_size: usize) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open cvec {}", path.display()))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("{}: expected GGUF magic, got {:?}", path.display(), magic);
        }
        let version = read_u32(&mut f)?;
        if version != 2 && version != 3 {
            bail!("{}: unsupported GGUF version {version}", path.display());
        }
        let n_tensors = read_u64(&mut f)? as usize;
        let n_kv = read_u64(&mut f)? as usize;

        let mut alignment: u64 = 32;
        for _ in 0..n_kv {
            let key = read_gguf_string(&mut f)?;
            let vtype = read_u32(&mut f)?;
            if key == "general.alignment" && vtype == 4 {
                alignment = read_u32(&mut f)? as u64;
            } else {
                skip_gguf_value(&mut f, vtype)?;
            }
        }

        struct TensorInfo {
            name: String,
            dim0: usize,
            ggml_type: u32,
            offset: u64,
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_string(&mut f)?;
            let ndim = read_u32(&mut f)? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u64(&mut f)? as usize);
            }
            let ggml_type = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            let total_elems: usize = dims.iter().product();
            infos.push(TensorInfo {
                name,
                dim0: total_elems,
                ggml_type,
                offset,
            });
        }

        let pos = f.stream_position()?;
        let align = alignment.max(1);
        let data_base = (pos + align - 1) & !(align - 1);

        let mut dirs_f32 = vec![0.0f32; n_layers * hidden_size];
        let mut layer_mask = vec![0u8; n_layers];
        let mut n_active = 0usize;

        for ti in infos {
            let Some(rest) = ti.name.strip_prefix("direction.") else {
                continue;
            };
            let Ok(layer_idx) = rest.parse::<usize>() else {
                continue;
            };
            if layer_idx >= n_layers {
                continue;
            }
            if ti.dim0 != hidden_size {
                bail!(
                    "{}: tensor {} has {} elements, expected hidden_size={}",
                    path.display(),
                    ti.name,
                    ti.dim0,
                    hidden_size
                );
            }
            f.seek(SeekFrom::Start(data_base + ti.offset))?;
            let dst = &mut dirs_f32[layer_idx * hidden_size..(layer_idx + 1) * hidden_size];
            match ti.ggml_type {
                0 => {
                    // GGML_TYPE_F32
                    let mut raw = vec![0u8; hidden_size * 4];
                    f.read_exact(&mut raw)?;
                    for (i, ch) in raw.chunks_exact(4).enumerate() {
                        dst[i] = f32::from_le_bytes(ch.try_into().unwrap());
                    }
                }
                1 => {
                    // GGML_TYPE_F16
                    let mut raw = vec![0u8; hidden_size * 2];
                    f.read_exact(&mut raw)?;
                    for (i, ch) in raw.chunks_exact(2).enumerate() {
                        dst[i] = f16::from_le_bytes(ch.try_into().unwrap()).to_f32();
                    }
                }
                30 => {
                    // GGML_TYPE_BF16
                    let mut raw = vec![0u8; hidden_size * 2];
                    f.read_exact(&mut raw)?;
                    for (i, ch) in raw.chunks_exact(2).enumerate() {
                        dst[i] = bf16::from_le_bytes(ch.try_into().unwrap()).to_f32();
                    }
                }
                other => bail!("{}: unsupported ggml_type {other} for {}", path.display(), ti.name),
            }

            let norm_sq: f64 = dst.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                let inv = (1.0 / norm) as f32;
                for x in dst.iter_mut() {
                    *x *= inv;
                }
                layer_mask[layer_idx] = 1;
                n_active += 1;
            }
        }

        anyhow::ensure!(
            n_active > 0,
            "{}: no valid `direction.<layer>` tensors found for n_layers={n_layers}, H={hidden_size}",
            path.display()
        );

        Ok(Self {
            dirs_f32,
            layer_mask,
            n_layers,
            hidden_size,
            n_active,
        })
    }
}
