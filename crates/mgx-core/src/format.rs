use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub const MGX_MAGIC: [u8; 4] = *b"MGX\0";
pub const MGX_VERSION: u32 = 1;
pub const MGX_ALIGN: u64 = 64;

#[inline]
pub const fn align64(x: u64) -> u64 {
    (x + (MGX_ALIGN - 1)) & !(MGX_ALIGN - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    #[serde(rename = "BF16")]
    BF16,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "Q8_0_GPU")]
    Q8_0Gpu,
    #[serde(rename = "FRAC_Q4_G256")]
    FracQ4G256,
    #[serde(rename = "NVFP4")]
    Nvfp4,
    #[serde(rename = "TRELLIS")]
    Trellis,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

impl TensorMeta {
    pub fn meta_u64(&self, key: &str) -> Result<u64> {
        self.meta
            .as_ref()
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_u64())
            .with_context(|| format!("missing u64 meta key `{key}`"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MgxHeader {
    pub format: String,
    pub version: u32,
    pub arch: String,
    pub profile: String,
    pub config: serde_json::Value,
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub tensors: BTreeMap<String, TensorMeta>,
}

pub struct MgxFile {
    pub path: PathBuf,
    pub header: MgxHeader,
    pub data_base: u64,
    mmap: Mmap,
}

impl MgxFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).with_context(|| format!("mmap {}", path.display()))? };
        if mmap.len() < 16 || mmap[0..4] != MGX_MAGIC {
            bail!("{}: invalid MGX magic", path.display());
        }
        let ver = u32::from_le_bytes(mmap[4..8].try_into()?);
        if ver != MGX_VERSION {
            bail!("{}: unsupported MGX version {ver}", path.display());
        }
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
        if 16 + hdr_len > mmap.len() {
            bail!("{}: truncated MGX header", path.display());
        }
        let header: MgxHeader = serde_json::from_slice(&mmap[16..16 + hdr_len])
            .with_context(|| format!("parse MGX header in {}", path.display()))?;
        let data_base = align64((16 + hdr_len) as u64);
        Ok(Self {
            path,
            header,
            data_base,
            mmap,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let meta = self
            .header
            .tensors
            .get(name)
            .with_context(|| format!("tensor `{name}` not found in {}", self.path.display()))?;
        let start = (self.data_base + meta.offset) as usize;
        let end = start + meta.nbytes as usize;
        if end > self.mmap.len() {
            bail!("tensor `{name}` out of bounds ({end} > {})", self.mmap.len());
        }
        Ok((meta, &self.mmap[start..end]))
    }

    pub fn tokenizer_json(&self) -> Option<&str> {
        self.header
            .metadata
            .get("tokenizer_json")
            .and_then(|v| v.as_str())
    }
}

/// Lossless BF16 token embedding table residing in host RAM (`[vocab, hidden]` u16 = 2.69 GB).
/// Zero VRAM footprint; O(1) row lookup (`13.3 KB/token`) copied into device staging buffer.
pub struct HostEmbedTable {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Owned BF16 raw u16 rows (copied or mmapped in host RAM).
    pub data: Vec<u16>,
}

impl HostEmbedTable {
    pub fn from_mgx(mgx: &MgxFile) -> Result<Self> {
        let (meta, bytes) = mgx.tensor("embed_tokens.weight")?;
        if meta.dtype != DType::BF16 || meta.shape.len() != 2 {
            bail!(
                "embed_tokens.weight expected BF16 2D, got {:?} {:?}",
                meta.dtype,
                meta.shape
            );
        }
        let vocab_size = meta.shape[0];
        let hidden_size = meta.shape[1];
        let mut data = vec![0u16; vocab_size * hidden_size];
        bytemuck::cast_slice_mut::<u16, u8>(&mut data).copy_from_slice(bytes);
        Ok(Self {
            vocab_size,
            hidden_size,
            data,
        })
    }

    #[inline]
    pub fn row(&self, tok: u32) -> &[u16] {
        let id = (tok as usize).min(self.vocab_size - 1);
        let off = id * self.hidden_size;
        &self.data[off..off + self.hidden_size]
    }

    pub fn gather_into(&self, tokens: &[u32], dst: &mut [u16]) {
        let h = self.hidden_size;
        debug_assert!(dst.len() >= tokens.len() * h);
        for (i, &t) in tokens.iter().enumerate() {
            dst[i * h..(i + 1) * h].copy_from_slice(self.row(t));
        }
    }
}
