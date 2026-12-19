//! Lock-free NCCL-free TP=2 exchange over Write-Combined mapped host memory.
//!
//! Two ping-pong slots (`slot = sync_idx & 1`) per direction (`g0 -> g1`, `g1 -> g0`),
//! 64-byte-aligned static flag slots for Dual-GPU CUDA Graphs, and tiny vocab-sharded
//! top-64 exchange (`512 B/tok`) for `lm_head`.

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::gpu::HostBuf;
#[cfg(feature = "cuda")]
use anyhow::Result;

pub const MAX_EXCHANGE_TOKENS: usize = 2048;
pub const HIDDEN_DIM: usize = 6656;
pub const TOPK_EXCHANGE: usize = 64;
/// 52 layers x 2 all-reduces x 4 full-duplex chunks + extra slots = 512 sync slots!
pub const MAX_SYNC_SLOTS: usize = 512;

// Coherent flags & tiny top-k return buffer (NON-WC: fast host & GPU polling + strict ordering!)
pub const OFF_FLAGS_G0_TO_G1: usize = 0;
pub const OFF_FLAGS_G1_TO_G0: usize = MAX_SYNC_SLOTS * 64;
pub const FLAGS_CLEAR_BYTES: usize = OFF_FLAGS_G1_TO_G0 + MAX_SYNC_SLOTS * 64;
// Vocab-sharded top-64 return buffer (GPU1 -> GPU0): [MAX_EXCHANGE_TOKENS, 64] f32 + i32
pub const OFF_TOPK_VAL_G1: usize = (FLAGS_CLEAR_BYTES + 4095) & !4095;
pub const OFF_TOPK_ID_G1: usize = OFF_TOPK_VAL_G1 + MAX_EXCHANGE_TOKENS * TOPK_EXCHANGE * 4;
// DFlash-2 2-GPU split lm_head top-16 return buffer (GPU1 -> GPU0): [15, 16] f32 + i32
pub const OFF_DF_TOPK_VAL_G1: usize = OFF_TOPK_ID_G1 + MAX_EXCHANGE_TOKENS * TOPK_EXCHANGE * 4;
pub const OFF_DF_TOPK_ID_G1: usize = OFF_DF_TOPK_VAL_G1 + 1024;
pub const FLAGS_TOTAL_BYTES: usize = OFF_DF_TOPK_ID_G1 + 1024 + 4096;

// Write-Combined payload buffer (128B PCIe bursts for BF16/Q8_0 activations + DFlash-2 xq!)
// Two ping-pong BF16 buffers per direction: [2][MAX_EXCHANGE_TOKENS][HIDDEN_DIM] u16
// 2 * 2048 * 6656 * 2 B = 54.5 MB per direction (also reused as Q8_0 qs + sc!)
pub const SLOT_BYTES: usize = MAX_EXCHANGE_TOKENS * HIDDEN_DIM * 2;
pub const OFF_BUF_G0_TO_G1: usize = 0;
pub const OFF_BUF_G1_TO_G0: usize = 2 * SLOT_BYTES;
// Q8_0 scale plane inside each slot starts after `MAX_EXCHANGE_TOKENS * HIDDEN_DIM` bytes
pub const SLOT_SC_OFFSET: usize = MAX_EXCHANGE_TOKENS * HIDDEN_DIM;
// DFlash-2 2-GPU split lm_head quantized activation broadcast (GPU0 -> GPU1): [15, 6656] i8 + scale + gsum
pub const OFF_DF_XQ_G0_TO_G1: usize = OFF_BUF_G1_TO_G0 + 2 * SLOT_BYTES;
pub const OFF_DF_XSC_G0_TO_G1: usize = OFF_DF_XQ_G0_TO_G1 + 102400;
pub const OFF_DF_XGS_G0_TO_G1: usize = OFF_DF_XSC_G0_TO_G1 + 256;
pub const PAYLOAD_TOTAL_BYTES: usize = OFF_DF_XGS_G0_TO_G1 + 2048 + 4096;

// Dedicated sync slots for PP=2 micro-batched prefill, 2-GPU split DFlash-2 lm_head & Target lm_head
pub const SYNC_SLOT_PP_MB0: usize = 400; // 400..431 (up to 32 concurrent micro-batches!)
pub const SYNC_SLOT_PP_FINAL_XQ: usize = 432;
pub const SYNC_SLOT_LM_HEAD: usize = 500;
pub const SYNC_SLOT_DF_XQ: usize = 502;
pub const SYNC_SLOT_DF_TOPK: usize = 503;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Topology {
    Tp2,
    SingleGpu,
}

impl Default for Topology {
    fn default() -> Self {
        Self::Tp2
    }
}

impl Topology {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tp2" | "tp" | "dual" => Some(Self::Tp2),
            "single" | "single-gpu" | "tp1" | "gpu0" => Some(Self::SingleGpu),
            _ => None,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct Tp2Exchange {
    pub flags_buf: HostBuf,
    pub payload_buf: HostBuf,
    pub epoch: u32,
}

#[cfg(feature = "cuda")]
impl Tp2Exchange {
    pub fn new() -> Result<Self> {
        let use_wc = std::env::var("MGX_TP2_WC")
            .map(|v| v != "0")
            .unwrap_or(true);
        // Flags + small top-k results stay in coherent non-WC pinned host memory;
        // bulk activation payloads use Write-Combined pinned host memory for full 128B PCIe bursts!
        let flags_buf = HostBuf::new(FLAGS_TOTAL_BYTES, false)?;
        let payload_buf = HostBuf::new(PAYLOAD_TOTAL_BYTES, use_wc)?;
        Ok(Self {
            flags_buf,
            payload_buf,
            epoch: 0,
        })
    }

    #[inline]
    pub fn flag_ptr(&self, offset: usize) -> u64 {
        self.flags_buf.dev_ptr + offset as u64
    }

    #[inline]
    pub fn payload_ptr(&self, offset: usize) -> u64 {
        self.payload_buf.dev_ptr + offset as u64
    }

    #[inline]
    pub fn flag_g0_to_g1(&self, slot: usize) -> u64 {
        self.flag_ptr(OFF_FLAGS_G0_TO_G1 + slot * 64)
    }

    #[inline]
    pub fn flag_g1_to_g0(&self, slot: usize) -> u64 {
        self.flag_ptr(OFF_FLAGS_G1_TO_G0 + slot * 64)
    }

    #[inline]
    pub fn buf_g0_to_g1(&self, ping: usize) -> u64 {
        self.payload_ptr(OFF_BUF_G0_TO_G1 + (ping & 1) * SLOT_BYTES)
    }

    #[inline]
    pub fn buf_g1_to_g0(&self, ping: usize) -> u64 {
        self.payload_ptr(OFF_BUF_G1_TO_G0 + (ping & 1) * SLOT_BYTES)
    }

    #[inline]
    pub fn topk_val_g1(&self) -> u64 {
        self.flag_ptr(OFF_TOPK_VAL_G1)
    }

    #[inline]
    pub fn topk_id_g1(&self) -> u64 {
        self.flag_ptr(OFF_TOPK_ID_G1)
    }

    #[inline]
    pub fn df_xq_g0_to_g1(&self) -> u64 {
        self.payload_ptr(OFF_DF_XQ_G0_TO_G1)
    }

    #[inline]
    pub fn df_xsc_g0_to_g1(&self) -> u64 {
        self.payload_ptr(OFF_DF_XSC_G0_TO_G1)
    }

    #[inline]
    pub fn df_xgs_g0_to_g1(&self) -> u64 {
        self.payload_ptr(OFF_DF_XGS_G0_TO_G1)
    }

    #[inline]
    pub fn df_topk_val_g1(&self) -> u64 {
        self.flag_ptr(OFF_DF_TOPK_VAL_G1)
    }

    #[inline]
    pub fn df_topk_id_g1(&self) -> u64 {
        self.flag_ptr(OFF_DF_TOPK_ID_G1)
    }

    pub fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.epoch
    }
}
