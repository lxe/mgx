#[cfg(feature = "cuda")]
pub mod dflash2;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod handoff;
#[cfg(feature = "cuda")]
pub mod model;
#[cfg(feature = "cuda")]
pub mod weights;

#[cfg(feature = "cuda")]
pub use dflash2::{DFlash2Engine, DraftBlockResult, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K};
pub use handoff::Topology;
#[cfg(feature = "cuda")]
pub use model::MgxEngine;
