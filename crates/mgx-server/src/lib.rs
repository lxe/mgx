#[cfg(feature = "metal")]
pub use mgx_metal as backend;
#[cfg(not(feature = "metal"))]
pub use mgx_cuda as backend;

pub mod sampling;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod server;
pub mod suffix;
