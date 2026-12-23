//! Minimal pure-Rust DongLao-TTS student inference runtime (CPU, GGUF, streaming).
//!
//! Adapted from `DongLaoAI/donglao-tts/rust` (MIT License). Drops the unused voice-cloning
//! encoder and reference test harness, and adds static in-memory GGUF and `.npy` voice loading
//! so `sd_donglao` can run as a single self-contained binary with zero runtime dependencies.

mod decoder;
mod engine;
mod gguf;
mod lm;
mod matrix;
mod pool;
mod simd;
mod text;

pub use engine::{Engine, Params, Request, Stats, Voice, SAMPLE_RATE};
pub use text::{split_chunks, Boundary, Frontend};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
