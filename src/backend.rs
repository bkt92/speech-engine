use crate::audio::AudioBackend;
use crate::logger::Logger;
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice};

/// Result of a synthesis + audio playback run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthesisOutcome {
    Completed,
    Cancelled,
}

/// Common interface implemented by TTS backends (`WyomingBackend`, `OpenAiBackend`, ...).
pub trait TtsBackend: Send + Sync {
    /// Discover voices across all configured servers.
    fn discover(&self, logger: &Logger) -> DiscoverySummary;

    /// Ensure discovery has run (with cooldown on empty retry).
    fn ensure_discovered(&self, logger: &Logger);

    /// Return listed voices filtered by optional language and variant.
    fn list_voices(&self, lang: Option<&str>, variant: Option<&str>) -> Vec<ListedVoice>;

    /// Synthesize `text` and play PCM through `audio`, handling multi-server failover
    /// and prompt cancellation via `is_cancelled`.
    fn synthesize_and_play(
        &self,
        text: &str,
        settings: &SpeechSettings,
        is_cancelled: &dyn Fn() -> bool,
        audio: &dyn AudioBackend,
        logger: &Logger,
    ) -> SynthesisOutcome;

    /// Display name for `299-...` startup banner.
    fn module_name(&self) -> &'static str;
}
