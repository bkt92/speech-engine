use crate::audio::{AudioBackend, AudioError};
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::Config;
use crate::logger::Logger;
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice, VoiceEndpoint, VoiceRegistry};
use crate::wyoming::{synthesize_stream, SynthesisEvent, WyomingError};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

const REDISCOVERY_COOLDOWN: Duration = Duration::from_secs(5);

/// `TtsBackend` implementation for multi-server Wyoming TCP TTS.
pub struct WyomingBackend {
    config: Config,
    registry: RwLock<Option<VoiceRegistry>>,
    last_discovery: Mutex<Option<Instant>>,
}

impl WyomingBackend {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            registry: RwLock::new(None),
            last_discovery: Mutex::new(None),
        }
    }
}

impl TtsBackend for WyomingBackend {
    fn module_name(&self) -> &'static str {
        "sd_wyoming"
    }

    fn discover(&self, logger: &Logger) -> DiscoverySummary {
        let reg = VoiceRegistry::discover(&self.config, logger);
        let summary = reg.summary().clone();
        *self.registry.write().unwrap() = Some(reg);
        *self.last_discovery.lock().unwrap() = Some(Instant::now());
        summary
    }

    fn ensure_discovered(&self, logger: &Logger) {
        let (has_registry, is_empty) = {
            let guard = self.registry.read().unwrap();
            match &*guard {
                None => (false, true),
                Some(reg) => (true, reg.is_empty()),
            }
        };

        if has_registry && !is_empty {
            return;
        }

        if has_registry {
            let recent = self
                .last_discovery
                .lock()
                .unwrap()
                .map(|t| t.elapsed() < REDISCOVERY_COOLDOWN)
                .unwrap_or(false);
            if recent {
                return;
            }
        }

        let _ = self.discover(logger);
    }

    fn list_voices(&self, lang: Option<&str>, variant: Option<&str>) -> Vec<ListedVoice> {
        let guard = self.registry.read().unwrap();
        match &*guard {
            Some(reg) => reg
                .list_voices(lang, variant)
                .into_iter()
                .cloned()
                .collect(),
            None => Vec::new(),
        }
    }

    fn synthesize_and_play(
        &self,
        text: &str,
        settings: &SpeechSettings,
        is_cancelled: &dyn Fn() -> bool,
        audio: &dyn AudioBackend,
        logger: &Logger,
    ) -> SynthesisOutcome {
        self.ensure_discovered(logger);

        let targets: Vec<VoiceEndpoint> = {
            let guard = self.registry.read().unwrap();
            match &*guard {
                Some(reg) => reg.resolve_targets(
                    settings.synthesis_voice.as_deref(),
                    settings.language.as_deref(),
                ),
                None => Vec::new(),
            }
        };

        if targets.is_empty() {
            logger.error("no Wyoming servers available for synthesis");
            return SynthesisOutcome::Completed;
        }

        for (idx, target) in targets.iter().enumerate() {
            if is_cancelled() {
                return SynthesisOutcome::Cancelled;
            }

            logger.info(&format!(
                "synthesizing via '{}' ({}) voice='{}' lang='{}' ({} chars)",
                target.server_name,
                target.addr,
                target.remote_voice_name,
                target.full_lang,
                text.chars().count()
            ));

            let mut sink_slot: Option<Box<dyn crate::audio::AudioSink>> = None;
            let mut audio_started = false;

            let synth_res = synthesize_stream(
                &target.addr,
                text,
                non_empty(&target.remote_voice_name),
                non_empty(&target.full_lang),
                target.speaker.as_deref(),
                self.config.connect_timeout,
                self.config.synthesis_timeout,
                is_cancelled,
                |ev| match ev {
                    SynthesisEvent::AudioStart(fmt) => {
                        audio_started = true;
                        let sink = audio.open(fmt, settings.volume).map_err(|e| match e {
                            AudioError::Cancelled => WyomingError::Cancelled,
                            other => WyomingError::Protocol(other.to_string()),
                        })?;
                        sink_slot = Some(sink);
                        Ok(())
                    }
                    SynthesisEvent::AudioChunk(pcm) => {
                        let Some(ref mut sink) = sink_slot else {
                            return Ok(());
                        };
                        sink.write_pcm(pcm, is_cancelled).map_err(|e| match e {
                            AudioError::Cancelled => WyomingError::Cancelled,
                            other => WyomingError::Protocol(other.to_string()),
                        })
                    }
                },
            );

            match synth_res {
                Ok(()) => {
                    if let Some(sink) = sink_slot.take() {
                        match sink.finish(is_cancelled) {
                            Ok(()) => return SynthesisOutcome::Completed,
                            Err(AudioError::Cancelled) => return SynthesisOutcome::Cancelled,
                            Err(e) => {
                                logger.error(&format!("audio finish error: {}", e));
                                return SynthesisOutcome::Completed;
                            }
                        }
                    }
                    return SynthesisOutcome::Completed;
                }
                Err(WyomingError::Cancelled) => {
                    drop(sink_slot);
                    return SynthesisOutcome::Cancelled;
                }
                Err(e) => {
                    drop(sink_slot);
                    let has_fallback = idx + 1 < targets.len();
                    if !audio_started && has_fallback {
                        logger.warn(&format!(
                            "server '{}' ({}) failed before audio started ({}), failing over to next server",
                            target.server_name, target.addr, e
                        ));
                        continue;
                    }
                    logger.error(&format!(
                        "synthesis failed on '{}' ({}): {}",
                        target.server_name, target.addr, e
                    ));
                    return SynthesisOutcome::Completed;
                }
            }
        }

        SynthesisOutcome::Completed
    }
}

fn non_empty(s: &str) -> Option<&str> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}
