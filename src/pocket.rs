use crate::audio::{AudioBackend, AudioError, AudioSink};
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::normalize_lang_prefix;
use crate::kitten::f32_to_s16le;
use crate::logger::Logger;
use crate::openai::sd_rate_to_openai_speed;
use crate::pocket_config::PocketConfig;
use crate::pocket_model::{
    AnyPocketModel, ModelLoadParams, ModelYamlConfig, PocketTokenizer, StreamError, WeightsSource,
    EMBEDDED_7M_REFL_YAML,
};
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice};
use crate::text_rules::CustomRules;
use crate::wyoming::AudioFormat;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, OnceLock, RwLock};
use std::thread;
use std::time::Duration;

/// Pocket TTS 7M outputs 24 kHz mono float32 waveforms.
pub const POCKET_SAMPLE_RATE: u32 = 24_000;
const DEFAULT_NUM_THREADS: usize = 4;

/// A single precomputed voice embedding embedded in `sd_pocket`.
#[derive(Clone, Copy)]
pub struct EmbeddedPocketVoice {
    pub key: &'static str,
    pub display_name: &'static str,
    pub safetensors: &'static [u8],
}

/// Static Pocket TTS 7M REFL assets embedded directly inside `sd_pocket`.
#[derive(Clone, Copy)]
pub struct EmbeddedPocketAssets {
    pub model_safetensors: &'static [u8],
    pub tokenizer_json: &'static [u8],
    pub voices: &'static [EmbeddedPocketVoice],
}

#[derive(Clone, Debug)]
struct VoiceMeta {
    key: String,
    display_name: String,
    short_lang: String,
    variant: String,
    source: VoiceBytesSource,
}

#[derive(Clone, Debug)]
enum VoiceBytesSource {
    Embedded(&'static [u8]),
    File(PathBuf),
}

impl VoiceBytesSource {
    fn load_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Embedded(bytes) => Ok(bytes.to_vec()),
            Self::File(path) => fs::read(path)
                .map_err(|e| format!("failed to read voice file '{}': {}", path.display(), e)),
        }
    }
}

struct PocketEngine {
    model: AnyPocketModel,
    listed: Vec<VoiceMeta>,
    by_key: HashMap<String, usize>,
    sample_rate: u32,
}

static XN_THREADS_INIT: OnceLock<()> = OnceLock::new();

fn configure_xn_threads(configured: usize) {
    XN_THREADS_INIT.get_or_init(|| {
        if configured > 0 {
            xn::set_num_threads(configured);
        } else if env::var_os("RAYON_NUM_THREADS").is_none() {
            let cpus = thread::available_parallelism().map_or(1, |n| n.get());
            xn::set_num_threads(DEFAULT_NUM_THREADS.min(cpus));
        }
    });
}

impl PocketEngine {
    fn load(
        config: &PocketConfig,
        assets: EmbeddedPocketAssets,
        logger: &Logger,
    ) -> Result<Self, String> {
        configure_xn_threads(config.threads);

        let yaml_str = match config.config_path {
            Some(ref p) => fs::read_to_string(p)
                .map_err(|e| format!("failed to read config_path '{}': {}", p.display(), e))?,
            None => EMBEDDED_7M_REFL_YAML.to_string(),
        };
        let yaml_cfg = ModelYamlConfig::parse(&yaml_str)?;
        let n_bins = yaml_cfg.flow_lm.lookup_table.n_bins;

        let tokenizer = match config.tokenizer_path {
            Some(ref p) => Arc::new(PocketTokenizer::from_file(p, n_bins)?),
            None => Arc::new(PocketTokenizer::from_bytes(assets.tokenizer_json, n_bins)?),
        };

        let weights_source = match config.model_path {
            Some(ref p) => {
                logger.info(&format!(
                    "loading external Pocket TTS model '{}' (quantize={})",
                    p.display(),
                    config.quantize
                ));
                WeightsSource::File(p.as_path())
            }
            None => {
                logger.info(&format!(
                    "loading embedded Pocket TTS 7M REFL model ({:.1} MB, quantize={})",
                    assets.model_safetensors.len() as f64 / (1024.0 * 1024.0),
                    config.quantize
                ));
                WeightsSource::Bytes(assets.model_safetensors)
            }
        };

        let (custom_rules, rule_warnings, rules_file) = CustomRules::load(
            config.custom_rules_path.as_deref(),
            config.disable_default_custom_rules,
            &config.inline_rules,
        );
        for w in rule_warnings {
            logger.warn(&format!("custom rules: {}", w));
        }
        if !custom_rules.is_empty() {
            if let Some(ref p) = rules_file {
                logger.info(&format!(
                    "loaded {} custom rules (shared file: {})",
                    custom_rules.len(),
                    p.display()
                ));
            } else {
                logger.info(&format!(
                    "loaded {} inline custom rules",
                    custom_rules.len()
                ));
            }
        }

        let load_params = ModelLoadParams {
            temperature: config.temperature,
            eos_threshold: config.eos_threshold,
            noise_clamp: config.noise_clamp,
            seed: config.seed,
            normalize: config.normalize,
            normalize_rules: config.normalize_rules,
            custom_rules,
        };

        let model = AnyPocketModel::load(
            config.quantize,
            yaml_cfg,
            weights_source,
            tokenizer,
            load_params,
        )?;
        let sample_rate = model.sample_rate();

        let (listed, by_key) = build_voice_catalog(assets.voices, config.voices_dir.as_deref());
        if listed.is_empty() {
            return Err("no Pocket TTS voices available".to_string());
        }

        logger.info(&format!(
            "Pocket TTS 7M ready ({} voices, {} Hz, quantize={})",
            listed.len(),
            sample_rate,
            config.quantize
        ));

        Ok(Self {
            model,
            listed,
            by_key,
            sample_rate,
        })
    }

    fn resolve_voice<'a>(
        &'a self,
        settings: &SpeechSettings,
        default_voice: &str,
    ) -> &'a VoiceMeta {
        // 1. Explicit synthesis_voice (case-insensitive, optional "pocket:" prefix)
        if let Some(req) = settings
            .synthesis_voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            if let Some(v) = self.find_voice(req) {
                return v;
            }
        }

        // 2. Speech Dispatcher voice_type (MALE1..3 / FEMALE1..3 / CHILD_*) for espeak-ng drop-in
        if let Some(vt) = settings
            .voice_type
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let mapped = match vt.to_ascii_uppercase().as_str() {
                "FEMALE1" => Some("alba"),
                "FEMALE2" => Some("caro_davy"),
                "FEMALE3" => Some("fantine"),
                "CHILD_FEMALE" => Some("anna"),
                "MALE1" => Some("marius"),
                "MALE2" => Some("javert"),
                "MALE3" => Some("charles"),
                "CHILD_MALE" => Some("bill_boerst"),
                _ => None,
            };
            if let Some(candidate) = mapped {
                if let Some(v) = self.find_voice(candidate) {
                    return v;
                }
            }
        }

        // 3. Configured default_voice
        if let Some(v) = self.find_voice(default_voice) {
            return v;
        }

        // 4. First available voice
        &self.listed[0]
    }

    fn find_voice(&self, query: &str) -> Option<&VoiceMeta> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        let q = q.rsplit_once(':').map(|(_, v)| v).unwrap_or(q);
        let lower = q.to_ascii_lowercase();
        if let Some(&idx) = self.by_key.get(&lower) {
            return Some(&self.listed[idx]);
        }
        self.listed
            .iter()
            .find(|v| v.display_name.eq_ignore_ascii_case(q))
    }
}

fn build_voice_catalog(
    embedded: &[EmbeddedPocketVoice],
    external_dir: Option<&Path>,
) -> (Vec<VoiceMeta>, HashMap<String, usize>) {
    let mut listed: Vec<VoiceMeta> = Vec::new();
    let mut by_key: HashMap<String, usize> = HashMap::new();

    for ev in embedded {
        let key = ev.key.to_ascii_lowercase();
        if by_key.contains_key(&key) {
            continue;
        }
        let idx = listed.len();
        by_key.insert(key.clone(), idx);
        listed.push(VoiceMeta {
            key,
            display_name: ev.display_name.to_string(),
            short_lang: "en".to_string(),
            variant: "none".to_string(),
            source: VoiceBytesSource::Embedded(ev.safetensors),
        });
    }

    if let Some(dir) = external_dir {
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|s| s.to_str())
                            .map_or(false, |ext| ext.eq_ignore_ascii_case("safetensors"))
                })
                .collect();
            paths.sort();

            for path in paths {
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let key = stem.to_ascii_lowercase();
                if let Some(&existing_idx) = by_key.get(&key) {
                    listed[existing_idx].source = VoiceBytesSource::File(path);
                } else {
                    let idx = listed.len();
                    by_key.insert(key.clone(), idx);
                    listed.push(VoiceMeta {
                        key,
                        display_name: title_case_voice(stem),
                        short_lang: "en".to_string(),
                        variant: "none".to_string(),
                        source: VoiceBytesSource::File(path),
                    });
                }
            }
        }
    }

    (listed, by_key)
}

fn title_case_voice(stem: &str) -> String {
    stem.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join("_")
}

/// Native embedded `TtsBackend` powered by Kyutai Pocket TTS 7M (`english_7m_refl_2026-10`).
pub struct PocketBackend {
    config: PocketConfig,
    assets: EmbeddedPocketAssets,
    engine: RwLock<Option<PocketEngine>>,
}

impl PocketBackend {
    pub fn new(config: PocketConfig, assets: EmbeddedPocketAssets) -> Self {
        Self {
            config,
            assets,
            engine: RwLock::new(None),
        }
    }

    /// Directly synthesize text into 24 kHz mono f32 audio (useful for tests & benchmarks).
    pub fn synthesize_samples(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        logger: &Logger,
    ) -> Result<Vec<f32>, String> {
        self.ensure_discovered(logger);
        let guard = self.engine.read().unwrap();
        let eng = guard
            .as_ref()
            .ok_or_else(|| "Pocket TTS engine failed to initialize".to_string())?;

        let mut settings = SpeechSettings::default();
        settings.synthesis_voice = voice.map(str::to_string);
        let meta = eng.resolve_voice(&settings, &self.config.default_voice);
        let voice_bytes = meta.source.load_bytes()?;

        let mut out = Vec::new();
        let mut wsola = if (speed - 1.0).abs() > 0.02 {
            Some(StreamingWsola::new(eng.sample_rate as usize, speed))
        } else {
            None
        };

        let never_cancel = || false;
        let mut on_chunk = |chunk: &[f32]| -> Result<(), StreamError> {
            if let Some(ref mut w) = wsola {
                out.extend_from_slice(&w.process(chunk));
            } else {
                out.extend_from_slice(chunk);
            }
            Ok(())
        };

        eng.model
            .synthesize_stream(
                &meta.key,
                &voice_bytes,
                text,
                self.config.max_tokens,
                self.config.frames_after_eos,
                &never_cancel,
                &mut on_chunk,
            )
            .map_err(|e| match e {
                StreamError::Cancelled => "cancelled".to_string(),
                StreamError::Other(msg) => msg,
            })?;

        if let Some(mut w) = wsola {
            out.extend_from_slice(&w.finish());
        }

        Ok(out)
    }
}

impl TtsBackend for PocketBackend {
    fn module_name(&self) -> &'static str {
        "sd_pocket"
    }

    fn discover(&self, logger: &Logger) -> DiscoverySummary {
        {
            let guard = self.engine.read().unwrap();
            if let Some(ref eng) = *guard {
                return DiscoverySummary {
                    total_servers: 1,
                    reachable_servers: 1,
                    total_voices: eng.listed.len(),
                };
            }
        }

        match PocketEngine::load(&self.config, self.assets, logger) {
            Ok(eng) => {
                let count = eng.listed.len();
                *self.engine.write().unwrap() = Some(eng);
                DiscoverySummary {
                    total_servers: 1,
                    reachable_servers: 1,
                    total_voices: count,
                }
            }
            Err(e) => {
                logger.error(&format!("Pocket TTS initialization error: {}", e));
                DiscoverySummary {
                    total_servers: 1,
                    reachable_servers: 0,
                    total_voices: 0,
                }
            }
        }
    }

    fn ensure_discovered(&self, logger: &Logger) {
        if self.engine.read().unwrap().is_some() {
            return;
        }
        let _ = self.discover(logger);
    }

    fn list_voices(&self, lang: Option<&str>, variant: Option<&str>) -> Vec<ListedVoice> {
        let req_lang = lang
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*")
            .map(normalize_lang_prefix);
        let req_variant = variant
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*");

        let guard = self.engine.read().unwrap();
        let Some(ref eng) = *guard else {
            return Vec::new();
        };

        eng.listed
            .iter()
            .filter(|v| {
                let lang_ok = match &req_lang {
                    Some(l) => v.short_lang.eq_ignore_ascii_case(l),
                    None => true,
                };
                let var_ok = match req_variant {
                    Some(var) => v.variant.eq_ignore_ascii_case(var),
                    None => true,
                };
                lang_ok && var_ok
            })
            .map(|v| ListedVoice {
                display_name: v.display_name.clone(),
                short_lang: v.short_lang.clone(),
                variant: v.variant.clone(),
            })
            .collect()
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

        let guard = self.engine.read().unwrap();
        let Some(ref eng) = *guard else {
            logger.error("Pocket TTS engine unavailable; cannot synthesize");
            return SynthesisOutcome::Completed;
        };

        if is_cancelled() {
            return SynthesisOutcome::Cancelled;
        }

        let trimmed = text.trim();
        if trimmed.is_empty() {
            return SynthesisOutcome::Completed;
        }

        let voice_meta = eng.resolve_voice(settings, &self.config.default_voice);
        let voice_bytes = match voice_meta.source.load_bytes() {
            Ok(b) => b,
            Err(e) => {
                logger.error(&format!("Pocket TTS voice load error: {}", e));
                return SynthesisOutcome::Completed;
            }
        };

        let speed = compute_speed(self.config.speed, self.config.use_rate, settings.rate);
        logger.info(&format!(
            "synthesizing via Pocket TTS 7M voice='{}' speed={:.2} quantize={} ({} chars)",
            voice_meta.display_name,
            speed,
            self.config.quantize,
            trimmed.chars().count()
        ));

        let format = AudioFormat {
            rate: eng.sample_rate,
            width: 2,
            channels: 1,
        };

        let cancel_flag = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<f32>, String>>(4);
        let max_tokens = self.config.max_tokens;
        let frames_after_eos = self.config.frames_after_eos;

        let outcome = thread::scope(|scope| {
            let cancel_ref = &cancel_flag;
            let voice_key = voice_meta.key.as_str();
            let voice_bytes_ref = voice_bytes.as_slice();

            scope.spawn(move || {
                let check_cancel = || cancel_ref.load(Ordering::SeqCst);
                let mut on_chunk = |samples: &[f32]| -> Result<(), StreamError> {
                    if cancel_ref.load(Ordering::SeqCst) {
                        return Err(StreamError::Cancelled);
                    }
                    if samples.is_empty() {
                        return Ok(());
                    }
                    tx.send(Ok(samples.to_vec()))
                        .map_err(|_| StreamError::Cancelled)
                };

                if let Err(err) = eng.model.synthesize_stream(
                    voice_key,
                    voice_bytes_ref,
                    trimmed,
                    max_tokens,
                    frames_after_eos,
                    &check_cancel,
                    &mut on_chunk,
                ) {
                    if let StreamError::Other(msg) = err {
                        let _ = tx.send(Err(msg));
                    }
                }
            });

            let mut sink_slot: Option<Box<dyn AudioSink>> = None;
            let mut wsola = if (speed - 1.0).abs() > 0.02 {
                Some(StreamingWsola::new(eng.sample_rate as usize, speed))
            } else {
                None
            };

            let write_samples = |sink_slot: &mut Option<Box<dyn AudioSink>>,
                                 samples: &[f32]|
             -> Result<(), SynthesisOutcome> {
                if samples.is_empty() {
                    return Ok(());
                }
                if sink_slot.is_none() {
                    match audio.open(format, settings.volume) {
                        Ok(s) => *sink_slot = Some(s),
                        Err(AudioError::Cancelled) => return Err(SynthesisOutcome::Cancelled),
                        Err(e) => {
                            logger.error(&format!("failed to open audio sink: {}", e));
                            return Err(SynthesisOutcome::Completed);
                        }
                    }
                }
                let pcm = f32_to_s16le(samples);
                if let Some(ref mut sink) = sink_slot {
                    if let Err(e) = sink.write_pcm(&pcm, is_cancelled) {
                        return match e {
                            AudioError::Cancelled => Err(SynthesisOutcome::Cancelled),
                            other => {
                                logger.error(&format!("audio write error: {}", other));
                                Err(SynthesisOutcome::Completed)
                            }
                        };
                    }
                }
                Ok(())
            };

            loop {
                if is_cancelled() {
                    cancel_flag.store(true, Ordering::SeqCst);
                    drop(rx);
                    drop(sink_slot);
                    return SynthesisOutcome::Cancelled;
                }

                match rx.recv_timeout(Duration::from_millis(15)) {
                    Ok(Ok(chunk)) => {
                        if is_cancelled() {
                            cancel_flag.store(true, Ordering::SeqCst);
                            drop(rx);
                            drop(sink_slot);
                            return SynthesisOutcome::Cancelled;
                        }
                        let stretched;
                        let to_play: &[f32] = if let Some(ref mut w) = wsola {
                            stretched = w.process(&chunk);
                            &stretched
                        } else {
                            &chunk
                        };
                        if let Err(early) = write_samples(&mut sink_slot, to_play) {
                            cancel_flag.store(true, Ordering::SeqCst);
                            drop(rx);
                            drop(sink_slot);
                            return early;
                        }
                    }
                    Ok(Err(msg)) => {
                        logger.error(&format!("Pocket TTS synthesis failed: {}", msg));
                        cancel_flag.store(true, Ordering::SeqCst);
                        drop(rx);
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }

            if let Some(mut w) = wsola {
                let tail = w.finish();
                if let Err(early) = write_samples(&mut sink_slot, &tail) {
                    drop(sink_slot);
                    return early;
                }
            }

            if let Some(sink) = sink_slot {
                match sink.finish(is_cancelled) {
                    Ok(()) => SynthesisOutcome::Completed,
                    Err(AudioError::Cancelled) => SynthesisOutcome::Cancelled,
                    Err(e) => {
                        logger.error(&format!("audio finish error: {}", e));
                        SynthesisOutcome::Completed
                    }
                }
            } else {
                SynthesisOutcome::Completed
            }
        });

        outcome
    }
}

fn compute_speed(base_speed: f32, use_rate: bool, sd_rate: i32) -> f32 {
    let rate_mult = if use_rate {
        sd_rate_to_openai_speed(sd_rate) as f32
    } else {
        1.0
    };
    (base_speed * rate_mult).clamp(0.5, 2.5)
}

/// Lightweight streaming WSOLA (Waveform Similarity Overlap-Add) pitch-preserving time-stretcher.
///
/// Used only when playback speed deviates from `1.0` (e.g. Speech Dispatcher `rate != 0`).
pub(crate) struct StreamingWsola {
    speed: f64,
    win_len: usize,
    syn_hop: usize,
    search_delta: usize,
    hann: Vec<f32>,
    in_buf: Vec<f32>,
    /// Next fractional analysis read position relative to `in_buf[0]`.
    next_pos: f64,
    /// Trailing `syn_hop` samples from the previous output frame to cross-correlate against.
    natural_tail: Vec<f32>,
    /// Half-window overlap-add accumulator (`syn_hop` samples).
    ola_tail: Vec<f32>,
    initialized: bool,
}

impl StreamingWsola {
    pub(crate) fn new(sample_rate: usize, speed: f32) -> Self {
        let syn_hop = (sample_rate / 100).max(64); // 10 ms (240 samples @ 24 kHz)
        let win_len = syn_hop * 2; // 20 ms (480 samples) -> 50% Hann COLA = 1.0
        let search_delta = syn_hop / 2; // ±5 ms (120 samples)
        let hann = (0..win_len)
            .map(|i| {
                let phase = std::f32::consts::PI * (i as f32) / (win_len as f32);
                let s = phase.sin();
                s * s
            })
            .collect();
        Self {
            speed: (speed as f64).clamp(0.5, 2.5),
            win_len,
            syn_hop,
            search_delta,
            hann,
            in_buf: Vec::new(),
            next_pos: 0.0,
            natural_tail: Vec::new(),
            ola_tail: vec![0.0; syn_hop],
            initialized: false,
        }
    }

    pub(crate) fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        self.in_buf.extend_from_slice(samples);
        let mut out = Vec::new();
        self.drain_frames(&mut out);
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        // Pad with silence so the last frame can be emitted cleanly.
        let pad = self.win_len + self.search_delta;
        self.in_buf.resize(self.in_buf.len() + pad, 0.0);
        self.drain_frames(&mut out);
        if self.initialized {
            out.extend_from_slice(&self.ola_tail);
        }
        out
    }

    fn drain_frames(&mut self, out: &mut Vec<f32>) {
        let hop_in = self.syn_hop as f64 * self.speed;

        loop {
            let target = self.next_pos.round() as usize;
            let needed = target + self.search_delta + self.win_len;
            if self.in_buf.len() < needed {
                break;
            }

            let best_start = if !self.initialized {
                self.initialized = true;
                target
            } else {
                let min_pos = target.saturating_sub(self.search_delta);
                let max_pos = (target + self.search_delta)
                    .min(self.in_buf.len().saturating_sub(self.win_len));
                self.find_best_offset(min_pos, max_pos)
            };

            let frame = &self.in_buf[best_start..best_start + self.win_len];
            for i in 0..self.syn_hop {
                let sample = self.ola_tail[i] + frame[i] * self.hann[i];
                out.push(sample);
            }
            for i in 0..self.syn_hop {
                self.ola_tail[i] = frame[self.syn_hop + i] * self.hann[self.syn_hop + i];
            }

            // Natural continuation starts `syn_hop` samples after `best_start`.
            let nat_start = best_start + self.syn_hop;
            if nat_start + self.syn_hop <= self.in_buf.len() {
                self.natural_tail.clear();
                self.natural_tail
                    .extend_from_slice(&self.in_buf[nat_start..nat_start + self.syn_hop]);
            }

            self.next_pos += hop_in;

            // Compact consumed prefix to bound buffer growth.
            let safe_keep = (self.next_pos.floor() as usize).saturating_sub(self.search_delta);
            if safe_keep > self.win_len * 4 {
                self.in_buf.drain(..safe_keep);
                self.next_pos -= safe_keep as f64;
            }
        }
    }

    fn find_best_offset(&self, min_pos: usize, max_pos: usize) -> usize {
        if self.natural_tail.len() != self.syn_hop || min_pos >= max_pos {
            return min_pos;
        }
        let mut best_pos = min_pos;
        let mut best_score = f32::NEG_INFINITY;
        // Stride by 2 samples for speed while keeping phase alignment crisp (<0.08 ms resolution).
        for pos in (min_pos..=max_pos).step_by(2) {
            let cand = &self.in_buf[pos..pos + self.syn_hop];
            let mut dot = 0.0f32;
            let mut energy = 1e-9f32;
            for i in (0..self.syn_hop).step_by(2) {
                let c = cand[i];
                dot += c * self.natural_tail[i];
                energy += c * c;
            }
            let score = dot / energy.sqrt();
            if score > best_score {
                best_score = score;
                best_pos = pos;
            }
        }
        best_pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsola_changes_duration_according_to_speed() {
        let sr = 24_000usize;
        // 0.5 seconds of 440 Hz sine wave
        let input: Vec<f32> = (0..sr / 2)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();

        let mut fast = StreamingWsola::new(sr, 1.5);
        let mut out_fast = fast.process(&input);
        out_fast.extend_from_slice(&fast.finish());
        let ratio_fast = input.len() as f32 / out_fast.len() as f32;
        assert!(
            (ratio_fast - 1.5).abs() < 0.25,
            "expected ~1.5x speedup, got ratio {:.2}",
            ratio_fast
        );

        let mut slow = StreamingWsola::new(sr, 0.75);
        let mut out_slow = slow.process(&input);
        out_slow.extend_from_slice(&slow.finish());
        let ratio_slow = input.len() as f32 / out_slow.len() as f32;
        assert!(
            (ratio_slow - 0.75).abs() < 0.15,
            "expected ~0.75x slowdown, got ratio {:.2}",
            ratio_slow
        );
    }
}
