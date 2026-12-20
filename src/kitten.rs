use crate::audio::{AudioBackend, AudioError, AudioSink};
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::normalize_lang_prefix;
use crate::kitten_config::KittenConfig;
use crate::kitten_g2p::{EnglishG2p, KittenVocab};
use crate::logger::Logger;
use crate::openai::sd_rate_to_openai_speed;
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice};
use crate::text_rules::CustomRules;
use crate::wyoming::AudioFormat;
use flate2::read::DeflateDecoder;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::Duration;

/// KittenTTS 2 Nano outputs 24 kHz mono float32 waveforms.
pub const KITTEN_SAMPLE_RATE: u32 = 24_000;
/// Inter-chunk silence duration in seconds (matches KittenTTS 2 `GAP_S = 0.15`).
const CHUNK_GAP_SAMPLES: usize = (KITTEN_SAMPLE_RATE as usize * 15) / 100; // 3600 samples = 0.15s

/// Static assets embedded directly inside `sd_kitten`.
#[derive(Clone, Copy)]
pub struct EmbeddedKittenAssets {
    pub model_onnx: &'static [u8],
    pub voices_npz: &'static [u8],
    pub vocab_json: &'static str,
    pub lexicon_tsv_gz: &'static [u8],
}

/// Metadata for a built-in KittenTTS 2 Nano English voice.
#[derive(Clone, Debug)]
struct VoiceMeta {
    key: String,
    display_name: String,
    short_lang: String,
    variant: String,
}

const BUILTIN_EN_VOICES: &[(&str, &str)] = &[
    ("eleanor", "Eleanor"),
    ("martha", "Martha"),
    ("serena", "Serena"),
    ("iris", "Iris"),
    ("grace", "Grace"),
    ("edith", "Edith"),
    ("otis", "Otis"),
    ("vincent", "Vincent"),
    ("max", "Max"),
    ("danny", "Danny"),
];

/// Parsed NumPy `.npz` style pack: maps lowercase voice key -> `[rows, cols]` f32 table.
#[derive(Clone, Debug)]
pub struct VoicePack {
    entries: HashMap<String, StyleMatrix>,
    ordered_keys: Vec<String>,
}

#[derive(Clone, Debug)]
struct StyleMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl StyleMatrix {
    fn row_for_token_len(&self, token_len: usize) -> &[f32] {
        let idx = token_len.saturating_sub(1).min(self.rows.saturating_sub(1));
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }
}

impl VoicePack {
    /// Parse a NumPy `.npz` (ZIP archive of `<voice>.npy` float32 matrices).
    pub fn from_npz_bytes(bytes: &[u8]) -> Result<Self, String> {
        let files = extract_zip_entries(bytes)?;
        let mut entries = HashMap::new();
        let mut ordered_keys = Vec::new();

        for (filename, data) in files {
            let Some(stem) = filename.strip_suffix(".npy") else {
                continue;
            };
            let key = stem.to_ascii_lowercase();
            let mat = parse_npy_f32_2d(&data)
                .map_err(|e| format!("failed to parse '{}' in voices.npz: {}", filename, e))?;
            ordered_keys.push(key.clone());
            entries.insert(key, mat);
        }

        if entries.is_empty() {
            return Err("voices.npz contains no .npy voice matrices".to_string());
        }

        Ok(Self {
            entries,
            ordered_keys,
        })
    }

    pub fn style_for_token_len(&self, key: &str, token_len: usize) -> Option<&[f32]> {
        self.entries
            .get(&key.to_ascii_lowercase())
            .map(|m| m.row_for_token_len(token_len))
    }

    pub fn keys(&self) -> &[String] {
        &self.ordered_keys
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(&key.to_ascii_lowercase())
    }
}

struct KittenEngine {
    session: Mutex<Session>,
    voices: VoicePack,
    g2p: EnglishG2p,
    custom_rules: CustomRules,
    listed: Vec<VoiceMeta>,
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ensure_ort_env(configured_dylib: Option<&Path>, logger: &Logger) -> Result<&'static Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        let dylib = resolve_ort_dylib(configured_dylib).ok_or_else(|| {
            "libonnxruntime.so not found (install libonnxruntime / onnxruntime, or set ort_dylib_path / ORT_DYLIB_PATH)".to_string()
        })?;
        logger.info(&format!("loading ONNX Runtime library: {}", dylib.display()));
        // Debian/Ubuntu's system libonnxruntime1.21 emits ~1100 lines of benign duplicate-schema
        // messages to stderr during dlopen/CreateEnv; mute fd 2 briefly so Speech Dispatcher logs
        // stay clean.
        let _silence_stderr = StderrSilencer::new();
        let builder = ort::init_from(&dylib)
            .map_err(|e| format!("failed to load ONNX Runtime '{}': {}", dylib.display(), e))?;
        builder
            .with_name("sd_kitten")
            .build()
            .map_err(|e| format!("failed to initialize ONNX Runtime environment: {}", e))
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(msg.clone()),
    }
}

#[cfg(unix)]
struct StderrSilencer {
    saved_fd: i32,
}

#[cfg(unix)]
impl StderrSilencer {
    fn new() -> Self {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn dup(fd: i32) -> i32;
            fn dup2(oldfd: i32, newfd: i32) -> i32;
        }
        let saved_fd = unsafe { dup(2) };
        if saved_fd >= 0 {
            if let Ok(devnull) = fs::OpenOptions::new().write(true).open("/dev/null") {
                unsafe {
                    dup2(devnull.as_raw_fd(), 2);
                }
            }
        }
        Self { saved_fd }
    }
}

#[cfg(unix)]
impl Drop for StderrSilencer {
    fn drop(&mut self) {
        extern "C" {
            fn dup2(oldfd: i32, newfd: i32) -> i32;
            fn close(fd: i32) -> i32;
        }
        if self.saved_fd >= 0 {
            unsafe {
                dup2(self.saved_fd, 2);
                close(self.saved_fd);
            }
        }
    }
}

#[cfg(not(unix))]
struct StderrSilencer;

#[cfg(not(unix))]
impl StderrSilencer {
    fn new() -> Self {
        Self
    }
}

fn resolve_ort_dylib(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = configured {
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_p) = env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_p.trim());
        if p.exists() {
            return Some(p);
        }
    }

    let search_dirs = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
    ];
    for dir in search_dirs {
        let dir_path = Path::new(dir);
        let direct = dir_path.join("libonnxruntime.so");
        if direct.exists() {
            return Some(direct);
        }
        if let Ok(entries) = fs::read_dir(dir_path) {
            let mut candidates: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("libonnxruntime.so."))
                        .unwrap_or(false)
                })
                .collect();
            // Sort descending so newest ABI version (e.g., .so.1.21.0) is picked first.
            candidates.sort();
            candidates.reverse();
            if let Some(best) = candidates.into_iter().next() {
                return Some(best);
            }
        }
    }

    // Fallback to dynamic linker search name.
    Some(PathBuf::from("libonnxruntime.so"))
}

impl KittenEngine {
    fn load(config: &KittenConfig, assets: EmbeddedKittenAssets, logger: &Logger) -> Result<Self, String> {
        let ort_env = ensure_ort_env(config.ort_dylib_path.as_deref(), logger)?;

        let vocab_str = match config.vocab_path {
            Some(ref p) => fs::read_to_string(p)
                .map_err(|e| format!("failed to read vocab_path '{}': {}", p.display(), e))?,
            None => assets.vocab_json.to_string(),
        };
        let vocab = KittenVocab::from_json_str(&vocab_str)?;
        let g2p = EnglishG2p::from_gzip_tsv(assets.lexicon_tsv_gz, vocab)?;

        let voices = match config.voices_path {
            Some(ref p) => {
                let raw = fs::read(p)
                    .map_err(|e| format!("failed to read voices_path '{}': {}", p.display(), e))?;
                VoicePack::from_npz_bytes(&raw)?
            }
            None => VoicePack::from_npz_bytes(assets.voices_npz)?,
        };

        let threads = resolve_threads(config.threads);
        let mut builder = Session::builder(ort_env)
            .map_err(|e| format!("failed to create ONNX Runtime session builder: {}", e))?
            .with_intra_threads(threads)
            .map_err(|e| format!("failed to set ONNX intra threads: {}", e))?
            .with_inter_threads(1)
            .map_err(|e| format!("failed to set ONNX inter threads: {}", e))?;

        let session = match config.model_path {
            Some(ref p) => {
                logger.info(&format!(
                    "loading external KittenTTS ONNX model '{}' (threads={})",
                    p.display(),
                    threads
                ));
                let _silence_stderr = StderrSilencer::new();
                builder
                    .commit_from_file(p)
                    .map_err(|e| format!("failed to load ONNX model '{}': {}", p.display(), e))?
            }
            None => {
                logger.info(&format!(
                    "loading embedded KittenTTS 2 Nano EN model ({:.1} MB, threads={})",
                    assets.model_onnx.len() as f64 / (1024.0 * 1024.0),
                    threads
                ));
                let _silence_stderr = StderrSilencer::new();
                builder
                    .commit_from_memory(assets.model_onnx)
                    .map_err(|e| format!("failed to load embedded ONNX model: {}", e))?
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

        let listed = build_voice_list(&voices);
        logger.info(&format!(
            "KittenTTS 2 Nano ready ({} voices, {} lexicon entries)",
            listed.len(),
            g2p.lexicon_len()
        ));

        Ok(Self {
            session: Mutex::new(session),
            voices,
            g2p,
            custom_rules,
            listed,
        })
    }

    fn resolve_voice_key(&self, settings: &SpeechSettings, default_voice: &str) -> String {
        // 1. Explicit synthesis_voice (case-insensitive match on key or display name)
        if let Some(req) = settings
            .synthesis_voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            if let Some(k) = self.find_voice_key(req) {
                return k;
            }
        }

        // 2. Speech Dispatcher voice_type (MALE1/FEMALE1/etc.) for seamless espeak-ng replacement
        if let Some(vt) = settings
            .voice_type
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let mapped = match vt.to_ascii_uppercase().as_str() {
                "FEMALE1" => Some("eleanor"),
                "FEMALE2" => Some("serena"),
                "FEMALE3" => Some("martha"),
                "CHILD_FEMALE" => Some("grace"),
                "MALE1" => Some("danny"),
                "MALE2" => Some("max"),
                "MALE3" => Some("otis"),
                "CHILD_MALE" => Some("vincent"),
                _ => None,
            };
            if let Some(candidate) = mapped {
                if self.voices.contains(candidate) {
                    return candidate.to_string();
                }
            }
        }

        // 3. Configured default_voice
        if let Some(k) = self.find_voice_key(default_voice) {
            return k;
        }

        // 4. First available voice
        self.listed
            .first()
            .map(|v| v.key.clone())
            .unwrap_or_else(|| "eleanor".to_string())
    }

    fn find_voice_key(&self, query: &str) -> Option<String> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        // Strip optional prefix like "kitten:Eleanor"
        let q = q.rsplit_once(':').map(|(_, v)| v).unwrap_or(q);
        for v in &self.listed {
            if v.key.eq_ignore_ascii_case(q) || v.display_name.eq_ignore_ascii_case(q) {
                return Some(v.key.clone());
            }
        }
        let lower = q.to_ascii_lowercase();
        if self.voices.contains(&lower) {
            return Some(lower);
        }
        None
    }

    /// Synthesize one phoneme chunk -> 24 kHz mono f32 audio samples (trimmed & faded per KittenTTS 2 recipe).
    fn synthesize_chunk(
        &self,
        voice_key: &str,
        phonemes: &str,
        speed: f32,
        keep_start: bool,
    ) -> Result<Vec<f32>, String> {
        let tokens = self.g2p.vocab().encode(phonemes);
        let style_slice = self
            .voices
            .style_for_token_len(voice_key, tokens.len())
            .ok_or_else(|| format!("unknown voice key '{}'", voice_key))?;

        let tok_len = tokens.len();
        let style_dim = style_slice.len();

        let input_ids = Tensor::from_array(([1usize, tok_len], tokens))
            .map_err(|e| format!("failed to build input_ids tensor: {}", e))?;
        let style = Tensor::from_array(([1usize, style_dim], style_slice.to_vec()))
            .map_err(|e| format!("failed to build style tensor: {}", e))?;
        let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
            .map_err(|e| format!("failed to build speed tensor: {}", e))?;

        let mut session = self.session.lock().unwrap();
        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "style" => style,
                "speed" => speed_tensor,
            ])
            .map_err(|e| format!("ONNX inference failed: {}", e))?;

        let (_, wav_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract waveform tensor: {}", e))?;
        let (_, dur_slice) = outputs[1]
            .try_extract_tensor::<i64>()
            .map_err(|e| format!("failed to extract durations tensor: {}", e))?;

        Ok(postprocess_chunk(wav_slice, dur_slice, keep_start))
    }
}

/// Exact KittenTTS 2 Nano chunk post-processing (mirrors `model.py::_chunk`).
fn postprocess_chunk(wav: &[f32], dur: &[i64], keep_start: bool) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }

    let total_dur: i64 = dur.iter().copied().sum::<i64>().max(1);
    let spf = ((wav.len() as f64) / (total_dur as f64)).round().max(1.0) as usize;
    let lead = if keep_start {
        0
    } else {
        dur.first()
            .copied()
            .unwrap_or(0)
            .saturating_sub(1)
            .max(0) as usize
            * spf
    };
    let trail = dur
        .last()
        .copied()
        .unwrap_or(0)
        .saturating_sub(1)
        .max(0) as usize
        * spf;

    let slice = if lead + trail + spf < wav.len() {
        let end = wav.len().saturating_sub(trail);
        &wav[lead..end]
    } else {
        wav
    };

    let mut out: Vec<f32> = slice
        .iter()
        .map(|&s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })
        .collect();

    // ~5 ms linear fade-in / fade-out (120 samples at 24 kHz)
    let fade = 120usize.min(out.len() / 8);
    if fade > 1 {
        let denom = (fade - 1) as f32;
        for i in 0..fade {
            let g = i as f32 / denom;
            out[i] *= g;
            let tail_idx = out.len() - 1 - i;
            out[tail_idx] *= g;
        }
    }

    out
}

/// Convert mono f32 [-1.0, 1.0] samples to s16le PCM bytes.
pub fn f32_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let v = (clamped * 32767.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    pcm
}

/// Native embedded `TtsBackend` powered by KittenTTS 2 Nano (17M ONNX).
pub struct KittenBackend {
    config: KittenConfig,
    assets: EmbeddedKittenAssets,
    engine: RwLock<Option<KittenEngine>>,
}

impl KittenBackend {
    pub fn new(config: KittenConfig, assets: EmbeddedKittenAssets) -> Self {
        Self {
            config,
            assets,
            engine: RwLock::new(None),
        }
    }

    /// Directly synthesize text into 24 kHz mono f32 audio (useful for tests & diagnostics).
    pub fn synthesize_samples(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        logger: &Logger,
    ) -> Result<Vec<f32>, String> {
        self.ensure_discovered(logger);
        let guard = self.engine.read().unwrap();
        let engine = guard
            .as_ref()
            .ok_or_else(|| "KittenTTS engine failed to initialize".to_string())?;

        let mut settings = SpeechSettings::default();
        settings.synthesis_voice = voice.map(str::to_string);
        let voice_key = engine.resolve_voice_key(&settings, &self.config.default_voice);
        let chunks = engine
            .g2p
            .phonemize_chunks_with_rules(text, &engine.custom_rules);
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let mut all = Vec::new();
        for (i, ph) in chunks.iter().enumerate() {
            let wav = engine.synthesize_chunk(&voice_key, ph, speed, i == 0)?;
            if i > 0 && !all.is_empty() && !wav.is_empty() {
                all.resize(all.len() + CHUNK_GAP_SAMPLES, 0.0);
            }
            all.extend_from_slice(&wav);
        }
        Ok(all)
    }
}

impl TtsBackend for KittenBackend {
    fn module_name(&self) -> &'static str {
        "sd_kitten"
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

        match KittenEngine::load(&self.config, self.assets, logger) {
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
                logger.error(&format!("KittenTTS initialization error: {}", e));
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
            logger.error("KittenTTS engine unavailable; cannot synthesize");
            return SynthesisOutcome::Completed;
        };

        if is_cancelled() {
            return SynthesisOutcome::Cancelled;
        }

        let voice_key = eng.resolve_voice_key(settings, &self.config.default_voice);
        let speed = compute_speed(self.config.speed, self.config.use_rate, settings.rate);

        let chunks = eng
            .g2p
            .phonemize_streaming_chunks_with_rules(text, &eng.custom_rules);
        if chunks.is_empty() {
            logger.debug("text produced no speakable phonemes");
            return SynthesisOutcome::Completed;
        }

        logger.info(&format!(
            "synthesizing via embedded KittenTTS 2 Nano voice='{}' speed={:.2} chunks={} ({} chars)",
            voice_key,
            speed,
            chunks.len(),
            text.chars().count()
        ));

        let format = AudioFormat {
            rate: KITTEN_SAMPLE_RATE,
            width: 2,
            channels: 1,
        };

        // Single-chunk fast path: synthesize directly without spawning a producer thread.
        if chunks.len() == 1 {
            let samples = match eng.synthesize_chunk(&voice_key, &chunks[0].phonemes, speed, true) {
                Ok(s) => s,
                Err(e) => {
                    logger.error(&format!("KittenTTS synthesis failed: {}", e));
                    return SynthesisOutcome::Completed;
                }
            };
            if is_cancelled() {
                return SynthesisOutcome::Cancelled;
            }
            if samples.is_empty() {
                return SynthesisOutcome::Completed;
            }
            let mut sink = match audio.open(format, settings.volume) {
                Ok(s) => s,
                Err(AudioError::Cancelled) => return SynthesisOutcome::Cancelled,
                Err(e) => {
                    logger.error(&format!("failed to open audio sink: {}", e));
                    return SynthesisOutcome::Completed;
                }
            };
            let pcm = f32_to_s16le(&samples);
            if let Err(e) = sink.write_pcm(&pcm, is_cancelled) {
                return match e {
                    AudioError::Cancelled => SynthesisOutcome::Cancelled,
                    other => {
                        logger.error(&format!("audio write error: {}", other));
                        SynthesisOutcome::Completed
                    }
                };
            }
            return match sink.finish(is_cancelled) {
                Ok(()) => SynthesisOutcome::Completed,
                Err(AudioError::Cancelled) => SynthesisOutcome::Cancelled,
                Err(e) => {
                    logger.error(&format!("audio finish error: {}", e));
                    SynthesisOutcome::Completed
                }
            };
        }

        // Multi-chunk pipelined path: synthesize next sentence(s) on a background producer thread
        // while the current sentence is playing so transitions inside a paragraph have zero gap.
        let producer_cancel = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Result<(Vec<u8>, u32), String>>(2);

        thread::scope(|scope| {
            let chunks_ref = &chunks;
            let voice_ref = voice_key.as_str();
            let cancel_ref = &producer_cancel;

            scope.spawn(move || {
                for (idx, chunk) in chunks_ref.iter().enumerate() {
                    if cancel_ref.load(Ordering::SeqCst) {
                        return;
                    }
                    match eng.synthesize_chunk(voice_ref, &chunk.phonemes, speed, idx == 0) {
                        Ok(samples) => {
                            if cancel_ref.load(Ordering::SeqCst) {
                                return;
                            }
                            if !samples.is_empty() {
                                let pcm = f32_to_s16le(&samples);
                                if tx.send(Ok((pcm, chunk.gap_after_ms))).is_err() {
                                    return;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(format!("chunk {} failed: {}", idx, e)));
                            return;
                        }
                    }
                }
            });

            let mut sink_slot: Option<Box<dyn AudioSink>> = None;
            let mut prev_gap_ms = 0u32;

            loop {
                if is_cancelled() {
                    producer_cancel.store(true, Ordering::SeqCst);
                    drop(rx);
                    drop(sink_slot);
                    return SynthesisOutcome::Cancelled;
                }

                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(Ok((pcm, gap_after_ms))) => {
                        if is_cancelled() {
                            producer_cancel.store(true, Ordering::SeqCst);
                            drop(rx);
                            drop(sink_slot);
                            return SynthesisOutcome::Cancelled;
                        }
                        if sink_slot.is_none() {
                            match audio.open(format, settings.volume) {
                                Ok(s) => sink_slot = Some(s),
                                Err(AudioError::Cancelled) => {
                                    producer_cancel.store(true, Ordering::SeqCst);
                                    drop(rx);
                                    return SynthesisOutcome::Cancelled;
                                }
                                Err(e) => {
                                    logger.error(&format!("failed to open audio sink: {}", e));
                                    producer_cancel.store(true, Ordering::SeqCst);
                                    drop(rx);
                                    return SynthesisOutcome::Completed;
                                }
                            }
                        } else if prev_gap_ms > 0 {
                            let gap_bytes =
                                ((KITTEN_SAMPLE_RATE as usize * prev_gap_ms as usize) / 1000) * 2;
                            if gap_bytes > 0 {
                                let gap_pcm = vec![0u8; gap_bytes];
                                if let Some(ref mut sink) = sink_slot {
                                    match sink.write_pcm(&gap_pcm, is_cancelled) {
                                        Ok(()) => {}
                                        Err(AudioError::Cancelled) => {
                                            producer_cancel.store(true, Ordering::SeqCst);
                                            drop(rx);
                                            drop(sink_slot);
                                            return SynthesisOutcome::Cancelled;
                                        }
                                        Err(e) => {
                                            logger.error(&format!("audio write error: {}", e));
                                            producer_cancel.store(true, Ordering::SeqCst);
                                            drop(rx);
                                            drop(sink_slot);
                                            return SynthesisOutcome::Completed;
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(ref mut sink) = sink_slot {
                            match sink.write_pcm(&pcm, is_cancelled) {
                                Ok(()) => {}
                                Err(AudioError::Cancelled) => {
                                    producer_cancel.store(true, Ordering::SeqCst);
                                    drop(rx);
                                    drop(sink_slot);
                                    return SynthesisOutcome::Cancelled;
                                }
                                Err(e) => {
                                    logger.error(&format!("audio write error: {}", e));
                                    producer_cancel.store(true, Ordering::SeqCst);
                                    drop(rx);
                                    drop(sink_slot);
                                    return SynthesisOutcome::Completed;
                                }
                            }
                        }
                        prev_gap_ms = gap_after_ms;
                    }
                    Ok(Err(err_msg)) => {
                        logger.error(&format!("KittenTTS {}", err_msg));
                        producer_cancel.store(true, Ordering::SeqCst);
                        drop(rx);
                        drop(sink_slot);
                        return SynthesisOutcome::Completed;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }

            if let Some(sink) = sink_slot.take() {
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
        })
    }
}

pub fn compute_speed(base_speed: f32, use_rate: bool, sd_rate: i32) -> f32 {
    let mult = if use_rate {
        sd_rate_to_openai_speed(sd_rate) as f32
    } else {
        1.0
    };
    (base_speed * mult).clamp(0.5, 2.0)
}

fn resolve_threads(configured: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    // Keep desktop CPU impact light while staying well faster than real-time.
    (avail / 2).clamp(1, 4)
}

fn build_voice_list(voices: &VoicePack) -> Vec<VoiceMeta> {
    let mut list = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for &(key, display) in BUILTIN_EN_VOICES {
        if voices.contains(key) {
            seen.insert(key.to_string());
            list.push(VoiceMeta {
                key: key.to_string(),
                display_name: display.to_string(),
                short_lang: "en".to_string(),
                variant: "none".to_string(),
            });
        }
    }

    for k in voices.keys() {
        if seen.insert(k.clone()) {
            let mut chars = k.chars();
            let display = match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => k.clone(),
            };
            list.push(VoiceMeta {
                key: k.clone(),
                display_name: display,
                short_lang: "en".to_string(),
                variant: "none".to_string(),
            });
        }
    }

    list
}

// ============================================================================
// Minimal zero-dependency ZIP (.npz) + NumPy (.npy) parser
// ============================================================================

fn read_u16_le(b: &[u8], off: usize) -> Result<u16, String> {
    let slice = b
        .get(off..off + 2)
        .ok_or_else(|| "unexpected EOF in archive".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let slice = b
        .get(off..off + 4)
        .ok_or_else(|| "unexpected EOF in archive".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn extract_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if bytes.len() < 22 {
        return Err("invalid .npz archive (too small)".to_string());
    }

    // Locate End of Central Directory record (0x06054b50) scanning backwards.
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_off = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd_off = Some(i);
            break;
        }
    }
    let eocd = eocd_off.ok_or_else(|| "ZIP end-of-central-directory not found".to_string())?;
    let entry_count = read_u16_le(bytes, eocd + 10)? as usize;
    let cd_offset = read_u32_le(bytes, eocd + 16)? as usize;

    let mut pos = cd_offset;
    let mut out = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if bytes.get(pos..pos + 4) != Some(b"PK\x01\x02") {
            return Err("invalid ZIP central directory entry".to_string());
        }
        let method = read_u16_le(bytes, pos + 10)?;
        let comp_size = read_u32_le(bytes, pos + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, pos + 24)? as usize;
        let name_len = read_u16_le(bytes, pos + 28)? as usize;
        let extra_len = read_u16_le(bytes, pos + 30)? as usize;
        let comment_len = read_u16_le(bytes, pos + 32)? as usize;
        let local_off = read_u32_le(bytes, pos + 42)? as usize;

        let name_bytes = bytes
            .get(pos + 46..pos + 46 + name_len)
            .ok_or_else(|| "truncated ZIP entry name".to_string())?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        // Read local file header to locate payload start.
        if bytes.get(local_off..local_off + 4) != Some(b"PK\x03\x04") {
            return Err(format!("invalid local header for '{}'", name));
        }
        let lh_name_len = read_u16_le(bytes, local_off + 26)? as usize;
        let lh_extra_len = read_u16_le(bytes, local_off + 28)? as usize;
        let data_start = local_off + 30 + lh_name_len + lh_extra_len;
        let payload = bytes
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| format!("truncated payload for '{}'", name))?;

        let decoded = match method {
            0 => payload.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(payload);
                let mut buf = Vec::with_capacity(uncomp_size);
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("deflate error for '{}': {}", name, e))?;
                buf
            }
            other => {
                return Err(format!(
                    "unsupported ZIP compression method {} for '{}'",
                    other, name
                ))
            }
        };

        out.push((name, decoded));
    }

    Ok(out)
}

fn parse_npy_f32_2d(bytes: &[u8]) -> Result<StyleMatrix, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("missing \\x93NUMPY magic".to_string());
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (read_u16_le(bytes, 8)? as usize, 10usize),
        2 | 3 => (read_u32_le(bytes, 8)? as usize, 12usize),
        _ => return Err(format!("unsupported .npy version {}", major)),
    };
    let data_start = hdr_start + hdr_len;
    let hdr_bytes = bytes
        .get(hdr_start..data_start)
        .ok_or_else(|| "truncated .npy header".to_string())?;
    let header = std::str::from_utf8(hdr_bytes)
        .map_err(|e| format!("non-UTF8 .npy header: {}", e))?;

    if !header.contains("'<f4'") && !header.contains("\"<f4\"") {
        return Err(format!("expected float32 '<f4' array, header: {}", header.trim()));
    }
    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": True") {
        return Err("fortran_order .npy arrays are not supported".to_string());
    }

    let (rows, cols) = parse_npy_shape(header)?;
    let expected_floats = rows
        .checked_mul(cols)
        .ok_or_else(|| "shape overflow".to_string())?;
    let raw = bytes
        .get(data_start..data_start + expected_floats * 4)
        .ok_or_else(|| "truncated .npy float32 payload".to_string())?;

    let mut data = Vec::with_capacity(expected_floats);
    for chunk in raw.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    Ok(StyleMatrix { rows, cols, data })
}

fn parse_npy_shape(header: &str) -> Result<(usize, usize), String> {
    let shape_pos = header
        .find("shape")
        .ok_or_else(|| "missing shape in .npy header".to_string())?;
    let rest = &header[shape_pos..];
    let open = rest
        .find('(')
        .ok_or_else(|| "missing '(' in .npy shape".to_string())?;
    let close = rest[open..]
        .find(')')
        .ok_or_else(|| "missing ')' in .npy shape".to_string())?;
    let inner = &rest[open + 1..open + close];
    let dims: Vec<usize> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("invalid shape dim in .npy: {}", e))?;

    match dims.as_slice() {
        [rows, cols] if *rows > 0 && *cols > 0 => Ok((*rows, *cols)),
        [cols] if *cols > 0 => Ok((1, *cols)),
        _ => Err(format!("unexpected .npy shape {:?}", dims)),
    }
}
