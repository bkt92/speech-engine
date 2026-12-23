use crate::audio::{AudioBackend, AudioError, AudioSink};
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::normalize_lang_prefix;
use crate::donglao_config::DongLaoConfig;
use crate::donglao_rt::{split_chunks, Engine, Frontend, Params, Request, Voice, SAMPLE_RATE};
use crate::kitten::f32_to_s16le;
use crate::logger::Logger;
use crate::openai::sd_rate_to_openai_speed;
use crate::pocket::StreamingWsola;
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice};
use crate::text_rules::CustomRules;
use crate::wyoming::AudioFormat;
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

/// DongLao-TTS outputs 24 kHz mono float32 waveforms.
pub const DONGLAO_SAMPLE_RATE: u32 = SAMPLE_RATE as u32;
const DEFAULT_NUM_THREADS: usize = 4;
const G2P_CACHE_FILENAME: &str = "sea_g2p_vi_en-v0.10.0.bin";

/// A single precomputed `.npy` voice latent prompt embedded in `sd_donglao`.
#[derive(Clone, Copy)]
pub struct EmbeddedDongLaoVoice {
    pub id: &'static str,
    pub display_name: &'static str,
    pub short_lang: &'static str,
    pub variant: &'static str,
    pub npy: &'static [u8],
}

/// Static DongLao-TTS assets embedded directly inside `sd_donglao`.
#[derive(Clone, Copy)]
pub struct EmbeddedDongLaoAssets {
    pub model_gguf: &'static [u8],
    pub g2p_dict_gz: &'static [u8],
    pub voices: &'static [EmbeddedDongLaoVoice],
}

#[derive(Clone, Debug)]
struct VoiceMeta {
    id: String,
    display_name: String,
    short_lang: String,
    variant: String,
    source: VoiceSource,
}

#[derive(Clone, Debug)]
enum VoiceSource {
    Embedded(&'static [u8]),
    File(PathBuf),
}

impl VoiceSource {
    fn load_voice(&self, label: &str) -> Result<Voice, String> {
        match self {
            Self::Embedded(bytes) => Voice::from_npy_bytes(bytes, label).map_err(|e| e.to_string()),
            Self::File(path) => Voice::read_npy(path).map_err(|e| e.to_string()),
        }
    }
}

struct DongLaoEngine {
    engine: Engine,
    frontend: Frontend,
    custom_rules: CustomRules,
    listed: Vec<VoiceMeta>,
    by_key: HashMap<String, usize>,
    voice_cache: Mutex<HashMap<String, Arc<Voice>>>,
}

impl DongLaoEngine {
    fn load(
        config: &DongLaoConfig,
        assets: EmbeddedDongLaoAssets,
        logger: &Logger,
    ) -> Result<Self, String> {
        let cpus = thread::available_parallelism().map_or(1, |n| n.get());
        let threads = if config.threads > 0 {
            config.threads.min(cpus.max(1))
        } else {
            DEFAULT_NUM_THREADS.min(cpus.max(1))
        };

        let engine = match config.model_path {
            Some(ref p) => {
                logger.info(&format!(
                    "loading external DongLao-TTS GGUF '{}' (threads={})",
                    p.display(),
                    threads
                ));
                Engine::open(p, threads).map_err(|e| format!("failed to load GGUF: {e}"))?
            }
            None => {
                logger.info(&format!(
                    "loading embedded DongLao-TTS student-q8_0 GGUF ({:.1} MiB, threads={})",
                    assets.model_gguf.len() as f64 / (1024.0 * 1024.0),
                    threads
                ));
                Engine::open_static(assets.model_gguf, "embedded student-q8_0.gguf", threads)
                    .map_err(|e| format!("failed to load embedded GGUF: {e}"))?
            }
        };

        let g2p_path = match config.g2p_dict_path {
            Some(ref p) => p.clone(),
            None => ensure_cached_g2p_dict(assets.g2p_dict_gz, logger)?,
        };
        let frontend = Frontend::open(&g2p_path)
            .map_err(|e| format!("failed to load sea-g2p dict '{}': {e}", g2p_path.display()))?;

        let (custom_rules, rule_warnings, rules_file) = CustomRules::load(
            config.custom_rules_path.as_deref(),
            config.disable_default_custom_rules,
            &config.inline_rules,
        );
        for w in rule_warnings {
            logger.warn(&format!("custom rules: {w}"));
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

        let (listed, by_key) = build_voice_catalog(assets.voices, config.voices_dir.as_deref());
        if listed.is_empty() {
            return Err("no DongLao-TTS voices available".to_string());
        }

        logger.info(&format!(
            "DongLao-TTS ready ({} voices, {} Hz, threads={})",
            listed.len(),
            DONGLAO_SAMPLE_RATE,
            threads
        ));

        Ok(Self {
            engine,
            frontend,
            custom_rules,
            listed,
            by_key,
            voice_cache: Mutex::new(HashMap::new()),
        })
    }

    fn get_or_load_voice(&self, meta: &VoiceMeta) -> Result<Arc<Voice>, String> {
        {
            let cache = self.voice_cache.lock().unwrap();
            if let Some(v) = cache.get(&meta.id) {
                return Ok(Arc::clone(v));
            }
        }
        let voice = Arc::new(meta.source.load_voice(&meta.id)?);
        let mut cache = self.voice_cache.lock().unwrap();
        cache.insert(meta.id.clone(), Arc::clone(&voice));
        Ok(voice)
    }

    fn params(&self, config: &DongLaoConfig, seed: u64) -> Params {
        let mut p = self.engine.defaults();
        if let Some(t) = config.temperature {
            p.temperature = t;
        }
        if let Some(e) = config.eos_threshold {
            p.eos_threshold = e;
        }
        if let Some(m) = config.max_seconds {
            p.max_seconds = m;
        }
        p.seed = seed;
        p
    }

    fn resolve_voice<'a>(
        &'a self,
        settings: &SpeechSettings,
        default_voice: &str,
    ) -> &'a VoiceMeta {
        // 1. Explicit synthesis_voice (supports optional "donglao:" prefix)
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

        // 2. Speech Dispatcher voice_type, aware of requested language (`en` vs `vi`)
        if let Some(vt) = settings
            .voice_type
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let want_en = settings
                .language
                .as_deref()
                .map(|l| normalize_lang_prefix(l).eq_ignore_ascii_case("en"))
                .unwrap_or(false);
            let mapped = if want_en {
                match vt.to_ascii_uppercase().as_str() {
                    "FEMALE1" | "FEMALE3" | "CHILD_FEMALE" => Some("bella-irwin"),
                    "FEMALE2" => Some("lucy-young"),
                    "MALE1" | "MALE3" | "CHILD_MALE" => Some("ethan-vance"),
                    "MALE2" => Some("isaac-turner"),
                    _ => None,
                }
            } else {
                match vt.to_ascii_uppercase().as_str() {
                    "FEMALE1" => Some("bich-tinh"),
                    "FEMALE2" => Some("an-duyen"),
                    "FEMALE3" => Some("ha-ly"),
                    "CHILD_FEMALE" => Some("cam-tu"),
                    "MALE1" => Some("an-hoang"),
                    "MALE2" => Some("anh-trung"),
                    "MALE3" => Some("khoi-vi"),
                    "CHILD_MALE" => Some("hieu-tan"),
                    _ => None,
                }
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
        let hyphen = lower.replace('_', "-");
        if let Some(&idx) = self.by_key.get(&hyphen) {
            return Some(&self.listed[idx]);
        }
        self.listed.iter().find(|v| {
            v.id.eq_ignore_ascii_case(q)
                || v.display_name.eq_ignore_ascii_case(q)
                || v.display_name.replace(' ', "_").eq_ignore_ascii_case(q)
        })
    }

    fn prepare_chunks(&self, text: &str, max_chars: usize) -> Vec<(Vec<u32>, usize)> {
        let pre = self.custom_rules.apply_pre(text);
        let mut out = Vec::new();
        for (chunk, boundary) in split_chunks(&pre, max_chars) {
            let phonemes = self.frontend.phonemize(&chunk);
            let phonemes = self.custom_rules.apply_post(&phonemes);
            let tokens = self.engine.tokens(&phonemes);
            if !tokens.is_empty() {
                out.push((tokens, boundary.pause_ms()));
            }
        }
        out
    }
}

fn ensure_cached_g2p_dict(gz_bytes: &[u8], logger: &Logger) -> Result<PathBuf, String> {
    let cache_root = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(env::temp_dir);
    let cache_dir = cache_root.join("speech-dispatcher").join("sd_donglao");
    let target = cache_dir.join(G2P_CACHE_FILENAME);

    if let Ok(meta) = fs::metadata(&target) {
        if meta.is_file() && meta.len() > 1_000_000 {
            return Ok(target);
        }
    }

    fs::create_dir_all(&cache_dir).map_err(|e| {
        format!(
            "failed to create G2P cache dir '{}': {e}",
            cache_dir.display()
        )
    })?;

    let tmp_path = cache_dir.join(format!("{}.tmp.{}", G2P_CACHE_FILENAME, std::process::id()));
    logger.info(&format!(
        "extracting embedded VI+EN sea-g2p dictionary to '{}'",
        target.display()
    ));

    let unpack_res = (|| -> io::Result<()> {
        let mut decoder = GzDecoder::new(gz_bytes);
        let mut file = File::create(&tmp_path)?;
        io::copy(&mut decoder, &mut file)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = unpack_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to decompress sea-g2p dictionary to '{}': {e}",
            tmp_path.display()
        ));
    }

    if let Err(e) = fs::rename(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        if target.is_file() {
            return Ok(target);
        }
        return Err(format!(
            "failed to move sea-g2p dictionary into '{}': {e}",
            target.display()
        ));
    }

    Ok(target)
}

fn build_voice_catalog(
    embedded: &[EmbeddedDongLaoVoice],
    external_dir: Option<&Path>,
) -> (Vec<VoiceMeta>, HashMap<String, usize>) {
    let mut listed = Vec::new();
    let mut by_key = HashMap::new();

    for ev in embedded {
        let key = ev.id.to_ascii_lowercase();
        if by_key.contains_key(&key) {
            continue;
        }
        let idx = listed.len();
        by_key.insert(key.clone(), idx);
        listed.push(VoiceMeta {
            id: key,
            display_name: ev.display_name.to_string(),
            short_lang: ev.short_lang.to_string(),
            variant: ev.variant.to_string(),
            source: VoiceSource::Embedded(ev.npy),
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
                            .map_or(false, |ext| ext.eq_ignore_ascii_case("npy"))
                })
                .collect();
            paths.sort();

            for path in paths {
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let key = stem.to_ascii_lowercase();
                if let Some(&existing_idx) = by_key.get(&key) {
                    listed[existing_idx].source = VoiceSource::File(path);
                } else {
                    let idx = listed.len();
                    by_key.insert(key.clone(), idx);
                    listed.push(VoiceMeta {
                        id: key,
                        display_name: stem.to_string(),
                        short_lang: "vi".to_string(),
                        variant: "custom".to_string(),
                        source: VoiceSource::File(path),
                    });
                }
            }
        }
    }

    (listed, by_key)
}

fn compute_speed(base_speed: f32, use_rate: bool, sd_rate: i32) -> f32 {
    let rate_mult = if use_rate {
        sd_rate_to_openai_speed(sd_rate) as f32
    } else {
        1.0
    };
    (base_speed * rate_mult).clamp(0.5, 2.5)
}

/// Native embedded `TtsBackend` powered by DongLao-TTS v1 (`student-q8_0.gguf` + VI+EN `sea-g2p`).
pub struct DongLaoBackend {
    config: DongLaoConfig,
    assets: EmbeddedDongLaoAssets,
    engine: RwLock<Option<DongLaoEngine>>,
}

impl DongLaoBackend {
    pub fn new(config: DongLaoConfig, assets: EmbeddedDongLaoAssets) -> Self {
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
        voice_id: Option<&str>,
        speed: f32,
        logger: &Logger,
    ) -> Result<Vec<f32>, String> {
        self.ensure_discovered(logger);
        let guard = self.engine.read().unwrap();
        let eng = guard
            .as_ref()
            .ok_or_else(|| "DongLao-TTS engine failed to initialize".to_string())?;

        let mut settings = SpeechSettings::default();
        settings.synthesis_voice = voice_id.map(str::to_string);
        let meta = eng.resolve_voice(&settings, &self.config.default_voice);
        let voice = eng.get_or_load_voice(meta)?;

        let chunks = eng.prepare_chunks(text, self.config.max_chars);
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        let mut wsola = if (speed - 1.0).abs() > 0.02 {
            Some(StreamingWsola::new(DONGLAO_SAMPLE_RATE as usize, speed))
        } else {
            None
        };

        for (i, (tokens, pause_ms)) in chunks.iter().enumerate() {
            let req = Request {
                tokens,
                voice: &voice,
                params: eng.params(&self.config, self.config.seed.wrapping_add(i as u64)),
            };
            let (samples, _) = eng
                .engine
                .synthesize(&req)
                .map_err(|e| format!("synthesis failed: {e}"))?;
            if let Some(ref mut w) = wsola {
                out.extend_from_slice(&w.process(&samples));
            } else {
                out.extend_from_slice(&samples);
            }
            if i + 1 < chunks.len() && *pause_ms > 0 {
                let silence = vec![0.0f32; pause_ms * SAMPLE_RATE / 1000];
                if let Some(ref mut w) = wsola {
                    out.extend_from_slice(&w.process(&silence));
                } else {
                    out.extend_from_slice(&silence);
                }
            }
        }

        if let Some(mut w) = wsola {
            out.extend_from_slice(&w.finish());
        }
        Ok(out)
    }
}

impl TtsBackend for DongLaoBackend {
    fn module_name(&self) -> &'static str {
        "sd_donglao"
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

        match DongLaoEngine::load(&self.config, self.assets, logger) {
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
                logger.error(&format!("DongLao-TTS initialization error: {e}"));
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
            logger.error("DongLao-TTS engine unavailable; cannot synthesize");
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
        let voice = match eng.get_or_load_voice(voice_meta) {
            Ok(v) => v,
            Err(e) => {
                logger.error(&format!("DongLao-TTS voice load error: {e}"));
                return SynthesisOutcome::Completed;
            }
        };

        let chunks = eng.prepare_chunks(trimmed, self.config.max_chars);
        if chunks.is_empty() {
            return SynthesisOutcome::Completed;
        }

        let speed = compute_speed(self.config.speed, self.config.use_rate, settings.rate);
        logger.info(&format!(
            "synthesizing via DongLao-TTS voice='{}' speed={:.2} chunks={} ({} chars)",
            voice_meta.display_name,
            speed,
            chunks.len(),
            trimmed.chars().count()
        ));

        let format = AudioFormat {
            rate: DONGLAO_SAMPLE_RATE,
            width: 2,
            channels: 1,
        };

        let cancel_flag = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<f32>, String>>(4);
        let config_ref = &self.config;
        let voice_ref = voice.as_ref();
        let chunks_ref = chunks.as_slice();

        thread::scope(|scope| {
            let cancel_ref = &cancel_flag;
            scope.spawn(move || {
                for (i, (tokens, pause_ms)) in chunks_ref.iter().enumerate() {
                    if cancel_ref.load(Ordering::SeqCst) {
                        return;
                    }
                    let req = Request {
                        tokens,
                        voice: voice_ref,
                        params: eng.params(config_ref, config_ref.seed.wrapping_add(i as u64)),
                    };
                    let res = eng.engine.stream(&req, |samples: &[f32]| -> bool {
                        if cancel_ref.load(Ordering::SeqCst) {
                            return false;
                        }
                        if samples.is_empty() {
                            return true;
                        }
                        tx.send(Ok(samples.to_vec())).is_ok()
                    });
                    if let Err(e) = res {
                        let _ = tx.send(Err(e.to_string()));
                        return;
                    }
                    if i + 1 < chunks_ref.len() && *pause_ms > 0 {
                        if cancel_ref.load(Ordering::SeqCst) {
                            return;
                        }
                        let silence = vec![0.0f32; pause_ms * SAMPLE_RATE / 1000];
                        if tx.send(Ok(silence)).is_err() {
                            return;
                        }
                    }
                }
            });

            let mut sink_slot: Option<Box<dyn AudioSink>> = None;
            let mut wsola = if (speed - 1.0).abs() > 0.02 {
                Some(StreamingWsola::new(DONGLAO_SAMPLE_RATE as usize, speed))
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
                            logger.error(&format!("failed to open audio sink: {e}"));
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
                                logger.error(&format!("audio write error: {other}"));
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
                        logger.error(&format!("DongLao-TTS synthesis failed: {msg}"));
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
                        logger.error(&format!("audio finish error: {e}"));
                        SynthesisOutcome::Completed
                    }
                }
            } else {
                SynthesisOutcome::Completed
            }
        })
    }
}
