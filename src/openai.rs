use crate::audio::{AudioBackend, AudioError};
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::{normalize_lang_prefix, PrefixMode};
use crate::logger::Logger;
use crate::openai_config::{OpenAiAudioFormat, OpenAiConfig, OpenAiServerConfig};
use crate::protocol::SpeechSettings;
use crate::registry::{DiscoverySummary, ListedVoice};
use crate::wav::StreamingAudioParser;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::{Duration, Instant};
use ureq::tls::{Certificate, RootCerts, TlsConfig, TlsProvider};
use ureq::Agent;

fn system_root_certs() -> Arc<Vec<Certificate<'static>>> {
    static CERTS: OnceLock<Arc<Vec<Certificate<'static>>>> = OnceLock::new();
    Arc::clone(CERTS.get_or_init(|| {
        let res = rustls_native_certs::load_native_certs();
        let certs: Vec<Certificate<'static>> = res
            .certs
            .into_iter()
            .map(|c| Certificate::from_der(c.as_ref()).to_owned())
            .collect();
        Arc::new(certs)
    }))
}

fn ensure_rustls_provider() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn build_http_agent(connect_timeout: Duration, recv_timeout: Duration) -> Agent {
    ensure_rustls_provider();
    let tls = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(RootCerts::Specific(system_root_certs()))
        .build();
    let cfg = Agent::config_builder()
        .tls_config(tls)
        .timeout_connect(Some(connect_timeout))
        .timeout_recv_response(Some(recv_timeout))
        .timeout_recv_body(Some(recv_timeout))
        .http_status_as_error(false)
        .build();
    cfg.into()
}

const REDISCOVERY_COOLDOWN: Duration = Duration::from_secs(5);

const BUILTIN_OPENAI_VOICES: &[&str] = &[
    "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse",
];

#[derive(Clone, Debug)]
struct DiscoveredVoice {
    name: String,
    lang: String,
}

#[derive(Clone, Debug)]
struct OpenAiTarget {
    server: OpenAiServerConfig,
    remote_voice: String,
    short_lang: String,
}

struct OpenAiRegistry {
    listed: Vec<ListedVoice>,
    routes: HashMap<String, Vec<OpenAiTarget>>,
    servers: Vec<OpenAiServerConfig>,
    default_voice: Option<String>,
    summary: DiscoverySummary,
}

impl OpenAiRegistry {
    fn discover(config: &OpenAiConfig, agent: &Agent, logger: &Logger) -> Self {
        let server_results: Vec<(OpenAiServerConfig, Option<Vec<DiscoveredVoice>>)> =
            thread::scope(|s| {
                let handles: Vec<_> = config
                    .servers
                    .iter()
                    .map(|srv| {
                        let srv_clone = srv.clone();
                        let agent_clone = agent.clone();
                        s.spawn(move || {
                            let res = fetch_server_voices(&srv_clone, &agent_clone, logger);
                            (srv_clone, res)
                        })
                    })
                    .collect();

                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        Self::from_discovery(config, server_results)
    }

    fn from_discovery(
        config: &OpenAiConfig,
        server_results: Vec<(OpenAiServerConfig, Option<Vec<DiscoveredVoice>>)>,
    ) -> Self {
        let total_servers = server_results.len();
        let mut reachable_servers = 0usize;

        let mut voice_order: Vec<String> = Vec::new();
        let mut by_voice: HashMap<String, Vec<OpenAiTarget>> = HashMap::new();
        let mut routes: HashMap<String, Vec<OpenAiTarget>> = HashMap::new();

        for (srv, maybe_voices) in server_results {
            let Some(voices) = maybe_voices else {
                continue;
            };
            reachable_servers += 1;

            for v in voices {
                if !config.language_allowed(&v.lang) {
                    continue;
                }
                let short_lang = normalize_lang_prefix(&v.lang);
                let short_lang = if short_lang.is_empty() {
                    "en".to_string()
                } else {
                    short_lang
                };

                let target = OpenAiTarget {
                    server: srv.clone(),
                    remote_voice: v.name.clone(),
                    short_lang,
                };

                // Always allow explicit `server:voice` targeting.
                routes.insert(format!("{}:{}", srv.name, v.name), vec![target.clone()]);

                if !by_voice.contains_key(&v.name) {
                    voice_order.push(v.name.clone());
                }
                let list = by_voice.entry(v.name.clone()).or_default();
                if !list.iter().any(|t| t.server.name == target.server.name) {
                    list.push(target);
                }
            }
        }

        let mut listed = Vec::new();
        let mut seen_display = HashSet::new();

        for vname in &voice_order {
            if let Some(targets) = by_voice.get(vname) {
                routes.insert(vname.clone(), targets.clone());

                match config.prefix_mode {
                    PrefixMode::Failover => {
                        if let Some(first) = targets.first() {
                            if seen_display.insert(vname.clone()) {
                                listed.push(ListedVoice {
                                    display_name: vname.clone(),
                                    short_lang: first.short_lang.clone(),
                                    variant: "none".to_string(),
                                });
                            }
                        }
                    }
                    PrefixMode::Duplicate => {
                        if let Some(first) = targets.first() {
                            if seen_display.insert(vname.clone()) {
                                listed.push(ListedVoice {
                                    display_name: vname.clone(),
                                    short_lang: first.short_lang.clone(),
                                    variant: "none".to_string(),
                                });
                            }
                        }
                        if targets.len() > 1 {
                            for t in targets {
                                let key = format!("{}:{}", t.server.name, vname);
                                if seen_display.insert(key.clone()) {
                                    listed.push(ListedVoice {
                                        display_name: key,
                                        short_lang: t.short_lang.clone(),
                                        variant: "none".to_string(),
                                    });
                                }
                            }
                        }
                    }
                    PrefixMode::Always => {
                        for t in targets {
                            let key = format!("{}:{}", t.server.name, vname);
                            if seen_display.insert(key.clone()) {
                                listed.push(ListedVoice {
                                    display_name: key,
                                    short_lang: t.short_lang.clone(),
                                    variant: "none".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        let summary = DiscoverySummary {
            total_servers,
            reachable_servers,
            total_voices: listed.len(),
        };

        Self {
            listed,
            routes,
            servers: config.servers.clone(),
            default_voice: config.default_voice.clone(),
            summary,
        }
    }

    fn is_empty(&self) -> bool {
        self.listed.is_empty()
    }

    fn list_voices(&self, lang_filter: Option<&str>, variant_filter: Option<&str>) -> Vec<ListedVoice> {
        let req_lang = lang_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*")
            .map(normalize_lang_prefix);
        let req_variant = variant_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*");

        self.listed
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
            .cloned()
            .collect()
    }

    fn resolve_targets(
        &self,
        requested_voice: Option<&str>,
        requested_language: Option<&str>,
    ) -> Vec<OpenAiTarget> {
        // 1. Explicit voice match (`server:voice` or `voice`)
        if let Some(raw_voice) = requested_voice
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            if let Some(targets) = self.routes.get(raw_voice) {
                return targets.clone();
            }

            if let Some((srv_name, remote_voice)) = raw_voice.split_once(':') {
                if let Some(srv) = self.servers.iter().find(|s| s.name == srv_name) {
                    let lang = infer_language(
                        remote_voice,
                        requested_language.or(srv.default_language.as_deref()),
                    );
                    return vec![OpenAiTarget {
                        server: srv.clone(),
                        remote_voice: remote_voice.to_string(),
                        short_lang: normalize_lang_prefix(&lang),
                    }];
                }
            }
        }

        // 2. Language match (prefer configured default_voice if matching language)
        if let Some(lang) = requested_language
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let req_short = normalize_lang_prefix(lang);
            if let Some(ref def) = self.default_voice {
                if let Some(targets) = self.routes.get(def) {
                    if targets
                        .iter()
                        .any(|t| t.short_lang.eq_ignore_ascii_case(&req_short))
                    {
                        return targets.clone();
                    }
                }
            }
            if let Some(first_match) = self
                .listed
                .iter()
                .find(|v| v.short_lang.eq_ignore_ascii_case(&req_short))
            {
                if let Some(targets) = self.routes.get(&first_match.display_name) {
                    return targets.clone();
                }
            }
        }

        // 3. Configured default_voice
        if let Some(ref def) = self.default_voice {
            if let Some(targets) = self.routes.get(def) {
                return targets.clone();
            }
        }

        // 4. First discovered voice
        if let Some(first) = self.listed.first() {
            if let Some(targets) = self.routes.get(&first.display_name) {
                return targets.clone();
            }
        }

        // 5. Fallback directly to configured servers
        let fallback_voice = requested_voice
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
            .or(self.default_voice.as_deref())
            .unwrap_or("alloy");

        self.servers
            .iter()
            .map(|srv| OpenAiTarget {
                server: srv.clone(),
                remote_voice: fallback_voice.to_string(),
                short_lang: srv
                    .default_language
                    .as_deref()
                    .map(normalize_lang_prefix)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "en".to_string()),
            })
            .collect()
    }
}

/// `TtsBackend` implementation for multi-server OpenAI-compatible TTS HTTP APIs.
pub struct OpenAiBackend {
    config: OpenAiConfig,
    /// Shared HTTP/HTTPS agent with Keep-Alive connection pooling across utterances.
    speech_agent: Agent,
    voices_agent: Agent,
    registry: RwLock<Option<OpenAiRegistry>>,
    last_discovery: Mutex<Option<Instant>>,
}

impl OpenAiBackend {
    pub fn new(config: OpenAiConfig) -> Self {
        let speech_agent = build_http_agent(config.connect_timeout, config.synthesis_timeout);
        let voices_agent = build_http_agent(config.connect_timeout, config.describe_timeout);
        Self {
            config,
            speech_agent,
            voices_agent,
            registry: RwLock::new(None),
            last_discovery: Mutex::new(None),
        }
    }
}

impl TtsBackend for OpenAiBackend {
    fn module_name(&self) -> &'static str {
        "sd_openai"
    }

    fn discover(&self, logger: &Logger) -> DiscoverySummary {
        let reg = OpenAiRegistry::discover(&self.config, &self.voices_agent, logger);
        let summary = reg.summary.clone();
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
            Some(reg) => reg.list_voices(lang, variant),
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

        let targets = {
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
            logger.error("no OpenAI TTS servers available for synthesis");
            return SynthesisOutcome::Completed;
        }

        for (idx, target) in targets.iter().enumerate() {
            if is_cancelled() {
                return SynthesisOutcome::Cancelled;
            }

            let send_speed = target.server.send_speed.unwrap_or(self.config.send_speed);
            let speed = if send_speed {
                Some(sd_rate_to_openai_speed(settings.rate))
            } else {
                None
            };

            logger.info(&format!(
                "synthesizing via '{}' ({}) model='{}' voice='{}' format='{}' ({} chars)",
                target.server.name,
                target.server.speech_url(),
                target.server.model,
                target.remote_voice,
                target.server.response_format.as_api_str(),
                text.chars().count()
            ));

            match stream_openai_speech(
                &self.speech_agent,
                &target.server,
                text,
                &target.remote_voice,
                speed,
                settings.volume,
                self.config.synthesis_timeout,
                is_cancelled,
                audio,
            ) {
                Ok(SynthesisOutcome::Completed) => return SynthesisOutcome::Completed,
                Ok(SynthesisOutcome::Cancelled) => return SynthesisOutcome::Cancelled,
                Err((err_msg, audio_started)) => {
                    let has_fallback = idx + 1 < targets.len();
                    if !audio_started && has_fallback {
                        logger.warn(&format!(
                            "OpenAI server '{}' failed before audio started ({}), failing over to next server",
                            target.server.name, err_msg
                        ));
                        continue;
                    }
                    logger.error(&format!(
                        "OpenAI synthesis failed on '{}': {}",
                        target.server.name, err_msg
                    ));
                    return SynthesisOutcome::Completed;
                }
            }
        }

        SynthesisOutcome::Completed
    }
}

/// Convert Speech Dispatcher rate (`-100..=100`, 0 = normal) to OpenAI `speed` (`0.25..=4.0`).
pub fn sd_rate_to_openai_speed(rate: i32) -> f64 {
    let r = rate.clamp(-100, 100) as f64;
    let raw = if r < 0.0 {
        1.0 + (r / 100.0) * 0.5 // -100 -> 0.5, 0 -> 1.0
    } else {
        1.0 + (r / 100.0) * 1.0 // 0 -> 1.0, +100 -> 2.0
    };
    let clamped = raw.clamp(0.25, 4.0);
    (clamped * 100.0).round() / 100.0
}

enum StreamChunk {
    FormatHint(crate::wyoming::AudioFormat),
    Bytes(Vec<u8>),
    Eof,
    Error(String),
}

#[allow(clippy::too_many_arguments)]
fn stream_openai_speech(
    agent: &Agent,
    server: &OpenAiServerConfig,
    text: &str,
    voice: &str,
    speed: Option<f64>,
    sd_volume: i32,
    synthesis_timeout: Duration,
    is_cancelled: &dyn Fn() -> bool,
    audio: &dyn AudioBackend,
) -> Result<SynthesisOutcome, (String, bool)> {
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String(server.model.clone()));
    payload.insert("input".to_string(), Value::String(text.to_string()));
    payload.insert("voice".to_string(), Value::String(voice.to_string()));
    payload.insert(
        "response_format".to_string(),
        Value::String(server.response_format.as_api_str().to_string()),
    );
    if let Some(sp) = speed {
        payload.insert("speed".to_string(), Value::from(sp));
    }
    if let Some(ref instr) = server.instructions {
        payload.insert("instructions".to_string(), Value::String(instr.clone()));
    }

    let body_bytes =
        serde_json::to_vec(&Value::Object(payload)).map_err(|e| (e.to_string(), false))?;

    let url = server.speech_url();
    let api_key = server.resolve_api_key();
    let server_pcm_format = server.pcm_format;
    let agent = agent.clone();

    // Run blocking HTTP connect + response streaming on a helper thread fed into a bounded channel
    // so STOP/PAUSE can abort in <= 30ms even while waiting on slow TLS or TTFB.
    let (tx, rx) = mpsc::sync_channel::<StreamChunk>(4);
    let http_cancel = Arc::new(AtomicBool::new(false));
    let http_cancel_clone = Arc::clone(&http_cancel);

    thread::spawn(move || {

        let mut req = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "*/*");
        if let Some(key) = api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = match req.send(&body_bytes) {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(StreamChunk::Error(format!("HTTP request failed: {}", e)));
                return;
            }
        };

        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let err_body = resp
                .into_body()
                .read_to_string()
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            let _ = tx.send(StreamChunk::Error(format!(
                "HTTP {} from {}: {}",
                status, url, err_body
            )));
            return;
        }

        let mut pcm_hint = server_pcm_format;
        if let Some(rate) = resp
            .headers()
            .get("x-audio-sample-rate")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&r| r > 0)
        {
            pcm_hint.rate = rate;
        }
        if let Some(ch) = resp
            .headers()
            .get("x-audio-channels")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&c| c > 0 && c <= 8)
        {
            pcm_hint.channels = ch;
        }
        if tx.send(StreamChunk::FormatHint(pcm_hint)).is_err() {
            return;
        }

        let mut reader = resp.into_body().into_reader();
        let mut buf = [0u8; 8192];

        loop {
            if http_cancel_clone.load(Ordering::SeqCst) {
                return;
            }
            match reader.read(&mut buf) {
                Ok(0) => {
                    let _ = tx.send(StreamChunk::Eof);
                    return;
                }
                Ok(n) => {
                    if http_cancel_clone.load(Ordering::SeqCst) {
                        return;
                    }
                    if tx.send(StreamChunk::Bytes(buf[..n].to_vec())).is_err() {
                        return;
                    }
                }
                Err(e) => {
                    if !http_cancel_clone.load(Ordering::SeqCst) {
                        let _ = tx.send(StreamChunk::Error(format!("HTTP body read error: {}", e)));
                    }
                    return;
                }
            }
        }
    });

    let expect_wav = server.response_format == OpenAiAudioFormat::Wav;
    let mut parser = StreamingAudioParser::new(expect_wav, server.pcm_format);
    let mut sink_slot: Option<Box<dyn crate::audio::AudioSink>> = None;
    let mut audio_started = false;
    let mut last_activity = Instant::now();

    loop {
        if is_cancelled() {
            http_cancel.store(true, Ordering::SeqCst);
            drop(sink_slot);
            return Ok(SynthesisOutcome::Cancelled);
        }

        match rx.recv_timeout(Duration::from_millis(30)) {
            Ok(StreamChunk::FormatHint(fmt)) => {
                parser.set_fallback_pcm(fmt);
            }
            Ok(StreamChunk::Bytes(bytes)) => {
                last_activity = Instant::now();
                let batch = match parser.push(&bytes) {
                    Ok(b) => b,
                    Err(e) => {
                        http_cancel.store(true, Ordering::SeqCst);
                        drop(sink_slot);
                        return Err((e, audio_started));
                    }
                };
                if let Some(fmt) = batch.started_format {
                    audio_started = true;
                    let sink = audio.open(fmt, sd_volume).map_err(|e| match e {
                        AudioError::Cancelled => ("cancelled".to_string(), true),
                        other => (other.to_string(), true),
                    });
                    match sink {
                        Ok(s) => sink_slot = Some(s),
                        Err((_, _)) if is_cancelled() => {
                            http_cancel.store(true, Ordering::SeqCst);
                            return Ok(SynthesisOutcome::Cancelled);
                        }
                        Err(e) => {
                            http_cancel.store(true, Ordering::SeqCst);
                            return Err(e);
                        }
                    }
                }
                if !batch.pcm.is_empty() {
                    if let Some(ref mut sink) = sink_slot {
                        match sink.write_pcm(&batch.pcm, is_cancelled) {
                            Ok(()) => {}
                            Err(AudioError::Cancelled) => {
                                http_cancel.store(true, Ordering::SeqCst);
                                drop(sink_slot);
                                return Ok(SynthesisOutcome::Cancelled);
                            }
                            Err(e) => {
                                http_cancel.store(true, Ordering::SeqCst);
                                drop(sink_slot);
                                return Err((e.to_string(), audio_started));
                            }
                        }
                    }
                }
            }
            Ok(StreamChunk::Eof) => {
                if let Ok(tail) = parser.finish() {
                    if let Some(fmt) = tail.started_format {
                        audio_started = true;
                        if let Ok(s) = audio.open(fmt, sd_volume) {
                            sink_slot = Some(s);
                        }
                    }
                    if !tail.pcm.is_empty() {
                        if let Some(ref mut sink) = sink_slot {
                            let _ = sink.write_pcm(&tail.pcm, is_cancelled);
                        }
                    }
                }
                if let Some(sink) = sink_slot.take() {
                    return match sink.finish(is_cancelled) {
                        Ok(()) => Ok(SynthesisOutcome::Completed),
                        Err(AudioError::Cancelled) => Ok(SynthesisOutcome::Cancelled),
                        Err(e) => Err((e.to_string(), audio_started)),
                    };
                }
                return Ok(SynthesisOutcome::Completed);
            }
            Ok(StreamChunk::Error(msg)) => {
                http_cancel.store(true, Ordering::SeqCst);
                drop(sink_slot);
                return Err((msg, audio_started));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if last_activity.elapsed() >= synthesis_timeout {
                    http_cancel.store(true, Ordering::SeqCst);
                    drop(sink_slot);
                    return Err(("timed out waiting for OpenAI TTS response".to_string(), audio_started));
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(sink) = sink_slot.take() {
                    return match sink.finish(is_cancelled) {
                        Ok(()) => Ok(SynthesisOutcome::Completed),
                        Err(AudioError::Cancelled) => Ok(SynthesisOutcome::Cancelled),
                        Err(e) => Err((e.to_string(), audio_started)),
                    };
                }
                return Ok(SynthesisOutcome::Completed);
            }
        }
    }
}

fn fetch_server_voices(
    srv: &OpenAiServerConfig,
    agent: &Agent,
    logger: &Logger,
) -> Option<Vec<DiscoveredVoice>> {
    let mut voices: Vec<DiscoveredVoice> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut reached_via_http = false;

    // 1. Try HTTP auto-discovery if `voices_path` is enabled
    if let Some(url) = srv.voices_url() {

        let mut req = agent.get(&url).header("Accept", "application/json");
        if let Some(key) = srv.resolve_api_key() {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        match req.call() {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if (200..300).contains(&status) {
                    reached_via_http = true;
                    if let Ok(text) = resp.into_body().read_to_string() {
                        if let Ok(json) = serde_json::from_str::<Value>(&text) {
                            let parsed =
                                parse_voices_json(&json, srv.default_language.as_deref());
                            logger.info(&format!(
                                "discovered {} voices from '{}' ({})",
                                parsed.len(),
                                srv.name,
                                url
                            ));
                            for v in parsed {
                                if seen.insert(v.name.clone()) {
                                    voices.push(v);
                                }
                            }
                        }
                    }
                } else {
                    logger.debug(&format!(
                        "voices endpoint '{}' returned HTTP {} for '{}'",
                        url, status, srv.name
                    ));
                }
            }
            Err(e) => {
                logger.warn(&format!(
                    "failed to query voices from '{}' ({}): {}",
                    srv.name, url, e
                ));
            }
        }
    }

    // 2. Append any static voices configured for this server
    for name in &srv.static_voices {
        if seen.insert(name.clone()) {
            let lang = infer_language(name, srv.default_language.as_deref());
            voices.push(DiscoveredVoice {
                name: name.clone(),
                lang,
            });
        }
    }

    // 3. Built-in fallback for official api.openai.com when no static voices were listed
    if voices.is_empty() && srv.base_url.contains("api.openai.com") {
        let default_lang = srv.default_language.as_deref().unwrap_or("en");
        for &name in BUILTIN_OPENAI_VOICES {
            voices.push(DiscoveredVoice {
                name: name.to_string(),
                lang: default_lang.to_string(),
            });
        }
    }

    if !voices.is_empty() || reached_via_http {
        Some(voices)
    } else {
        None
    }
}

/// Parse common OpenAI-compatible `/audio/voices` JSON response formats:
/// - `{"voices": ["af_heart", "af_bella"]}` (Kokoro-FastAPI)
/// - `{"voices": [{"id": "...", "name": "...", "language": "vi_VN", "languages": ["vi"]}]}`
/// - `{"data": [{"id": "..."}]}`
/// - `["voice1", "voice2"]` or `[{"name": "...", "lang": "..."}]`
fn parse_voices_json(val: &Value, default_lang: Option<&str>) -> Vec<DiscoveredVoice> {
    let mut candidate_lists: Vec<&Vec<Value>> = Vec::new();
    if let Some(arr) = val.as_array() {
        candidate_lists.push(arr);
    } else {
        // When both `"data"` (rich voice objects with `language`, etc.) and `"voices"`
        // (often plain strings) are present, process object arrays first so metadata is preserved.
        let data_arr = val.get("data").and_then(Value::as_array);
        let voices_arr = val.get("voices").and_then(Value::as_array);
        let data_has_objects = data_arr
            .map(|a| a.iter().any(Value::is_object))
            .unwrap_or(false);
        let voices_has_objects = voices_arr
            .map(|a| a.iter().any(Value::is_object))
            .unwrap_or(false);

        if data_has_objects && !voices_has_objects {
            if let Some(a) = data_arr {
                candidate_lists.push(a);
            }
            if let Some(a) = voices_arr {
                candidate_lists.push(a);
            }
        } else {
            if let Some(a) = voices_arr {
                candidate_lists.push(a);
            }
            if let Some(a) = data_arr {
                candidate_lists.push(a);
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for items in candidate_lists {
        for item in items {
            if let Some(s) = item.as_str() {
                let name = s.trim();
                if !name.is_empty() && seen.insert(name.to_string()) {
                    out.push(DiscoveredVoice {
                        name: name.to_string(),
                        lang: infer_language(name, default_lang),
                    });
                }
            } else if let Some(obj) = item.as_object() {
                let name = obj
                    .get("id")
                    .or_else(|| obj.get("name"))
                    .or_else(|| obj.get("voice"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if name.is_empty() || !seen.insert(name.to_string()) {
                    continue;
                }
                let explicit_lang = obj
                    .get("language")
                    .or_else(|| obj.get("lang"))
                    .or_else(|| obj.get("locale"))
                    .and_then(Value::as_str)
                    .or_else(|| {
                        obj.get("languages")
                            .and_then(Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(Value::as_str)
                    });
                let lang = match explicit_lang.map(str::trim).filter(|s| !s.is_empty()) {
                    Some(l) => l.to_string(),
                    None => infer_language(name, default_lang),
                };
                out.push(DiscoveredVoice {
                    name: name.to_string(),
                    lang,
                });
            }
        }
    }
    out
}

/// Infer a language tag from common voice naming conventions (Piper/VITS `vi_VN-...`,
/// Kokoro `af_heart`/`jf_alpha`/`zf_xiaobei`, or server default).
pub fn infer_language(voice_name: &str, default_lang: Option<&str>) -> String {
    let lower = voice_name.trim().to_ascii_lowercase();

    // Piper / locale style: e.g. `vi_VN-banmai-medium`, `en_US-lessac`, `vi-banmai`
    if let Some((prefix, rest)) = lower.split_once(['_', '-']) {
        if prefix.len() == 2 && prefix.chars().all(|c| c.is_ascii_alphabetic()) {
            // Distinguish Kokoro two-letter gender-coded prefixes (`af_`, `am_`, `bf_`, `bm_`, `jf_`, `zf_`, ...)
            match prefix {
                "af" | "am" | "bf" | "bm" => return "en".to_string(),
                "jf" | "jm" => return "ja".to_string(),
                "zf" | "zm" => return "zh".to_string(),
                "ef" | "em" => return "es".to_string(),
                "ff" | "fm" => return "fr".to_string(),
                "hf" | "hm" => return "hi".to_string(),
                "if" | "im" => return "it".to_string(),
                "pf" | "pm" => return "pt".to_string(),
                _ => {
                    // Check ISO 639-1 common TTS languages
                    if matches!(
                        prefix,
                        "vi" | "en" | "fr" | "de" | "es" | "it" | "ja" | "ko" | "zh" | "ru" | "pt" | "th" | "id" | "ar" | "hi"
                    ) && !rest.is_empty()
                    {
                        return prefix.to_string();
                    }
                }
            }
        }
    }

    default_lang
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("en")
        .to_string()
}
