use crate::config::{normalize_lang_prefix, AudioPlayerKind, PrefixMode};
use crate::wyoming::AudioFormat;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenAiAudioFormat {
    /// Request `response_format: "pcm"` (24kHz s16le mono by OpenAI spec; auto-detects WAV if server sends WAV anyway).
    Pcm,
    /// Request `response_format: "wav"` (parses RIFF/WAVE header dynamically and streams PCM).
    Wav,
}

impl OpenAiAudioFormat {
    pub fn as_api_str(self) -> &'static str {
        match self {
            Self::Pcm => "pcm",
            Self::Wav => "wav",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAiServerConfig {
    pub name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub response_format: OpenAiAudioFormat,
    pub pcm_format: AudioFormat,
    /// Path appended to `base_url` for speech synthesis (default `/audio/speech`).
    pub speech_path: String,
    /// Path appended to `base_url` to pull voices (default `Some("/audio/voices")`; `None` disables HTTP discovery).
    pub voices_path: Option<String>,
    /// Static voices declared in config (used alongside or instead of HTTP voice discovery).
    pub static_voices: Vec<String>,
    /// Optional fallback language tag for voices without explicit language metadata.
    pub default_language: Option<String>,
    /// Whether to include OpenAI `speed` parameter (derived from Speech Dispatcher `rate`).
    pub send_speed: Option<bool>,
    /// Optional `instructions` field (supported by `gpt-4o-mini-tts`).
    pub instructions: Option<String>,
}

impl OpenAiServerConfig {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_url: trim_trailing_slash(&base_url.into()),
            api_key: None,
            model: "tts-1".to_string(),
            response_format: OpenAiAudioFormat::Pcm,
            pcm_format: AudioFormat {
                rate: 24000,
                width: 2,
                channels: 1,
            },
            speech_path: "/audio/speech".to_string(),
            voices_path: Some("/audio/voices".to_string()),
            static_voices: Vec::new(),
            default_language: None,
            send_speed: None,
            instructions: None,
        }
    }

    pub fn speech_url(&self) -> String {
        join_url(&self.base_url, &self.speech_path)
    }

    pub fn voices_url(&self) -> Option<String> {
        self.voices_path
            .as_deref()
            .map(|p| join_url(&self.base_url, p))
    }

    /// Resolve `api_key`, supporting `env:VAR_NAME` or `$VAR_NAME` references.
    pub fn resolve_api_key(&self) -> Option<String> {
        let raw = self.api_key.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        if let Some(var) = raw.strip_prefix("env:") {
            return env::var(var.trim()).ok().filter(|v| !v.trim().is_empty());
        }
        if let Some(var) = raw.strip_prefix('$') {
            return env::var(var.trim()).ok().filter(|v| !v.trim().is_empty());
        }
        Some(raw.to_string())
    }
}

#[derive(Clone, Debug)]
pub struct OpenAiConfig {
    pub servers: Vec<OpenAiServerConfig>,
    pub language_filter: Vec<String>,
    pub prefix_mode: PrefixMode,
    pub connect_timeout: Duration,
    pub describe_timeout: Duration,
    pub synthesis_timeout: Duration,
    pub audio_player: AudioPlayerKind,
    pub prebuffer_ms: u32,
    pub audio_idle_timeout_ms: u32,
    pub trim_silence: bool,
    pub default_voice: Option<String>,
    pub send_speed: bool,
    pub log_level: u8,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            servers: vec![OpenAiServerConfig::new("default", "http://127.0.0.1:8880/v1")],
            language_filter: Vec::new(),
            prefix_mode: PrefixMode::Failover,
            connect_timeout: Duration::from_millis(1500),
            describe_timeout: Duration::from_secs(3),
            synthesis_timeout: Duration::from_secs(30),
            audio_player: AudioPlayerKind::Auto,
            prebuffer_ms: 500,
            audio_idle_timeout_ms: 5000,
            trim_silence: true,
            default_voice: None,
            send_speed: true,
            log_level: 2,
        }
    }
}

impl OpenAiConfig {
    pub fn resolve_path(cli_arg: Option<&str>) -> Option<PathBuf> {
        if let Some(arg) = cli_arg {
            let trimmed = arg.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }

        if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            let p = PathBuf::from(xdg)
                .join("speech-dispatcher")
                .join("modules")
                .join("openai.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("openai.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/openai.conf");
        if system.exists() {
            return Some(system);
        }

        None
    }

    pub fn load_from_path(path: Option<&Path>) -> Self {
        let Some(path) = path else {
            return Self::default();
        };
        let Ok(content) = fs::read_to_string(path) else {
            return Self::default();
        };
        Self::parse(&content)
    }

    pub fn parse(content: &str) -> Self {
        let mut cfg = Self {
            servers: Vec::new(),
            ..Self::default()
        };

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum Section {
            Root,
            Servers,
            Options,
            Server(usize),
        }

        let mut section = Section::Root;

        for raw_line in content.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if line.starts_with('[') && line.ends_with(']') {
                let sec_raw = line[1..line.len() - 1].trim();
                let sec_lower = sec_raw.to_ascii_lowercase();
                if sec_lower == "servers" {
                    section = Section::Servers;
                } else if matches!(sec_lower.as_str(), "options" | "settings" | "general") {
                    section = Section::Options;
                } else if let Some(srv_name) = sec_raw
                    .strip_prefix("server.")
                    .or_else(|| sec_raw.strip_prefix("server:"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let idx = cfg.get_or_insert_server(srv_name);
                    section = Section::Server(idx);
                } else {
                    section = Section::Root;
                }
                continue;
            }

            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            let key = raw_key.trim();
            let val = raw_val.trim().trim_matches('"').trim_matches('\'');
            if key.is_empty() {
                continue;
            }

            match section {
                Section::Server(idx) => {
                    apply_server_field(&mut cfg.servers[idx], key, val);
                }
                Section::Servers => {
                    if !val.is_empty() {
                        let idx = cfg.get_or_insert_server(key);
                        cfg.servers[idx].base_url = trim_trailing_slash(val);
                    }
                }
                Section::Options => {
                    apply_global_option(&mut cfg, key, val);
                }
                Section::Root => {
                    if !apply_global_option(&mut cfg, key, val) && !val.is_empty() {
                        // Shorthand at root: `local_kokoro = http://127.0.0.1:8880/v1`
                        if val.starts_with("http://") || val.starts_with("https://") {
                            let idx = cfg.get_or_insert_server(key);
                            cfg.servers[idx].base_url = trim_trailing_slash(val);
                        }
                    }
                }
            }
        }

        // Drop incomplete server sections without a base_url
        cfg.servers.retain(|s| !s.base_url.trim().is_empty());

        if cfg.servers.is_empty() {
            cfg.servers
                .push(OpenAiServerConfig::new("default", "http://127.0.0.1:8880/v1"));
        }

        cfg
    }

    fn get_or_insert_server(&mut self, name: &str) -> usize {
        if let Some(idx) = self.servers.iter().position(|s| s.name == name) {
            idx
        } else {
            self.servers.push(OpenAiServerConfig::new(name, ""));
            self.servers.len() - 1
        }
    }

    pub fn language_allowed(&self, lang: &str) -> bool {
        if self.language_filter.is_empty() {
            return true;
        }
        let norm_full = lang.trim().replace('-', "_").to_ascii_lowercase();
        let norm_short = normalize_lang_prefix(lang);
        self.language_filter.iter().any(|f| {
            let f_norm = f.replace('-', "_").to_ascii_lowercase();
            norm_full == f_norm
                || norm_short == f_norm
                || norm_full.starts_with(&format!("{}_", f_norm))
        })
    }
}

fn apply_server_field(srv: &mut OpenAiServerConfig, key: &str, val: &str) {
    match key.to_ascii_lowercase().as_str() {
        "base_url" | "url" | "endpoint" => {
            srv.base_url = trim_trailing_slash(val);
        }
        "api_key" | "token" => {
            srv.api_key = if val.is_empty() {
                None
            } else {
                Some(val.to_string())
            };
        }
        "model" => {
            if !val.is_empty() {
                srv.model = val.to_string();
            }
        }
        "response_format" | "format" => {
            srv.response_format = match val.to_ascii_lowercase().as_str() {
                "wav" | "wave" => OpenAiAudioFormat::Wav,
                _ => OpenAiAudioFormat::Pcm,
            };
        }
        "pcm_sample_rate" | "sample_rate" => {
            if let Ok(r) = val.parse::<u32>() {
                if r > 0 {
                    srv.pcm_format.rate = r;
                }
            }
        }
        "pcm_channels" | "channels" => {
            if let Ok(c) = val.parse::<u32>() {
                if c > 0 && c <= 8 {
                    srv.pcm_format.channels = c;
                }
            }
        }
        "pcm_width" | "sample_width" => {
            if let Ok(w) = val.parse::<u32>() {
                if matches!(w, 1 | 2 | 4) {
                    srv.pcm_format.width = w;
                }
            }
        }
        "speech_path" => {
            if !val.is_empty() {
                srv.speech_path = val.to_string();
            }
        }
        "voices_path" => {
            if val.is_empty()
                || val.eq_ignore_ascii_case("none")
                || val.eq_ignore_ascii_case("off")
                || val.eq_ignore_ascii_case("false")
            {
                srv.voices_path = None;
            } else {
                srv.voices_path = Some(val.to_string());
            }
        }
        "voices" => {
            srv.static_voices = val
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
        }
        "default_language" | "language" => {
            srv.default_language = if val.is_empty() {
                None
            } else {
                Some(val.to_string())
            };
        }
        "send_speed" => {
            if let Some(b) = parse_bool(val) {
                srv.send_speed = Some(b);
            }
        }
        "instructions" => {
            srv.instructions = if val.is_empty() {
                None
            } else {
                Some(val.to_string())
            };
        }
        _ => {}
    }
}

fn apply_global_option(cfg: &mut OpenAiConfig, key: &str, val: &str) -> bool {
    match key.to_ascii_lowercase().as_str() {
        "language_filter" | "languages" => {
            cfg.language_filter = val
                .split([',', ' '])
                .map(normalize_lang_prefix)
                .filter(|s| !s.is_empty())
                .collect();
            true
        }
        "prefix_mode" => {
            cfg.prefix_mode = match val.to_ascii_lowercase().as_str() {
                "always" => PrefixMode::Always,
                "duplicate" | "duplicates" | "both" => PrefixMode::Duplicate,
                _ => PrefixMode::Failover,
            };
            true
        }
        "connect_timeout_ms" => {
            if let Ok(ms) = val.parse::<u64>() {
                cfg.connect_timeout = Duration::from_millis(ms.max(50));
            }
            true
        }
        "describe_timeout_ms" => {
            if let Ok(ms) = val.parse::<u64>() {
                cfg.describe_timeout = Duration::from_millis(ms.max(100));
            }
            true
        }
        "synthesis_timeout_ms" => {
            if let Ok(ms) = val.parse::<u64>() {
                cfg.synthesis_timeout = Duration::from_millis(ms.max(500));
            }
            true
        }
        "audio_player" => {
            cfg.audio_player = match val.to_ascii_lowercase().as_str() {
                "pw-play" | "pipewire" => AudioPlayerKind::PwPlay,
                "paplay" | "pulse" | "pulseaudio" => AudioPlayerKind::Paplay,
                "aplay" | "alsa" => AudioPlayerKind::Aplay,
                _ => AudioPlayerKind::Auto,
            };
            true
        }
        "prebuffer_ms" => {
            if let Ok(ms) = val.parse::<u32>() {
                cfg.prebuffer_ms = ms.min(10_000);
            }
            true
        }
        "audio_idle_timeout_ms" => {
            if let Ok(ms) = val.parse::<u32>() {
                cfg.audio_idle_timeout_ms = ms.min(60_000);
            }
            true
        }
        "trim_silence" => {
            if let Some(b) = parse_bool(val) {
                cfg.trim_silence = b;
            }
            true
        }
        "default_voice" => {
            cfg.default_voice = if val.is_empty() {
                None
            } else {
                Some(val.to_string())
            };
            true
        }
        "send_speed" => {
            if let Some(b) = parse_bool(val) {
                cfg.send_speed = b;
            }
            true
        }
        "log_level" => {
            if let Ok(lvl) = val.parse::<u8>() {
                cfg.log_level = lvl.min(5);
            }
            true
        }
        _ => false,
    }
}

fn trim_trailing_slash(s: &str) -> String {
    s.trim().trim_end_matches('/').to_string()
}

fn join_url(base: &str, path: &str) -> String {
    let b = base.trim_end_matches('/');
    let p = path.trim();
    if p.starts_with("http://") || p.starts_with("https://") {
        p.to_string()
    } else if p.starts_with('/') {
        format!("{}{}", b, p)
    } else {
        format!("{}/{}", b, p)
    }
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn strip_comment(line: &str) -> &str {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') || trimmed.starts_with(';') {
        return "";
    }
    let bytes = line.as_bytes();
    for i in 1..bytes.len() {
        if bytes[i] == b'#' && bytes[i - 1].is_ascii_whitespace() {
            return &line[..i];
        }
    }
    line
}
