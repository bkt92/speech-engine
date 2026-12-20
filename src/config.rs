use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerConfig {
    pub name: String,
    pub addr: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixMode {
    /// List each unique voice name once; automatically failover across servers in config order.
    /// Explicit `server:voice` requests are still accepted in SET synthesis_voice.
    Failover,
    /// List unique voices as `voice`; when multiple servers provide the same voice name,
    /// expose `server:voice` entries for those duplicates as well.
    Duplicate,
    /// Always list voices with server prefix (`server:voice`) so users can explicitly pick a server.
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioPlayerKind {
    Auto,
    PwPlay,
    Paplay,
    Aplay,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub servers: Vec<ServerConfig>,
    pub language_filter: Vec<String>,
    pub only_installed: bool,
    pub prefix_mode: PrefixMode,
    pub connect_timeout: Duration,
    pub describe_timeout: Duration,
    pub synthesis_timeout: Duration,
    pub audio_player: AudioPlayerKind,
    pub prebuffer_ms: u32,
    pub audio_idle_timeout_ms: u32,
    pub trim_silence: bool,
    pub default_voice: Option<String>,
    pub log_level: u8,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            servers: vec![ServerConfig {
                name: "default".to_string(),
                addr: "127.0.0.1:10200".to_string(),
            }],
            language_filter: Vec::new(),
            only_installed: true,
            prefix_mode: PrefixMode::Failover,
            connect_timeout: Duration::from_millis(800),
            describe_timeout: Duration::from_secs(2),
            synthesis_timeout: Duration::from_secs(30),
            audio_player: AudioPlayerKind::Auto,
            prebuffer_ms: 150,
            audio_idle_timeout_ms: 5000,
            trim_silence: true,
            default_voice: None,
            log_level: 2,
        }
    }
}

impl Config {
    /// Resolve config file path: explicit CLI argument -> user config -> system config.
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
                .join("wyoming.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("wyoming.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/wyoming.conf");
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

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            Root,
            Servers,
            Options,
        }

        let mut section = Section::Root;

        for raw_line in content.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if line.starts_with('[') && line.ends_with(']') {
                let sec_name = line[1..line.len() - 1].trim().to_ascii_lowercase();
                section = match sec_name.as_str() {
                    "servers" => Section::Servers,
                    "options" | "settings" | "general" => Section::Options,
                    _ => Section::Root,
                };
                continue;
            }

            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            let key = raw_key.trim();
            let val = raw_val.trim().trim_matches('"').trim_matches('\'');
            if key.is_empty() || val.is_empty() {
                continue;
            }

            if section == Section::Servers {
                cfg.push_server(key, val);
                continue;
            }

            let key_lower = key.to_ascii_lowercase();
            let handled_option = match key_lower.as_str() {
                "language_filter" | "languages" => {
                    cfg.language_filter = val
                        .split([',', ' '])
                        .map(|s| normalize_lang_prefix(s))
                        .filter(|s| !s.is_empty())
                        .collect();
                    true
                }
                "only_installed" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.only_installed = b;
                    }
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
                    cfg.default_voice = Some(val.to_string());
                    true
                }
                "log_level" => {
                    if let Ok(lvl) = val.parse::<u8>() {
                        cfg.log_level = lvl.min(5);
                    }
                    true
                }
                _ => false,
            };

            if !handled_option && section == Section::Root {
                cfg.push_server(key, val);
            }
        }

        if cfg.servers.is_empty() {
            cfg.servers.push(ServerConfig {
                name: "default".to_string(),
                addr: "127.0.0.1:10200".to_string(),
            });
        }

        cfg
    }

    fn push_server(&mut self, name: &str, addr: &str) {
        // Avoid duplicate server names (last wins or keep first? Replace existing addr).
        if let Some(existing) = self.servers.iter_mut().find(|s| s.name == name) {
            existing.addr = addr.to_string();
        } else {
            self.servers.push(ServerConfig {
                name: name.to_string(),
                addr: addr.to_string(),
            });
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
            norm_full == f_norm || norm_short == f_norm || norm_full.starts_with(&format!("{}_", f_norm))
        })
    }
}

pub fn normalize_lang_prefix(lang: &str) -> String {
    lang.trim()
        .split(['_', '-'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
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
    // Strip inline `#` comment when preceded by whitespace.
    let bytes = line.as_bytes();
    for i in 1..bytes.len() {
        if bytes[i] == b'#' && bytes[i - 1].is_ascii_whitespace() {
            return &line[..i];
        }
    }
    line
}
