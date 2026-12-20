use crate::config::AudioPlayerKind;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct KittenConfig {
    /// Default voice name (case-insensitive, e.g. `Eleanor`, `Danny`, `Otis`).
    pub default_voice: String,
    /// Number of ONNX Runtime intra-op CPU threads (`0` = auto).
    pub threads: usize,
    /// Base speed multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Whether to scale synthesis speed from Speech Dispatcher `rate` (`-100..=100`).
    pub use_rate: bool,
    /// Optional external `.onnx` model override (uses embedded KittenTTS 2 Nano EN if `None`).
    pub model_path: Option<PathBuf>,
    /// Optional external `voices_*.npz` override (uses embedded EN voices if `None`).
    pub voices_path: Option<PathBuf>,
    /// Optional external `vocab.json` override.
    pub vocab_path: Option<PathBuf>,
    /// Optional explicit path to `libonnxruntime.so` (auto-discovered if `None`).
    pub ort_dylib_path: Option<PathBuf>,
    /// Optional path to shared custom rules file (`None` = auto-discover `tts_rules.conf`).
    pub custom_rules_path: Option<PathBuf>,
    /// Set `true` when `custom_rules_path = none|off` to skip auto-discovering `tts_rules.conf`.
    pub disable_default_custom_rules: bool,
    /// Inline replacement rules parsed from `[rules]` in `kitten.conf`.
    pub inline_rules: Vec<String>,
    /// Audio player backend (`auto` | `pw-play` | `paplay` | `aplay`).
    pub audio_player: AudioPlayerKind,
    /// Initial PCM prebuffer before starting audio playback (ms).
    pub prebuffer_ms: u32,
    /// Keep audio player alive between consecutive utterances for up to this many ms.
    pub audio_idle_timeout_ms: u32,
    /// Trim excessive leading/trailing silence with 5ms micro-fades.
    pub trim_silence: bool,
    /// Initial log level (`0..=5`).
    pub log_level: u8,
}

impl Default for KittenConfig {
    fn default() -> Self {
        Self {
            default_voice: "Eleanor".to_string(),
            threads: 0,
            speed: 1.0,
            use_rate: true,
            model_path: None,
            voices_path: None,
            vocab_path: None,
            ort_dylib_path: None,
            custom_rules_path: None,
            disable_default_custom_rules: false,
            inline_rules: Vec::new(),
            audio_player: AudioPlayerKind::Auto,
            prebuffer_ms: 0,
            audio_idle_timeout_ms: 5000,
            trim_silence: true,
            log_level: 2,
        }
    }
}

impl KittenConfig {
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
                .join("kitten.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("kitten.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/kitten.conf");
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
        let mut cfg = Self::default();
        let mut in_rules_section = false;

        for raw_line in content.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let sec = line[1..line.len() - 1].trim().to_ascii_lowercase();
                in_rules_section = sec == "rules";
                continue;
            }
            if in_rules_section {
                cfg.inline_rules.push(line.to_string());
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            let key = raw_key.trim().to_ascii_lowercase();
            let val = raw_val.trim().trim_matches('"').trim_matches('\'');

            match key.as_str() {
                "default_voice" | "voice" => {
                    if !val.is_empty() {
                        cfg.default_voice = val.to_string();
                    }
                }
                "threads" | "intra_op_threads" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.threads = n.min(64);
                    }
                }
                "speed" | "base_speed" => {
                    if let Ok(sp) = val.parse::<f32>() {
                        if sp.is_finite() {
                            cfg.speed = sp.clamp(0.5, 2.0);
                        }
                    }
                }
                "use_rate" | "send_speed" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.use_rate = b;
                    }
                }
                "model_path" | "onnx_path" => {
                    cfg.model_path = non_empty_path(val);
                }
                "voices_path" => {
                    cfg.voices_path = non_empty_path(val);
                }
                "vocab_path" => {
                    cfg.vocab_path = non_empty_path(val);
                }
                "ort_dylib_path" | "onnxruntime_path" => {
                    cfg.ort_dylib_path = non_empty_path(val);
                }
                "custom_rules_path" | "rules_path" => {
                    let lower = val.to_ascii_lowercase();
                    if matches!(lower.as_str(), "none" | "off" | "false") {
                        cfg.custom_rules_path = None;
                        cfg.disable_default_custom_rules = true;
                    } else {
                        cfg.custom_rules_path = non_empty_path(val);
                        cfg.disable_default_custom_rules = false;
                    }
                }
                "audio_player" => {
                    cfg.audio_player = match val.to_ascii_lowercase().as_str() {
                        "pw-play" | "pipewire" => AudioPlayerKind::PwPlay,
                        "paplay" | "pulse" | "pulseaudio" => AudioPlayerKind::Paplay,
                        "aplay" | "alsa" => AudioPlayerKind::Aplay,
                        _ => AudioPlayerKind::Auto,
                    };
                }
                "prebuffer_ms" => {
                    if let Ok(ms) = val.parse::<u32>() {
                        cfg.prebuffer_ms = ms.min(10_000);
                    }
                }
                "audio_idle_timeout_ms" => {
                    if let Ok(ms) = val.parse::<u32>() {
                        cfg.audio_idle_timeout_ms = ms.min(60_000);
                    }
                }
                "trim_silence" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.trim_silence = b;
                    }
                }
                "log_level" => {
                    if let Ok(lvl) = val.parse::<u8>() {
                        cfg.log_level = lvl.min(5);
                    }
                }
                _ => {}
            }
        }

        cfg
    }
}

fn non_empty_path(val: &str) -> Option<PathBuf> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return Some(PathBuf::from(home).join(rest));
        }
    }
    Some(PathBuf::from(trimmed))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_kitten_config() {
        let cfg = KittenConfig::parse(
            r#"
            [options]
            default_voice = Danny
            threads = 4
            speed = 1.15
            use_rate = true
            audio_player = pw-play
            prebuffer_ms = 100
            audio_idle_timeout_ms = 3000
            trim_silence = false
            log_level = 4

            [rules]
            k8s = Kubernetes
            "#,
        );
        assert_eq!(cfg.default_voice, "Danny");
        assert_eq!(cfg.threads, 4);
        assert!((cfg.speed - 1.15).abs() < 1e-6);
        assert!(cfg.use_rate);
        assert_eq!(cfg.audio_player, AudioPlayerKind::PwPlay);
        assert_eq!(cfg.prebuffer_ms, 100);
        assert_eq!(cfg.audio_idle_timeout_ms, 3000);
        assert!(!cfg.trim_silence);
        assert_eq!(cfg.log_level, 4);
        assert_eq!(cfg.inline_rules, vec!["k8s = Kubernetes"]);
    }
}
