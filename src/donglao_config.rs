use crate::config::AudioPlayerKind;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct DongLaoConfig {
    /// Default voice ID or display name (case-insensitive, e.g. `bich-tinh`, `an-duyen`, `bella-irwin`).
    pub default_voice: String,
    /// Total CPU threads for streaming inference (half LM, half decoder; `0` = auto capped to 4).
    pub threads: usize,
    /// Base speed multiplier (`0.5..=2.0`, default `1.0`). Uses pitch-preserving WSOLA when != 1.0.
    pub speed: f32,
    /// Map Speech Dispatcher `rate` (`-100..=100`) to playback speed via WSOLA time-stretching.
    pub use_rate: bool,
    /// Maximum characters per synthesized sentence chunk (default `180`).
    pub max_chars: usize,
    /// Optional sampling temperature override (`None` = GGUF default).
    pub temperature: Option<f32>,
    /// Optional EOS threshold override (`None` = GGUF default).
    pub eos_threshold: Option<f32>,
    /// Optional max duration per sentence chunk in seconds (`None` = GGUF default).
    pub max_seconds: Option<f32>,
    /// Base RNG seed for reproducible output (default `0`).
    pub seed: u64,
    /// Optional path to shared custom rules file (`None` = auto-discover `tts_rules.conf`).
    pub custom_rules_path: Option<PathBuf>,
    /// Set `true` when `custom_rules_path = none|off` to skip auto-discovering `tts_rules.conf`.
    pub disable_default_custom_rules: bool,
    /// Inline replacement rules parsed from `[rules]` in `donglao.conf`.
    pub inline_rules: Vec<String>,
    /// Optional external GGUF model override (e.g. `student-f16.gguf` or `student-f32.gguf`).
    pub model_path: Option<PathBuf>,
    /// Optional external `sea_g2p.bin` dictionary override.
    pub g2p_dict_path: Option<PathBuf>,
    /// Optional directory containing extra/replacement `*.npy` voice prompts (`[frames, 64]`).
    pub voices_dir: Option<PathBuf>,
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

impl Default for DongLaoConfig {
    fn default() -> Self {
        Self {
            default_voice: "bich-tinh".to_string(),
            threads: 0,
            speed: 1.0,
            use_rate: true,
            max_chars: 180,
            temperature: None,
            eos_threshold: None,
            max_seconds: None,
            seed: 0,
            custom_rules_path: None,
            disable_default_custom_rules: false,
            inline_rules: Vec::new(),
            model_path: None,
            g2p_dict_path: None,
            voices_dir: None,
            audio_player: AudioPlayerKind::Auto,
            prebuffer_ms: 0,
            audio_idle_timeout_ms: 5000,
            trim_silence: true,
            log_level: 2,
        }
    }
}

impl DongLaoConfig {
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
                .join("donglao.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("donglao.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/donglao.conf");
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
                "threads" | "num_threads" => {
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
                "max_chars" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.max_chars = n.clamp(40, 400);
                    }
                }
                "temperature" | "temp" => {
                    if val.is_empty() {
                        cfg.temperature = None;
                    } else if let Ok(t) = val.parse::<f32>() {
                        if t.is_finite() && t >= 0.0 {
                            cfg.temperature = Some(t.clamp(0.0, 2.0));
                        }
                    }
                }
                "eos_threshold" => {
                    if val.is_empty() {
                        cfg.eos_threshold = None;
                    } else if let Ok(e) = val.parse::<f32>() {
                        if e.is_finite() {
                            cfg.eos_threshold = Some(e.clamp(-20.0, 20.0));
                        }
                    }
                }
                "max_seconds" => {
                    if val.is_empty() {
                        cfg.max_seconds = None;
                    } else if let Ok(s) = val.parse::<f32>() {
                        if s.is_finite() && s > 0.0 {
                            cfg.max_seconds = Some(s.clamp(1.0, 60.0));
                        }
                    }
                }
                "seed" => {
                    if let Ok(s) = val.parse::<u64>() {
                        cfg.seed = s;
                    }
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
                "model_path" | "weights_path" => {
                    cfg.model_path = non_empty_path(val);
                }
                "g2p_dict_path" | "g2p_dict" => {
                    cfg.g2p_dict_path = non_empty_path(val);
                }
                "voices_dir" | "voices_path" => {
                    cfg.voices_dir = non_empty_path(val);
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
    fn parse_donglao_config() {
        let cfg = DongLaoConfig::parse(
            r#"
            [options]
            default_voice = an-duyen
            threads = 4
            speed = 1.15
            use_rate = true
            max_chars = 160
            temperature = 0.25
            eos_threshold = -1.2
            max_seconds = 18
            seed = 7
            audio_player = pw-play
            prebuffer_ms = 20
            audio_idle_timeout_ms = 4000
            trim_silence = false
            log_level = 3

            [rules]
            zalo = da lô
            k8s = kubernetes
            "#,
        );
        assert_eq!(cfg.default_voice, "an-duyen");
        assert_eq!(cfg.threads, 4);
        assert!((cfg.speed - 1.15).abs() < 1e-6);
        assert!(cfg.use_rate);
        assert_eq!(cfg.max_chars, 160);
        assert_eq!(cfg.temperature, Some(0.25));
        assert_eq!(cfg.eos_threshold, Some(-1.2));
        assert_eq!(cfg.max_seconds, Some(18.0));
        assert_eq!(cfg.seed, 7);
        assert_eq!(cfg.inline_rules, vec!["zalo = da lô", "k8s = kubernetes"]);
        assert_eq!(cfg.audio_player, AudioPlayerKind::PwPlay);
        assert_eq!(cfg.prebuffer_ms, 20);
        assert_eq!(cfg.audio_idle_timeout_ms, 4000);
        assert!(!cfg.trim_silence);
        assert_eq!(cfg.log_level, 3);
    }
}
