use crate::config::AudioPlayerKind;
use ptts::preprocess::{Lang as PttsLang, Rules as PttsRules};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Built-in text normalization mode for `sd_pocket`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PocketNormalizeMode {
    /// Use `ptts::preprocess` (Kyutai/Gradium native multilingual normalizer).
    Ptts(PttsLang),
    /// Reuse `sd_kitten`'s English screen-reader normalizer (`kitten_g2p::normalize_english_text`).
    Kitten,
    /// Disable built-in normalization (only YAML `replace_characters` and custom rules apply).
    Off,
}

#[derive(Clone, Debug)]
pub struct PocketConfig {
    /// Default voice name (case-insensitive, e.g. `Alba`, `Marius`, `Caro_Davy`).
    pub default_voice: String,
    /// Use int8 quantization (`Q8_0`) for FlowLM linear layers on CPU.
    pub quantize: bool,
    /// Number of CPU threads for tensor ops (`0` = auto, capped to 4).
    pub threads: usize,
    /// Base speed multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Map Speech Dispatcher `rate` (`-100..=100`) to playback speed via WSOLA time-stretching.
    pub use_rate: bool,
    /// Built-in text normalizer (`en` | `fr` | `de` | `es` | `pt` | `kitten` | `off`). Default: `en`.
    pub normalize: PocketNormalizeMode,
    /// Rewrite rules for `ptts::preprocess` (`all` | `default` | `none` | comma-separated). Default: `all`.
    pub normalize_rules: PttsRules,
    /// Optional path to shared custom rules file (`None` = auto-discover `tts_rules.conf`).
    pub custom_rules_path: Option<PathBuf>,
    /// Set `true` when `custom_rules_path = none|off` to skip auto-discovering `tts_rules.conf`.
    pub disable_default_custom_rules: bool,
    /// Inline replacement rules parsed from `[rules]` in `pocket.conf`.
    pub inline_rules: Vec<String>,
    /// Optional sampling temperature override (`None` = model config default, `0.3` for 7M REFL).
    pub temperature: Option<f32>,
    /// Optional EOS threshold override (`None` = model config default, `-1.0` for 7M REFL).
    pub eos_threshold: Option<f32>,
    /// Optional noise clamp for truncated normal sampling.
    pub noise_clamp: Option<f32>,
    /// Optional fixed frames generated after EOS (`None` = automatic per sentence).
    pub frames_after_eos: Option<usize>,
    /// Maximum text tokens per sentence chunk (default `50`).
    pub max_tokens: usize,
    /// Sampling RNG seed for reproducible output (default `42`).
    pub seed: u64,
    /// Optional external YAML model config override (uses embedded `english_7m_refl_2026-10` if `None`).
    pub config_path: Option<PathBuf>,
    /// Optional external `.safetensors` or `.gguf` weights override.
    pub model_path: Option<PathBuf>,
    /// Optional external `tokenizer.json` override.
    pub tokenizer_path: Option<PathBuf>,
    /// Optional directory containing extra/replacement `*.safetensors` voice embeddings.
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

impl Default for PocketConfig {
    fn default() -> Self {
        Self {
            default_voice: "Alba".to_string(),
            quantize: true,
            threads: 0,
            speed: 1.0,
            use_rate: true,
            normalize: PocketNormalizeMode::Ptts(PttsLang::En),
            normalize_rules: PttsRules::ALL,
            custom_rules_path: None,
            disable_default_custom_rules: false,
            inline_rules: Vec::new(),
            temperature: None,
            eos_threshold: None,
            noise_clamp: None,
            frames_after_eos: None,
            max_tokens: 50,
            seed: 42,
            config_path: None,
            model_path: None,
            tokenizer_path: None,
            voices_dir: None,
            audio_player: AudioPlayerKind::Auto,
            prebuffer_ms: 0,
            audio_idle_timeout_ms: 5000,
            trim_silence: true,
            log_level: 2,
        }
    }
}

impl PocketConfig {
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
                .join("pocket.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("pocket.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/pocket.conf");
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
                "quantize" | "int8" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.quantize = b;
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
                "normalize" | "text_normalize" => {
                    match val.to_ascii_lowercase().as_str() {
                        "off" | "none" | "false" | "0" => {
                            cfg.normalize = PocketNormalizeMode::Off;
                        }
                        "kitten" => {
                            cfg.normalize = PocketNormalizeMode::Kitten;
                        }
                        "on" | "true" | "1" | "ptts" | "en" | "english" => {
                            cfg.normalize = PocketNormalizeMode::Ptts(PttsLang::En);
                        }
                        other => {
                            if let Ok(lang) = other.parse::<PttsLang>() {
                                cfg.normalize = PocketNormalizeMode::Ptts(lang);
                            }
                        }
                    }
                }
                "normalize_rules" | "rewrites" => {
                    if let Ok(rules) = val.parse::<PttsRules>() {
                        cfg.normalize_rules = rules;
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
                "noise_clamp" => {
                    if val.is_empty() {
                        cfg.noise_clamp = None;
                    } else if let Ok(c) = val.parse::<f32>() {
                        if c.is_finite() && c > 0.0 {
                            cfg.noise_clamp = Some(c);
                        }
                    }
                }
                "frames_after_eos" => {
                    if val.is_empty() {
                        cfg.frames_after_eos = None;
                    } else if let Ok(n) = val.parse::<usize>() {
                        cfg.frames_after_eos = Some(n.min(50));
                    }
                }
                "max_tokens" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.max_tokens = n.clamp(10, 500);
                    }
                }
                "seed" => {
                    if let Ok(s) = val.parse::<u64>() {
                        cfg.seed = s;
                    }
                }
                "config_path" | "yaml_path" => {
                    cfg.config_path = non_empty_path(val);
                }
                "model_path" | "weights_path" => {
                    cfg.model_path = non_empty_path(val);
                }
                "tokenizer_path" => {
                    cfg.tokenizer_path = non_empty_path(val);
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
    fn parse_pocket_config() {
        let cfg = PocketConfig::parse(
            r#"
            [options]
            default_voice = Marius
            quantize = false
            threads = 4
            speed = 1.2
            use_rate = true
            normalize = en
            normalize_rules = default
            temperature = 0.25
            eos_threshold = -1.5
            noise_clamp = 2.0
            frames_after_eos = 3
            max_tokens = 60
            seed = 123
            audio_player = pw-play
            prebuffer_ms = 50
            audio_idle_timeout_ms = 3000
            trim_silence = false
            log_level = 4

            [rules]
            k8s = Kubernetes
            *-> = to
            "#,
        );
        assert_eq!(cfg.default_voice, "Marius");
        assert!(!cfg.quantize);
        assert_eq!(cfg.threads, 4);
        assert!((cfg.speed - 1.2).abs() < 1e-6);
        assert!(cfg.use_rate);
        assert_eq!(cfg.normalize, PocketNormalizeMode::Ptts(PttsLang::En));
        assert_eq!(cfg.normalize_rules, PttsRules::DEFAULT);
        assert_eq!(cfg.inline_rules, vec!["k8s = Kubernetes", "*-> = to"]);
        assert_eq!(cfg.temperature, Some(0.25));
        assert_eq!(cfg.eos_threshold, Some(-1.5));
        assert_eq!(cfg.noise_clamp, Some(2.0));
        assert_eq!(cfg.frames_after_eos, Some(3));
        assert_eq!(cfg.max_tokens, 60);
        assert_eq!(cfg.seed, 123);
        assert_eq!(cfg.audio_player, AudioPlayerKind::PwPlay);
        assert_eq!(cfg.prebuffer_ms, 50);
        assert_eq!(cfg.audio_idle_timeout_ms, 3000);
        assert!(!cfg.trim_silence);
        assert_eq!(cfg.log_level, 4);
    }
}
