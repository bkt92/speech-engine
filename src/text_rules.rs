//! Shared custom text-normalization & pronunciation replacement rules for both
//! `sd_pocket` and `sd_kitten`.
//!
//! Rules can be loaded from a shared user file (`~/.config/speech-dispatcher/modules/tts_rules.conf`
//! or an explicit `custom_rules_path`) and/or defined inline under `[rules]` in `pocket.conf` or
//! `kitten.conf`.
//!
//! Supported rule syntax (one per line, `key = replacement`):
//! - `word = replacement`        — case-insensitive whole-word match (default, runs before built-in normalizer)
//! - `=Word = replacement`       — case-sensitive whole-word match
//! - `*literal = replacement`    — case-sensitive literal substring match
//! - `~literal = replacement`    — case-insensitive literal substring match
//! - `re:pattern = replacement`  — regular expression match (supports `$1`, `$2`, ... captures)
//!
//! Prefix any rule with `post:` (e.g. `post:word = ...` or `post:re:... = ...`) to run it AFTER
//! the built-in text normalizer instead of before.

use regex::{Regex, RegexBuilder};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuleStage {
    Pre,
    Post,
}

#[derive(Clone, Debug)]
struct CompiledRule {
    stage: RuleStage,
    regex: Regex,
    replacement: String,
    literal_replacement: bool,
}

/// Ordered list of pre- and post-normalization replacement rules.
#[derive(Clone, Debug, Default)]
pub struct CustomRules {
    rules: Vec<CompiledRule>,
}

impl CustomRules {
    /// Discover the default shared rules file if present:
    /// `$XDG_CONFIG_HOME/speech-dispatcher/modules/tts_rules.conf` ->
    /// `~/.config/speech-dispatcher/modules/tts_rules.conf` ->
    /// `/etc/speech-dispatcher/modules/tts_rules.conf`.
    pub fn resolve_default_path() -> Option<PathBuf> {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            let p = PathBuf::from(xdg)
                .join("speech-dispatcher")
                .join("modules")
                .join("tts_rules.conf");
            if p.exists() {
                return Some(p);
            }
        }

        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".config")
                .join("speech-dispatcher")
                .join("modules")
                .join("tts_rules.conf");
            if p.exists() {
                return Some(p);
            }
        }

        let system = PathBuf::from("/etc/speech-dispatcher/modules/tts_rules.conf");
        if system.exists() {
            return Some(system);
        }

        None
    }

    /// Load rules from an optional file (or auto-discovered default unless `disable_default` is
    /// true), then append any inline `[rules]` lines from the module config.
    ///
    /// Returns `(rules, warnings, loaded_file_path)`.
    pub fn load(
        explicit_path: Option<&Path>,
        disable_default: bool,
        inline_lines: &[String],
    ) -> (Self, Vec<String>, Option<PathBuf>) {
        let mut combined = Self::default();
        let mut warnings = Vec::new();
        let mut loaded_path = None;

        let file_path = match explicit_path {
            Some(p) => Some(p.to_path_buf()),
            None if !disable_default => Self::resolve_default_path(),
            None => None,
        };

        if let Some(path) = file_path {
            match fs::read_to_string(&path) {
                Ok(content) => {
                    loaded_path = Some(path.clone());
                    for (idx, line) in content.lines().enumerate() {
                        if let Err(err) = combined.push_line(line) {
                            warnings.push(format!("{}:{}: {}", path.display(), idx + 1, err));
                        }
                    }
                }
                Err(e) => {
                    // Only warn if the user explicitly configured a path.
                    if explicit_path.is_some() {
                        warnings.push(format!(
                            "failed to read custom_rules_path '{}': {}",
                            path.display(),
                            e
                        ));
                    }
                }
            }
        }

        for (idx, line) in inline_lines.iter().enumerate() {
            if let Err(err) = combined.push_line(line) {
                warnings.push(format!("inline [rules] #{}: {}", idx + 1, err));
            }
        }

        (combined, warnings, loaded_path)
    }

    /// Parse all rules from a text block (useful for unit tests).
    pub fn parse(content: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for (idx, line) in content.lines().enumerate() {
            out.push_line(line)
                .map_err(|e| format!("line {}: {}", idx + 1, e))?;
        }
        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Apply rules scheduled BEFORE built-in text normalization.
    pub fn apply_pre(&self, text: &str) -> String {
        self.apply_stage(text, RuleStage::Pre)
    }

    /// Apply rules scheduled AFTER built-in text normalization.
    pub fn apply_post(&self, text: &str) -> String {
        self.apply_stage(text, RuleStage::Post)
    }

    fn apply_stage(&self, text: &str, stage: RuleStage) -> String {
        if !self.rules.iter().any(|r| r.stage == stage) {
            return text.to_string();
        }
        let mut current = text.to_string();
        for rule in &self.rules {
            if rule.stage != stage {
                continue;
            }
            let replaced = if rule.literal_replacement {
                rule.regex
                    .replace_all(&current, regex::NoExpand(rule.replacement.as_str()))
            } else {
                rule.regex.replace_all(&current, rule.replacement.as_str())
            };
            if let std::borrow::Cow::Owned(next) = replaced {
                current = next;
            }
        }
        current
    }

    pub fn push_line(&mut self, raw_line: &str) -> Result<(), String> {
        let line = strip_comment(raw_line).trim();
        if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
            return Ok(());
        }

        let (raw_lhs, raw_rhs) = split_rule_kv(line)
            .ok_or_else(|| format!("expected 'pattern = replacement', got {:?}", line))?;

        let lhs = raw_lhs.trim();
        let rhs = unquote(raw_rhs.trim());
        if lhs.is_empty() {
            return Err("empty rule pattern".to_string());
        }

        let (stage, pattern_spec) = if let Some(rest) = lhs.strip_prefix("post:") {
            (RuleStage::Post, rest.trim())
        } else if let Some(rest) = lhs.strip_prefix("pre:") {
            (RuleStage::Pre, rest.trim())
        } else {
            (RuleStage::Pre, lhs)
        };

        if pattern_spec.is_empty() {
            return Err("empty rule pattern after stage prefix".to_string());
        }

        let (regex, literal_replacement) = if let Some(pat) = pattern_spec.strip_prefix("re:") {
            let pat = unquote(pat.trim());
            let re = Regex::new(&pat)
                .map_err(|e| format!("invalid regex '{}': {}", pat, e))?;
            (re, false)
        } else if let Some(lit) = pattern_spec.strip_prefix('*') {
            let lit = unquote(lit);
            if lit.is_empty() {
                return Err("empty literal rule pattern".to_string());
            }
            let re = Regex::new(&regex::escape(&lit))
                .map_err(|e| format!("failed to compile literal '{}': {}", lit, e))?;
            (re, true)
        } else if let Some(lit) = pattern_spec.strip_prefix('~') {
            let lit = unquote(lit);
            if lit.is_empty() {
                return Err("empty case-insensitive literal rule pattern".to_string());
            }
            let re = RegexBuilder::new(&regex::escape(&lit))
                .case_insensitive(true)
                .build()
                .map_err(|e| format!("failed to compile literal '{}': {}", lit, e))?;
            (re, true)
        } else if let Some(word) = pattern_spec.strip_prefix('=') {
            let word = unquote(word.trim());
            if word.is_empty() {
                return Err("empty case-sensitive word rule pattern".to_string());
            }
            let re = build_word_regex(&word, false)?;
            (re, true)
        } else {
            let word = unquote(pattern_spec);
            if word.is_empty() {
                return Err("empty word rule pattern".to_string());
            }
            let re = build_word_regex(&word, true)?;
            (re, true)
        };

        self.rules.push(CompiledRule {
            stage,
            regex,
            replacement: rhs,
            literal_replacement,
        });
        Ok(())
    }
}

/// Build a whole-word boundary regex using Unicode word boundaries (`\b`) when the term starts/ends
/// with a word character, avoiding accidental matches inside longer words.
fn build_word_regex(word: &str, case_insensitive: bool) -> Result<Regex, String> {
    let escaped = regex::escape(word);
    let prefix = if word.chars().next().map_or(false, is_word_char) {
        r"\b"
    } else {
        ""
    };
    let suffix = if word.chars().last().map_or(false, is_word_char) {
        r"\b"
    } else {
        ""
    };
    let pattern = format!("{}{}{}", prefix, escaped, suffix);
    RegexBuilder::new(&pattern)
        .case_insensitive(case_insensitive)
        .build()
        .map_err(|e| format!("failed to compile word rule '{}': {}", word, e))
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Split `lhs = rhs` carefully so leading `=Word = replacement` and `*>= = greater...` work!
fn split_rule_kv(line: &str) -> Option<(&str, &str)> {
    // Allow leading `=` (case-sensitive word) or `post:=` / `pre:=` by skipping prefix markers.
    let bytes = line.as_bytes();
    let start_search = if line.starts_with("post:=") {
        6
    } else if line.starts_with("pre:=") {
        5
    } else if line.starts_with('=') {
        1
    } else if line.starts_with("*=") || line.starts_with("~=") {
        2
    } else {
        0
    };

    // Prefer ` = ` (whitespace around `=`) so patterns containing `=` like `*>= = ...` or `re:a=b = ...` parse cleanly.
    if let Some(pos) = find_spaced_equals(&line[start_search..]) {
        let abs = start_search + pos;
        return Some((&line[..abs], &line[abs + 1..]));
    }

    // Fallback: first `=` at or after `start_search`.
    for i in start_search..bytes.len() {
        if bytes[i] == b'=' {
            return Some((&line[..i], &line[i + 1..]));
        }
    }
    None
}

fn find_spaced_equals(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for i in 1..bytes.len().saturating_sub(1) {
        if bytes[i] == b'=' && bytes[i - 1].is_ascii_whitespace() && bytes[i + 1].is_ascii_whitespace() {
            return Some(i);
        }
    }
    // Also match ` =` at very end (empty replacement, e.g. `foo =`).
    if bytes.len() >= 2 && bytes[bytes.len() - 1] == b'=' && bytes[bytes.len() - 2].is_ascii_whitespace() {
        return Some(bytes.len() - 1);
    }
    None
}

fn unquote(s: &str) -> String {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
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
    fn custom_rules_support_word_case_literal_regex_and_stages() {
        let rules = CustomRules::parse(
            r#"
            # Comment line
            [rules]
            k8s = Kubernetes
            =Go = Go language
            *-> = to
            *>= = greater than or equal to
            ~nvim = Neovim
            re:\bPR#(\d+)\b = pull request $1
            post:forty-two = 42 special
            "#,
        )
        .expect("parse custom rules");

        assert_eq!(rules.len(), 7);

        let pre = rules.apply_pre("Deploy K8S -> Go and go with NVIM >= PR#42.");
        assert_eq!(
            pre,
            "Deploy Kubernetes to Go language and go with Neovim greater than or equal to pull request 42."
        );

        let post = rules.apply_post("The answer is forty-two.");
        assert_eq!(post, "The answer is 42 special.");
    }

    #[test]
    fn word_rule_does_not_match_inside_longer_words() {
        let rules = CustomRules::parse("cat = feline").unwrap();
        assert_eq!(
            rules.apply_pre("The cat sat on the catalog."),
            "The feline sat on the catalog."
        );
    }
}
