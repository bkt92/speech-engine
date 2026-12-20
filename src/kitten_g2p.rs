use crate::text_rules::CustomRules;
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::io::Read;

/// Maximum phoneme characters per ONNX synthesis chunk (matches KittenTTS 2 training `MAX_PHON`).
pub const MAX_PHON: usize = 350;
/// Target upper bound for the very first chunk so speech starts quickly (~200–350 ms TTFB).
const FIRST_CHUNK_CLAUSE_LIMIT: usize = 110;
/// Minimum prefix length when splitting the first chunk at a clause boundary (`, ; : —`).
const FIRST_CHUNK_CLAUSE_MIN: usize = 30;
/// Target maximum size for subsequent chunks so background pipelining always stays ahead of audio.
const STREAM_CHUNK_TARGET: usize = 240;
/// End-of-chunk pause token id in KittenTTS 2 (`…` = 10 in `vocab.json`).
pub const END_TOKEN: i64 = 10;

/// One phonemized chunk plus the silence gap to insert after it (before the next chunk).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhonemeChunk {
    pub phonemes: String,
    pub gap_after_ms: u32,
}

/// IPA phoneme symbol -> integer token ID mapping from `vocab.json`.
#[derive(Clone, Debug)]
pub struct KittenVocab {
    map: HashMap<char, i64>,
    comma_id: i64,
}

impl KittenVocab {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let parsed: HashMap<String, i64> =
            serde_json::from_str(json_str).map_err(|e| format!("invalid vocab.json: {}", e))?;
        let mut map = HashMap::with_capacity(parsed.len());
        for (k, v) in parsed {
            let mut chars = k.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                map.insert(ch, v);
            }
        }
        let comma_id = *map.get(&',').unwrap_or(&3);
        Ok(Self { map, comma_id })
    }

    pub fn contains(&self, ch: char) -> bool {
        self.map.contains_key(&ch)
    }

    /// Encode a phoneme string into KittenTTS 2 token IDs: `[0] + phonemes + [END_TOKEN, 0]`.
    pub fn encode(&self, phonemes: &str) -> Vec<i64> {
        let mut ids = Vec::with_capacity(phonemes.chars().count() + 3);
        ids.push(0);
        for ch in phonemes.chars() {
            if let Some(&id) = self.map.get(&ch) {
                ids.push(id);
            } else if ch == '(' || ch == ')' {
                ids.push(self.comma_id);
            }
        }
        ids.push(END_TOKEN);
        ids.push(0);
        ids
    }
}

/// Self-contained English G2P front-end for KittenTTS 2 Nano (Misaki IPA alphabet).
///
/// Pipeline:
/// 1. Spoken-form text normalization (dates, times, currency, units, fractions, numbers, abbreviations).
/// 2. Misaki-aligned CMUdict lookup (124,915 words) + unstressed function words & `the` vowel liaison.
/// 3. Morphological rules (possessive `'s`, plurals, `-ed`, `-ing`, common prefixes/suffixes),
///    camelCase/acronym splitting, and compound splitting.
/// 4. Rule-based English Letter-to-Sound (LTS) fallback emitting Misaki IPA directly.
pub struct EnglishG2p {
    lexicon: HashMap<String, String>,
    vocab: KittenVocab,
}

impl EnglishG2p {
    /// Load lexicon from gzipped TSV (`word\tphonemes\n`) and `vocab.json`.
    pub fn from_gzip_tsv(gz_bytes: &[u8], vocab: KittenVocab) -> Result<Self, String> {
        let mut decoder = GzDecoder::new(gz_bytes);
        let mut raw = String::new();
        decoder
            .read_to_string(&mut raw)
            .map_err(|e| format!("failed to decompress G2P lexicon: {}", e))?;

        let mut lexicon = HashMap::with_capacity(130_000);
        for line in raw.lines() {
            if let Some((word, phon)) = line.split_once('\t') {
                if !word.is_empty() && !phon.is_empty() {
                    lexicon.insert(word.to_string(), phon.to_string());
                }
            }
        }
        Ok(Self { lexicon, vocab })
    }

    pub fn vocab(&self) -> &KittenVocab {
        &self.vocab
    }

    pub fn lexicon_len(&self) -> usize {
        self.lexicon.len()
    }

    /// Normalize and phonemize `text`, splitting into low-latency sentence/clause chunks
    /// (each at most `MAX_PHON` symbols) for fast Time-To-First-Byte in readers like Readest.
    pub fn phonemize_streaming_chunks(&self, text: &str) -> Vec<PhonemeChunk> {
        self.phonemize_streaming_chunks_with_rules(text, &CustomRules::default())
    }

    /// Normalize (with optional pre/post [`CustomRules`]) and phonemize `text` into streaming chunks.
    pub fn phonemize_streaming_chunks_with_rules(
        &self,
        text: &str,
        custom_rules: &CustomRules,
    ) -> Vec<PhonemeChunk> {
        let pre = custom_rules.apply_pre(text);
        let normalized = custom_rules.apply_post(&normalize_english_text(&pre));
        if normalized.is_empty() {
            return Vec::new();
        }

        let sentences = split_sentences(&normalized);
        let mut raw_sentences: Vec<String> = Vec::with_capacity(sentences.len());
        for sent in sentences {
            let trimmed = sent.trim();
            if trimmed.is_empty() {
                continue;
            }
            let ps = self.phonemize_normalized(trimmed);
            if !ps.is_empty() {
                raw_sentences.push(ps);
            }
        }
        if raw_sentences.is_empty() {
            return Vec::new();
        }

        // Merge tiny micro-sentences (<25 phonemes, e.g. "Yes." / "Oh!") with the next sentence
        // if combined length stays small (<= 90 phonemes) so prosody stays smooth.
        let mut merged: Vec<String> = Vec::with_capacity(raw_sentences.len());
        for ps in raw_sentences {
            let ps_len = ps.chars().count();
            if let Some(prev) = merged.last_mut() {
                let prev_len = prev.chars().count();
                if (prev_len < 25 || ps_len < 20) && prev_len + 1 + ps_len <= 90 {
                    prev.push(' ');
                    prev.push_str(&ps);
                    continue;
                }
            }
            merged.push(ps);
        }

        let mut chunks: Vec<PhonemeChunk> = Vec::new();
        for (sent_idx, sent_ps) in merged.into_iter().enumerate() {
            let is_first = sent_idx == 0 && chunks.is_empty();
            let sent_len = sent_ps.chars().count();

            // If the very first sentence is long, split its leading clause at a natural pause
            // (`, ; : —`) so the first audio starts playing in ~200-350 ms instead of >1s.
            if is_first && sent_len > FIRST_CHUNK_CLAUSE_LIMIT {
                if let Some((head, tail)) =
                    split_at_clause(&sent_ps, FIRST_CHUNK_CLAUSE_MIN, FIRST_CHUNK_CLAUSE_LIMIT)
                {
                    chunks.push(PhonemeChunk {
                        phonemes: head,
                        gap_after_ms: 40,
                    });
                    for piece in split_long_sentence_phonemes(&tail, STREAM_CHUNK_TARGET, MAX_PHON) {
                        chunks.push(piece);
                    }
                    if let Some(last) = chunks.last_mut() {
                        last.gap_after_ms = 140;
                    }
                    continue;
                }
            }

            if sent_len <= MAX_PHON {
                if sent_len > STREAM_CHUNK_TARGET {
                    for piece in split_long_sentence_phonemes(&sent_ps, STREAM_CHUNK_TARGET, MAX_PHON) {
                        chunks.push(piece);
                    }
                    if let Some(last) = chunks.last_mut() {
                        last.gap_after_ms = 140;
                    }
                } else {
                    chunks.push(PhonemeChunk {
                        phonemes: sent_ps,
                        gap_after_ms: 140,
                    });
                }
            } else {
                for piece in split_long_sentence_phonemes(&sent_ps, STREAM_CHUNK_TARGET, MAX_PHON) {
                    chunks.push(piece);
                }
                if let Some(last) = chunks.last_mut() {
                    last.gap_after_ms = 140;
                }
            }
        }

        if let Some(last) = chunks.last_mut() {
            last.gap_after_ms = 0;
        }
        chunks
    }

    /// Normalize and phonemize `text`, returning just the phoneme chunk strings (each `<= MAX_PHON`).
    pub fn phonemize_chunks(&self, text: &str) -> Vec<String> {
        self.phonemize_streaming_chunks(text)
            .into_iter()
            .map(|c| c.phonemes)
            .collect()
    }

    /// Normalize (with optional [`CustomRules`]) and phonemize `text`, returning phoneme chunk strings.
    pub fn phonemize_chunks_with_rules(
        &self,
        text: &str,
        custom_rules: &CustomRules,
    ) -> Vec<String> {
        self.phonemize_streaming_chunks_with_rules(text, custom_rules)
            .into_iter()
            .map(|c| c.phonemes)
            .collect()
    }

    /// Phonemize already-normalized English text into Misaki IPA filtered by `vocab`.
    pub fn phonemize_normalized(&self, text: &str) -> String {
        let tokens = tokenize_words_and_punct(text);
        if tokens.is_empty() {
            return String::new();
        }

        // First resolve each word token to phonemes so context rules (like `the` + vowel) can peek ahead.
        let mut resolved: Vec<ResolvedToken> = Vec::with_capacity(tokens.len());
        let word_count = tokens
            .iter()
            .filter(|t| matches!(t, RawTok::Word(_)))
            .count();

        for tok in &tokens {
            match tok {
                RawTok::Word(w) => {
                    let ps = self.word_to_phonemes(w, word_count == 1);
                    if !ps.is_empty() {
                        resolved.push(ResolvedToken::Word {
                            raw_lower: w.to_ascii_lowercase(),
                            phonemes: ps,
                        });
                    }
                }
                RawTok::Punct(ch) => {
                    resolved.push(ResolvedToken::Punct(*ch));
                }
            }
        }

        // Apply connected-speech refinements (e.g., "the" before a vowel phoneme -> "ði").
        for i in 0..resolved.len() {
            let is_the = matches!(
                &resolved[i],
                ResolvedToken::Word { raw_lower, .. } if raw_lower == "the"
            );
            if is_the {
                let next_is_vowel = resolved
                    .get(i + 1)
                    .and_then(|t| match t {
                        ResolvedToken::Word { phonemes, .. } => Some(starts_with_ipa_vowel(phonemes)),
                        ResolvedToken::Punct(_) => None,
                    })
                    .unwrap_or(false);
                if let ResolvedToken::Word { phonemes, .. } = &mut resolved[i] {
                    *phonemes = if next_is_vowel {
                        "ði".to_string()
                    } else {
                        "ðə".to_string()
                    };
                }
            }
        }

        // Assemble output string with proper punctuation spacing.
        let mut out = String::with_capacity(text.len() * 2);
        let mut prev_was_open_punct = false;
        for tok in resolved {
            match tok {
                ResolvedToken::Word { phonemes, .. } => {
                    if !out.is_empty() && !prev_was_open_punct {
                        out.push(' ');
                    }
                    out.push_str(&phonemes);
                    prev_was_open_punct = false;
                }
                ResolvedToken::Punct(ch) => {
                    if matches!(ch, '(' | '“') {
                        if !out.is_empty() && !prev_was_open_punct {
                            out.push(' ');
                        }
                        out.push(ch);
                        prev_was_open_punct = true;
                    } else if ch == '—' {
                        if !out.is_empty() {
                            out.push(' ');
                        }
                        out.push('—');
                        prev_was_open_punct = false;
                    } else {
                        // Closing / trailing punctuation attaches directly to previous word.
                        out.push(ch);
                        prev_was_open_punct = false;
                    }
                }
            }
        }

        // Filter strictly to vocab symbols and collapse duplicate spaces.
        let filtered: String = out
            .chars()
            .filter(|ch| self.vocab.contains(*ch))
            .collect();
        collapse_spaces(&filtered)
    }

    fn word_to_phonemes(&self, raw: &str, is_single_word: bool) -> String {
        let trimmed = raw.trim_matches(|c: char| c == '\'' || c == '-');
        if trimmed.is_empty() {
            return String::new();
        }

        // Handle hyphenated words like "real-time", "open-source".
        if trimmed.contains('-') {
            let parts: Vec<String> = trimmed
                .split('-')
                .filter(|p| !p.is_empty())
                .map(|p| self.word_to_phonemes(p, false))
                .filter(|p| !p.is_empty())
                .collect();
            return parts.join(" ");
        }

        let lower = trimmed.to_ascii_lowercase();

        // Single-letter utterances (e.g. CHAR "a" or KEY "ctrl a"): speak letter name.
        if trimmed.len() == 1 {
            let b = lower.as_bytes()[0];
            if b.is_ascii_alphabetic() {
                if is_single_word || b != b'a' && b != b'i' {
                    return letter_name_ipa(b as char).to_string();
                }
            }
        }

        // Unstressed function words in connected speech (matches Misaki prosody).
        if !is_single_word {
            if let Some(fw) = function_word_ipa(&lower) {
                return fw.to_string();
            }
        }

        // Known all-caps acronyms (2-5 uppercase ASCII letters, e.g., CPU, HTTP, TTS, API, USB).
        if is_acronym_to_spell(trimmed, &lower, &self.lexicon) {
            return spell_letters_ipa(trimmed);
        }

        // 1. Direct CMU-Misaki dictionary lookup.
        if let Some(ps) = self.lookup_direct(&lower) {
            return ps;
        }

        // 2. CamelCase or alphanumeric splits (e.g. "SpeechDispatcher", "PipeWire", "v2", "mp3").
        let subparts = split_camel_and_digits(trimmed);
        if subparts.len() > 1 {
            let parts: Vec<String> = subparts
                .into_iter()
                .map(|p| {
                    if p.chars().all(|c| c.is_ascii_digit()) {
                        let spoken = number_to_words_str(&p);
                        self.phonemize_normalized(&spoken)
                    } else {
                        self.word_to_phonemes(&p, false)
                    }
                })
                .filter(|p| !p.is_empty())
                .collect();
            if !parts.is_empty() {
                return parts.join(" ");
            }
        }

        // 3. Morphological suffix/prefix rules against dictionary.
        if let Some(ps) = self.lookup_morphology(&lower) {
            return ps;
        }

        // 4. Two-part compound split against dictionary (e.g. "pipewire" -> "pipe" + "wire").
        if let Some(ps) = self.lookup_compound(&lower) {
            return ps;
        }

        // 5. Rule-based English Letter-to-Sound fallback (Misaki IPA).
        lts_english_to_misaki(&lower)
    }

    fn lookup_direct(&self, lower: &str) -> Option<String> {
        if let Some(ps) = self.lexicon.get(lower) {
            return Some(ps.clone());
        }
        // Possessive 's (exact Misaki rule from KittenTTS english.py).
        if let Some(stem) = lower.strip_suffix("'s") {
            if let Some(stem_ps) = self.lexicon.get(stem) {
                return Some(append_s_suffix(stem_ps));
            }
        }
        // Common contractions if missing from dict.
        for (suf, add) in [
            ("n't", "ᵊnt"),
            ("'re", "ɹ"),
            ("'ve", "v"),
            ("'ll", "l"),
            ("'d", "d"),
            ("'m", "m"),
        ] {
            if let Some(stem) = lower.strip_suffix(suf) {
                if let Some(stem_ps) = self.lexicon.get(stem) {
                    return Some(format!("{}{}", stem_ps, add));
                }
            }
        }
        None
    }

    fn lookup_morphology(&self, lower: &str) -> Option<String> {
        if lower.len() < 4 || !lower.is_ascii() {
            return None;
        }

        // Plural / 3rd-person singular: -ies, -es, -s
        if let Some(stem) = lower.strip_suffix("ies") {
            let y_stem = format!("{}y", stem);
            if let Some(ps) = self.lexicon.get(&y_stem) {
                return Some(format!("{}z", ps));
            }
        }
        if let Some(stem) = lower.strip_suffix("es") {
            if let Some(ps) = self.lexicon.get(stem) {
                return Some(append_s_suffix(ps));
            }
        }
        if let Some(stem) = lower.strip_suffix('s') {
            if let Some(ps) = self.lexicon.get(stem) {
                return Some(append_s_suffix(ps));
            }
        }

        // Past tense: -ied, -ed, -d
        if let Some(stem) = lower.strip_suffix("ied") {
            let y_stem = format!("{}y", stem);
            if let Some(ps) = self.lexicon.get(&y_stem) {
                return Some(append_ed_suffix(ps));
            }
        }
        if let Some(stem) = lower.strip_suffix("ed") {
            if let Some(ps) = self.lexicon.get(stem) {
                return Some(append_ed_suffix(ps));
            }
            let e_stem = format!("{}e", stem);
            if let Some(ps) = self.lexicon.get(&e_stem) {
                return Some(append_ed_suffix(ps));
            }
            // Doubled final consonant: "stopped" -> "stop"
            if stem.len() >= 3 {
                let b = stem.as_bytes();
                if b[b.len() - 1] == b[b.len() - 2] {
                    if let Some(ps) = self.lexicon.get(&stem[..stem.len() - 1]) {
                        return Some(append_ed_suffix(ps));
                    }
                }
            }
        }

        // Progressive: -ing
        if let Some(stem) = lower.strip_suffix("ing") {
            if let Some(ps) = self.lexicon.get(stem) {
                return Some(format!("{}ɪŋ", ps));
            }
            let e_stem = format!("{}e", stem);
            if let Some(ps) = self.lexicon.get(&e_stem) {
                return Some(format!("{}ɪŋ", ps));
            }
            if stem.len() >= 3 {
                let b = stem.as_bytes();
                if b[b.len() - 1] == b[b.len() - 2] {
                    if let Some(ps) = self.lexicon.get(&stem[..stem.len() - 1]) {
                        return Some(format!("{}ɪŋ", ps));
                    }
                }
            }
        }

        // Common derivational suffixes
        for (suf, add_ipa) in [
            ("ness", "nəs"),
            ("ment", "mənt"),
            ("less", "ləs"),
            ("ful", "fəl"),
            ("ly", "li"),
            ("er", "əɹ"),
            ("est", "əst"),
        ] {
            if let Some(stem) = lower.strip_suffix(suf) {
                if stem.len() >= 3 {
                    if let Some(ps) = self.lexicon.get(stem) {
                        return Some(format!("{}{}", ps, add_ipa));
                    }
                }
            }
        }

        // Common prefixes
        for (pref, pref_ipa) in [
            ("multi", "mˌʌlti"),
            ("micro", "mˌIkɹO"),
            ("macro", "mˌækɹO"),
            ("super", "sˌupəɹ"),
            ("inter", "ˌɪntəɹ"),
            ("under", "ˌʌndəɹ"),
            ("over", "ˌOvəɹ"),
            ("auto", "ˌɔTO"),
            ("anti", "ˌænti"),
            ("semi", "sˌɛmi"),
            ("meta", "mˌɛTə"),
            ("non", "nˌɑn"),
            ("pre", "pɹˌi"),
            ("sub", "sˌʌb"),
            ("dis", "dˌɪs"),
            ("mis", "mˌɪs"),
            ("out", "ˌWt"),
            ("un", "ˌʌn"),
            ("re", "ɹˌi"),
            ("co", "kˌO"),
            ("de", "dˌi"),
        ] {
            if let Some(rest) = lower.strip_prefix(pref) {
                if rest.len() >= 3 {
                    if let Some(ps) = self.lexicon.get(rest) {
                        return Some(format!("{}{}", pref_ipa, ps));
                    }
                }
            }
        }

        None
    }

    fn lookup_compound(&self, lower: &str) -> Option<String> {
        if lower.len() < 6 || !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        // Prefer balanced splits where both halves exist in the dictionary.
        let mut best: Option<(usize, String)> = None;
        for split in 3..=(lower.len() - 3) {
            let left = &lower[..split];
            let right = &lower[split..];
            if let (Some(lp), Some(rp)) = (self.lexicon.get(left), self.lexicon.get(right)) {
                let imbalance = split.abs_diff(lower.len() - split);
                let rp_secondary = rp.replacen('ˈ', "ˌ", 1);
                let combined = format!("{}{}", lp, rp_secondary);
                if best.as_ref().map_or(true, |(b_imb, _)| imbalance < *b_imb) {
                    best = Some((imbalance, combined));
                }
            }
        }
        best.map(|(_, s)| s)
    }
}

enum RawTok {
    Word(String),
    Punct(char),
}

enum ResolvedToken {
    Word { raw_lower: String, phonemes: String },
    Punct(char),
}

fn tokenize_words_and_punct(text: &str) -> Vec<RawTok> {
    let mut out = Vec::new();
    let mut cur = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' || ch == '-' {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                // Standalone '-' acts as pause/dash
                if cur == "-" || cur == "--" {
                    out.push(RawTok::Punct('—'));
                } else {
                    out.push(RawTok::Word(std::mem::take(&mut cur)));
                }
                cur.clear();
            }
            if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '—' | '…' | '"' | '(' | ')' | '“' | '”') {
                out.push(RawTok::Punct(ch));
            }
        }
    }
    if !cur.is_empty() {
        if cur != "-" && cur != "--" {
            out.push(RawTok::Word(cur));
        }
    }
    out
}

fn starts_with_ipa_vowel(ps: &str) -> bool {
    for ch in ps.chars() {
        if ch == 'ˈ' || ch == 'ˌ' {
            continue;
        }
        return matches!(
            ch,
            'a' | 'e' | 'i' | 'o' | 'u' | 'æ' | 'ɑ' | 'ɔ' | 'ə' | 'ɛ' | 'ɜ' | 'ɪ' | 'ʊ' | 'ʌ' | 'A' | 'I' | 'O' | 'W' | 'Y' | 'ɐ' | 'ɚ'
        );
    }
    false
}

fn append_s_suffix(stem_ps: &str) -> String {
    let last = stem_ps.chars().last().unwrap_or(' ');
    if matches!(last, 'p' | 't' | 'k' | 'f' | 'θ') {
        format!("{}s", stem_ps)
    } else if matches!(last, 's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') {
        format!("{}ᵻz", stem_ps)
    } else {
        format!("{}z", stem_ps)
    }
}

fn append_ed_suffix(stem_ps: &str) -> String {
    let last = stem_ps.chars().last().unwrap_or(' ');
    if matches!(last, 't' | 'd' | 'T') {
        format!("{}ᵻd", stem_ps)
    } else if matches!(last, 'p' | 'k' | 'f' | 's' | 'ʃ' | 'ʧ' | 'θ') {
        format!("{}t", stem_ps)
    } else {
        format!("{}d", stem_ps)
    }
}

fn function_word_ipa(lower: &str) -> Option<&'static str> {
    match lower {
        "the" => Some("ðə"),
        "a" => Some("ɐ"),
        "an" => Some("æn"),
        "to" => Some("tə"),
        "of" => Some("ʌv"),
        "and" => Some("ænd"),
        "in" => Some("ɪn"),
        "is" => Some("ɪz"),
        "it" => Some("ɪt"),
        "for" => Some("fɔɹ"),
        "that" => Some("ðæt"),
        "on" => Some("ɑn"),
        "with" => Some("wɪð"),
        "as" => Some("æz"),
        "are" => Some("ɑɹ"),
        "was" => Some("wʌz"),
        "be" => Some("bi"),
        "at" => Some("æt"),
        "by" => Some("bI"),
        "this" => Some("ðɪs"),
        "from" => Some("fɹʌm"),
        "or" => Some("ɔɹ"),
        "but" => Some("bʌt"),
        "you" => Some("ju"),
        "he" => Some("hi"),
        "she" => Some("ʃi"),
        "we" => Some("wi"),
        "they" => Some("ðA"),
        "have" => Some("hæv"),
        "has" => Some("hæz"),
        "had" => Some("hæd"),
        "do" => Some("du"),
        "can" => Some("kæn"),
        "will" => Some("wɪl"),
        "his" => Some("hɪz"),
        "her" => Some("hɜɹ"),
        "its" => Some("ɪts"),
        "our" => Some("Wəɹ"),
        "their" => Some("ðɛɹ"),
        "were" => Some("wɜɹ"),
        "been" => Some("bɪn"),
        _ => None,
    }
}

fn is_acronym_to_spell(raw: &str, lower: &str, lexicon: &HashMap<String, String>) -> bool {
    if raw.len() < 2 || raw.len() > 5 {
        return false;
    }
    if !raw.bytes().all(|b| b.is_ascii_uppercase()) {
        return false;
    }
    // Always spell common technical/system acronyms letter-by-letter.
    if matches!(
        raw,
        "CPU"
            | "GPU"
            | "USB"
            | "SSH"
            | "HTTP"
            | "HTTPS"
            | "API"
            | "TTS"
            | "STT"
            | "ASR"
            | "PDF"
            | "URL"
            | "URI"
            | "CLI"
            | "GUI"
            | "OS"
            | "AI"
            | "UI"
            | "UX"
            | "SSD"
            | "HDD"
            | "DNS"
            | "VPN"
            | "HTML"
            | "CSS"
            | "XML"
            | "SQL"
            | "CSV"
            | "PNG"
            | "JPG"
            | "PCM"
            | "UTF"
            | "TCP"
            | "UDP"
            | "TLS"
            | "SSL"
            | "IPC"
            | "PID"
            | "UID"
            | "GID"
            | "TTY"
            | "ALSA"
            | "HDMI"
            | "NVME"
            | "AM"
            | "PM"
            | "US"
            | "UK"
            | "EU"
            | "OK"
            | "ID"
            | "IP"
            | "TV"
            | "PC"
            | "CD"
            | "DVD"
            | "FAQ"
            | "FYI"
            | "DIY"
            | "VIP"
    ) {
        return true;
    }
    // Otherwise spell if not in the dictionary AND contains no vowel (e.g. "GTK", "SDL", "XDG", "WSL").
    if !lexicon.contains_key(lower) {
        let has_vowel = raw.bytes().any(|b| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U'));
        if !has_vowel || raw.len() <= 3 {
            return true;
        }
    }
    false
}

fn spell_letters_ipa(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| letter_name_ipa(c.to_ascii_lowercase()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn letter_name_ipa(ch: char) -> &'static str {
    match ch {
        'a' => "ˈA",
        'b' => "bˈi",
        'c' => "sˈi",
        'd' => "dˈi",
        'e' => "ˈi",
        'f' => "ˈɛf",
        'g' => "ʤˈi",
        'h' => "ˈAʧ",
        'i' => "ˈI",
        'j' => "ʤˈA",
        'k' => "kˈA",
        'l' => "ˈɛl",
        'm' => "ˈɛm",
        'n' => "ˈɛn",
        'o' => "ˈO",
        'p' => "pˈi",
        'q' => "kjˈu",
        'r' => "ˈɑɹ",
        's' => "ˈɛs",
        't' => "tˈi",
        'u' => "jˈu",
        'v' => "vˈi",
        'w' => "dˈʌbᵊlju",
        'x' => "ˈɛks",
        'y' => "wˈI",
        'z' => "zˈi",
        _ => "",
    }
}

fn split_camel_and_digits(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() <= 1 {
        return vec![word.to_string()];
    }
    let mut parts = Vec::new();
    let mut cur = String::new();
    for i in 0..chars.len() {
        let c = chars[i];
        if i > 0 {
            let prev = chars[i - 1];
            let next = chars.get(i + 1).copied();
            let boundary = (prev.is_ascii_lowercase() && c.is_ascii_uppercase())
                || (prev.is_ascii_alphabetic() && c.is_ascii_digit())
                || (prev.is_ascii_digit() && c.is_ascii_alphabetic())
                || (prev.is_ascii_uppercase()
                    && c.is_ascii_uppercase()
                    && next.map_or(false, |n| n.is_ascii_lowercase()));
            if boundary && !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Rule-based English Letter-to-Sound fallback emitting Misaki IPA directly for OOV words.
fn lts_english_to_misaki(word: &str) -> String {
    let clean: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if clean.is_empty() {
        return String::new();
    }
    let bytes = clean.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len * 2);
    let mut i = 0usize;
    let mut stressed = false;

    fn push_vowel(s: &mut String, stressed: &mut bool, ipa: &str) {
        if !*stressed {
            s.push('ˈ');
            *stressed = true;
        }
        s.push_str(ipa);
    }

    while i < len {
        let rest = &clean[i..];

        // Multi-character suffix / digraph rules (longest first).
        if rest == "tion" || rest == "tions" {
            out.push_str(if rest.ends_with('s') { "ʃənz" } else { "ʃən" });
            break;
        }
        if rest == "sion" || rest == "sions" {
            out.push_str(if rest.ends_with('s') { "ʒənz" } else { "ʒən" });
            break;
        }
        if rest.starts_with("ough") {
            push_vowel(&mut out, &mut stressed, "O");
            i += 4;
            continue;
        }
        if rest.starts_with("igh") {
            push_vowel(&mut out, &mut stressed, "I");
            i += 3;
            continue;
        }
        if rest.starts_with("tch") {
            out.push('ʧ');
            i += 3;
            continue;
        }
        if rest.starts_with("dge") {
            out.push('ʤ');
            i += 3;
            continue;
        }
        if rest.starts_with("sch") {
            out.push_str("sk");
            i += 3;
            continue;
        }
        if rest.starts_with("ck") {
            out.push('k');
            i += 2;
            continue;
        }
        if rest.starts_with("ch") {
            out.push('ʧ');
            i += 2;
            continue;
        }
        if rest.starts_with("sh") {
            out.push('ʃ');
            i += 2;
            continue;
        }
        if rest.starts_with("th") {
            out.push('θ');
            i += 2;
            continue;
        }
        if rest.starts_with("ph") {
            out.push('f');
            i += 2;
            continue;
        }
        if rest.starts_with("wh") {
            out.push('w');
            i += 2;
            continue;
        }
        if rest.starts_with("gh") {
            if i == 0 {
                out.push('ɡ');
            }
            i += 2;
            continue;
        }
        if rest.starts_with("ng") {
            out.push('ŋ');
            i += 2;
            continue;
        }
        if rest.starts_with("qu") {
            out.push_str("kw");
            i += 2;
            continue;
        }
        if rest.starts_with("kn") && i == 0 {
            out.push('n');
            i += 2;
            continue;
        }
        if rest.starts_with("wr") && i == 0 {
            out.push('ɹ');
            i += 2;
            continue;
        }

        // Vowel digraphs & r-controlled vowels
        if rest.starts_with("ee") || rest.starts_with("ea") {
            push_vowel(&mut out, &mut stressed, "i");
            i += 2;
            continue;
        }
        if rest.starts_with("oo") {
            push_vowel(&mut out, &mut stressed, "u");
            i += 2;
            continue;
        }
        if rest.starts_with("ou") || rest.starts_with("ow") {
            push_vowel(&mut out, &mut stressed, "W");
            i += 2;
            continue;
        }
        if rest.starts_with("oi") || rest.starts_with("oy") {
            push_vowel(&mut out, &mut stressed, "Y");
            i += 2;
            continue;
        }
        if rest.starts_with("ai") || rest.starts_with("ay") {
            push_vowel(&mut out, &mut stressed, "A");
            i += 2;
            continue;
        }
        if rest.starts_with("au") || rest.starts_with("aw") {
            push_vowel(&mut out, &mut stressed, "ɔ");
            i += 2;
            continue;
        }
        if rest.starts_with("oa") {
            push_vowel(&mut out, &mut stressed, "O");
            i += 2;
            continue;
        }
        if rest.starts_with("ie") || rest.starts_with("ei") {
            push_vowel(&mut out, &mut stressed, "i");
            i += 2;
            continue;
        }
        if rest.starts_with("eu") || rest.starts_with("ew") {
            push_vowel(&mut out, &mut stressed, "ju");
            i += 2;
            continue;
        }
        if rest.starts_with("ar") {
            push_vowel(&mut out, &mut stressed, "ɑɹ");
            i += 2;
            continue;
        }
        if rest.starts_with("er") || rest.starts_with("ir") || rest.starts_with("ur") {
            if !stressed {
                push_vowel(&mut out, &mut stressed, "ɜɹ");
            } else {
                out.push_str("əɹ");
            }
            i += 2;
            continue;
        }
        if rest.starts_with("or") {
            push_vowel(&mut out, &mut stressed, "ɔɹ");
            i += 2;
            continue;
        }

        // Skip doubled consonants (e.g. "tt", "ll", "ss")
        if i + 1 < len && bytes[i] == bytes[i + 1] && !is_ascii_vowel(bytes[i]) {
            i += 1;
            continue;
        }

        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        let magic_e = i + 2 == len - 1
            && bytes[len - 1] == b'e'
            && next.map_or(false, |n| !is_ascii_vowel(n));

        match b {
            b'a' => push_vowel(&mut out, &mut stressed, if magic_e { "A" } else { "æ" }),
            b'e' => {
                // Silent final 'e' if another vowel already occurred.
                if i + 1 == len && stressed {
                    i += 1;
                    continue;
                }
                push_vowel(&mut out, &mut stressed, if magic_e { "i" } else { "ɛ" });
            }
            b'i' => push_vowel(&mut out, &mut stressed, if magic_e { "I" } else { "ɪ" }),
            b'o' => push_vowel(&mut out, &mut stressed, if magic_e || i + 1 == len { "O" } else { "ɑ" }),
            b'u' => push_vowel(&mut out, &mut stressed, if magic_e { "ju" } else { "ʌ" }),
            b'y' => {
                if i == 0 {
                    out.push('j');
                } else if i + 1 == len && len > 3 {
                    out.push('i');
                } else {
                    push_vowel(&mut out, &mut stressed, "I");
                }
            }
            b'b' => out.push('b'),
            b'c' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            b'd' => out.push('d'),
            b'f' => out.push('f'),
            b'g' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('ʤ');
                } else {
                    out.push('ɡ');
                }
            }
            b'h' => out.push('h'),
            b'j' => out.push('ʤ'),
            b'k' => out.push('k'),
            b'l' => out.push('l'),
            b'm' => out.push('m'),
            b'n' => out.push('n'),
            b'p' => out.push('p'),
            b'q' => out.push('k'),
            b'r' => out.push('ɹ'),
            b's' => out.push('s'),
            b't' => out.push('t'),
            b'v' => out.push('v'),
            b'w' => out.push('w'),
            b'x' => out.push_str("ks"),
            b'z' => out.push('z'),
            _ => {}
        }
        i += 1;
    }

    out
}

fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for i in 0..chars.len() {
        let c = chars[i];
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '…') {
            let next_is_ws = chars.get(i + 1).map_or(true, |n| n.is_whitespace());
            if next_is_ws {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    out.push(t);
                }
                cur.clear();
            }
        }
    }
    let rem = cur.trim().to_string();
    if !rem.is_empty() {
        out.push(rem);
    }
    out
}

fn split_at_clause(ps: &str, min_chars: usize, max_chars: usize) -> Option<(String, String)> {
    let mut best_byte = None;
    let mut count = 0usize;
    for (idx, ch) in ps.char_indices() {
        count += 1;
        if count > max_chars {
            break;
        }
        if count >= min_chars && matches!(ch, ',' | ';' | ':' | '—') {
            best_byte = Some(idx + ch.len_utf8());
        }
    }
    let split_at = best_byte?;
    let head = ps[..split_at].trim();
    let tail = ps[split_at..].trim();
    if head.is_empty() || tail.chars().count() < 15 {
        return None;
    }
    Some((head.to_string(), tail.to_string()))
}

fn split_long_sentence_phonemes(ps: &str, target: usize, hard_max: usize) -> Vec<PhonemeChunk> {
    let mut out = Vec::new();
    let mut rest = ps.trim().to_string();

    while rest.chars().count() > hard_max || rest.chars().count() > target {
        if let Some((head, tail)) = split_at_clause(&rest, 40, target.min(hard_max)) {
            out.push(PhonemeChunk {
                phonemes: head,
                gap_after_ms: 40,
            });
            rest = tail;
            continue;
        }
        if rest.chars().count() <= hard_max {
            break;
        }
        let wrapped = wrap_phonemes(&rest, hard_max);
        for piece in wrapped {
            out.push(PhonemeChunk {
                phonemes: piece,
                gap_after_ms: 20,
            });
        }
        return out;
    }

    if !rest.is_empty() {
        out.push(PhonemeChunk {
            phonemes: rest,
            gap_after_ms: 40,
        });
    }
    out
}

fn wrap_phonemes(ps: &str, max_len: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut rest = ps.trim();

    while rest.chars().count() > max_len {
        let mut split_byte = None;
        let mut count = 0usize;
        for (idx, ch) in rest.char_indices() {
            if count >= max_len {
                break;
            }
            if ch == ' ' {
                split_byte = Some(idx);
            }
            count += 1;
        }
        let cut = split_byte.unwrap_or_else(|| {
            rest.char_indices()
                .nth(max_len)
                .map(|(idx, _)| idx)
                .unwrap_or(rest.len())
        });
        let head = rest[..cut].trim();
        if !head.is_empty() {
            chunks.push(head.to_string());
        }
        rest = rest[cut..].trim();
    }
    if !rest.is_empty() {
        chunks.push(rest.to_string());
    }
    chunks
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

// ============================================================================
// English Text Normalizer (pure Rust port of KittenTTS `tts_norm.py`)
// ============================================================================

/// Expand English text into spoken form while preserving prosody punctuation (`. , ! ? ; —`).
pub fn normalize_english_text(input: &str) -> String {
    let s = fold_unicode_to_ascii_friendly(input);
    let mut tokens: Vec<String> = Vec::new();

    for raw_tok in s.split_whitespace() {
        let expanded = normalize_token(raw_tok);
        if !expanded.is_empty() {
            tokens.push(expanded);
        }
    }

    // Second pass for context-dependent abbreviations ("St. Paul" vs "Paul St.", "Chapter IV").
    let mut joined = apply_context_rules(&tokens);

    // Replace remaining symbols with spoken words.
    joined = expand_symbols(&joined);

    // Replace stray colons with commas (natural pause without stray colon token).
    joined = joined.replace(':', ",");

    // Remove stray code/markdown characters.
    let mut cleaned = String::with_capacity(joined.len());
    for ch in joined.chars() {
        if matches!(ch, '_' | '*' | '`' | '^' | '|' | '\\' | '/' | '[' | ']' | '{' | '}' | '<' | '>') {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }

    // Clean spaces before punctuation and ensure space after sentence punctuation.
    let collapsed = collapse_spaces(&cleaned);
    normalize_punct_spacing(&collapsed)
}

fn fold_unicode_to_ascii_friendly(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '’' | '‘' | 'ʼ' => out.push('\''),
            '“' | '”' => out.push('"'),
            '—' => out.push_str(" — "),
            '–' | '−' => out.push('-'),
            '…' => out.push_str("..."),
            '\u{00a0}' | '\u{202f}' => out.push(' '),
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'ß' => out.push_str("ss"),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("AE"),
            'œ' => out.push_str("oe"),
            'Œ' => out.push_str("OE"),
            'ł' => out.push('l'),
            'Ł' => out.push('L'),
            'đ' | 'ð' => out.push('d'),
            'Đ' | 'Ð' => out.push('D'),
            _ => out.push(fold_latin_diacritic(ch)),
        }
    }
    out
}

/// Fold accented Latin characters (including Vietnamese/European diacritics) to base ASCII letters
/// so non-English words in system notifications degrade gracefully instead of vanishing.
fn fold_latin_diacritic(ch: char) -> char {
    if ch.is_ascii() || matches!(ch, '—' | '…' | '€' | '£' | '¥' | '°' | '×' | '÷' | '©' | '™' | '§') {
        return ch;
    }
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ă' | 'ą' | 'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ'
        | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ă' | 'Ą' | 'Ạ' | 'Ả' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ'
        | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ' => 'A',
        'ç' | 'ć' | 'č' => 'c',
        'Ç' | 'Ć' | 'Č' => 'C',
        'ď' => 'd',
        'Ď' => 'D',
        'è' | 'é' | 'ê' | 'ë' | 'ě' | 'ę' | 'ẹ' | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ě' | 'Ę' | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'E',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ị' | 'ỉ' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ị' | 'Ỉ' => 'I',
        'ñ' | 'ń' | 'ň' => 'n',
        'Ñ' | 'Ń' | 'Ň' => 'N',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ơ' | 'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ớ' | 'ờ'
        | 'ở' | 'ỡ' | 'ợ' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ơ' | 'Ọ' | 'Ỏ' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ' | 'Ớ' | 'Ờ'
        | 'Ở' | 'Ỡ' | 'Ợ' => 'O',
        'ř' => 'r',
        'Ř' => 'R',
        'ś' | 'š' | 'ş' => 's',
        'Ś' | 'Š' | 'Ş' => 'S',
        'ť' | 'ţ' => 't',
        'Ť' | 'Ţ' => 'T',
        'ù' | 'ú' | 'û' | 'ü' | 'ư' | 'ũ' | 'ụ' | 'ủ' | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ư' | 'Ũ' | 'Ụ' | 'Ủ' | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ' | 'Ự' => 'U',
        'ý' | 'ÿ' | 'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
        'Ý' | 'Ÿ' | 'Ỳ' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'Y',
        'ź' | 'ż' | 'ž' => 'z',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        _ => ch,
    }
}

fn normalize_token(tok: &str) -> String {
    // URLs & emails
    let lower = tok.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("www.") {
        let trail = trailing_sentence_punct(tok);
        return format!("link{}", trail);
    }
    if tok.contains('@') && tok.contains('.') && !tok.starts_with('@') && !tok.ends_with('@') {
        let trail = trailing_sentence_punct(tok);
        return format!("email address{}", trail);
    }

    // Separate leading/trailing quotes & punctuation
    let (lead, core, trail) = peel_punct(tok);
    if core.is_empty() {
        return tok.to_string();
    }

    // Check abbreviation with trailing dot (e.g., "Dr.", "etc.", "e.g.", "vs.")
    if trail == "." {
        let with_dot_lower = format!("{}.", core.to_ascii_lowercase());
        if let Some(exp) = match with_dot_lower.as_str() {
            "e.g." => Some("for example,"),
            "i.e." => Some("that is,"),
            "etc." => Some("etcetera"),
            "vs." => Some("versus"),
            "mr." => Some("Mister"),
            "mrs." => Some("Missus"),
            "ms." => Some("Miss"),
            "dr." => Some("Doctor"),
            "prof." => Some("Professor"),
            "rev." => Some("Reverend"),
            "ext." => Some("extension"),
            "approx." => Some("approximately"),
            "dept." => Some("department"),
            "fig." => Some("figure"),
            "vol." => Some("volume"),
            "min." => Some("minimum"),
            "max." => Some("maximum"),
            "avg." => Some("average"),
            "jr." => Some("Junior"),
            "sr." => Some("Senior"),
            "inc." => Some("Incorporated"),
            "ltd." => Some("Limited"),
            "corp." => Some("Corporation"),
            "ave." => Some("Avenue"),
            "rd." => Some("Road"),
            "blvd." => Some("Boulevard"),
            "no." => Some("number"),
            _ => None,
        } {
            return format!("{}{}", lead, exp);
        }
        // Case-sensitive days/months abbreviations
        if let Some(exp) = match core {
            "Mon" => Some("Monday"),
            "Tue" | "Tues" => Some("Tuesday"),
            "Wed" | "Weds" => Some("Wednesday"),
            "Thu" | "Thur" | "Thurs" => Some("Thursday"),
            "Fri" => Some("Friday"),
            "Sat" => Some("Saturday"),
            "Sun" => Some("Sunday"),
            "Jan" => Some("January"),
            "Feb" => Some("February"),
            "Mar" => Some("March"),
            "Apr" => Some("April"),
            "Jun" => Some("June"),
            "Jul" => Some("July"),
            "Aug" => Some("August"),
            "Sep" | "Sept" => Some("September"),
            "Oct" => Some("October"),
            "Nov" => Some("November"),
            "Dec" => Some("December"),
            _ => None,
        } {
            return format!("{}{}", lead, exp);
        }
    }

    // ISO date: YYYY-MM-DD
    if let Some(date_str) = try_parse_iso_date(core) {
        return format!("{}{}{}", lead, date_str, trail);
    }

    // Slash date: MM/DD/YYYY or MM/DD/YY
    if let Some(date_str) = try_parse_slash_date(core) {
        return format!("{}{}{}", lead, date_str, trail);
    }

    // Time: H:MM, H:MMam, H:MMpm, 9am, 11pm
    if let Some(time_str) = try_parse_time(core) {
        return format!("{}{}{}", lead, time_str, trail);
    }

    // Phone number: 555-0123 or 800-555-0199
    if let Some(phone_str) = try_parse_phone(core) {
        return format!("{}{}{}", lead, phone_str, trail);
    }

    // Money: $5.99, $24.5B, €10, £20
    if let Some(money_str) = try_parse_money(core) {
        return format!("{}{}{}", lead, money_str, trail);
    }

    // Temperature: -3°C, 72°F
    if let Some(temp_str) = try_parse_temperature(core) {
        return format!("{}{}{}", lead, temp_str, trail);
    }

    // Semver: 2.0.1
    if let Some(ver_str) = try_parse_version(core) {
        return format!("{}{}{}", lead, ver_str, trail);
    }

    // Fraction: 3/4
    if let Some(frac_str) = try_parse_fraction(core) {
        return format!("{}{}{}", lead, frac_str, trail);
    }

    // Percent attached: 12% or 99.5%
    if let Some(num_part) = core.strip_suffix('%') {
        if let Some(spoken) = try_parse_number(num_part, false) {
            return format!("{}{} percent{}", lead, spoken, trail);
        }
    }

    // Number + unit or magnitude: 5km, 250ml, 1.5kg, 100ms, 24kHz, 10K, 17M
    if let Some(unit_str) = try_parse_number_with_unit(core) {
        return format!("{}{}{}", lead, unit_str, trail);
    }

    // Ordinal: 1st, 2nd, 3rd, 42nd
    if let Some(ord_str) = try_parse_ordinal(core) {
        return format!("{}{}{}", lead, ord_str, trail);
    }

    // Numeric range: 10-15
    if let Some(range_str) = try_parse_range(core) {
        return format!("{}{}{}", lead, range_str, trail);
    }

    // Plain/signed/decimal/comma number or 4-digit year
    if let Some(num_str) = try_parse_number(core, true) {
        return format!("{}{}{}", lead, num_str, trail);
    }

    tok.to_string()
}

fn apply_context_rules(tokens: &[String]) -> String {
    let mut out = Vec::with_capacity(tokens.len());
    for i in 0..tokens.len() {
        let tok = &tokens[i];
        let next = tokens.get(i + 1).map(|s| s.as_str()).unwrap_or("");
        let prev = if i > 0 { tokens[i - 1].as_str() } else { "" };

        // "St." -> "Saint" before a capitalized word, else "Street"
        if tok == "St." {
            let next_starts_upper = next.chars().next().map_or(false, |c| c.is_ascii_uppercase());
            if next_starts_upper {
                out.push("Saint".to_string());
            } else if next.is_empty() {
                out.push("Street.".to_string());
            } else {
                out.push("Street".to_string());
            }
            continue;
        }

        // Roman numerals after Chapter / Section / Part / Volume / Version / etc.
        let prev_lower = prev.trim_matches(|c: char| !c.is_ascii_alphabetic()).to_ascii_lowercase();
        if matches!(
            prev_lower.as_str(),
            "chapter" | "section" | "part" | "volume" | "book" | "act" | "phase" | "war" | "stage" | "step" | "figure" | "table"
        ) {
            let (lead, core, trail) = peel_punct(tok);
            if let Some(n) = parse_small_roman(core) {
                out.push(format!("{}{}{}", lead, cardinal_to_words(n), trail));
                continue;
            }
        }

        out.push(tok.clone());
    }
    out.join(" ")
}

fn expand_symbols(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '%' => out.push_str(" percent "),
            '&' => out.push_str(" and "),
            '@' => out.push_str(" at "),
            '+' => out.push_str(" plus "),
            '=' => out.push_str(" equals "),
            '×' => out.push_str(" times "),
            '÷' => out.push_str(" divided by "),
            '<' => out.push_str(" less than "),
            '>' => out.push_str(" greater than "),
            '~' => out.push_str(" about "),
            '°' => out.push_str(" degrees "),
            '€' => out.push_str(" euros "),
            '£' => out.push_str(" pounds "),
            '¥' => out.push_str(" yen "),
            '©' => out.push_str(" copyright "),
            '™' => out.push_str(" trademark "),
            '§' => out.push_str(" section "),
            _ => out.push(ch),
        }
    }
    out
}

fn normalize_punct_spacing(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == ' ' {
            if let Some(&next) = chars.get(i + 1) {
                if matches!(next, '.' | ',' | '!' | '?' | ';') {
                    continue;
                }
            }
        }
        out.push(ch);
        if matches!(ch, '.' | ',' | '!' | '?' | ';') {
            if let Some(&next) = chars.get(i + 1) {
                if !next.is_whitespace() && !matches!(next, '"' | '\'' | '.' | ',' | '!' | '?' | ';' | ')') {
                    out.push(' ');
                }
            }
        }
    }
    collapse_spaces(&out)
}

fn peel_punct(tok: &str) -> (&str, &str, &str) {
    let start = tok
        .char_indices()
        .find(|(_, c)| !matches!(c, '"' | '(' | '[' | '{'))
        .map(|(i, _)| i)
        .unwrap_or(tok.len());
    let rest = &tok[start..];
    let end = rest
        .char_indices()
        .rev()
        .find(|(_, c)| !matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | ')' | ']' | '}'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    (&tok[..start], &rest[..end], &rest[end..])
}

fn trailing_sentence_punct(tok: &str) -> &str {
    if let Some(last) = tok.chars().last() {
        if matches!(last, '.' | ',' | '!' | '?' | ';') {
            return &tok[tok.len() - last.len_utf8()..];
        }
    }
    ""
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn try_parse_iso_date(s: &str) -> Option<String> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 || parts[0].len() != 4 {
        return None;
    }
    let y: u64 = parts[0].parse().ok()?;
    let m: usize = parts[1].parse().ok()?;
    let d: u64 = parts[2].parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    Some(format!(
        "{} {}, {}",
        MONTHS[m - 1],
        ordinal_to_words(d),
        year_to_words(y)
    ))
}

fn try_parse_slash_date(s: &str) -> Option<String> {
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() != 3 {
        return None;
    }
    let m: usize = parts[0].parse().ok()?;
    let d: u64 = parts[1].parse().ok()?;
    let mut y: u64 = parts[2].parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    if parts[2].len() == 2 {
        y += if y < 50 { 2000 } else { 1900 };
    } else if parts[2].len() != 4 {
        return None;
    }
    Some(format!(
        "{} {}, {}",
        MONTHS[m - 1],
        ordinal_to_words(d),
        year_to_words(y)
    ))
}

fn try_parse_time(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let (time_part, ampm) = if let Some(p) = lower.strip_suffix("am").or_else(|| lower.strip_suffix("a.m")) {
        (p, Some("AM"))
    } else if let Some(p) = lower.strip_suffix("pm").or_else(|| lower.strip_suffix("p.m")) {
        (p, Some("PM"))
    } else {
        (lower.as_str(), None)
    };

    if let Some((h_s, m_s)) = time_part.split_once(':') {
        if m_s.len() != 2 {
            return None;
        }
        let h: u64 = h_s.parse().ok()?;
        let m: u64 = m_s.parse().ok()?;
        if h > 23 || m > 59 {
            return None;
        }
        let (disp_h, suffix) = match ampm {
            Some(ap) => (if h > 12 { h - 12 } else if h == 0 { 12 } else { h }, format!(" {}", ap)),
            None if h == 0 => (12, " AM".to_string()),
            None => (h, String::new()),
        };
        let spoken = if m == 0 {
            if suffix.is_empty() {
                format!("{} o'clock", cardinal_to_words(disp_h))
            } else {
                cardinal_to_words(disp_h)
            }
        } else if m < 10 {
            format!("{} oh {}", cardinal_to_words(disp_h), cardinal_to_words(m))
        } else {
            format!("{} {}", cardinal_to_words(disp_h), cardinal_to_words(m))
        };
        return Some(format!("{}{}", spoken, suffix));
    }

    if let Some(ap) = ampm {
        let h: u64 = time_part.parse().ok()?;
        if (1..=12).contains(&h) {
            return Some(format!("{} {}", cardinal_to_words(h), ap));
        }
    }
    None
}

fn try_parse_phone(s: &str) -> Option<String> {
    if !s.contains('-') {
        return None;
    }
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() == 2 && parts[0].len() == 3 && parts[1].len() == 4
        && parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return Some(format!(
            "{}, {}",
            spell_digits(parts[0]),
            spell_digits(parts[1])
        ));
    }
    if parts.len() == 3 && parts[0].len() == 3 && parts[1].len() == 3 && parts[2].len() == 4
        && parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return Some(format!(
            "{}, {}, {}",
            spell_digits(parts[0]),
            spell_digits(parts[1]),
            spell_digits(parts[2])
        ));
    }
    None
}

fn try_parse_money(s: &str) -> Option<String> {
    let (unit_sing, unit_plur, rest) = if let Some(r) = s.strip_prefix('$') {
        ("dollar", "dollars", r)
    } else if let Some(r) = s.strip_prefix('€') {
        ("euro", "euros", r)
    } else if let Some(r) = s.strip_prefix('£') {
        ("pound", "pounds", r)
    } else {
        return None;
    };
    if rest.is_empty() {
        return None;
    }

    let last = rest.chars().last().unwrap();
    let mag = match last.to_ascii_lowercase() {
        'k' => Some("thousand"),
        'm' => Some("million"),
        'b' => Some("billion"),
        't' => Some("trillion"),
        _ => None,
    };
    if let Some(mag_word) = mag {
        let num_str = &rest[..rest.len() - 1];
        let spoken = try_parse_number(num_str, false)?;
        return Some(format!("{} {} {}", spoken, mag_word, unit_plur));
    }

    let clean = rest.replace(',', "");
    if let Some((d_s, c_s)) = clean.split_once('.') {
        let d: u64 = d_s.parse().ok()?;
        let c_padded = format!("{}00", c_s);
        let c: u64 = c_padded[..2].parse().ok()?;
        let major = format!(
            "{} {}",
            cardinal_to_words(d),
            if d == 1 { unit_sing } else { unit_plur }
        );
        if c > 0 {
            let minor = format!("{} {}", cardinal_to_words(c), if c == 1 { "cent" } else { "cents" });
            return Some(format!("{} and {}", major, minor));
        }
        return Some(major);
    }

    let d: u64 = clean.parse().ok()?;
    Some(format!(
        "{} {}",
        cardinal_to_words(d),
        if d == 1 { unit_sing } else { unit_plur }
    ))
}

fn try_parse_temperature(s: &str) -> Option<String> {
    let (num_part, scale) = if let Some(p) = s.strip_suffix("°C").or_else(|| s.strip_suffix("°c")) {
        (p, "Celsius")
    } else if let Some(p) = s.strip_suffix("°F").or_else(|| s.strip_suffix("°f")) {
        (p, "Fahrenheit")
    } else {
        return None;
    };
    let spoken = try_parse_number(num_part, false)?;
    Some(format!("{} degrees {}", spoken, scale))
}

fn try_parse_version(s: &str) -> Option<String> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() < 3 || parts.len() > 4 {
        return None;
    }
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 4 && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let words: Vec<String> = parts
        .iter()
        .map(|p| cardinal_to_words(p.parse::<u64>().unwrap_or(0)))
        .collect();
    Some(words.join(" point "))
}

fn try_parse_fraction(s: &str) -> Option<String> {
    let (a_s, b_s) = s.split_once('/')?;
    if a_s.len() > 3 || b_s.len() > 3 {
        return None;
    }
    let a: u64 = a_s.parse().ok()?;
    let b: u64 = b_s.parse().ok()?;
    if b == 0 {
        return None;
    }
    let special = match (a, b) {
        (1, 2) => Some("a half"),
        (1, 3) => Some("a third"),
        (2, 3) => Some("two thirds"),
        (1, 4) => Some("a quarter"),
        (3, 4) => Some("three quarters"),
        (1, 8) => Some("an eighth"),
        _ => None,
    };
    if let Some(sp) = special {
        return Some(sp.to_string());
    }
    let denom = ordinal_to_words(b);
    if a == 1 {
        Some(format!("one {}", denom))
    } else {
        Some(format!("{} {}s", cardinal_to_words(a), denom))
    }
}

fn try_parse_number_with_unit(s: &str) -> Option<String> {
    let split = s
        .char_indices()
        .find(|(_, c)| c.is_ascii_alphabetic())
        .map(|(i, _)| i)?;
    if split == 0 {
        return None;
    }
    let num_part = &s[..split];
    let unit_raw = &s[split..];
    let unit_lower = unit_raw.to_ascii_lowercase();

    // Check magnitude suffixes (only uppercase K/M/B/T so "10m" = metres, "17M" = million)
    let mag_word = match unit_raw {
        "K" => Some("thousand"),
        "M" => Some("million"),
        "B" => Some("billion"),
        "T" => Some("trillion"),
        _ => None,
    };
    if let Some(mw) = mag_word {
        let spoken = try_parse_number(num_part, false)?;
        return Some(format!("{} {}", spoken, mw));
    }

    let unit_word = match unit_lower.as_str() {
        "km" => "kilometres",
        "mi" => "miles",
        "cm" => "centimetres",
        "mm" => "millimetres",
        "kg" => "kilograms",
        "lb" | "lbs" => "pounds",
        "oz" => "ounces",
        "ml" => "millilitres",
        "ft" => "feet",
        "hr" | "hrs" => "hours",
        "min" | "mins" => "minutes",
        "sec" | "secs" => "seconds",
        "ms" => "milliseconds",
        "gb" => "gigabytes",
        "mb" => "megabytes",
        "kb" => "kilobytes",
        "tb" => "terabytes",
        "hz" => "hertz",
        "khz" => "kilohertz",
        "mhz" => "megahertz",
        "ghz" => "gigahertz",
        "kw" => "kilowatts",
        "mph" => "miles per hour",
        "kph" => "kilometres per hour",
        _ => return None,
    };

    let spoken = try_parse_number(num_part, false)?;
    let is_one = num_part == "1" || num_part == "1.0";
    let final_unit = if is_one && unit_word.ends_with('s') {
        &unit_word[..unit_word.len() - 1]
    } else {
        unit_word
    };
    Some(format!("{} {}", spoken, final_unit))
}

fn try_parse_ordinal(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let num_part = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = num_part.parse().ok()?;
    Some(ordinal_to_words(n))
}

fn try_parse_range(s: &str) -> Option<String> {
    let (a_s, b_s) = s.split_once('-')?;
    if a_s.is_empty() || b_s.is_empty() {
        return None;
    }
    if !a_s.bytes().all(|b| b.is_ascii_digit()) || !b_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let a: u64 = a_s.parse().ok()?;
    let b: u64 = b_s.parse().ok()?;
    Some(format!("{} to {}", cardinal_to_words(a), cardinal_to_words(b)))
}

fn try_parse_number(s: &str, allow_year: bool) -> Option<String> {
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else {
        (false, s)
    };
    if rest.is_empty() {
        return None;
    }
    if !rest.bytes().all(|b| b.is_ascii_digit() || b == b',' || b == b'.') {
        return None;
    }
    if !rest.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }

    let has_comma = rest.contains(',');
    let clean = rest.replace(',', "");

    if let Some((a_s, b_s)) = clean.split_once('.') {
        if b_s.contains('.') || b_s.is_empty() {
            return None;
        }
        let whole = if a_s.is_empty() {
            0
        } else {
            a_s.parse::<u64>().ok()?
        };
        let frac = spell_digits(b_s);
        let prefix = if neg { "minus " } else { "" };
        return Some(format!("{}{} point {}", prefix, cardinal_to_words(whole), frac));
    }

    let val: u64 = clean.parse().ok()?;
    let prefix = if neg { "minus " } else { "" };
    if allow_year && !neg && !has_comma && clean.len() == 4 && (1100..=2099).contains(&val) {
        return Some(year_to_words(val));
    }
    Some(format!("{}{}", prefix, cardinal_to_words(val)))
}

fn number_to_words_str(s: &str) -> String {
    if let Ok(n) = s.parse::<u64>() {
        cardinal_to_words(n)
    } else {
        spell_digits(s)
    }
}

fn parse_small_roman(s: &str) -> Option<u64> {
    match s {
        "I" => Some(1),
        "II" => Some(2),
        "III" => Some(3),
        "IV" => Some(4),
        "V" => Some(5),
        "VI" => Some(6),
        "VII" => Some(7),
        "VIII" => Some(8),
        "IX" => Some(9),
        "X" => Some(10),
        "XI" => Some(11),
        "XII" => Some(12),
        _ => None,
    }
}

fn spell_digits(s: &str) -> String {
    const D: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    s.bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| D[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn year_to_words(y: u64) -> String {
    if (2000..=2009).contains(&y) {
        return cardinal_to_words(y);
    }
    if (1100..=2099).contains(&y) {
        let hi = y / 100;
        let lo = y % 100;
        if lo == 0 {
            return format!("{} hundred", cardinal_to_words(hi));
        }
        if lo < 10 {
            return format!("{} oh {}", cardinal_to_words(hi), cardinal_to_words(lo));
        }
        return format!("{} {}", cardinal_to_words(hi), cardinal_to_words(lo));
    }
    cardinal_to_words(y)
}

pub fn cardinal_to_words(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    const ONES: [&str; 20] = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    const SCALES: [&str; 5] = ["", "thousand", "million", "billion", "trillion"];

    fn under_1000(n: u64, ones: &[&str; 20], tens: &[&str; 10]) -> String {
        let mut parts = Vec::new();
        let h = n / 100;
        let rem = n % 100;
        if h > 0 {
            parts.push(format!("{} hundred", ones[h as usize]));
        }
        if rem >= 20 {
            let t = tens[(rem / 10) as usize];
            let o = rem % 10;
            if o > 0 {
                parts.push(format!("{}-{}", t, ones[o as usize]));
            } else {
                parts.push(t.to_string());
            }
        } else if rem > 0 {
            parts.push(ones[rem as usize].to_string());
        }
        parts.join(" ")
    }

    let mut groups = Vec::new();
    let mut rem = n;
    let mut scale_idx = 0usize;
    while rem > 0 && scale_idx < SCALES.len() {
        let chunk = rem % 1000;
        if chunk > 0 {
            let w = under_1000(chunk, &ONES, &TENS);
            if scale_idx == 0 {
                groups.push(w);
            } else {
                groups.push(format!("{} {}", w, SCALES[scale_idx]));
            }
        }
        rem /= 1000;
        scale_idx += 1;
    }
    if rem > 0 {
        return spell_digits(&n.to_string());
    }
    groups.reverse();
    groups.join(" ")
}

fn ordinal_to_words(n: u64) -> String {
    let base = cardinal_to_words(n);
    if let Some((prefix, last)) = base.rsplit_once([' ', '-']) {
        let sep = &base[prefix.len()..prefix.len() + 1];
        return format!("{}{}{}", prefix, sep, ordinal_last_word(last));
    }
    ordinal_last_word(&base)
}

fn ordinal_last_word(w: &str) -> String {
    match w {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        _ if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        _ => format!("{}th", w),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizer_handles_common_patterns() {
        assert_eq!(
            normalize_english_text("It cost $5.99 at the store."),
            "It cost five dollars and ninety-nine cents at the store."
        );
        assert_eq!(
            normalize_english_text("The meeting is at 3:45pm on 2026-10-13."),
            "The meeting is at three forty-five PM on October thirteenth, twenty twenty-six."
        );
        assert_eq!(
            normalize_english_text("Dr. Smith lives on St. Paul St."),
            "Doctor Smith lives on Saint Paul Street."
        );
        assert_eq!(
            normalize_english_text("The temperature is -3°C today."),
            "The temperature is minus three degrees Celsius today."
        );
        assert_eq!(
            normalize_english_text("Version 2.0.1 fixes 3/4 of the bugs."),
            "Version two point zero point one fixes three quarters of the bugs."
        );
        assert_eq!(
            normalize_english_text("He ran 5km in 10-15 minutes."),
            "He ran five kilometres in ten to fifteen minutes."
        );
        assert_eq!(
            normalize_english_text("Kitten TTS 17M runs 100% locally."),
            "Kitten TTS seventeen million runs one hundred percent locally."
        );
    }

    #[test]
    fn diacritics_fold_gracefully() {
        assert_eq!(
            normalize_english_text("Xin chào Việt Nam!"),
            "Xin chao Viet Nam!"
        );
    }

    #[test]
    fn lts_fallback_produces_valid_misaki_ipa() {
        let ps = lts_english_to_misaki("kittentts");
        assert!(!ps.is_empty());
        assert!(ps.contains('k'));
        assert!(ps.contains('t'));
    }
}
