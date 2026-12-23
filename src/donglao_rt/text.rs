//! Text in, phonemes out: the same rules as `donglaotts.onnx.frontend` and `donglaotts.text`, with sea-g2p compiled in.
use crate::donglao_rt::{Error, Result};

pub struct Frontend {
    g2p: sea_g2p_rs::g2p::G2PEngine,
    normalizer: sea_g2p_rs::lang::vi::Normalizer,
}

impl Frontend {
    /// `dictionary` is the `sea_g2p.bin` of sea-g2p 0.10.0 (it is inside the Python wheel).
    pub fn open(dictionary: &std::path::Path) -> Result<Frontend> {
        let path = dictionary
            .to_str()
            .ok_or_else(|| Error::new("the path of the dictionary is not UTF-8"))?;
        let g2p = sea_g2p_rs::g2p::G2PEngine::new(path).map_err(|e| Error::new(format!("cannot read {path}: {e}")))?;
        Ok(Frontend {
            g2p,
            normalizer: sea_g2p_rs::lang::vi::Normalizer::new("vi", Some(path)),
        })
    }

    /// The phonemes of one sentence. Text with a Vietnamese letter is normalised (numbers, dates, units) and read as a whole;
    /// other text is English and read word by word.
    pub fn phonemize(&self, text: &str) -> String {
        let mut text = text.trim().to_string();
        if text.chars().next_back().is_some_and(|c| !".!?…\"'".contains(c)) {
            text.push('.');
        }
        let phonemes = if is_vietnamese(&text) {
            self.g2p.phonemize(&self.normalizer.normalize(&text, false))
        } else {
            text.split_whitespace().map(|w| self.g2p.phonemize(w)).collect::<Vec<_>>().join(" ")
        };
        phonemes.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

fn is_vietnamese(text: &str) -> bool {
    const LETTERS: &str = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ";
    text.chars().flat_map(char::to_lowercase).any(|c| LETTERS.contains(c))
}

/// What ended a piece of a long text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Boundary {
    Paragraph,
    Sentence,
    Clause,
    Word,
}

impl Boundary {
    /// Silence to put after the piece: the audio of a piece stops right after its last word.
    pub fn pause_ms(self) -> usize {
        match self {
            Boundary::Paragraph => 700,
            Boundary::Sentence => 400,
            Boundary::Clause => 220,
            Boundary::Word => 80,
        }
    }
}

/// A shorter sentence ("Vâng.") is joined with the next one: an utterance of one word is not stable.
const SHORTEST: usize = 12;

/// Splits a long text into sentences, and sentences longer than `max_chars` at commas, then at spaces.
pub fn split_chunks(text: &str, max_chars: usize) -> Vec<(String, Boundary)> {
    let mut pieces = Vec::new();
    for paragraph in text.lines().map(str::trim).filter(|p| !p.is_empty()) {
        let sentences = split_after(paragraph, ".!?…");
        for (i, sentence) in sentences.iter().enumerate() {
            let end = if i + 1 == sentences.len() {
                Boundary::Paragraph
            } else {
                Boundary::Sentence
            };
            if length(sentence) <= max_chars {
                pieces.push((sentence.to_string(), end));
                continue;
            }
            let clauses = split_after(sentence, ",;:");
            let mut parts = Vec::new();
            for (j, clause) in clauses.iter().enumerate() {
                let kind = if j + 1 == clauses.len() { end } else { Boundary::Clause };
                if length(clause) <= max_chars {
                    parts.push((clause.to_string(), kind));
                } else {
                    let words = clause.split_whitespace().map(|w| (w.to_string(), Boundary::Word));
                    pack(words, max_chars, &mut parts);
                    parts.last_mut().unwrap().1 = kind;
                }
            }
            pack(parts.into_iter(), max_chars, &mut pieces);
        }
    }
    let mut chunks: Vec<(String, Boundary)> = Vec::new();
    let mut carry = String::new();
    for (piece, kind) in pieces {
        let piece = join(&std::mem::take(&mut carry), &piece);
        if length(&piece) < SHORTEST {
            carry = piece;
        } else {
            chunks.push((piece, kind));
        }
    }
    if !carry.is_empty() {
        match chunks.last_mut() {
            Some((last, _)) if length(last) + 1 + length(&carry) <= max_chars => *last = join(last, &carry),
            _ => chunks.push((carry, Boundary::Paragraph)),
        }
    }
    chunks
}

/// Joins neighbours while they fit in `max_chars`; a joined piece keeps the boundary of its last part.
fn pack(parts: impl Iterator<Item = (String, Boundary)>, max_chars: usize, out: &mut Vec<(String, Boundary)>) {
    let mut current: Option<(String, Boundary)> = None;
    for (part, kind) in parts {
        current = Some(match current {
            Some((text, _)) if length(&text) + 1 + length(&part) <= max_chars => (join(&text, &part), kind),
            previous => {
                out.extend(previous);
                (part, kind)
            }
        });
    }
    out.extend(current);
}

/// Cuts at white space that follows one of `marks`.
fn split_after<'a>(text: &'a str, marks: &str) -> Vec<&'a str> {
    let (mut out, mut start, mut after_mark) = (Vec::new(), 0, false);
    for (i, c) in text.char_indices() {
        if c.is_whitespace() && after_mark {
            out.push(text[start..i].trim());
            start = i;
        }
        after_mark = marks.contains(c);
    }
    out.push(text[start..].trim());
    out.retain(|s| !s.is_empty());
    out
}

fn length(s: &str) -> usize {
    s.chars().count()
}

fn join(a: &str, b: &str) -> String {
    format!("{a} {b}").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Boundary::*;

    #[test]
    fn one_chunk_per_sentence() {
        let text = "Xin chào các bạn. Tôi là trợ lý ảo. Hôm nay trời đẹp lắm!\nBuổi chiều chúng ta đi dạo quanh hồ nhé.";
        let want = [
            ("Xin chào các bạn.", Sentence),
            ("Tôi là trợ lý ảo.", Sentence),
            ("Hôm nay trời đẹp lắm!", Paragraph),
            ("Buổi chiều chúng ta đi dạo quanh hồ nhé.", Paragraph),
        ];
        assert_eq!(split_chunks(text, 180), want.map(|(s, b)| (s.to_string(), b)));
        assert!(split_chunks(" \n ", 180).is_empty());
    }

    #[test]
    fn short_sentences_join_a_neighbour() {
        let text = "Vâng. Tôi hiểu rồi, cảm ơn bạn nhiều. Dạ.";
        assert_eq!(split_chunks(text, 180), [(text.to_string(), Sentence)]);
        assert_eq!(split_chunks("Dạ.", 180), [("Dạ.".to_string(), Paragraph)]);
    }

    #[test]
    fn long_sentences_are_cut_at_commas_then_spaces() {
        let clauses: Vec<String> = (0..8).map(|i| format!("mệnh đề số {i} nói về chuyện hàng ngày")).collect();
        let chunks = split_chunks(&(clauses.join(", ") + "."), 100);
        assert!(chunks.len() > 1 && chunks.iter().all(|c| length(&c.0) <= 100));
        assert!(chunks[..chunks.len() - 1].iter().all(|c| c.1 == Clause) && chunks.last().unwrap().1 == Paragraph);
        let chunks = split_chunks(&"từ ".repeat(200), 50);
        assert!(chunks.len() > 1 && chunks.iter().all(|c| length(&c.0) <= 50) && chunks[0].1 == Word);
    }

    #[test]
    fn language() {
        assert!(is_vietnamese("ĐƯỜNG") && is_vietnamese("a ệ") && !is_vietnamese("Hello, café naïve"[..5].as_ref()));
    }
}
