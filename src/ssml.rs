/// Strip SSML/XML tags and decode XML entities sent by Speech Dispatcher.
///
/// Speech Dispatcher commonly wraps utterances in `<speak>...</speak>` and XML-escapes
/// special characters (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&#...;`).
pub fn clean_ssml(input: &str) -> String {
    let mut stripped = String::with_capacity(input.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();

    for ch in input.chars() {
        match ch {
            '<' => {
                in_tag = true;
                tag_buf.clear();
            }
            '>' if in_tag => {
                in_tag = false;
                let tag = tag_buf.trim().to_ascii_lowercase();
                // Insert a space for block/break tags so words don't glue together.
                if is_separator_tag(&tag) && !stripped.ends_with(char::is_whitespace) {
                    stripped.push(' ');
                }
            }
            _ if in_tag => {
                tag_buf.push(ch);
            }
            _ => stripped.push(ch),
        }
    }

    let decoded = decode_xml_entities(&stripped);
    collapse_whitespace(&decoded)
}

/// Format a Speech Dispatcher `CHAR` payload into speakable text.
pub fn normalize_char(input: &str) -> String {
    let cleaned = clean_ssml(input);
    if cleaned.is_empty() {
        // Preserve whitespace characters like "space" when explicitly sent as CHAR.
        if input.contains(' ') {
            return "space".to_string();
        }
        if input.contains('\t') {
            return "tab".to_string();
        }
    }
    cleaned
}

/// Format a Speech Dispatcher `KEY` payload (e.g. `shift_a`, `control_alt_delete`)
/// into readable words.
pub fn normalize_key(input: &str) -> String {
    let cleaned = clean_ssml(input);
    cleaned.replace('_', " ")
}

fn is_separator_tag(tag: &str) -> bool {
    let name = tag
        .trim_start_matches('/')
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches('/');
    matches!(name, "break" | "p" | "s" | "br" | "mark")
}

fn decode_xml_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }

        let mut entity = String::new();
        let mut closed = false;
        while let Some(&next) = chars.peek() {
            if next == ';' {
                chars.next();
                closed = true;
                break;
            }
            if next.is_whitespace() || next == '&' || entity.len() >= 12 {
                break;
            }
            entity.push(next);
            chars.next();
        }

        if closed {
            if let Some(decoded) = decode_entity(&entity) {
                out.push(decoded);
                continue;
            }
            out.push('&');
            out.push_str(&entity);
            out.push(';');
        } else {
            out.push('&');
            out.push_str(&entity);
        }
    }

    out
}

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16).ok().and_then(char::from_u32)
        }
        _ if entity.starts_with('#') => entity[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
