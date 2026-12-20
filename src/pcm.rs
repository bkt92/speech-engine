use crate::wyoming::AudioFormat;

/// Streaming PCM silence trimmer for 16-bit signed little-endian audio.
///
/// - Trims excessive leading silence (keeping a tiny lead-in) with a 5 ms fade-in.
/// - Preserves all mid-sentence pauses untouched (only holds silent 10 ms frames until
///   either more speech arrives or EOF).
/// - At EOF (`finish()`), discards dead trailing silence (e.g. ZeroTTS's ~450 ms tail),
///   keeping a natural short tail (`keep_tail_ms`) with a smooth 5 ms fade-out.
pub struct StreamingSilenceTrimmer {
    format: AudioFormat,
    enabled: bool,
    threshold: i16,
    keep_lead_bytes: usize,
    keep_tail_bytes: usize,
    max_hold_bytes: usize,
    window_bytes: usize,

    seen_speech: bool,
    pending_input: Vec<u8>,
    lead_ring: Vec<u8>,
    held_silence: Vec<u8>,
}

impl StreamingSilenceTrimmer {
    pub fn new(format: AudioFormat, enabled: bool) -> Self {
        let enabled = enabled && format.width == 2 && format.rate > 0 && format.channels > 0;
        let frame_bytes = (format.width.max(1) * format.channels.max(1)) as usize;
        let bytes_per_ms = ((format.rate as usize * frame_bytes) / 1000).max(frame_bytes);
        let align = |n: usize| (n / frame_bytes).max(1) * frame_bytes;

        Self {
            format,
            enabled,
            threshold: 180,
            keep_lead_bytes: align(bytes_per_ms * 15),   // 15 ms lead-in before first word
            keep_tail_bytes: align(bytes_per_ms * 40),   // 40 ms natural breath after last word
            max_hold_bytes: align(bytes_per_ms * 1500),  // never buffer >1.5s of mid-sentence silence
            window_bytes: align(bytes_per_ms * 10),      // analyze in 10 ms windows
            seen_speech: false,
            pending_input: Vec::new(),
            lead_ring: Vec::new(),
            held_silence: Vec::new(),
        }
    }

    pub fn push(&mut self, pcm: &[u8]) -> Vec<u8> {
        if !self.enabled || pcm.is_empty() {
            return pcm.to_vec();
        }

        self.pending_input.extend_from_slice(pcm);
        let mut out = Vec::new();

        while self.pending_input.len() >= self.window_bytes {
            let win: Vec<u8> = self.pending_input.drain(..self.window_bytes).collect();
            let active = window_has_speech(&win, self.threshold);

            if !self.seen_speech {
                if active {
                    self.seen_speech = true;
                    let mut start_chunk = std::mem::take(&mut self.lead_ring);
                    start_chunk.extend_from_slice(&win);
                    apply_fade_in_s16(&mut start_chunk, self.format, 5);
                    out.extend_from_slice(&start_chunk);
                } else {
                    self.lead_ring.extend_from_slice(&win);
                    if self.lead_ring.len() > self.keep_lead_bytes {
                        let excess = self.lead_ring.len() - self.keep_lead_bytes;
                        self.lead_ring.drain(..excess);
                    }
                }
            } else if active {
                // Mid-sentence pause ended: flush held silence first so pauses stay natural.
                if !self.held_silence.is_empty() {
                    out.extend_from_slice(&self.held_silence);
                    self.held_silence.clear();
                }
                out.extend_from_slice(&win);
            } else {
                self.held_silence.extend_from_slice(&win);
                if self.held_silence.len() > self.max_hold_bytes {
                    let flush_len = self.held_silence.len() - self.keep_tail_bytes;
                    out.extend(self.held_silence.drain(..flush_len));
                }
            }
        }

        out
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if !self.enabled {
            return Vec::new();
        }

        let mut out = Vec::new();
        let rem = std::mem::take(&mut self.pending_input);

        if !self.seen_speech {
            // Utterance was very quiet or tiny: check remainder before dropping everything.
            if !rem.is_empty() && window_has_speech(&rem, self.threshold) {
                self.seen_speech = true;
                out.extend_from_slice(&self.lead_ring);
                out.extend_from_slice(&rem);
                apply_fade_in_s16(&mut out, self.format, 5);
                apply_fade_out_s16(&mut out, self.format, 5);
            }
            self.lead_ring.clear();
            self.held_silence.clear();
            return out;
        }

        if !rem.is_empty() && window_has_speech(&rem, self.threshold) {
            if !self.held_silence.is_empty() {
                out.extend_from_slice(&self.held_silence);
                self.held_silence.clear();
            }
            out.extend_from_slice(&rem);
            apply_fade_out_s16(&mut out, self.format, 5);
            return out;
        }

        // Discard excess trailing silence, keeping only a short smooth tail.
        let mut tail = std::mem::take(&mut self.held_silence);
        tail.extend_from_slice(&rem);
        if tail.len() > self.keep_tail_bytes {
            tail.truncate(self.keep_tail_bytes);
        }
        if !tail.is_empty() {
            apply_fade_out_s16(&mut tail, self.format, 5);
            out.extend_from_slice(&tail);
        }
        out
    }
}

fn window_has_speech(bytes: &[u8], threshold: i16) -> bool {
    let thresh = threshold as i32;
    for pair in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]) as i32;
        if s.abs() > thresh {
            return true;
        }
    }
    false
}

fn apply_fade_in_s16(bytes: &mut [u8], format: AudioFormat, fade_ms: u32) {
    let channels = format.channels.max(1) as usize;
    let fade_frames = ((format.rate as usize * fade_ms as usize) / 1000).max(1);
    let total_frames = bytes.len() / (2 * channels);
    let n = fade_frames.min(total_frames);
    if n == 0 {
        return;
    }

    for frame in 0..n {
        let gain = frame as f32 / n as f32;
        for ch in 0..channels {
            let idx = (frame * channels + ch) * 2;
            let sample = i16::from_le_bytes([bytes[idx], bytes[idx + 1]]) as f32;
            let scaled = (sample * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            let le = scaled.to_le_bytes();
            bytes[idx] = le[0];
            bytes[idx + 1] = le[1];
        }
    }
}

fn apply_fade_out_s16(bytes: &mut [u8], format: AudioFormat, fade_ms: u32) {
    let channels = format.channels.max(1) as usize;
    let fade_frames = ((format.rate as usize * fade_ms as usize) / 1000).max(1);
    let total_frames = bytes.len() / (2 * channels);
    let n = fade_frames.min(total_frames);
    if n == 0 {
        return;
    }

    let start_frame = total_frames - n;
    for i in 0..n {
        let frame = start_frame + i;
        let gain = (n - 1 - i) as f32 / n as f32;
        for ch in 0..channels {
            let idx = (frame * channels + ch) * 2;
            let sample = i16::from_le_bytes([bytes[idx], bytes[idx + 1]]) as f32;
            let scaled = (sample * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            let le = scaled.to_le_bytes();
            bytes[idx] = le[0];
            bytes[idx + 1] = le[1];
        }
    }
}
