use crate::wyoming::AudioFormat;

/// Streaming audio demuxer that handles both raw PCM and RIFF/WAVE streams
/// (including auto-detecting WAV when a server ignores `response_format: "pcm"`),
/// and aligns PCM output to whole audio frames.
pub struct StreamingAudioParser {
    expect_wav: bool,
    fallback_pcm: AudioFormat,
    state: ParserState,
    header_buf: Vec<u8>,
    frame_remainder: Vec<u8>,
    active_format: Option<AudioFormat>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Detecting,
    ParsingWavHeader,
    StreamingPcm,
}

#[derive(Debug)]
pub struct ParsedAudioBatch {
    /// Emitted once when the audio format is resolved (before the first PCM chunk).
    pub started_format: Option<AudioFormat>,
    /// Frame-aligned raw PCM bytes ready for playback.
    pub pcm: Vec<u8>,
}

impl StreamingAudioParser {
    pub fn new(expect_wav: bool, fallback_pcm: AudioFormat) -> Self {
        Self {
            expect_wav,
            fallback_pcm,
            state: ParserState::Detecting,
            header_buf: Vec::new(),
            frame_remainder: Vec::new(),
            active_format: None,
        }
    }

    /// Update fallback PCM format (e.g. from `x-audio-sample-rate` / `x-audio-channels` HTTP headers)
    /// before streaming begins.
    pub fn set_fallback_pcm(&mut self, fmt: AudioFormat) {
        if self.state == ParserState::Detecting {
            self.fallback_pcm = fmt;
        }
    }

    /// Push the next network chunk and receive resolved format (if newly started) + aligned PCM.
    pub fn push(&mut self, bytes: &[u8]) -> Result<ParsedAudioBatch, String> {
        let mut out = ParsedAudioBatch {
            started_format: None,
            pcm: Vec::new(),
        };

        if bytes.is_empty() {
            return Ok(out);
        }

        match self.state {
            ParserState::Detecting => {
                self.header_buf.extend_from_slice(bytes);
                if self.header_buf.len() < 12 {
                    return Ok(out);
                }

                let is_riff_wave =
                    &self.header_buf[0..4] == b"RIFF" && &self.header_buf[8..12] == b"WAVE";
                if is_riff_wave || self.expect_wav {
                    if !is_riff_wave {
                        return Err(format!(
                            "expected RIFF/WAVE audio stream, got header bytes {:02x?}",
                            &self.header_buf[..4]
                        ));
                    }
                    self.state = ParserState::ParsingWavHeader;
                    self.try_parse_wav(&mut out)?;
                } else {
                    let fmt = self.fallback_pcm;
                    self.active_format = Some(fmt);
                    self.state = ParserState::StreamingPcm;
                    out.started_format = Some(fmt);
                    let buffered = std::mem::take(&mut self.header_buf);
                    self.append_aligned(&buffered, &mut out.pcm);
                }
            }
            ParserState::ParsingWavHeader => {
                self.header_buf.extend_from_slice(bytes);
                self.try_parse_wav(&mut out)?;
            }
            ParserState::StreamingPcm => {
                self.append_aligned(bytes, &mut out.pcm);
            }
        }

        Ok(out)
    }

    /// Flush any short stream (< 12 bytes) if EOF arrived during detection.
    pub fn finish(&mut self) -> Result<ParsedAudioBatch, String> {
        let mut out = ParsedAudioBatch {
            started_format: None,
            pcm: Vec::new(),
        };
        if self.state == ParserState::Detecting && !self.header_buf.is_empty() && !self.expect_wav {
            let fmt = self.fallback_pcm;
            self.active_format = Some(fmt);
            self.state = ParserState::StreamingPcm;
            out.started_format = Some(fmt);
            let buffered = std::mem::take(&mut self.header_buf);
            self.append_aligned(&buffered, &mut out.pcm);
        }
        Ok(out)
    }

    fn try_parse_wav(&mut self, out: &mut ParsedAudioBatch) -> Result<(), String> {
        // Walk RIFF chunks starting at byte 12 (after "RIFF" <size> "WAVE").
        let mut offset = 12usize;
        let mut fmt_found: Option<AudioFormat> = None;

        while offset + 8 <= self.header_buf.len() {
            let chunk_id = &self.header_buf[offset..offset + 4];
            let chunk_size = u32::from_le_bytes([
                self.header_buf[offset + 4],
                self.header_buf[offset + 5],
                self.header_buf[offset + 6],
                self.header_buf[offset + 7],
            ]) as usize;
            let data_start = offset + 8;

            if chunk_id == b"data" {
                let fmt = fmt_found.unwrap_or(self.fallback_pcm);
                self.active_format = Some(fmt);
                self.state = ParserState::StreamingPcm;
                out.started_format = Some(fmt);

                let remaining = self.header_buf[data_start..].to_vec();
                self.header_buf.clear();
                self.append_aligned(&remaining, &mut out.pcm);
                return Ok(());
            }

            // Need full chunk payload to advance past non-data chunks.
            let padded_size = chunk_size + (chunk_size % 2);
            if data_start + padded_size > self.header_buf.len() {
                // Guard against malformed non-WAV headers growing unboundedly.
                if self.header_buf.len() > 256 * 1024 {
                    return Err("WAV header exceeded 256 KiB without 'data' chunk".to_string());
                }
                return Ok(());
            }

            if chunk_id == b"fmt " {
                if chunk_size < 16 {
                    return Err(format!("invalid WAV 'fmt ' chunk size: {}", chunk_size));
                }
                let audio_format = u16::from_le_bytes([
                    self.header_buf[data_start],
                    self.header_buf[data_start + 1],
                ]);
                // 1 = PCM, 0xFFFE = WAVE_FORMAT_EXTENSIBLE (PCM subformat)
                if audio_format != 1 && audio_format != 0xFFFE {
                    return Err(format!(
                        "unsupported WAV audio format tag {} (only linear PCM is supported)",
                        audio_format
                    ));
                }
                let channels = u16::from_le_bytes([
                    self.header_buf[data_start + 2],
                    self.header_buf[data_start + 3],
                ]) as u32;
                let sample_rate = u32::from_le_bytes([
                    self.header_buf[data_start + 4],
                    self.header_buf[data_start + 5],
                    self.header_buf[data_start + 6],
                    self.header_buf[data_start + 7],
                ]);
                let bits_per_sample = u16::from_le_bytes([
                    self.header_buf[data_start + 14],
                    self.header_buf[data_start + 15],
                ]) as u32;
                let width = (bits_per_sample / 8).max(1);
                if !matches!(width, 1 | 2 | 4) {
                    return Err(format!(
                        "unsupported WAV sample width: {} bits",
                        bits_per_sample
                    ));
                }
                fmt_found = Some(AudioFormat {
                    rate: if sample_rate > 0 { sample_rate } else { self.fallback_pcm.rate },
                    width,
                    channels: if channels > 0 { channels } else { 1 },
                });
            }

            offset = data_start + padded_size;
        }

        Ok(())
    }

    fn append_aligned(&mut self, incoming: &[u8], out: &mut Vec<u8>) {
        if incoming.is_empty() {
            return;
        }
        let frame_bytes = self
            .active_format
            .map(|f| (f.width.max(1) * f.channels.max(1)) as usize)
            .unwrap_or(2);

        if frame_bytes <= 1 {
            out.extend_from_slice(incoming);
            return;
        }

        if self.frame_remainder.is_empty() {
            let aligned_len = (incoming.len() / frame_bytes) * frame_bytes;
            out.extend_from_slice(&incoming[..aligned_len]);
            if aligned_len < incoming.len() {
                self.frame_remainder
                    .extend_from_slice(&incoming[aligned_len..]);
            }
        } else {
            self.frame_remainder.extend_from_slice(incoming);
            let aligned_len = (self.frame_remainder.len() / frame_bytes) * frame_bytes;
            out.extend_from_slice(&self.frame_remainder[..aligned_len]);
            let tail = self.frame_remainder[aligned_len..].to_vec();
            self.frame_remainder = tail;
        }
    }
}
