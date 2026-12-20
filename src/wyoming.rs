use serde_json::{json, Map, Value};
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Raw PCM audio format parameters reported by Wyoming `audio-start` / `audio-chunk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFormat {
    pub rate: u32,
    pub width: u32,
    pub channels: u32,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            rate: 22050,
            width: 2,
            channels: 1,
        }
    }
}

/// Discovered voice metadata returned by a Wyoming TTS server (`info` event).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteVoice {
    pub name: String,
    pub languages: Vec<String>,
    pub installed: bool,
    pub speakers: Vec<String>,
}

/// A parsed Wyoming protocol event (JSON header + merged `data` + binary `payload`).
#[derive(Clone, Debug)]
pub struct WyomingEvent {
    pub event_type: String,
    pub data: Map<String, Value>,
    pub payload: Vec<u8>,
}

#[derive(Debug)]
pub enum WyomingError {
    Cancelled,
    Timeout,
    Connect(String),
    Io(io::Error),
    Protocol(String),
    ServerError(String),
}

impl fmt::Display for WyomingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "cancelled"),
            Self::Timeout => write!(f, "timed out waiting for Wyoming server"),
            Self::Connect(msg) => write!(f, "connect error: {}", msg),
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Protocol(msg) => write!(f, "protocol error: {}", msg),
            Self::ServerError(msg) => write!(f, "Wyoming server error: {}", msg),
        }
    }
}

impl std::error::Error for WyomingError {}

impl From<io::Error> for WyomingError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Connect to a Wyoming TCP endpoint with a strict per-address timeout.
pub fn connect_tcp(addr: &str, timeout: Duration) -> Result<TcpStream, WyomingError> {
    let addrs: Vec<_> = addr
        .to_socket_addrs()
        .map_err(|e| WyomingError::Connect(format!("DNS/address parse failed for '{}': {}", addr, e)))?
        .collect();

    if addrs.is_empty() {
        return Err(WyomingError::Connect(format!("no socket addresses resolved for '{}'", addr)));
    }

    let mut last_err = None;
    for sock_addr in addrs {
        match TcpStream::connect_timeout(&sock_addr, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(e) => last_err = Some(e),
        }
    }

    Err(WyomingError::Connect(format!(
        "failed to connect to '{}': {}",
        addr,
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown error".to_string())
    )))
}

/// Write a Wyoming event header (JSONL) + optional payload to a stream.
pub fn write_event(
    stream: &mut impl Write,
    event_type: &str,
    data: Option<&Value>,
    payload: Option<&[u8]>,
) -> io::Result<()> {
    let mut header = Map::new();
    header.insert("type".to_string(), Value::String(event_type.to_string()));
    if let Some(d) = data {
        header.insert("data".to_string(), d.clone());
    }
    if let Some(p) = payload {
        if !p.is_empty() {
            header.insert("payload_length".to_string(), json!(p.len()));
        }
    }

    let line = serde_json::to_string(&Value::Object(header))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n")?;
    if let Some(p) = payload {
        if !p.is_empty() {
            stream.write_all(p)?;
        }
    }
    stream.flush()
}

/// Read one Wyoming event, polling `is_cancelled` between short socket timeouts so
/// STOP/PAUSE can interrupt a blocked read promptly without desyncing framing.
pub fn read_event_interruptible<R: BufRead>(
    reader: &mut R,
    max_wait: Duration,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Option<WyomingEvent>, WyomingError> {
    let mut header_line = String::new();
    let mut last_progress = Instant::now();

    loop {
        if is_cancelled() {
            return Err(WyomingError::Cancelled);
        }
        let prev_len = header_line.len();
        match reader.read_line(&mut header_line) {
            Ok(0) => {
                if header_line.trim().is_empty() {
                    return Ok(None);
                }
                break;
            }
            Ok(_) => {
                last_progress = Instant::now();
                if header_line.ends_with('\n') {
                    if header_line.trim().is_empty() {
                        // Skip blank keepalive lines if any.
                        header_line.clear();
                        continue;
                    }
                    break;
                }
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if header_line.len() > prev_len {
                    last_progress = Instant::now();
                }
                if is_cancelled() {
                    return Err(WyomingError::Cancelled);
                }
                if last_progress.elapsed() >= max_wait {
                    return Err(WyomingError::Timeout);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(WyomingError::Io(e)),
        }
    }

    let header: Value = serde_json::from_str(header_line.trim()).map_err(|e| {
        WyomingError::Protocol(format!("invalid Wyoming JSON header '{}': {}", header_line.trim(), e))
    })?;

    let event_type = header["type"]
        .as_str()
        .ok_or_else(|| WyomingError::Protocol("missing 'type' field in Wyoming header".to_string()))?
        .to_string();

    let mut data = header
        .get("data")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let data_len = header
        .get("data_length")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let payload_len = header
        .get("payload_length")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    // Guard against absurdly large malformed frames (64 MiB cap).
    const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
    if data_len > MAX_FRAME_BYTES || payload_len > MAX_FRAME_BYTES {
        return Err(WyomingError::Protocol(format!(
            "frame too large: data_length={}, payload_length={}",
            data_len, payload_len
        )));
    }

    if data_len > 0 {
        let data_bytes = read_exact_interruptible(reader, data_len, max_wait, is_cancelled)?;
        let extra: Value = serde_json::from_slice(&data_bytes).map_err(|e| {
            WyomingError::Protocol(format!("invalid Wyoming data JSON ({} bytes): {}", data_len, e))
        })?;
        if let Some(obj) = extra.as_object() {
            for (k, v) in obj {
                data.insert(k.clone(), v.clone());
            }
        }
    }

    let payload = if payload_len > 0 {
        read_exact_interruptible(reader, payload_len, max_wait, is_cancelled)?
    } else {
        Vec::new()
    };

    Ok(Some(WyomingEvent {
        event_type,
        data,
        payload,
    }))
}

fn read_exact_interruptible<R: Read>(
    reader: &mut R,
    len: usize,
    max_wait: Duration,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Vec<u8>, WyomingError> {
    let mut buf = vec![0u8; len];
    let mut offset = 0;
    let mut last_progress = Instant::now();

    while offset < len {
        if is_cancelled() {
            return Err(WyomingError::Cancelled);
        }
        match reader.read(&mut buf[offset..]) {
            Ok(0) => {
                return Err(WyomingError::Protocol(format!(
                    "unexpected EOF reading {} bytes (got {})",
                    len, offset
                )));
            }
            Ok(n) => {
                offset += n;
                last_progress = Instant::now();
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if is_cancelled() {
                    return Err(WyomingError::Cancelled);
                }
                if last_progress.elapsed() >= max_wait {
                    return Err(WyomingError::Timeout);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(WyomingError::Io(e)),
        }
    }

    Ok(buf)
}

/// Query a Wyoming TTS server (`describe` -> `info`) and return its voices.
pub fn describe_voices(
    addr: &str,
    connect_timeout: Duration,
    describe_timeout: Duration,
) -> Result<Vec<RemoteVoice>, WyomingError> {
    let mut stream = connect_tcp(addr, connect_timeout)?;
    let _ = stream.set_write_timeout(Some(describe_timeout));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));

    write_event(&mut stream, "describe", None, None)?;

    let mut reader = BufReader::new(stream);
    let never_cancel = || false;

    while let Some(ev) = read_event_interruptible(&mut reader, describe_timeout, &never_cancel)? {
        match ev.event_type.as_str() {
            "info" => {
                return Ok(parse_info_voices(&ev.data));
            }
            "error" => {
                let text = ev
                    .data
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error");
                return Err(WyomingError::ServerError(text.to_string()));
            }
            _ => continue,
        }
    }

    Err(WyomingError::Protocol(
        "Wyoming server closed connection before sending 'info'".to_string(),
    ))
}

fn parse_info_voices(data: &Map<String, Value>) -> Vec<RemoteVoice> {
    let mut voices = Vec::new();
    let Some(tts_list) = data.get("tts").and_then(Value::as_array) else {
        return voices;
    };

    for tts in tts_list {
        let program_installed = tts.get("installed").and_then(Value::as_bool).unwrap_or(true);
        let Some(vlist) = tts.get("voices").and_then(Value::as_array) else {
            continue;
        };

        for v in vlist {
            let name = v.get("name").and_then(Value::as_str).unwrap_or("").trim();
            if name.is_empty() {
                continue;
            }
            let installed = v
                .get("installed")
                .and_then(Value::as_bool)
                .unwrap_or(program_installed);

            let languages: Vec<String> = v
                .get("languages")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();

            let speakers: Vec<String> = v
                .get("speakers")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|s| s.get("name").and_then(Value::as_str))
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();

            voices.push(RemoteVoice {
                name: name.to_string(),
                languages,
                installed,
                speakers,
            });
        }
    }

    voices
}

/// Events streamed from `synthesize_stream`.
pub enum SynthesisEvent<'a> {
    AudioStart(AudioFormat),
    AudioChunk(&'a [u8]),
}

/// Request TTS synthesis from a Wyoming server and stream PCM events into `on_event`.
///
/// `SynthesisEvent::AudioStart(format)` is emitted once before the first `AudioChunk`.
pub fn synthesize_stream<F>(
    addr: &str,
    text: &str,
    voice_name: Option<&str>,
    language: Option<&str>,
    speaker: Option<&str>,
    connect_timeout: Duration,
    synthesis_timeout: Duration,
    is_cancelled: &dyn Fn() -> bool,
    mut on_event: F,
) -> Result<(), WyomingError>
where
    F: FnMut(SynthesisEvent<'_>) -> Result<(), WyomingError>,
{
    if is_cancelled() {
        return Err(WyomingError::Cancelled);
    }

    let mut stream = connect_tcp(addr, connect_timeout)?;
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));

    let mut data_map = Map::new();
    data_map.insert("text".to_string(), Value::String(text.to_string()));

    let mut voice_obj = Map::new();
    if let Some(v) = voice_name.filter(|s| !s.is_empty()) {
        voice_obj.insert("name".to_string(), Value::String(v.to_string()));
    }
    if let Some(l) = language.filter(|s| !s.is_empty()) {
        voice_obj.insert("language".to_string(), Value::String(l.to_string()));
    }
    if let Some(sp) = speaker.filter(|s| !s.is_empty()) {
        voice_obj.insert("speaker".to_string(), Value::String(sp.to_string()));
    }
    if !voice_obj.is_empty() {
        data_map.insert("voice".to_string(), Value::Object(voice_obj));
    }

    write_event(&mut stream, "synthesize", Some(&Value::Object(data_map)), None)?;

    let mut reader = BufReader::new(stream);
    let mut started = false;
    let mut current_format = AudioFormat::default();

    while let Some(ev) = read_event_interruptible(&mut reader, synthesis_timeout, is_cancelled)? {
        if is_cancelled() {
            return Err(WyomingError::Cancelled);
        }

        match ev.event_type.as_str() {
            "audio-start" => {
                current_format = extract_audio_format(&ev.data, current_format);
                if !started {
                    on_event(SynthesisEvent::AudioStart(current_format))?;
                    started = true;
                }
            }
            "audio-chunk" => {
                if !started {
                    current_format = extract_audio_format(&ev.data, current_format);
                    on_event(SynthesisEvent::AudioStart(current_format))?;
                    started = true;
                }
                if !ev.payload.is_empty() {
                    on_event(SynthesisEvent::AudioChunk(&ev.payload))?;
                }
            }
            "audio-stop" => {
                break;
            }
            "error" => {
                let text = ev
                    .data
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("synthesis failed");
                return Err(WyomingError::ServerError(text.to_string()));
            }
            _ => continue,
        }
    }

    Ok(())
}

fn extract_audio_format(data: &Map<String, Value>, fallback: AudioFormat) -> AudioFormat {
    let rate = data
        .get("rate")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .filter(|&v| v > 0)
        .unwrap_or(fallback.rate);
    let width = data
        .get("width")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .filter(|&v| matches!(v, 1 | 2 | 4))
        .unwrap_or(fallback.width);
    let channels = data
        .get("channels")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .filter(|&v| v > 0 && v <= 8)
        .unwrap_or(fallback.channels);

    AudioFormat {
        rate,
        width,
        channels,
    }
}
