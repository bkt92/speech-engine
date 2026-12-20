use sd_wyoming::audio::{pcm_bytes_for_ms, AudioBackend, AudioError, AudioSink};
use sd_wyoming::config::{AudioPlayerKind, PrefixMode};
use sd_wyoming::logger::Logger;
use sd_wyoming::openai::{infer_language, sd_rate_to_openai_speed, OpenAiBackend};
use sd_wyoming::openai_config::{OpenAiAudioFormat, OpenAiConfig};
use sd_wyoming::pcm::StreamingSilenceTrimmer;
use sd_wyoming::protocol::run_protocol_with_backend;
use sd_wyoming::wav::StreamingAudioParser;
use sd_wyoming::wyoming::AudioFormat;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct CaptureAudioBackend {
    captured: Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>,
    aborted: Arc<AtomicBool>,
}

impl CaptureAudioBackend {
    fn new() -> (Self, Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let backend = Self {
            captured: Arc::clone(&captured),
            aborted: Arc::new(AtomicBool::new(false)),
        };
        (backend, captured)
    }
}

impl AudioBackend for CaptureAudioBackend {
    fn open(&self, format: AudioFormat, sd_volume: i32) -> Result<Box<dyn AudioSink>, AudioError> {
        self.aborted.store(false, Ordering::SeqCst);
        Ok(Box::new(CaptureAudioSink {
            format,
            sd_volume,
            buf: Vec::new(),
            captured: Arc::clone(&self.captured),
            aborted: Arc::clone(&self.aborted),
        }))
    }

    fn abort_active(&self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

struct CaptureAudioSink {
    format: AudioFormat,
    sd_volume: i32,
    buf: Vec<u8>,
    captured: Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>,
    aborted: Arc<AtomicBool>,
}

impl AudioSink for CaptureAudioSink {
    fn write_pcm(&mut self, bytes: &[u8], is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if is_cancelled() || self.aborted.load(Ordering::SeqCst) {
            return Err(AudioError::Cancelled);
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn finish(self: Box<Self>, is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if is_cancelled() || self.aborted.load(Ordering::SeqCst) {
            return Err(AudioError::Cancelled);
        }
        self.captured
            .lock()
            .unwrap()
            .push((self.format, self.sd_volume, self.buf));
        Ok(())
    }
}

struct SharedVecWriter {
    buf: Arc<Mutex<Vec<u8>>>,
}

impl Write for SharedVecWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct ChannelReader {
    rx: mpsc::Receiver<String>,
    pending: Vec<u8>,
    pos: usize,
}

impl ChannelReader {
    fn new(rx: mpsc::Receiver<String>) -> Self {
        Self {
            rx,
            pending: Vec::new(),
            pos: 0,
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.pending.len() {
            match self.rx.recv() {
                Ok(s) => {
                    self.pending = s.into_bytes();
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = (self.pending.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.pending[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[derive(Clone, Debug)]
struct RecordedHttpReq {
    path: String,
    auth: Option<String>,
    body: Option<Value>,
}

struct MockOpenAiServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedHttpReq>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockOpenAiServer {
    fn spawn(
        voices_response: Value,
        speech_status: u16,
        speech_body: Vec<u8>,
        ttfb_delay: Duration,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}/v1", addr);
        let stop = Arc::new(AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::new()));

        let stop_flag = Arc::clone(&stop);
        let rec_clone = Arc::clone(&recorded);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let voices = voices_response.clone();
                        let body = speech_body.clone();
                        let rec = Arc::clone(&rec_clone);
                        let stop_inner = Arc::clone(&stop_flag);
                        thread::spawn(move || {
                            handle_http_conn(
                                stream,
                                voices,
                                speech_status,
                                body,
                                ttfb_delay,
                                rec,
                                stop_inner,
                            );
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url,
            stop,
            recorded,
            handle: Some(handle),
        }
    }
}

impl Drop for MockOpenAiServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_http_conn(
    mut stream: TcpStream,
    voices_response: Value,
    speech_status: u16,
    speech_body: Vec<u8>,
    ttfb_delay: Duration,
    recorded: Arc<Mutex<Vec<RecordedHttpReq>>>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let path = parts[1].to_string();

    let mut content_length = 0usize;
    let mut auth = None;
    let mut header_line = String::new();
    loop {
        header_line.clear();
        if reader.read_line(&mut header_line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let k_lower = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            if k_lower == "content-length" {
                content_length = v_trim.parse::<usize>().unwrap_or(0);
            } else if k_lower == "authorization" {
                auth = Some(v_trim.to_string());
            }
        }
    }

    let mut req_body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut req_body).is_err() {
        return;
    }
    let body_json = if content_length > 0 {
        serde_json::from_slice::<Value>(&req_body).ok()
    } else {
        None
    };

    recorded.lock().unwrap().push(RecordedHttpReq {
        path: path.clone(),
        auth,
        body: body_json,
    });

    if path.ends_with("/audio/voices") {
        let payload = serde_json::to_vec(&voices_response).unwrap();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.write_all(&payload);
        let _ = stream.flush();
    } else if path.ends_with("/audio/speech") {
        if !ttfb_delay.is_zero() {
            let steps = 50;
            let step = ttfb_delay / steps;
            for _ in 0..steps {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                thread::sleep(step);
            }
        }
        let reason = if speech_status == 200 { "OK" } else { "ERROR" };
        let resp = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            speech_status,
            reason,
            speech_body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.write_all(&speech_body);
        let _ = stream.flush();
    } else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let _ = stream.flush();
    }
}

/// Build a valid RIFF/WAVE file with an extra `LIST` metadata chunk before `data`.
fn build_test_wav(sample_rate: u32, channels: u16, bits_per_sample: u16, pcm: &[u8]) -> Vec<u8> {
    let byte_rate = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
    let block_align = channels * (bits_per_sample / 8);
    let list_payload = b"INFOINAM\x04\x00\x00\x00test"; // 16 bytes

    let riff_size = 4 + (8 + 16) + (8 + list_payload.len()) + (8 + pcm.len());
    let mut wav = Vec::with_capacity(8 + riff_size);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(riff_size as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");

    // fmt chunk
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());

    // extra LIST chunk to verify chunk skipping
    wav.extend_from_slice(b"LIST");
    wav.extend_from_slice(&(list_payload.len() as u32).to_le_bytes());
    wav.extend_from_slice(list_payload);

    // data chunk
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

fn wait_for_output_containing(buf: &Arc<Mutex<Vec<u8>>>, needle: &str, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    loop {
        let s = String::from_utf8_lossy(&buf.lock().unwrap()).to_string();
        if s.contains(needle) {
            return s;
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for '{}' in output:\n{}", needle, s);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn test_openai_config_and_helpers() {
    let raw = r#"
        quick_local = http://127.0.0.1:8880/v1

        [server.home_tts]
        base_url = http://192.168.1.50:8000/v1/
        api_key = sk-test-123
        model = kokoro
        response_format = wav
        pcm_sample_rate = 22050
        voices = vi_VN-banmai-medium, af_heart
        voices_path = none
        default_language = vi
        instructions = Speak clearly

        [options]
        language_filter = vi, en
        prefix_mode = always
        default_voice = vi_VN-banmai-medium
        audio_player = pw-play
        prebuffer_ms = 600
        audio_idle_timeout_ms = 8000
        trim_silence = false
        send_speed = true
        log_level = 3
    "#;

    let cfg = OpenAiConfig::parse(raw);
    assert_eq!(cfg.servers.len(), 2);
    assert_eq!(cfg.servers[0].name, "quick_local");
    assert_eq!(cfg.servers[0].speech_url(), "http://127.0.0.1:8880/v1/audio/speech");
    assert_eq!(cfg.servers[1].name, "home_tts");
    assert_eq!(cfg.servers[1].base_url, "http://192.168.1.50:8000/v1");
    assert_eq!(cfg.servers[1].resolve_api_key().as_deref(), Some("sk-test-123"));
    assert_eq!(cfg.servers[1].model, "kokoro");
    assert_eq!(cfg.servers[1].response_format, OpenAiAudioFormat::Wav);
    assert_eq!(cfg.servers[1].pcm_format.rate, 22050);
    assert_eq!(cfg.servers[1].voices_path, None);
    assert_eq!(cfg.servers[1].static_voices, vec!["vi_VN-banmai-medium", "af_heart"]);
    assert_eq!(cfg.servers[1].instructions.as_deref(), Some("Speak clearly"));
    assert_eq!(cfg.prefix_mode, PrefixMode::Always);
    assert_eq!(cfg.audio_player, AudioPlayerKind::PwPlay);
    assert_eq!(cfg.prebuffer_ms, 600);
    assert_eq!(cfg.audio_idle_timeout_ms, 8000);
    assert!(!cfg.trim_silence);
    assert_eq!(
        pcm_bytes_for_ms(
            AudioFormat {
                rate: 24000,
                width: 2,
                channels: 1
            },
            500
        ),
        24000
    );

    assert_eq!(sd_rate_to_openai_speed(-100), 0.5);
    assert_eq!(sd_rate_to_openai_speed(0), 1.0);
    assert_eq!(sd_rate_to_openai_speed(50), 1.5);
    assert_eq!(sd_rate_to_openai_speed(100), 2.0);

    assert_eq!(infer_language("vi_VN-banmai-medium", None), "vi");
    assert_eq!(infer_language("af_heart", None), "en");
    assert_eq!(infer_language("jf_alpha", None), "ja");
    assert_eq!(infer_language("alloy", Some("vi")), "vi");
}

#[test]
fn test_streaming_wav_and_pcm_alignment() {
    let raw_pcm = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
    let wav = build_test_wav(22050, 1, 16, &raw_pcm);

    // Feed WAV in tiny 5-byte chunks with expect_wav=false to test BOTH auto-detection AND chunk splitting!
    let mut parser = StreamingAudioParser::new(
        false,
        AudioFormat {
            rate: 24000,
            width: 2,
            channels: 1,
        },
    );
    let mut detected_fmt = None;
    let mut out_pcm = Vec::new();

    for chunk in wav.chunks(5) {
        let batch = parser.push(chunk).unwrap();
        if let Some(fmt) = batch.started_format {
            assert!(detected_fmt.is_none());
            detected_fmt = Some(fmt);
        }
        assert_eq!(batch.pcm.len() % 2, 0, "16-bit mono PCM chunks must stay frame-aligned");
        out_pcm.extend_from_slice(&batch.pcm);
    }

    assert_eq!(
        detected_fmt,
        Some(AudioFormat {
            rate: 22050,
            width: 2,
            channels: 1
        })
    );
    assert_eq!(out_pcm, raw_pcm);
}

#[test]
fn test_openai_full_protocol_discovery_wav_and_failover() {
    let expected_pcm = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let wav_bytes = build_test_wav(22050, 1, 16, &expected_pcm);

    // Primary advertises vi_VN-banmai-medium but fails HTTP 500 on /audio/speech
    let primary = MockOpenAiServer::spawn(
        json!({ "voices": ["vi_VN-banmai-medium"] }),
        500,
        b"internal error".to_vec(),
        Duration::ZERO,
    );

    // Backup advertises vi_VN-banmai-medium (object format) + af_heart (string format) and returns WAV
    let backup = MockOpenAiServer::spawn(
        json!({
            "voices": [
                { "id": "vi_VN-banmai-medium", "language": "vi_VN" },
                "af_heart",
                "jf_alpha"
            ]
        }),
        200,
        wav_bytes,
        Duration::ZERO,
    );

    let cfg = OpenAiConfig::parse(&format!(
        r#"
        [server.primary]
        base_url = {}
        model = tts-primary
        response_format = wav

        [server.backup]
        base_url = {}
        api_key = secret-token
        model = tts-backup
        response_format = wav

        [options]
        language_filter = vi, en
        prefix_mode = failover
        "#,
        primary.base_url, backup.base_url
    ));

    let (audio_backend, captured) = CaptureAudioBackend::new();
    let audio = Arc::new(audio_backend);
    let backend = Arc::new(OpenAiBackend::new(cfg));
    let logger = Arc::new(Logger::with_name("sd_openai", 0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol_with_backend(
            BufReader::new(ChannelReader::new(rx)),
            writer,
            backend,
            audio,
            logger,
        );
    });

    tx.send("INIT\n".into()).unwrap();
    let init_out = wait_for_output_containing(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(3));
    assert!(init_out.contains("299-sd_openai initialized"));

    tx.send("LIST VOICES\n".into()).unwrap();
    let list_out = wait_for_output_containing(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(2));
    assert!(list_out.contains("200-vi_VN-banmai-medium\tvi\tnone\n"), "got:\n{}", list_out);
    assert!(list_out.contains("200-af_heart\ten\tnone\n"), "got:\n{}", list_out);
    assert!(!list_out.contains("jf_alpha"), "ja voice should be filtered by language_filter=vi,en");

    tx.send("SET\nsynthesis_voice=vi_VN-banmai-medium\nrate=50\nvolume=90\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "203 OK SETTINGS RECEIVED", Duration::from_secs(2));

    tx.send("SPEAK\n<speak>Xin chào từ OpenAI API &amp; failover</speak>\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "702 END", Duration::from_secs(3));

    {
        let cap = captured.lock().unwrap();
        assert_eq!(cap.len(), 1);
        assert_eq!(
            cap[0].0,
            AudioFormat {
                rate: 22050,
                width: 2,
                channels: 1
            }
        );
        assert_eq!(cap[0].1, 90);
        assert_eq!(cap[0].2, expected_pcm);
    }

    {
        let reqs = backup.recorded.lock().unwrap();
        let speech_req = reqs
            .iter()
            .find(|r| r.path.ends_with("/audio/speech"))
            .expect("backup should have received /audio/speech");
        assert_eq!(speech_req.auth.as_deref(), Some("Bearer secret-token"));
        let body = speech_req.body.as_ref().unwrap();
        assert_eq!(body["model"], "tts-backup");
        assert_eq!(body["voice"], "vi_VN-banmai-medium");
        assert_eq!(body["input"], "Xin chào từ OpenAI API & failover");
        assert_eq!(body["response_format"], "wav");
        assert_eq!(body["speed"], 1.5);
    }

    tx.send("QUIT\n".into()).unwrap();
    proto_thread.join().unwrap();
}

#[test]
fn test_openai_stop_interrupts_slow_ttfb_promptly() {
    // Server stalls 3 seconds before sending any HTTP response bytes
    let slow = MockOpenAiServer::spawn(
        json!({ "voices": ["alloy"] }),
        200,
        vec![0u8; 4096],
        Duration::from_secs(3),
    );

    let cfg = OpenAiConfig::parse(&format!(
        "[server.slow]\nbase_url={}\nresponse_format=pcm\n",
        slow.base_url
    ));

    let (audio_backend, _captured) = CaptureAudioBackend::new();
    let audio = Arc::new(audio_backend);
    let backend = Arc::new(OpenAiBackend::new(cfg));
    let logger = Arc::new(Logger::with_name("sd_openai", 0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol_with_backend(
            BufReader::new(ChannelReader::new(rx)),
            writer,
            backend,
            audio,
            logger,
        );
    });

    tx.send("INIT\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(2));

    tx.send("SPEAK\nTesting immediate STOP during slow TTFB\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "701 BEGIN", Duration::from_secs(2));

    let stop_sent = Instant::now();
    tx.send("STOP\n".into()).unwrap();
    let out = wait_for_output_containing(&out_buf, "703 STOP", Duration::from_secs(1));
    assert!(
        stop_sent.elapsed() < Duration::from_millis(400),
        "STOP during slow TTFB took too long: {:?}",
        stop_sent.elapsed()
    );
    assert!(!out.contains("702 END"), "STOPped speech must NOT emit 702 END");

    tx.send("QUIT\n".into()).unwrap();
    proto_thread.join().unwrap();
}

#[test]
fn test_openai_explicit_server_prefix_and_raw_pcm() {
    let lan_pcm = vec![0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];
    let cloud_pcm = vec![0xAAu8, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];

    let lan = MockOpenAiServer::spawn(
        json!({ "voices": ["vi_VN-banmai-medium"] }),
        200,
        lan_pcm,
        Duration::ZERO,
    );
    let cloud = MockOpenAiServer::spawn(
        json!({ "voices": ["vi_VN-banmai-medium"] }),
        200,
        cloud_pcm.clone(),
        Duration::ZERO,
    );

    let cfg = OpenAiConfig::parse(&format!(
        r#"
        [server.lan_tts]
        base_url = {}
        response_format = pcm
        pcm_sample_rate = 24000

        [server.cloud_tts]
        base_url = {}
        response_format = pcm
        pcm_sample_rate = 24000

        [options]
        prefix_mode = always
        "#,
        lan.base_url, cloud.base_url
    ));

    let (audio_backend, captured) = CaptureAudioBackend::new();
    let audio = Arc::new(audio_backend);
    let backend = Arc::new(OpenAiBackend::new(cfg));
    let logger = Arc::new(Logger::with_name("sd_openai", 0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol_with_backend(
            BufReader::new(ChannelReader::new(rx)),
            writer,
            backend,
            audio,
            logger,
        );
    });

    tx.send("INIT\nLIST VOICES\n".into()).unwrap();
    let list_out = wait_for_output_containing(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(2));
    assert!(list_out.contains("200-lan_tts:vi_VN-banmai-medium\tvi\tnone\n"));
    assert!(list_out.contains("200-cloud_tts:vi_VN-banmai-medium\tvi\tnone\n"));

    tx.send("SET\nsynthesis_voice=cloud_tts:vi_VN-banmai-medium\n.\nSPEAK\nHello cloud\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "702 END", Duration::from_secs(2));

    {
        let cap = captured.lock().unwrap();
        assert_eq!(cap.len(), 1);
        assert_eq!(
            cap[0].0,
            AudioFormat {
                rate: 24000,
                width: 2,
                channels: 1
            }
        );
        assert_eq!(cap[0].2, cloud_pcm);
    }

    {
        let reqs = cloud.recorded.lock().unwrap();
        let speech_req = reqs
            .iter()
            .find(|r| r.path.ends_with("/audio/speech"))
            .unwrap();
        assert_eq!(speech_req.body.as_ref().unwrap()["voice"], "vi_VN-banmai-medium");
    }

    tx.send("QUIT\n".into()).unwrap();
    proto_thread.join().unwrap();
}

#[test]
fn test_streaming_silence_trimmer() {
    let fmt = AudioFormat {
        rate: 24000,
        width: 2,
        channels: 1,
    };
    let mut trimmer = StreamingSilenceTrimmer::new(fmt, true);

    // 200ms leading silence + 100ms speech + 120ms mid pause + 100ms speech + 450ms trailing silence
    let mut input = Vec::new();
    let silence_ms = |ms: usize| vec![0u8; ms * 48];
    let speech_ms = |ms: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(ms * 48);
        for _ in 0..(ms * 24) {
            v.extend_from_slice(&5000i16.to_le_bytes());
        }
        v
    };

    input.extend_from_slice(&silence_ms(200));
    input.extend_from_slice(&speech_ms(100));
    input.extend_from_slice(&silence_ms(120));
    input.extend_from_slice(&speech_ms(100));
    input.extend_from_slice(&silence_ms(450));

    let mut out = Vec::new();
    for chunk in input.chunks(1024) {
        out.extend_from_slice(&trimmer.push(chunk));
    }
    out.extend_from_slice(&trimmer.finish());

    // Expected duration: ~15ms lead + 100ms speech + 120ms mid pause + 100ms speech + ~40ms tail = ~375ms
    // Original was 970ms (trimmed ~595ms of dead leading/trailing silence while keeping 120ms mid pause!)
    let out_ms = out.len() as f64 / 48.0;
    assert!(
        (350.0..=410.0).contains(&out_ms),
        "expected ~375ms after trimming leading+trailing silence while keeping mid-pause, got {:.1}ms",
        out_ms
    );

    // Verify first sample faded in smoothly from 0 and last sample faded out to 0
    let first = i16::from_le_bytes([out[0], out[1]]);
    let last = i16::from_le_bytes([out[out.len() - 2], out[out.len() - 1]]);
    assert_eq!(first, 0);
    assert_eq!(last, 0);
}
