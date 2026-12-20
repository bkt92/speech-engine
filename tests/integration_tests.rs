use sd_wyoming::audio::{sd_volume_to_linear, AudioBackend, AudioError, AudioSink};
use sd_wyoming::config::{AudioPlayerKind, Config, PrefixMode};
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::{read_until_dot, run_protocol};
use sd_wyoming::ssml::{clean_ssml, normalize_char, normalize_key};
use sd_wyoming::wyoming::AudioFormat;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// In-memory audio backend for deterministic integration tests.
struct CaptureAudioBackend {
    captured: Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>,
    aborted: Arc<AtomicBool>,
    chunk_delay: Duration,
}

impl CaptureAudioBackend {
    fn new(chunk_delay: Duration) -> (Self, Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let backend = Self {
            captured: Arc::clone(&captured),
            aborted: Arc::new(AtomicBool::new(false)),
            chunk_delay,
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
            chunk_delay: self.chunk_delay,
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
    chunk_delay: Duration,
}

impl AudioSink for CaptureAudioSink {
    fn write_pcm(&mut self, bytes: &[u8], is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if is_cancelled() || self.aborted.load(Ordering::SeqCst) {
            return Err(AudioError::Cancelled);
        }
        if !self.chunk_delay.is_zero() {
            let steps = 10;
            let step = self.chunk_delay / steps;
            for _ in 0..steps {
                if is_cancelled() || self.aborted.load(Ordering::SeqCst) {
                    return Err(AudioError::Cancelled);
                }
                thread::sleep(step);
            }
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

/// Pipe-backed writer that lets tests inspect stdout lines as they arrive.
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

/// Channel-backed BufRead so tests can send commands dynamically (e.g. STOP mid-SPEAK).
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

/// Spawn a mock Wyoming TTS TCP server on localhost.
struct MockServer {
    addr: String,
    stop: Arc<AtomicBool>,
    seen_requests: Arc<Mutex<Vec<Value>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockServer {
    fn spawn(
        voices_json: Value,
        use_data_length: bool,
        audio_chunks: Vec<Vec<u8>>,
        chunk_pause: Duration,
        fail_synthesize: bool,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let seen_requests = Arc::new(Mutex::new(Vec::new()));

        let stop_flag = Arc::clone(&stop);
        let seen_clone = Arc::clone(&seen_requests);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let voices = voices_json.clone();
                        let chunks = audio_chunks.clone();
                        let seen = Arc::clone(&seen_clone);
                        let stop_inner = Arc::clone(&stop_flag);
                        thread::spawn(move || {
                            handle_mock_client(
                                stream,
                                voices,
                                use_data_length,
                                chunks,
                                chunk_pause,
                                fail_synthesize,
                                seen,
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
            addr,
            stop,
            seen_requests,
            handle: Some(handle),
        }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_mock_client(
    mut stream: TcpStream,
    voices_json: Value,
    use_data_length: bool,
    audio_chunks: Vec<Vec<u8>>,
    chunk_pause: Duration,
    fail_synthesize: bool,
    seen: Arc<Mutex<Vec<Value>>>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();

    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let Ok(ev) = serde_json::from_str::<Value>(line.trim()) else {
        return;
    };
    seen.lock().unwrap().push(ev.clone());

    match ev["type"].as_str().unwrap_or("") {
        "describe" => {
            let info_data = json!({
                "tts": [{
                    "name": "mock-piper",
                    "installed": true,
                    "voices": voices_json
                }]
            });
            if use_data_length {
                let data_bytes = serde_json::to_vec(&info_data).unwrap();
                let header = json!({
                    "type": "info",
                    "data_length": data_bytes.len()
                });
                let _ = writeln!(stream, "{}", header);
                let _ = stream.write_all(&data_bytes);
            } else {
                let header = json!({
                    "type": "info",
                    "data": info_data
                });
                let _ = writeln!(stream, "{}", header);
            }
            let _ = stream.flush();
        }
        "synthesize" => {
            if fail_synthesize {
                let err = json!({
                    "type": "error",
                    "data": { "text": "simulated backend failure" }
                });
                let _ = writeln!(stream, "{}", err);
                let _ = stream.flush();
                return;
            }
            let start = json!({
                "type": "audio-start",
                "data": { "rate": 22050, "width": 2, "channels": 1 }
            });
            let _ = writeln!(stream, "{}", start);
            let _ = stream.flush();

            for chunk in audio_chunks {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                if !chunk_pause.is_zero() {
                    thread::sleep(chunk_pause);
                }
                let header = json!({
                    "type": "audio-chunk",
                    "data": { "rate": 22050, "width": 2, "channels": 1 },
                    "payload_length": chunk.len()
                });
                if writeln!(stream, "{}", header).is_err() {
                    return;
                }
                if stream.write_all(&chunk).is_err() {
                    return;
                }
                let _ = stream.flush();
            }

            let stop_ev = json!({ "type": "audio-stop" });
            let _ = writeln!(stream, "{}", stop_ev);
            let _ = stream.flush();
        }
        _ => {}
    }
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
fn test_config_parsing_simple_and_options() {
    let raw = r#"
        # Servers
        home_lan = 192.168.1.50:10200 # primary LAN server
        local_laptop = 127.0.0.1:10200

        language_filter = vi, en
        only_installed = true
        prefix_mode = duplicate
        connect_timeout_ms = 500
        describe_timeout_ms = 1500
        synthesis_timeout_ms = 12000
        audio_player = pw-play
        default_voice = vi_VN-banmai-medium
        log_level = 4
    "#;

    let cfg = Config::parse(raw);
    assert_eq!(cfg.servers.len(), 2);
    assert_eq!(cfg.servers[0].name, "home_lan");
    assert_eq!(cfg.servers[0].addr, "192.168.1.50:10200");
    assert_eq!(cfg.servers[1].name, "local_laptop");
    assert_eq!(cfg.servers[1].addr, "127.0.0.1:10200");
    assert_eq!(cfg.language_filter, vec!["vi", "en"]);
    assert!(cfg.language_allowed("vi_VN"));
    assert!(cfg.language_allowed("en-US"));
    assert!(!cfg.language_allowed("fr_FR"));
    assert_eq!(cfg.prefix_mode, PrefixMode::Duplicate);
    assert_eq!(cfg.connect_timeout, Duration::from_millis(500));
    assert_eq!(cfg.describe_timeout, Duration::from_millis(1500));
    assert_eq!(cfg.synthesis_timeout, Duration::from_millis(12000));
    assert_eq!(cfg.audio_player, AudioPlayerKind::PwPlay);
    assert_eq!(cfg.default_voice.as_deref(), Some("vi_VN-banmai-medium"));
    assert_eq!(cfg.log_level, 4);
}

#[test]
fn test_ssml_and_dot_unescaping() {
    assert_eq!(
        clean_ssml("<speak>Xin chào &amp; &lt;bạn&gt; &#39;A&#x20;B&#39;!<break time=\"200ms\"/>Tạm biệt</speak>"),
        "Xin chào & <bạn> 'A B'! Tạm biệt"
    );
    assert_eq!(normalize_char("<speak> </speak>"), "space");
    assert_eq!(normalize_key("<speak>shift_alt_a</speak>"), "shift alt a");

    let mut cur = Cursor::new("line1\n..leading dot\n...\n.\nafter\n");
    let lines = read_until_dot(&mut cur);
    assert_eq!(lines, vec!["line1", ".leading dot", ".."]);

    assert!((sd_volume_to_linear(100) - 1.0).abs() < 0.001);
    assert!((sd_volume_to_linear(0) - 0.5).abs() < 0.001);
    assert!((sd_volume_to_linear(-100) - 0.0).abs() < 0.001);
}

#[test]
fn test_full_protocol_multi_server_discovery_and_failover() {
    // Primary server advertises vi_VN-banmai-medium (via data_length framing) and fails synthesis.
    let primary = MockServer::spawn(
        json!([
            { "name": "vi_VN-banmai-medium", "languages": ["vi_VN"], "installed": true },
            { "name": "fr_FR-siwis-medium", "languages": ["fr_FR"], "installed": true },
            { "name": "vi_VN-not-installed", "languages": ["vi_VN"], "installed": false }
        ]),
        true,
        vec![],
        Duration::ZERO,
        true, // Simulate failure on synthesize -> must failover to backup!
    );

    // Backup server advertises vi_VN-banmai-medium + en_US-lessac-medium (inline data framing) and succeeds.
    let expected_pcm = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    let backup = MockServer::spawn(
        json!([
            { "name": "vi_VN-banmai-medium", "languages": ["vi_VN"], "installed": true },
            { "name": "en_US-lessac-medium", "languages": ["en_US"], "installed": true }
        ]),
        false,
        vec![expected_pcm.clone()],
        Duration::ZERO,
        false,
    );

    let cfg = Config::parse(&format!(
        "primary={}\nbackup={}\nlanguage_filter=vi,en\nonly_installed=true\nprefix_mode=failover\n",
        primary.addr, backup.addr
    ));

    let (audio_backend, captured) = CaptureAudioBackend::new(Duration::ZERO);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::new(0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol(BufReader::new(ChannelReader::new(rx)), writer, cfg, audio, logger);
    });

    // Standard Speech Dispatcher 0.12.0 startup handshake
    tx.send("INIT\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(3));

    tx.send("AUDIO\naudio_output_method=pulse\n.\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "203 OK AUDIO INITIALIZED", Duration::from_secs(2));

    tx.send("LOGLEVEL\nlog_level=2\n.\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "203 OK LOGLEVEL SET", Duration::from_secs(2));

    // LIST VOICES filtered to Vietnamese
    tx.send("LIST VOICES vi\n".into()).unwrap();
    let out = wait_for_output_containing(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(2));
    assert!(out.contains("200-vi_VN-banmai-medium\tvi\tnone\n"), "got:\n{}", out);
    assert!(!out.contains("en_US-lessac-medium"), "en voice should be filtered out by LIST VOICES vi");
    assert!(!out.contains("fr_FR-siwis-medium"), "fr voice should be filtered out by language_filter");
    assert!(!out.contains("vi_VN-not-installed"), "uninstalled voice should be filtered out");

    // SET voice + volume, then SPEAK (primary fails -> automatic failover to backup!)
    tx.send("SET\nsynthesis_voice=vi_VN-banmai-medium\nlanguage=vi\nvolume=80\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "203 OK SETTINGS RECEIVED", Duration::from_secs(2));

    tx.send("SPEAK\n<speak>Xin chào &amp; test failover</speak>\n.\n".into())
        .unwrap();
    let out = wait_for_output_containing(&out_buf, "702 END", Duration::from_secs(3));
    assert!(out.contains("202 OK RECEIVING MESSAGE"));
    assert!(out.contains("200 OK SPEAKING"));
    assert!(out.contains("701 BEGIN"));

    // Verify PCM arrived from backup server with exact AudioFormat and volume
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
        assert_eq!(cap[0].1, 80);
        assert_eq!(cap[0].2, expected_pcm);
    }

    // Verify backup received cleaned text (without SSML tags and with `&` decoded)
    {
        let reqs = backup.seen_requests.lock().unwrap();
        let synth = reqs.iter().find(|r| r["type"] == "synthesize").unwrap();
        assert_eq!(synth["data"]["text"], "Xin chào & test failover");
        assert_eq!(synth["data"]["voice"]["name"], "vi_VN-banmai-medium");
    }

    // Idle STOP/PAUSE should NOT emit stray 703/704
    tx.send("STOP\nPAUSE\nQUIT\n".into()).unwrap();
    proto_thread.join().unwrap();

    let final_out = String::from_utf8_lossy(&out_buf.lock().unwrap()).to_string();
    assert!(!final_out.contains("703 STOP"));
    assert!(!final_out.contains("704 PAUSED"));
    assert!(final_out.trim_end().ends_with("210 OK QUIT"));
}

#[test]
fn test_stop_and_pause_interrupt_streaming_promptly() {
    // Slow streaming server: 20 chunks spaced 100ms apart (2 seconds total)
    let slow_server = MockServer::spawn(
        json!([
            { "name": "vi_VN-banmai-medium", "languages": ["vi_VN"], "installed": true }
        ]),
        false,
        vec![vec![42u8; 512]; 20],
        Duration::from_millis(100),
        false,
    );

    let cfg = Config::parse(&format!("local={}\n", slow_server.addr));
    let (audio_backend, _captured) = CaptureAudioBackend::new(Duration::from_millis(20));
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::new(0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol(BufReader::new(ChannelReader::new(rx)), writer, cfg, audio, logger);
    });

    tx.send("INIT\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(2));

    // Test STOP mid-speech
    tx.send("SPEAK\n<speak>Đoạn văn dài để kiểm tra ngắt STOP tức thì</speak>\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "701 BEGIN", Duration::from_secs(2));

    let stop_sent = Instant::now();
    tx.send("STOP\n".into()).unwrap();
    let out = wait_for_output_containing(&out_buf, "703 STOP", Duration::from_secs(1));
    assert!(
        stop_sent.elapsed() < Duration::from_millis(500),
        "STOP took too long: {:?}",
        stop_sent.elapsed()
    );
    assert!(!out.contains("702 END"), "STOPped speech must NOT emit 702 END");

    // Immediately start another SPEAK and test PAUSE mid-speech
    tx.send("SPEAK\n<speak>Kiểm tra PAUSE</speak>\n.\n".into()).unwrap();
    wait_for_output_containing(&out_buf, "200 OK SPEAKING\n701 BEGIN", Duration::from_secs(2));
    // Wait briefly until second 701 BEGIN arrives
    let deadline = Instant::now() + Duration::from_secs(2);
    while String::from_utf8_lossy(&out_buf.lock().unwrap())
        .matches("701 BEGIN")
        .count()
        < 2
    {
        assert!(Instant::now() < deadline, "second 701 BEGIN never arrived");
        thread::sleep(Duration::from_millis(10));
    }

    tx.send("PAUSE\n".into()).unwrap();
    let out = wait_for_output_containing(&out_buf, "704 PAUSED", Duration::from_secs(1));
    assert!(!out.contains("702 END"), "PAUSEd speech must NOT emit 702 END");

    tx.send("QUIT\n".into()).unwrap();
    proto_thread.join().unwrap();
}

#[test]
fn test_explicit_server_prefix_and_prefix_modes() {
    let lan_pcm = vec![0x11u8; 4];
    let local_pcm = vec![0x22u8; 4];

    let home_lan = MockServer::spawn(
        json!([
            { "name": "vi_VN-banmai-medium", "languages": ["vi_VN"], "installed": true }
        ]),
        false,
        vec![lan_pcm.clone()],
        Duration::ZERO,
        false,
    );
    let local_laptop = MockServer::spawn(
        json!([
            { "name": "vi_VN-banmai-medium", "languages": ["vi_VN"], "installed": true }
        ]),
        false,
        vec![local_pcm.clone()],
        Duration::ZERO,
        false,
    );

    let cfg = Config::parse(&format!(
        "home_lan={}\nlocal_laptop={}\nprefix_mode=duplicate\n",
        home_lan.addr, local_laptop.addr
    ));

    let (audio_backend, captured) = CaptureAudioBackend::new(Duration::ZERO);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::new(0));
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let (tx, rx) = mpsc::channel::<String>();
    let proto_thread = thread::spawn(move || {
        run_protocol(BufReader::new(ChannelReader::new(rx)), writer, cfg, audio, logger);
    });

    tx.send("INIT\nLIST VOICES\n".into()).unwrap();
    let out = wait_for_output_containing(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(2));
    assert!(out.contains("200-vi_VN-banmai-medium\tvi\tnone\n"), "got:\n{}", out);
    assert!(out.contains("200-home_lan:vi_VN-banmai-medium\tvi\tnone\n"), "got:\n{}", out);
    assert!(out.contains("200-local_laptop:vi_VN-banmai-medium\tvi\tnone\n"), "got:\n{}", out);

    // Explicitly target local_laptop via server:voice prefix
    tx.send("SET\nsynthesis_voice=local_laptop:vi_VN-banmai-medium\n.\nSPEAK\nTest pinned server\n.\n".into())
        .unwrap();
    wait_for_output_containing(&out_buf, "702 END", Duration::from_secs(2));

    {
        let cap = captured.lock().unwrap();
        assert_eq!(cap.len(), 1);
        assert_eq!(cap[0].2, local_pcm);
    }

    // Verify local_laptop got stripped remote voice name `vi_VN-banmai-medium` (not `local_laptop:...`)
    {
        let reqs = local_laptop.seen_requests.lock().unwrap();
        let synth = reqs.iter().find(|r| r["type"] == "synthesize").unwrap();
        assert_eq!(synth["data"]["voice"]["name"], "vi_VN-banmai-medium");
    }

    tx.send("QUIT\n".into()).unwrap();
    proto_thread.join().unwrap();
}
