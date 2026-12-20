use sd_wyoming::audio::{AudioBackend, AudioError, AudioSink};
use sd_wyoming::kitten::{EmbeddedKittenAssets, KittenBackend, VoicePack, KITTEN_SAMPLE_RATE};
use sd_wyoming::kitten_config::KittenConfig;
use sd_wyoming::kitten_g2p::{EnglishG2p, KittenVocab, END_TOKEN, MAX_PHON};
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::run_protocol_with_backend;
use sd_wyoming::wyoming::AudioFormat;
use std::io::{self, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const TEST_ASSETS: EmbeddedKittenAssets = EmbeddedKittenAssets {
    model_onnx: include_bytes!("../assets/kitten-tts-2-nano/kitten_tts_2_nano_en.onnx"),
    voices_npz: include_bytes!("../assets/kitten-tts-2-nano/voices_en.npz"),
    vocab_json: include_str!("../assets/kitten-tts-2-nano/vocab.json"),
    lexicon_tsv_gz: include_bytes!("../assets/kitten-tts-2-nano/cmu_misaki_us.tsv.gz"),
};

struct CaptureAudioBackend {
    captured: Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>,
    aborted: Arc<AtomicBool>,
    slow_finish: bool,
}

impl CaptureAudioBackend {
    fn new(slow_finish: bool) -> (Self, Arc<Mutex<Vec<(AudioFormat, i32, Vec<u8>)>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let backend = Self {
            captured: Arc::clone(&captured),
            aborted: Arc::new(AtomicBool::new(false)),
            slow_finish,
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
            slow_finish: self.slow_finish,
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
    slow_finish: bool,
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
        if self.slow_finish {
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(3) {
                if is_cancelled() || self.aborted.load(Ordering::SeqCst) {
                    return Err(AudioError::Cancelled);
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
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

fn wait_for_output(buf: &Arc<Mutex<Vec<u8>>>, needle: &str, timeout: Duration) -> String {
    let start = Instant::now();
    while start.elapsed() < timeout {
        let s = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
        if s.contains(needle) {
            return s;
        }
        thread::sleep(Duration::from_millis(15));
    }
    String::from_utf8_lossy(&buf.lock().unwrap()).into_owned()
}

#[test]
fn voice_pack_and_g2p_assets_parse_cleanly() {
    let voices = VoicePack::from_npz_bytes(TEST_ASSETS.voices_npz).expect("parse voices_en.npz");
    assert_eq!(voices.keys().len(), 10);
    for key in [
        "eleanor", "martha", "serena", "iris", "grace", "edith", "otis", "vincent", "max", "danny",
    ] {
        let row = voices
            .style_for_token_len(key, 42)
            .unwrap_or_else(|| panic!("missing voice {}", key));
        assert_eq!(row.len(), 256);
        assert!(row.iter().all(|v| v.is_finite()));
    }

    let vocab = KittenVocab::from_json_str(TEST_ASSETS.vocab_json).expect("parse vocab.json");
    let g2p = EnglishG2p::from_gzip_tsv(TEST_ASSETS.lexicon_tsv_gz, vocab).expect("load lexicon");
    assert!(g2p.lexicon_len() > 120_000);

    let chunks = g2p.phonemize_chunks(
        "Hello from PipeWire! The SpeechDispatcher CPU is at 25% and it is 3:45pm on 2026-10-13.",
    );
    assert!(!chunks.is_empty());
    let joined_ps = chunks.join(" ");
    assert!(joined_ps.contains("həlˈO"));
    assert!(joined_ps.contains("ði") || joined_ps.contains("ðə"));

    let tokens = g2p.vocab().encode(&chunks[0]);
    assert_eq!(tokens.first(), Some(&0));
    assert_eq!(tokens.get(tokens.len() - 2), Some(&END_TOKEN));
    assert_eq!(tokens.last(), Some(&0));

    // Verify long multi-sentence text splits into <= MAX_PHON chunks.
    let long_text = "The quick brown fox jumps over the lazy dog. ".repeat(25);
    let multi = g2p.phonemize_chunks(&long_text);
    assert!(multi.len() >= 2);
    for c in &multi {
        assert!(c.chars().count() <= MAX_PHON);
    }
}

#[test]
fn end_to_end_protocol_synthesizes_real_kitten_audio() {
    let mut cfg = KittenConfig::default();
    cfg.threads = 2;

    let backend = Arc::new(KittenBackend::new(cfg, TEST_ASSETS));
    let (audio_backend, captured) = CaptureAudioBackend::new(false);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::with_name("sd_kitten_test", 1));

    let (tx, rx) = mpsc::channel::<String>();
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let proto_handle = thread::spawn(move || {
        let reader = BufReader::new(ChannelReader::new(rx));
        run_protocol_with_backend(reader, writer, backend, audio, logger);
    });

    tx.send("INIT\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(15));
    assert!(
        out.contains("299-sd_kitten initialized (10 voices from 1/1 servers)"),
        "unexpected INIT output: {}",
        out
    );

    tx.send("LIST VOICES\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(5));
    assert!(out.contains("200-Eleanor\ten\tnone"), "missing Eleanor: {}", out);
    assert!(out.contains("200-Danny\ten\tnone"), "missing Danny: {}", out);
    assert!(out.contains("200-Otis\ten\tnone"), "missing Otis: {}", out);

    tx.send("SET\nvoice_type=MALE1\nrate=10\nvolume=90\n.\n".to_string())
        .unwrap();
    let out = wait_for_output(&out_buf, "203 OK SETTINGS RECEIVED", Duration::from_secs(5));
    assert!(out.contains("203 OK SETTINGS RECEIVED"));

    tx.send("SPEAK\n<speak>Hello! Kitten TTS Nano version 2 works offline.</speak>\n.\n".to_string())
        .unwrap();
    let out = wait_for_output(&out_buf, "702 END", Duration::from_secs(30));
    assert!(out.contains("200 OK SPEAKING"), "missing 200 OK SPEAKING: {}", out);
    assert!(out.contains("701 BEGIN"), "missing 701 BEGIN: {}", out);
    assert!(out.contains("702 END"), "missing 702 END: {}", out);

    {
        let caps = captured.lock().unwrap();
        assert_eq!(caps.len(), 1, "expected 1 captured utterance");
        let (fmt, vol, ref pcm) = caps[0];
        assert_eq!(fmt.rate, KITTEN_SAMPLE_RATE);
        assert_eq!(fmt.width, 2);
        assert_eq!(fmt.channels, 1);
        assert_eq!(vol, 90);
        // Should be at least ~0.5 seconds of 24kHz s16le mono audio (>= 24000 bytes).
        assert!(
            pcm.len() >= 24_000,
            "PCM audio unexpectedly short: {} bytes",
            pcm.len()
        );
        // Check RMS amplitude to verify real audible waveform (not silence or NaN/zero).
        let sample_count = pcm.len() / 2;
        let energy: f64 = pcm
            .chunks_exact(2)
            .map(|c| {
                let s = i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0;
                s * s
            })
            .sum();
        let rms = (energy / sample_count as f64).sqrt();
        assert!(
            rms > 0.01 && rms < 0.9,
            "unexpected audio RMS {:.4} ({} samples)",
            rms,
            sample_count
        );
    }

    tx.send("QUIT\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "210 OK QUIT", Duration::from_secs(5));
    assert!(out.contains("210 OK QUIT"));
    proto_handle.join().unwrap();
}

#[test]
fn stop_cancels_active_kitten_playback() {
    let mut cfg = KittenConfig::default();
    cfg.threads = 2;

    let backend = Arc::new(KittenBackend::new(cfg, TEST_ASSETS));
    let (audio_backend, _captured) = CaptureAudioBackend::new(true);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::with_name("sd_kitten_stop_test", 1));

    let (tx, rx) = mpsc::channel::<String>();
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer = SharedVecWriter {
        buf: Arc::clone(&out_buf),
    };

    let proto_handle = thread::spawn(move || {
        let reader = BufReader::new(ChannelReader::new(rx));
        run_protocol_with_backend(reader, writer, backend, audio, logger);
    });

    tx.send("INIT\n".to_string()).unwrap();
    wait_for_output(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(15));

    tx.send("SPEAK\nHello world, testing immediate stop cancellation.\n.\n".to_string())
        .unwrap();
    wait_for_output(&out_buf, "701 BEGIN", Duration::from_secs(5));
    thread::sleep(Duration::from_millis(200));

    tx.send("STOP\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "703 STOP", Duration::from_secs(10));
    assert!(out.contains("703 STOP"), "expected 703 STOP, got: {}", out);
    assert!(!out.contains("702 END"), "must not emit 702 END after STOP");

    tx.send("QUIT\n".to_string()).unwrap();
    proto_handle.join().unwrap();
}

#[test]
#[ignore]
fn bench_paragraph_ttfb_and_threads() {
    use sd_wyoming::backend::TtsBackend;
    use sd_wyoming::protocol::SpeechSettings;

    struct TtfbAudioBackend {
        start: Mutex<Instant>,
        first_open: Mutex<Option<Duration>>,
        chunks_written: Mutex<usize>,
        total_bytes: Mutex<usize>,
    }

    struct TtfbSink<'a>(&'a TtfbAudioBackend);
    impl AudioSink for TtfbSink<'_> {
        fn write_pcm(&mut self, bytes: &[u8], _is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
            *self.0.chunks_written.lock().unwrap() += 1;
            *self.0.total_bytes.lock().unwrap() += bytes.len();
            Ok(())
        }
        fn finish(self: Box<Self>, _is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
            Ok(())
        }
    }

    // Wrap via Arc so AudioSink can be 'static
    struct ArcTtfbBackend(Arc<TtfbAudioBackend>);
    struct ArcTtfbSink(Arc<TtfbAudioBackend>);
    impl AudioSink for ArcTtfbSink {
        fn write_pcm(&mut self, bytes: &[u8], _is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
            *self.0.chunks_written.lock().unwrap() += 1;
            *self.0.total_bytes.lock().unwrap() += bytes.len();
            Ok(())
        }
        fn finish(self: Box<Self>, _is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
            Ok(())
        }
    }
    impl AudioBackend for ArcTtfbBackend {
        fn open(&self, _format: AudioFormat, _sd_volume: i32) -> Result<Box<dyn AudioSink>, AudioError> {
            let mut first = self.0.first_open.lock().unwrap();
            if first.is_none() {
                *first = Some(self.0.start.lock().unwrap().elapsed());
            }
            Ok(Box::new(ArcTtfbSink(Arc::clone(&self.0))))
        }
        fn abort_active(&self) {}
    }
    let _ = std::mem::size_of::<TtfbSink<'static>>();

    let long_para = "The morning sun rose slowly over the quiet valley, painting the distant ridges in warm shades of amber and gold. Down by the river, a thin mist still clung to the tall reeds as fishermen pushed their wooden boats out from the muddy bank. In the village square, shopkeepers lifted their shutters one by one, greeting neighbors with tired smiles and steaming cups of coffee.";

    let cfg = KittenConfig::default();
    let backend = KittenBackend::new(cfg, TEST_ASSETS);
    let logger = Logger::with_name("bench", 1);
    backend.discover(&logger);
    // Warmup
    let _ = backend.synthesize_samples("Warmup.", Some("eleanor"), 1.0, &logger).unwrap();

    let state = Arc::new(TtfbAudioBackend {
        start: Mutex::new(Instant::now()),
        first_open: Mutex::new(None),
        chunks_written: Mutex::new(0),
        total_bytes: Mutex::new(0),
    });
    let audio = ArcTtfbBackend(Arc::clone(&state));
    let settings = SpeechSettings::default();
    *state.start.lock().unwrap() = Instant::now();
    let outcome = backend.synthesize_and_play(long_para, &settings, &|| false, &audio, &logger);
    let total_dt = state.start.lock().unwrap().elapsed();
    let ttfb = state.first_open.lock().unwrap().unwrap();
    let total_bytes = *state.total_bytes.lock().unwrap();
    let audio_sec = total_bytes as f64 / (KITTEN_SAMPLE_RATE as f64 * 2.0);
    println!(
        "outcome={:?} | TTFB={:.0}ms | total_synth={:.0}ms | audio={:.2}s | writes={}",
        outcome,
        ttfb.as_secs_f64() * 1000.0,
        total_dt.as_secs_f64() * 1000.0,
        audio_sec,
        *state.chunks_written.lock().unwrap(),
    );
}

#[test]
#[ignore]
fn bench_int8_vs_int4() {
    use sd_wyoming::backend::TtsBackend;

    let cases = [
        ("2 words  ", "Hello world."),
        ("5 words  ", "The quick brown fox jumps."),
        ("9 words  ", "The morning sun rose slowly over the quiet valley."),
        ("16 words ", "The morning sun rose slowly over the quiet valley, painting the distant ridges in warm gold."),
    ];

    let mut configs: Vec<(&str, KittenConfig)> = vec![("int8 (17.4MB)", KittenConfig::default())];
    if let Ok(p) = std::env::var("KITTEN_INT4_PATH") {
        let mut c4 = KittenConfig::default();
        c4.model_path = Some(std::path::PathBuf::from(p));
        configs.push(("int4 ( 8.8MB)", c4));
    }

    for (label, cfg) in configs {
        let logger = Logger::with_name("bench_q", 1);
        let backend = KittenBackend::new(cfg, TEST_ASSETS);
        let t_init = Instant::now();
        let summary = backend.discover(&logger);
        let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(summary.reachable_servers, 1, "{} failed to init", label);

        // Warmup run (allocator + threadpool)
        let _ = backend.synthesize_samples("Warmup sentence.", Some("eleanor"), 1.0, &logger).unwrap();

        println!("\n=== {} (init={:.0}ms) ===", label, init_ms);
        for (name, text) in cases {
            // Average 3 runs for stable timing
            let mut times_ms = Vec::new();
            let mut audio_sec = 0.0;
            for _ in 0..3 {
                let t0 = Instant::now();
                let wav = backend.synthesize_samples(text, Some("eleanor"), 1.0, &logger).unwrap();
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                audio_sec = wav.len() as f64 / KITTEN_SAMPLE_RATE as f64;
            }
            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = times_ms[1];
            println!(
                "  {} | median={:5.0}ms (runs: {:.0}/{:.0}/{:.0}ms) | audio={:.2}s | RTF={:.1}x",
                name,
                median,
                times_ms[0],
                times_ms[1],
                times_ms[2],
                audio_sec,
                audio_sec / (median / 1000.0),
            );
        }
    }
}
