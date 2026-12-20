use sd_wyoming::audio::{AudioBackend, AudioError, AudioSink};
use sd_wyoming::logger::Logger;
use sd_wyoming::pocket::{
    EmbeddedPocketAssets, EmbeddedPocketVoice, PocketBackend, POCKET_SAMPLE_RATE,
};
use sd_wyoming::pocket_config::PocketConfig;
use sd_wyoming::protocol::run_protocol_with_backend;
use sd_wyoming::wyoming::AudioFormat;
use std::io::{self, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const TEST_VOICES: &[EmbeddedPocketVoice] = &[
    EmbeddedPocketVoice {
        key: "alba",
        display_name: "Alba",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/alba.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "caro_davy",
        display_name: "Caro_Davy",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/caro_davy.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "anna",
        display_name: "Anna",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/anna.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "vera",
        display_name: "Vera",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/vera.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "fantine",
        display_name: "Fantine",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/fantine.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "eponine",
        display_name: "Eponine",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/eponine.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "azelma",
        display_name: "Azelma",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/azelma.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "mary",
        display_name: "Mary",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/mary.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "jane",
        display_name: "Jane",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/jane.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "eve",
        display_name: "Eve",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/eve.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "marius",
        display_name: "Marius",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/marius.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "javert",
        display_name: "Javert",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/javert.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "bill_boerst",
        display_name: "Bill_Boerst",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/bill_boerst.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "peter_yearsley",
        display_name: "Peter_Yearsley",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/peter_yearsley.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "stuart_bell",
        display_name: "Stuart_Bell",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/stuart_bell.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "charles",
        display_name: "Charles",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/charles.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "paul",
        display_name: "Paul",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/paul.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "george",
        display_name: "George",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/george.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "michael",
        display_name: "Michael",
        safetensors: include_bytes!("../assets/pocket-tts-7m/voices/michael.safetensors"),
    },
];

const TEST_ASSETS: EmbeddedPocketAssets = EmbeddedPocketAssets {
    model_safetensors: include_bytes!("../assets/pocket-tts-7m/model.safetensors"),
    tokenizer_json: include_bytes!("../assets/pocket-tts-7m/tokenizer.json"),
    voices: TEST_VOICES,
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
    fn write_pcm(
        &mut self,
        bytes: &[u8],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(), AudioError> {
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
fn end_to_end_protocol_synthesizes_real_pocket_7m_audio() {
    let mut cfg = PocketConfig::default();
    cfg.quantize = true;
    cfg.threads = 4;

    let backend = Arc::new(PocketBackend::new(cfg, TEST_ASSETS));
    let (audio_backend, captured) = CaptureAudioBackend::new(false);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::with_name("sd_pocket_test", 1));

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
    let out = wait_for_output(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(30));
    assert!(
        out.contains("299-sd_pocket initialized (19 voices from 1/1 servers)"),
        "unexpected INIT output: {}",
        out
    );

    tx.send("LIST VOICES\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "200 OK VOICE LIST SENT", Duration::from_secs(5));
    assert!(out.contains("200-Alba\ten\tnone"), "missing Alba: {}", out);
    assert!(
        out.contains("200-Marius\ten\tnone"),
        "missing Marius: {}",
        out
    );
    assert!(
        out.contains("200-Caro_Davy\ten\tnone"),
        "missing Caro_Davy: {}",
        out
    );
    assert!(
        out.contains("200-Peter_Yearsley\ten\tnone"),
        "missing Peter_Yearsley: {}",
        out
    );
    assert!(
        out.contains("200-Michael\ten\tnone"),
        "missing Michael: {}",
        out
    );

    tx.send("SET\nvoice_type=MALE1\nrate=0\nvolume=90\n.\n".to_string())
        .unwrap();
    let out = wait_for_output(&out_buf, "203 OK SETTINGS RECEIVED", Duration::from_secs(5));
    assert!(out.contains("203 OK SETTINGS RECEIVED"));

    tx.send("SPEAK\n<speak>Hello! Pocket TTS seven million works offline.</speak>\n.\n".to_string())
        .unwrap();
    let out = wait_for_output(&out_buf, "702 END", Duration::from_secs(60));
    assert!(
        out.contains("200 OK SPEAKING"),
        "missing 200 OK SPEAKING: {}",
        out
    );
    assert!(out.contains("701 BEGIN"), "missing 701 BEGIN: {}", out);
    assert!(out.contains("702 END"), "missing 702 END: {}", out);

    {
        let caps = captured.lock().unwrap();
        assert_eq!(caps.len(), 1, "expected 1 captured utterance");
        let (fmt, vol, ref pcm) = caps[0];
        assert_eq!(fmt.rate, POCKET_SAMPLE_RATE);
        assert_eq!(fmt.width, 2);
        assert_eq!(fmt.channels, 1);
        assert_eq!(vol, 90);
        // Should be at least ~0.5 seconds of 24kHz s16le mono audio (>= 24000 bytes).
        assert!(
            pcm.len() >= 24_000,
            "PCM audio unexpectedly short: {} bytes",
            pcm.len()
        );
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
fn stop_cancels_active_pocket_playback() {
    let mut cfg = PocketConfig::default();
    cfg.quantize = true;
    cfg.threads = 4;

    let backend = Arc::new(PocketBackend::new(cfg, TEST_ASSETS));
    let (audio_backend, _captured) = CaptureAudioBackend::new(true);
    let audio = Arc::new(audio_backend);
    let logger = Arc::new(Logger::with_name("sd_pocket_stop_test", 1));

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
    wait_for_output(&out_buf, "299 OK LOADED SUCCESSFULLY", Duration::from_secs(30));

    tx.send("SPEAK\nHello world, testing immediate stop cancellation with Pocket TTS.\n.\n".to_string())
        .unwrap();
    wait_for_output(&out_buf, "701 BEGIN", Duration::from_secs(5));
    thread::sleep(Duration::from_millis(150));

    tx.send("STOP\n".to_string()).unwrap();
    let out = wait_for_output(&out_buf, "703 STOP", Duration::from_secs(15));
    assert!(out.contains("703 STOP"), "expected 703 STOP, got: {}", out);
    assert!(!out.contains("702 END"), "must not emit 702 END after STOP");

    tx.send("QUIT\n".to_string()).unwrap();
    proto_handle.join().unwrap();
}

#[test]
#[ignore]
fn bench_pocket_7m_f32_vs_int8() {
    use sd_wyoming::backend::TtsBackend;
    use sd_wyoming::protocol::SpeechSettings;

    struct TtfbState {
        start: Mutex<Instant>,
        first_open: Mutex<Option<Duration>>,
        chunks: Mutex<usize>,
        total_bytes: Mutex<usize>,
    }
    struct TtfbBackend(Arc<TtfbState>);
    struct TtfbSink(Arc<TtfbState>);
    impl AudioSink for TtfbSink {
        fn write_pcm(
            &mut self,
            bytes: &[u8],
            _is_cancelled: &dyn Fn() -> bool,
        ) -> Result<(), AudioError> {
            *self.0.chunks.lock().unwrap() += 1;
            *self.0.total_bytes.lock().unwrap() += bytes.len();
            Ok(())
        }
        fn finish(self: Box<Self>, _is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
            Ok(())
        }
    }
    impl AudioBackend for TtfbBackend {
        fn open(
            &self,
            _format: AudioFormat,
            _sd_volume: i32,
        ) -> Result<Box<dyn AudioSink>, AudioError> {
            let mut first = self.0.first_open.lock().unwrap();
            if first.is_none() {
                *first = Some(self.0.start.lock().unwrap().elapsed());
            }
            Ok(Box::new(TtfbSink(Arc::clone(&self.0))))
        }
        fn abort_active(&self) {}
    }

    let cases = [
        ("short ", "Hello world."),
        (
            "medium",
            "The morning sun rose slowly over the quiet valley, painting the distant ridges in warm gold.",
        ),
    ];

    for quantize in [false, true] {
        let label = if quantize { "int8 (Q8_0)" } else { "f32" };
        let mut cfg = PocketConfig::default();
        cfg.quantize = quantize;
        cfg.threads = 4;

        let backend = PocketBackend::new(cfg, TEST_ASSETS);
        let logger = Logger::with_name("bench_pocket", 1);
        let t_init = Instant::now();
        let summary = backend.discover(&logger);
        assert_eq!(summary.reachable_servers, 1);
        let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

        // Warmup
        let _ = backend
            .synthesize_samples("Warmup sentence.", Some("alba"), 1.0, &logger)
            .unwrap();

        println!("\n=== Pocket TTS 7M REFL [{}] (init={:.0}ms) ===", label, init_ms);
        for (name, text) in cases {
            let state = Arc::new(TtfbState {
                start: Mutex::new(Instant::now()),
                first_open: Mutex::new(None),
                chunks: Mutex::new(0),
                total_bytes: Mutex::new(0),
            });
            let audio = TtfbBackend(Arc::clone(&state));
            let settings = SpeechSettings::default();
            *state.start.lock().unwrap() = Instant::now();
            let outcome = backend.synthesize_and_play(text, &settings, &|| false, &audio, &logger);
            let total_ms = state.start.lock().unwrap().elapsed().as_secs_f64() * 1000.0;
            let ttfb_ms = state
                .first_open
                .lock()
                .unwrap()
                .map_or(0.0, |d| d.as_secs_f64() * 1000.0);
            let audio_sec =
                *state.total_bytes.lock().unwrap() as f64 / (POCKET_SAMPLE_RATE as f64 * 2.0);
            println!(
                "  {} | {:?} | TTFB={:5.0}ms | total={:5.0}ms | audio={:.2}s | RTF={:.1}x | chunks={}",
                name,
                outcome,
                ttfb_ms,
                total_ms,
                audio_sec,
                audio_sec / (total_ms / 1000.0),
                *state.chunks.lock().unwrap()
            );
        }
    }
}
