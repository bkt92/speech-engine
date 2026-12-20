use crate::audio::AudioBackend;
use crate::backend::{SynthesisOutcome, TtsBackend};
use crate::config::Config;
use crate::logger::Logger;
use crate::ssml::{clean_ssml, normalize_char, normalize_key};
use crate::wyoming_backend::WyomingBackend;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Speech synthesis parameters pushed by Speech Dispatcher via `SET`.
#[derive(Clone, Debug)]
pub struct SpeechSettings {
    pub synthesis_voice: Option<String>,
    pub language: Option<String>,
    pub voice_type: Option<String>,
    pub rate: i32,
    pub pitch: i32,
    pub pitch_range: i32,
    pub volume: i32,
    pub punctuation_mode: String,
    pub spelling_mode: String,
    pub cap_let_recogn: String,
    pub ssml_mode: bool,
}

impl Default for SpeechSettings {
    fn default() -> Self {
        Self {
            synthesis_voice: None,
            language: None,
            voice_type: None,
            rate: 0,
            pitch: 0,
            pitch_range: 0,
            volume: 100, // Speech Dispatcher DefaultVolume = 100
            punctuation_mode: "none".to_string(),
            spelling_mode: "off".to_string(),
            cap_let_recogn: "none".to_string(),
            ssml_mode: true,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CancelKind {
    None = 0,
    Stop = 1,
    Pause = 2,
}

impl CancelKind {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Stop,
            2 => Self::Pause,
            _ => Self::None,
        }
    }
}

struct SpeechControl {
    speaking: AtomicBool,
    cancel: AtomicU8,
    idle_mu: Mutex<bool>,
    idle_cv: Condvar,
}

impl SpeechControl {
    fn new() -> Self {
        Self {
            speaking: AtomicBool::new(false),
            cancel: AtomicU8::new(CancelKind::None as u8),
            idle_mu: Mutex::new(true),
            idle_cv: Condvar::new(),
        }
    }

    fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::SeqCst)
    }

    fn cancel_kind(&self) -> CancelKind {
        CancelKind::from_u8(self.cancel.load(Ordering::SeqCst))
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_kind() != CancelKind::None
    }

    fn begin_job(&self) {
        self.cancel.store(CancelKind::None as u8, Ordering::SeqCst);
        self.speaking.store(true, Ordering::SeqCst);
        if let Ok(mut idle) = self.idle_mu.lock() {
            *idle = false;
        }
    }

    fn finish_job(&self) {
        self.speaking.store(false, Ordering::SeqCst);
        self.cancel.store(CancelKind::None as u8, Ordering::SeqCst);
        if let Ok(mut idle) = self.idle_mu.lock() {
            *idle = true;
            self.idle_cv.notify_all();
        }
    }

    fn request_cancel(&self, kind: CancelKind) -> bool {
        if !self.is_speaking() {
            return false;
        }
        self.cancel.store(kind as u8, Ordering::SeqCst);
        true
    }

    fn wait_until_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut idle) = self.idle_mu.lock() else {
            return !self.is_speaking();
        };
        while !*idle {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, res) = self.idle_cv.wait_timeout(idle, deadline - now).unwrap();
            idle = guard;
            if res.timed_out() && !*idle {
                return false;
            }
        }
        true
    }
}

struct SpeechJob {
    text: String,
    settings: SpeechSettings,
}

struct ProtocolWriter<W: Write> {
    out: Mutex<W>,
}

impl<W: Write> ProtocolWriter<W> {
    fn new(out: W) -> Self {
        Self {
            out: Mutex::new(out),
        }
    }

    fn send(&self, line: &str) {
        if let Ok(mut guard) = self.out.lock() {
            let _ = writeln!(guard, "{}", line);
            let _ = guard.flush();
        }
    }
}

/// Convenience wrapper for `sd_wyoming`.
pub fn run_protocol<R, W>(
    reader: R,
    writer: W,
    config: Config,
    audio: Arc<dyn AudioBackend>,
    logger: Arc<Logger>,
) where
    R: BufRead,
    W: Write + Send + 'static,
{
    let backend = Arc::new(WyomingBackend::new(config));
    run_protocol_with_backend(reader, writer, backend, audio, logger);
}

/// Run the Speech Dispatcher 0.12.x native output module protocol loop with any `TtsBackend`.
pub fn run_protocol_with_backend<R, W>(
    mut reader: R,
    writer: W,
    backend: Arc<dyn TtsBackend>,
    audio: Arc<dyn AudioBackend>,
    logger: Arc<Logger>,
) where
    R: BufRead,
    W: Write + Send + 'static,
{
    let writer = Arc::new(ProtocolWriter::new(writer));
    let control = Arc::new(SpeechControl::new());
    let (tx, rx) = mpsc::channel::<SpeechJob>();

    // Dedicated single-utterance synthesis/playback worker thread.
    let worker_handle = {
        let writer = Arc::clone(&writer);
        let backend = Arc::clone(&backend);
        let control = Arc::clone(&control);
        let audio = Arc::clone(&audio);
        let logger = Arc::clone(&logger);

        thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                process_speech_job(
                    &job,
                    &writer,
                    backend.as_ref(),
                    &control,
                    audio.as_ref(),
                    &logger,
                );
                control.finish_job();
            }
        })
    };

    let mut settings = SpeechSettings::default();
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                logger.info("stdin EOF received, shutting down");
                break;
            }
            Ok(_) => {}
            Err(e) => {
                logger.error(&format!("stdin read error: {}", e));
                break;
            }
        }

        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }
        logger.debug(&format!("<<< {}", cmd));

        if cmd == "INIT" {
            let s = backend.discover(&logger);
            writer.send(&format!(
                "299-{} initialized ({} voices from {}/{} servers)",
                backend.module_name(),
                s.total_voices,
                s.reachable_servers,
                s.total_servers
            ));
            writer.send("299 OK LOADED SUCCESSFULLY");
        } else if cmd == "AUDIO" {
            writer.send("207 OK RECEIVING AUDIO SETTINGS");
            let block = read_until_dot(&mut reader);
            logger.debug(&format!("AUDIO settings: {:?}", block));
            writer.send("203 OK AUDIO INITIALIZED");
        } else if cmd == "LOGLEVEL" {
            writer.send("207 OK RECEIVING LOGLEVEL SETTINGS");
            let block = read_until_dot(&mut reader);
            for kv in block {
                if let Some((k, v)) = kv.split_once('=') {
                    if k.trim() == "log_level" {
                        if let Ok(lvl) = v.trim().parse::<u8>() {
                            logger.set_level(lvl.min(5));
                        }
                    }
                }
            }
            writer.send("203 OK LOGLEVEL SET");
        } else if cmd == "SET" {
            writer.send("203 OK RECEIVING SETTINGS");
            let block = read_until_dot(&mut reader);
            apply_settings(&mut settings, &block);
            logger.debug(&format!("updated settings: {:?}", settings));
            writer.send("203 OK SETTINGS RECEIVED");
        } else if cmd == "LIST VOICES" || cmd.starts_with("LIST VOICES ") {
            backend.ensure_discovered(&logger);

            let args: Vec<&str> = cmd["LIST VOICES".len()..].split_whitespace().collect();
            let lang_arg = args.first().copied();
            let variant_arg = args.get(1).copied();

            for v in backend.list_voices(lang_arg, variant_arg) {
                writer.send(&format!("200-{}\t{}\t{}", v.display_name, v.short_lang, v.variant));
            }
            writer.send("200 OK VOICE LIST SENT");
        } else if matches!(cmd, "SPEAK" | "CHAR" | "KEY") {
            writer.send("202 OK RECEIVING MESSAGE");
            let lines = read_until_dot(&mut reader);
            let raw = lines.join(" ");
            let text = match cmd {
                "CHAR" => normalize_char(&raw),
                "KEY" => normalize_key(&raw),
                _ => {
                    if settings.ssml_mode {
                        clean_ssml(&raw)
                    } else {
                        raw.trim().to_string()
                    }
                }
            };

            if control.is_speaking() && control.is_cancelled() {
                control.wait_until_idle(Duration::from_millis(300));
            }

            if control.is_speaking() {
                writer.send("301 ERROR CANT SPEAK");
                continue;
            }

            control.begin_job();
            writer.send("200 OK SPEAKING");
            let job = SpeechJob {
                text,
                settings: settings.clone(),
            };
            if tx.send(job).is_err() {
                control.finish_job();
                writer.send("701 BEGIN");
                writer.send("702 END");
            }
        } else if cmd == "SOUND_ICON" {
            writer.send("202 OK RECEIVING MESSAGE");
            let _lines = read_until_dot(&mut reader);
            writer.send("301 ERROR CANT SPEAK");
        } else if cmd == "STOP" {
            if control.request_cancel(CancelKind::Stop) {
                audio.abort_active();
            }
        } else if cmd == "PAUSE" {
            if control.request_cancel(CancelKind::Pause) {
                audio.abort_active();
            }
        } else if let Some(rest) = cmd.strip_prefix("DEBUG ") {
            let trimmed = rest.trim();
            if trimmed.eq_ignore_ascii_case("OFF") {
                logger.disable_debug_file();
                writer.send("200 OK DEBUGGING OFF");
            } else if let Some(path) = trimmed.strip_prefix("ON").map(str::trim) {
                if path.is_empty() {
                    logger.set_level(5);
                    writer.send("200 OK DEBUGGING ON");
                } else {
                    match logger.enable_debug_file(path) {
                        Ok(()) => {
                            if logger.level() < 4 {
                                logger.set_level(4);
                            }
                            writer.send("200 OK DEBUGGING ON");
                        }
                        Err(_) => {
                            writer.send("303 CANT OPEN CUSTOM DEBUG FILE");
                        }
                    }
                }
            } else {
                writer.send("300 ERR UNKNOWN COMMAND");
            }
        } else if cmd == "QUIT" {
            control.request_cancel(CancelKind::Stop);
            audio.abort_active();
            drop(tx);
            let _ = worker_handle.join();
            writer.send("210 OK QUIT");
            return;
        } else {
            writer.send("300 ERR UNKNOWN COMMAND");
        }
    }

    // EOF cleanup
    control.request_cancel(CancelKind::Stop);
    audio.abort_active();
    drop(tx);
    let _ = worker_handle.join();
}

fn process_speech_job<W: Write>(
    job: &SpeechJob,
    writer: &ProtocolWriter<W>,
    backend: &dyn TtsBackend,
    control: &SpeechControl,
    audio: &dyn AudioBackend,
    logger: &Logger,
) {
    writer.send("701 BEGIN");

    if control.is_cancelled() {
        emit_cancel_event(writer, control.cancel_kind());
        return;
    }

    if job.text.trim().is_empty() {
        writer.send("702 END");
        return;
    }

    let is_cancelled = || control.is_cancelled();
    match backend.synthesize_and_play(&job.text, &job.settings, &is_cancelled, audio, logger) {
        SynthesisOutcome::Completed => writer.send("702 END"),
        SynthesisOutcome::Cancelled => emit_cancel_event(writer, control.cancel_kind()),
    }
}

fn emit_cancel_event<W: Write>(writer: &ProtocolWriter<W>, kind: CancelKind) {
    match kind {
        CancelKind::Pause => writer.send("704 PAUSED"),
        _ => writer.send("703 STOP"),
    }
}

/// Read lines until a line containing only `.`, unescaping leading `..` -> `.`.
pub fn read_until_dot(reader: &mut impl BufRead) -> Vec<String> {
    let mut lines = Vec::new();
    let mut buf = String::new();
    while reader.read_line(&mut buf).unwrap_or(0) > 0 {
        let trimmed = buf.trim_end_matches(&['\r', '\n'][..]);
        if trimmed == "." {
            break;
        }
        let unescaped = if let Some(rest) = trimmed.strip_prefix("..") {
            format!(".{}", rest)
        } else {
            trimmed.to_string()
        };
        lines.push(unescaped);
        buf.clear();
    }
    lines
}

fn apply_settings(settings: &mut SpeechSettings, block: &[String]) {
    for kv in block {
        let Some((raw_k, raw_v)) = kv.split_once('=') else {
            continue;
        };
        let k = raw_k.trim();
        let v = raw_v.trim();
        let opt_val = if v.is_empty() || v.eq_ignore_ascii_case("NULL") {
            None
        } else {
            Some(v.to_string())
        };

        match k {
            "synthesis_voice" => settings.synthesis_voice = opt_val,
            "language" => settings.language = opt_val,
            "voice" | "voice_type" => settings.voice_type = opt_val,
            "rate" => {
                if let Ok(n) = v.parse::<i32>() {
                    settings.rate = n.clamp(-100, 100);
                }
            }
            "pitch" => {
                if let Ok(n) = v.parse::<i32>() {
                    settings.pitch = n.clamp(-100, 100);
                }
            }
            "pitch_range" => {
                if let Ok(n) = v.parse::<i32>() {
                    settings.pitch_range = n.clamp(-100, 100);
                }
            }
            "volume" => {
                if let Ok(n) = v.parse::<i32>() {
                    settings.volume = n.clamp(-100, 100);
                }
            }
            "punctuation_mode" => settings.punctuation_mode = v.to_string(),
            "spelling_mode" => settings.spelling_mode = v.to_string(),
            "cap_let_recogn" => settings.cap_let_recogn = v.to_string(),
            "ssml_mode" => {
                settings.ssml_mode = !matches!(v.to_ascii_lowercase().as_str(), "off" | "0" | "false");
            }
            _ => {}
        }
    }
}
