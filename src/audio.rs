use crate::config::AudioPlayerKind;
use crate::pcm::StreamingSilenceTrimmer;
use crate::wyoming::AudioFormat;
use std::env;
use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum AudioError {
    Cancelled,
    NoPlayerFound,
    Io(io::Error),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "audio playback cancelled"),
            Self::NoPlayerFound => write!(
                f,
                "no supported audio player found (tried pw-play, paplay, aplay)"
            ),
            Self::Io(e) => write!(f, "audio player I/O error: {}", e),
        }
    }
}

impl std::error::Error for AudioError {}

/// Abstract streaming PCM sink (implemented by subprocess audio players and test sinks).
pub trait AudioSink: Send {
    fn write_pcm(&mut self, bytes: &[u8], is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError>;
    fn finish(self: Box<Self>, is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError>;
}

/// Factory that creates a fresh `AudioSink` for each utterance's `AudioFormat`.
pub trait AudioBackend: Send + Sync {
    fn open(
        &self,
        format: AudioFormat,
        sd_volume: i32,
    ) -> Result<Box<dyn AudioSink>, AudioError>;
    fn abort_active(&self);
}

#[derive(Clone, Copy, Debug)]
pub struct ProcessAudioOptions {
    pub kind: AudioPlayerKind,
    pub prebuffer_ms: u32,
    /// Keep the audio player process alive between utterances for up to this many ms
    /// (prevents PipeWire node start/stop flicker and Bluetooth pop in ebook readers like Readest).
    /// Set to `0` to close the player immediately after each utterance.
    pub idle_timeout_ms: u32,
    /// Trim excessive leading/trailing silence (with 5 ms micro-fades) for smoother sentence transitions.
    pub trim_silence: bool,
}

impl Default for ProcessAudioOptions {
    fn default() -> Self {
        Self {
            kind: AudioPlayerKind::Auto,
            prebuffer_ms: 0,
            idle_timeout_ms: 5000,
            trim_silence: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedPlayer {
    PwPlay,
    Paplay,
    Aplay,
}

enum FeederCmd {
    WritePcm {
        seq: u64,
        player: ResolvedPlayer,
        format: AudioFormat,
        sd_volume: i32,
        bytes: Vec<u8>,
        ack_tx: mpsc::SyncSender<Result<(), AudioError>>,
    },
    FinishUtterance {
        seq: u64,
        done_tx: mpsc::SyncSender<Result<(), AudioError>>,
    },
    Shutdown,
}

struct FeederState {
    tx: mpsc::Sender<FeederCmd>,
    handle: Option<JoinHandle<()>>,
}

/// Subprocess-based audio backend using `pw-play`, `paplay`, or `aplay`,
/// with optional persistent playback across consecutive utterances.
pub struct ProcessAudioBackend {
    opts: ProcessAudioOptions,
    active_child: Arc<Mutex<Option<Child>>>,
    abort_seq: Arc<AtomicU64>,
    feeder: Mutex<Option<FeederState>>,
}

impl ProcessAudioBackend {
    pub fn new(kind: AudioPlayerKind) -> Self {
        Self::with_options(ProcessAudioOptions {
            kind,
            prebuffer_ms: 0,
            idle_timeout_ms: 5000,
            trim_silence: true,
        })
    }

    pub fn with_prebuffer(kind: AudioPlayerKind, prebuffer_ms: u32) -> Self {
        Self::with_options(ProcessAudioOptions {
            kind,
            prebuffer_ms,
            idle_timeout_ms: 5000,
            trim_silence: true,
        })
    }

    pub fn with_options(opts: ProcessAudioOptions) -> Self {
        Self {
            opts,
            active_child: Arc::new(Mutex::new(None)),
            abort_seq: Arc::new(AtomicU64::new(0)),
            feeder: Mutex::new(None),
        }
    }

    fn resolve_player(&self) -> Result<ResolvedPlayer, AudioError> {
        match self.opts.kind {
            AudioPlayerKind::PwPlay => Ok(ResolvedPlayer::PwPlay),
            AudioPlayerKind::Paplay => Ok(ResolvedPlayer::Paplay),
            AudioPlayerKind::Aplay => Ok(ResolvedPlayer::Aplay),
            AudioPlayerKind::Auto => {
                if command_exists("pw-play") {
                    Ok(ResolvedPlayer::PwPlay)
                } else if command_exists("paplay") {
                    Ok(ResolvedPlayer::Paplay)
                } else if command_exists("aplay") {
                    Ok(ResolvedPlayer::Aplay)
                } else {
                    Err(AudioError::NoPlayerFound)
                }
            }
        }
    }

    fn ensure_feeder(&self) -> mpsc::Sender<FeederCmd> {
        let mut guard = self.feeder.lock().unwrap();
        if let Some(ref state) = *guard {
            return state.tx.clone();
        }

        let (tx, rx) = mpsc::channel::<FeederCmd>();
        let active_child = Arc::clone(&self.active_child);
        let abort_seq = Arc::clone(&self.abort_seq);
        let idle_timeout = Duration::from_millis(self.opts.idle_timeout_ms as u64);

        let handle = thread::spawn(move || {
            run_feeder_loop(rx, active_child, abort_seq, idle_timeout);
        });

        let tx_clone = tx.clone();
        *guard = Some(FeederState {
            tx,
            handle: Some(handle),
        });
        tx_clone
    }
}

impl Drop for ProcessAudioBackend {
    fn drop(&mut self) {
        self.abort_active();
        if let Ok(mut guard) = self.feeder.lock() {
            if let Some(mut state) = guard.take() {
                let _ = state.tx.send(FeederCmd::Shutdown);
                if let Some(h) = state.handle.take() {
                    let _ = h.join();
                }
            }
        }
    }
}

/// Number of PCM bytes corresponding to `duration_ms` for `format`, rounded up to whole frames.
pub fn pcm_bytes_for_ms(format: AudioFormat, duration_ms: u32) -> usize {
    if duration_ms == 0 {
        return 0;
    }
    let frame_bytes = (format.width.max(1) * format.channels.max(1)) as u64;
    let bytes_per_sec = format.rate.max(1) as u64 * frame_bytes;
    let raw = (bytes_per_sec * duration_ms as u64) / 1000;
    let aligned = ((raw + frame_bytes - 1) / frame_bytes) * frame_bytes;
    aligned as usize
}

impl AudioBackend for ProcessAudioBackend {
    fn open(
        &self,
        format: AudioFormat,
        sd_volume: i32,
    ) -> Result<Box<dyn AudioSink>, AudioError> {
        let player = self.resolve_player()?;
        let tx = self.ensure_feeder();
        let seq = self.abort_seq.load(Ordering::SeqCst);
        let prebuffer_bytes = pcm_bytes_for_ms(format, self.opts.prebuffer_ms);

        Ok(Box::new(ProcessAudioSink {
            seq,
            abort_seq: Arc::clone(&self.abort_seq),
            tx,
            player,
            format,
            sd_volume,
            trimmer: StreamingSilenceTrimmer::new(format, self.opts.trim_silence),
            prebuffer_bytes,
            prebuffer: Vec::with_capacity(prebuffer_bytes.min(128 * 1024)),
            started_streaming: false,
        }))
    }

    fn abort_active(&self) {
        self.abort_seq.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.active_child.lock() {
            if let Some(ref mut child) = *guard {
                let _ = child.kill();
            }
        }
    }
}

struct ProcessAudioSink {
    seq: u64,
    abort_seq: Arc<AtomicU64>,
    tx: mpsc::Sender<FeederCmd>,
    player: ResolvedPlayer,
    format: AudioFormat,
    sd_volume: i32,
    trimmer: StreamingSilenceTrimmer,
    prebuffer_bytes: usize,
    prebuffer: Vec<u8>,
    started_streaming: bool,
}

impl ProcessAudioSink {
    fn is_aborted(&self, is_cancelled: &dyn Fn() -> bool) -> bool {
        is_cancelled() || self.abort_seq.load(Ordering::SeqCst) != self.seq
    }

    fn send_pcm_chunk(
        &mut self,
        bytes: Vec<u8>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(), AudioError> {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.is_aborted(is_cancelled) {
            return Err(AudioError::Cancelled);
        }

        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.tx
            .send(FeederCmd::WritePcm {
                seq: self.seq,
                player: self.player,
                format: self.format,
                sd_volume: self.sd_volume,
                bytes,
                ack_tx,
            })
            .map_err(|_| AudioError::Cancelled)?;

        loop {
            if self.is_aborted(is_cancelled) {
                return Err(AudioError::Cancelled);
            }
            match ack_rx.recv_timeout(Duration::from_millis(20)) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(AudioError::Cancelled),
            }
        }
    }
}

impl AudioSink for ProcessAudioSink {
    fn write_pcm(&mut self, bytes: &[u8], is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if self.is_aborted(is_cancelled) {
            return Err(AudioError::Cancelled);
        }
        if bytes.is_empty() {
            return Ok(());
        }

        let trimmed = self.trimmer.push(bytes);
        if trimmed.is_empty() {
            return Ok(());
        }

        if !self.started_streaming {
            self.prebuffer.extend_from_slice(&trimmed);
            if self.prebuffer.len() < self.prebuffer_bytes {
                return Ok(());
            }
            self.started_streaming = true;
            let buffered = std::mem::take(&mut self.prebuffer);
            return self.send_pcm_chunk(buffered, is_cancelled);
        }

        self.send_pcm_chunk(trimmed, is_cancelled)
    }

    fn finish(mut self: Box<Self>, is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if self.is_aborted(is_cancelled) {
            return Err(AudioError::Cancelled);
        }

        let tail = self.trimmer.finish();
        if !self.started_streaming {
            self.prebuffer.extend_from_slice(&tail);
            if !self.prebuffer.is_empty() {
                self.started_streaming = true;
                let buffered = std::mem::take(&mut self.prebuffer);
                self.send_pcm_chunk(buffered, is_cancelled)?;
            }
        } else if !tail.is_empty() {
            self.send_pcm_chunk(tail, is_cancelled)?;
        }

        if !self.started_streaming {
            return Ok(());
        }

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        self.tx
            .send(FeederCmd::FinishUtterance {
                seq: self.seq,
                done_tx,
            })
            .map_err(|_| AudioError::Cancelled)?;

        loop {
            if self.is_aborted(is_cancelled) {
                return Err(AudioError::Cancelled);
            }
            match done_rx.recv_timeout(Duration::from_millis(20)) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(AudioError::Cancelled),
            }
        }
    }
}

struct LivePlayer {
    player: ResolvedPlayer,
    format: AudioFormat,
    sd_volume: i32,
    stdin: ChildStdin,
    /// Estimated wall-clock time when all PCM written so far finishes playing.
    cursor: Instant,
    last_audio_at: Instant,
    bytes_per_sec: f64,
    silence_chunk_20ms: Vec<u8>,
}

impl LivePlayer {
    fn spawn(
        player: ResolvedPlayer,
        format: AudioFormat,
        sd_volume: i32,
        active_child: &Arc<Mutex<Option<Child>>>,
    ) -> Result<Self, AudioError> {
        let mut cmd = build_player_command(player, format, sd_volume);
        // CRITICAL: Never let child inherit stdout (reserved for Speech Dispatcher protocol).
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().map_err(AudioError::Io)?;
        let stdin = child.stdin.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            AudioError::Io(io::Error::new(
                io::ErrorKind::Other,
                "failed to open stdin pipe for audio player",
            ))
        })?;

        {
            let mut guard = active_child.lock().unwrap();
            if let Some(mut prev) = guard.take() {
                let _ = prev.kill();
                let _ = prev.wait();
            }
            *guard = Some(child);
        }

        let frame_bytes = (format.width.max(1) * format.channels.max(1)) as usize;
        let bytes_per_sec = (format.rate.max(1) as f64) * (frame_bytes as f64);
        let silence_len = pcm_bytes_for_ms(format, 20).max(frame_bytes);
        let now = Instant::now();

        Ok(Self {
            player,
            format,
            sd_volume,
            stdin,
            cursor: now,
            last_audio_at: now,
            bytes_per_sec,
            silence_chunk_20ms: vec![0u8; silence_len],
        })
    }

    fn matches(&self, player: ResolvedPlayer, format: AudioFormat, sd_volume: i32) -> bool {
        self.player == player && self.format == format && self.sd_volume == sd_volume
    }

    fn write_bytes(
        &mut self,
        bytes: &[u8],
        expected_seq: u64,
        abort_seq: &AtomicU64,
    ) -> Result<(), AudioError> {
        const CHUNK_SIZE: usize = 4096;
        for slice in bytes.chunks(CHUNK_SIZE) {
            if abort_seq.load(Ordering::SeqCst) != expected_seq {
                return Err(AudioError::Cancelled);
            }
            if let Err(e) = self.stdin.write_all(slice) {
                if abort_seq.load(Ordering::SeqCst) != expected_seq {
                    return Err(AudioError::Cancelled);
                }
                return Err(AudioError::Io(e));
            }
            // Advance playback cursor per slice rather than once at the end:
            // large chunks (>64 KB pipe buffer) block inside `write_all` while earlier slices
            // are already playing, so sampling `Instant::now()` only after the full write would
            // double-count the entire chunk duration and stall `FinishUtterance` in silence.
            let slice_dur = Duration::from_secs_f64(slice.len() as f64 / self.bytes_per_sec);
            let now = Instant::now();
            self.cursor = self.cursor.max(now) + slice_dur;
            self.last_audio_at = now;
        }
        Ok(())
    }

    /// Feed a 20 ms silent frame when our stream cursor is within 30 ms of wall-clock time,
    /// keeping `pw-play` alive without underrunning and without piling up silence lag.
    fn feed_silence_if_needed(&mut self) -> bool {
        let now = Instant::now();
        if self.cursor <= now + Duration::from_millis(30) {
            if self.stdin.write_all(&self.silence_chunk_20ms).is_err() {
                return false;
            }
            let dur = Duration::from_secs_f64(
                self.silence_chunk_20ms.len() as f64 / self.bytes_per_sec,
            );
            self.cursor = self.cursor.max(now) + dur;
        }
        true
    }
}

fn close_live_player(
    live: &mut Option<LivePlayer>,
    active_child: &Arc<Mutex<Option<Child>>>,
    kill_immediately: bool,
) {
    if let Some(mut lp) = live.take() {
        let _ = lp.stdin.flush();
        drop(lp.stdin);
    }
    if let Ok(mut guard) = active_child.lock() {
        if let Some(mut child) = guard.take() {
            if kill_immediately {
                let _ = child.kill();
                let _ = child.wait();
            } else {
                // Allow a short graceful drain before reaping.
                let deadline = Instant::now() + Duration::from_millis(400);
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        Ok(None) if Instant::now() < deadline => {
                            thread::sleep(Duration::from_millis(10));
                        }
                        _ => {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                    }
                }
            }
        }
    }
}

fn child_is_alive(active_child: &Arc<Mutex<Option<Child>>>) -> bool {
    let Ok(mut guard) = active_child.lock() else {
        return false;
    };
    match guard.as_mut() {
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => false,
    }
}

fn run_feeder_loop(
    rx: mpsc::Receiver<FeederCmd>,
    active_child: Arc<Mutex<Option<Child>>>,
    abort_seq: Arc<AtomicU64>,
    idle_timeout: Duration,
) {
    let mut live: Option<LivePlayer> = None;
    let mut last_seen_abort = abort_seq.load(Ordering::SeqCst);

    loop {
        let current_abort = abort_seq.load(Ordering::SeqCst);
        if current_abort != last_seen_abort {
            last_seen_abort = current_abort;
            close_live_player(&mut live, &active_child, true);
        }

        let wait = if live.is_some() {
            Duration::from_millis(15)
        } else {
            Duration::from_millis(100)
        };

        match rx.recv_timeout(wait) {
            Ok(FeederCmd::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                close_live_player(&mut live, &active_child, false);
                return;
            }
            Ok(FeederCmd::WritePcm {
                seq,
                player,
                format,
                sd_volume,
                bytes,
                ack_tx,
            }) => {
                if abort_seq.load(Ordering::SeqCst) != seq {
                    let _ = ack_tx.send(Err(AudioError::Cancelled));
                    continue;
                }

                let need_respawn = match &live {
                    Some(lp) => !lp.matches(player, format, sd_volume) || !child_is_alive(&active_child),
                    None => true,
                };

                if need_respawn {
                    close_live_player(&mut live, &active_child, false);
                    match LivePlayer::spawn(player, format, sd_volume, &active_child) {
                        Ok(lp) => live = Some(lp),
                        Err(e) => {
                            let _ = ack_tx.send(Err(e));
                            continue;
                        }
                    }
                }

                let res = live
                    .as_mut()
                    .unwrap()
                    .write_bytes(&bytes, seq, &abort_seq);
                if res.is_err() {
                    close_live_player(&mut live, &active_child, true);
                }
                let _ = ack_tx.send(res);
            }
            Ok(FeederCmd::FinishUtterance { seq, done_tx }) => {
                if abort_seq.load(Ordering::SeqCst) != seq {
                    close_live_player(&mut live, &active_child, true);
                    let _ = done_tx.send(Err(AudioError::Cancelled));
                    continue;
                }

                if idle_timeout.is_zero() {
                    // Classic mode: close stdin and wait for player process to exit cleanly.
                    if let Some(mut lp) = live.take() {
                        let _ = lp.stdin.flush();
                        drop(lp.stdin);
                    }
                    let res = loop {
                        if abort_seq.load(Ordering::SeqCst) != seq {
                            close_live_player(&mut live, &active_child, true);
                            break Err(AudioError::Cancelled);
                        }
                        let exited = {
                            let mut guard = active_child.lock().unwrap();
                            match guard.as_mut() {
                                Some(child) => match child.try_wait() {
                                    Ok(Some(_)) => {
                                        guard.take();
                                        true
                                    }
                                    Ok(None) => false,
                                    Err(_) => {
                                        if let Some(mut c) = guard.take() {
                                            let _ = c.kill();
                                            let _ = c.wait();
                                        }
                                        true
                                    }
                                },
                                None => true,
                            }
                        };
                        if exited {
                            break Ok(());
                        }
                        thread::sleep(Duration::from_millis(15));
                    };
                    let _ = done_tx.send(res);
                } else if let Some(ref mut lp) = live {
                    // Persistent mode: wait until spoken PCM (plus 90 ms PipeWire ring margin)
                    // has actually played while feeding silent keepalive frames, then keep pw-play open!
                    let end_target = lp.cursor + Duration::from_millis(90);
                    let res = loop {
                        if abort_seq.load(Ordering::SeqCst) != seq {
                            break Err(AudioError::Cancelled);
                        }
                        let now = Instant::now();
                        if now >= end_target {
                            break Ok(());
                        }
                        if !lp.feed_silence_if_needed() {
                            break Ok(());
                        }
                        let sleep_dur = (end_target - now).min(Duration::from_millis(15));
                        thread::sleep(sleep_dur);
                    };

                    if res.is_err() {
                        close_live_player(&mut live, &active_child, true);
                    } else if let Some(ref mut lp_alive) = live {
                        lp_alive.last_audio_at = Instant::now();
                    }
                    let _ = done_tx.send(res);
                } else {
                    let _ = done_tx.send(Ok(()));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(ref mut lp) = live {
                    if !child_is_alive(&active_child) {
                        close_live_player(&mut live, &active_child, true);
                    } else if lp.last_audio_at.elapsed() >= idle_timeout {
                        close_live_player(&mut live, &active_child, false);
                    } else if !lp.feed_silence_if_needed() {
                        close_live_player(&mut live, &active_child, true);
                    }
                }
            }
        }
    }
}

/// Convert Speech Dispatcher volume (-100..=100, where 100 is full volume) to 0.0..=1.0.
pub fn sd_volume_to_linear(sd_volume: i32) -> f32 {
    let clamped = sd_volume.clamp(-100, 100);
    ((clamped + 100) as f32 / 200.0).clamp(0.0, 1.0)
}

fn build_player_command(player: ResolvedPlayer, format: AudioFormat, sd_volume: i32) -> Command {
    let linear_vol = sd_volume_to_linear(sd_volume);

    match player {
        ResolvedPlayer::PwPlay => {
            let fmt = match format.width {
                1 => "u8",
                4 => "s32",
                _ => "s16",
            };
            let mut cmd = Command::new("pw-play");
            cmd.args([
                "--raw",
                "--rate",
                &format.rate.to_string(),
                "--channels",
                &format.channels.to_string(),
                "--format",
                fmt,
                "--volume",
                &format!("{:.3}", linear_vol),
                "--latency",
                "100ms",
                "--quality",
                "10",
                "--media-role",
                "Accessibility",
                "-",
            ]);
            cmd
        }
        ResolvedPlayer::Paplay => {
            let fmt = match format.width {
                1 => "u8",
                4 => "s32le",
                _ => "s16le",
            };
            let pa_vol = (linear_vol * 65536.0).round() as u32;
            let mut cmd = Command::new("paplay");
            cmd.args([
                "--raw",
                &format!("--rate={}", format.rate),
                &format!("--channels={}", format.channels),
                &format!("--format={}", fmt),
                &format!("--volume={}", pa_vol),
                "--latency-msec=100",
                "--property=media.role=accessibility",
            ]);
            cmd
        }
        ResolvedPlayer::Aplay => {
            let fmt = match format.width {
                1 => "U8",
                4 => "S32_LE",
                _ => "S16_LE",
            };
            let mut cmd = Command::new("aplay");
            cmd.args([
                "-q",
                "-t",
                "raw",
                "-r",
                &format.rate.to_string(),
                "-c",
                &format.channels.to_string(),
                "-f",
                fmt,
                "-",
            ]);
            cmd
        }
    }
}

fn command_exists(bin: &str) -> bool {
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return true;
            }
        }
    }
    Path::new("/usr/bin").join(bin).is_file()
}
