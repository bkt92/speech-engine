//! Phonemes and a voice in, audio out: sampling, the end-of-speech rule, chunked decoding and fades.
//! One [`Engine`] is shared by all threads (`&self`); everything that belongs to an utterance lives in the call.
use crate::donglao_rt::decoder::{Decoder, DecoderState, FRAME};
use crate::donglao_rt::gguf::{Gguf, Value};
use crate::donglao_rt::lm::{Cache, Frame, Lm, Segment, LATENT};
use crate::donglao_rt::pool::Pool;
use crate::donglao_rt::{Error, Result};
use std::path::Path;
use std::sync::{mpsc, Mutex};
use std::time::Instant;

pub const SAMPLE_RATE: usize = 24_000;
const FADE_IN: usize = SAMPLE_RATE * 20 / 1000;
const FADE_OUT: usize = SAMPLE_RATE * 40 / 1000;
const CONTEXT: usize = 1024;

/// A voice prompt: `[frames, 64]` latents. The model uses the first 5 seconds.
#[derive(Clone)]
pub struct Voice(Vec<f32>);

impl Voice {
    pub fn new(latents: Vec<f32>) -> Result<Voice> {
        if latents.len() % LATENT != 0 || latents.iter().any(|v| !v.is_finite()) {
            return Err(Error::new("a voice is a [frames, 64] array of finite numbers"));
        }
        Ok(Voice(latents))
    }

    /// Reads the `voice.npy` written by `DongLaoTTS.save_voice` (little-endian float32, `[frames, 64]`).
    pub fn read_npy(path: &Path) -> Result<Voice> {
        let data = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        Self::from_npy_bytes(&data, &path.display().to_string())
    }

    /// Parses a `.npy` voice prompt buffer (little-endian float32, shape `[frames, 64]`).
    pub fn from_npy_bytes(data: &[u8], label: &str) -> Result<Voice> {
        let context = |m: &str| Error::new(format!("{label}: {m}"));
        let bad = || context("expected a .npy file with little-endian float32 values of shape [frames, 64]");
        if data.len() < 12 || &data[..6] != b"\x93NUMPY" {
            return Err(bad());
        }
        let (start, len) = match data[6] {
            1 => (10, u16::from_le_bytes([data[8], data[9]]) as usize),
            _ => (12, u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize),
        };
        let header = data
            .get(start..start + len)
            .and_then(|h| std::str::from_utf8(h).ok())
            .ok_or_else(bad)?;
        let compact: String = header.split_whitespace().collect();
        let body = &data[start + len..];
        // The array is one block of rows only in C order. A Fortran-order file holds the same numbers transposed.
        let fortran = compact.contains("'fortran_order':True");
        let frames = compact
            .split("'shape':(")
            .nth(1)
            .and_then(|s| s.split(",64)").next()?.parse::<usize>().ok())
            .ok_or_else(bad)?;
        if !compact.contains("'descr':'<f4'") || body.len() != frames * LATENT * 4 {
            return Err(bad());
        }
        let v: Vec<f32> = body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Voice::new(if fortran {
            (0..v.len()).map(|i| v[i % LATENT * frames + i / LATENT]).collect()
        } else {
            v
        })
    }

    pub fn frames(&self) -> usize {
        self.0.len() / LATENT
    }

    pub fn latents(&self) -> &[f32] {
        &self.0
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub temperature: f32,
    pub eos_threshold: f32,
    /// Frames between the end-of-speech signal and the end of the audio (one of them is not emitted).
    pub eos_countdown: usize,
    pub max_seconds: f32,
    pub seed: u64,
    /// Frames per decoder call after the first two (which take 1 and 2 frames, for a fast start).
    pub chunk_frames: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub frames: usize,
    /// False when the length limit ended the utterance.
    pub finished: bool,
    pub first_audio_ms: f64,
    pub total_ms: f64,
}

impl Stats {
    pub fn audio_seconds(&self) -> f64 {
        (self.frames * FRAME) as f64 / SAMPLE_RATE as f64
    }
}

pub struct Request<'a> {
    pub tokens: &'a [u32],
    pub voice: &'a Voice,
    pub params: Params,
}

pub struct Engine {
    lm: Lm,
    decoder: Decoder,
    vocab: Vec<char>,
    defaults: Params,
    max_voice: usize,
    /// `stream` generates on `lm_pool` and decodes on `decoder_pool` at the same time; a batch uses all threads for each in turn.
    lm_pool: Pool,
    decoder_pool: Pool,
    batch_pool: Pool,
    serial: Pool,
}

impl Engine {
    /// `threads` is the total for one [`Engine::stream`] call: half generate, half decode.
    pub fn open(path: &Path, threads: usize) -> Result<Engine> {
        let g = Gguf::open(path)?;
        Self::open_gguf(&g, threads)
    }

    /// Load an embedded GGUF model directly from static `.rodata` memory.
    pub fn open_static(bytes: &'static [u8], label: &str, threads: usize) -> Result<Engine> {
        let g = Gguf::from_static(bytes, label)?;
        Self::open_gguf(&g, threads)
    }

    fn open_gguf(g: &Gguf, threads: usize) -> Result<Engine> {
        let u = |k: &str| g.u32(&format!("donglaotts.{k}"));
        if (u("sample_rate")?, u("frame_size")?) != (SAMPLE_RATE, FRAME) {
            return Err(Error::new("unsupported sample rate or frame size"));
        }
        let Some(Value::Strings(vocab)) = g.meta.get("donglaotts.vocab") else {
            return Err(Error::new("the model has no vocabulary"));
        };
        // Special entries such as "<pad>" are longer than one character and never come from text.
        let vocab = vocab
            .iter()
            .map(|s| s.chars().next().filter(|c| c.len_utf8() == s.len()).unwrap_or('\0'))
            .collect();
        let defaults = Params {
            temperature: g.f32("donglaotts.temp")?,
            eos_threshold: g.f32("donglaotts.eos_threshold")?,
            eos_countdown: u("eos_countdown")?.min(2), // later frames are decoder noise
            max_seconds: g.f32("donglaotts.max_sec")?,
            seed: 0,
            chunk_frames: 4,
        };
        let lm = Lm::load(&g, CONTEXT)?;
        let decoding = (threads / 2).max(1);
        Ok(Engine {
            lm,
            decoder: Decoder::load(&g)?,
            vocab,
            defaults,
            max_voice: u("max_voice_prompt_frames")?,
            lm_pool: Pool::new(threads.saturating_sub(decoding).max(1)),
            decoder_pool: Pool::new(decoding),
            batch_pool: Pool::new(threads),
            serial: Pool::new(1),
        })
    }

    pub fn defaults(&self) -> Params {
        self.defaults.clone()
    }

    /// Phoneme string -> token ids; characters outside the vocabulary are dropped.
    pub fn tokens(&self, phonemes: &str) -> Vec<u32> {
        let id = |c: char| self.vocab.iter().position(|&v| v == c && v != '\0');
        phonemes.chars().filter_map(id).map(|i| i as u32).collect()
    }

    fn start<'a>(&self, r: &Request<'a>, began: Instant) -> Result<Utterance<'a>> {
        let max_frames = (r.params.max_seconds * SAMPLE_RATE as f32 / FRAME as f32) as usize;
        let voice = &r.voice.0[..r.voice.frames().min(self.max_voice) * LATENT];
        let prompt = 1 + voice.len() / LATENT + r.tokens.len() + 1;
        if r.tokens.is_empty() || r.tokens.iter().any(|&t| t as usize >= self.lm.vocab) {
            return Err(Error::new("no phonemes, or an id outside the vocabulary"));
        }
        if prompt + 8 > self.lm.context {
            return Err(Error::new(format!(
                "the text is too long: {} phonemes; split it into sentences",
                r.tokens.len()
            )));
        }
        let max_frames = max_frames.min(self.lm.context - prompt);
        Ok(Utterance {
            tokens: r.tokens,
            voice,
            cache: self.lm.cache(prompt + max_frames),
            rng: Rng::new(r.params.seed),
            std: r.params.temperature.max(0.0).sqrt(),
            params: r.params.clone(),
            max_frames,
            last: None,
            countdown: None,
            done: max_frames == 0,
            ready: Vec::new(),
            chunks: 0,
            stats: Stats::default(),
            began,
        })
    }

    /// Generates the next frame of every utterance in one pass over the weights. New ones run their prompt in the same pass.
    fn advance(&self, live: &mut [&mut Utterance], pool: &Pool) {
        let mut x = Vec::new();
        let mut segments = Vec::with_capacity(live.len());
        for u in live.iter_mut() {
            let at = x.len();
            match &u.last {
                None => x.extend(self.lm.prompt(u.tokens, u.voice, pool)),
                Some(latent) => self.lm.push_latent(latent, &mut x, pool),
            }
            let noise = u.rng.normal(u.std);
            segments.push(Segment {
                rows: (x.len() - at) / self.lm.d,
                cache: &mut u.cache,
                noise,
            });
        }
        let frames = self.lm.forward(&mut x, &mut segments, pool);
        live.iter_mut().zip(frames).for_each(|(u, f)| u.accept(f));
    }

    /// Speaks one utterance; `sink` gets the audio in order while it is generated and returns `false` to stop early.
    pub fn stream(&self, request: &Request, mut sink: impl FnMut(&[f32]) -> bool + Send) -> Result<Stats> {
        let began = Instant::now();
        let mut u = self.start(request, began)?;
        let (send, receive) = mpsc::channel::<Vec<f32>>();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let first = std::thread::scope(|scope| {
            let stop = &stop;
            let decoding = scope.spawn(move || {
                let mut voice = Output::new(self.decoder.state());
                let mut first = None;
                let mut emit = |audio: &[f32]| {
                    if !audio.is_empty() && !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        first.get_or_insert_with(|| began.elapsed());
                        if !sink(audio) {
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                };
                for latents in receive {
                    emit(&voice.push(&self.decoder, &latents, &self.decoder_pool));
                }
                emit(&voice.finish());
                first
            });
            while !u.done && !stop.load(std::sync::atomic::Ordering::Relaxed) {
                // The prompt is the longest step, and the decoder has nothing to do yet: give it every thread.
                let pool = if u.last.is_none() { &self.batch_pool } else { &self.lm_pool };
                self.advance(&mut [&mut u], pool);
                if let Some(latents) = u.take_chunk() {
                    let _ = send.send(latents); // fails only if the decoder thread panicked: `join` reports that
                }
            }
            drop(send);
            decoding.join()
        });
        let first = first.unwrap_or_else(|e| std::panic::resume_unwind(e));
        u.stats.first_audio_ms = first.map_or(0.0, |t| t.as_secs_f64() * 1000.0);
        u.stats.total_ms = began.elapsed().as_secs_f64() * 1000.0;
        Ok(u.stats)
    }

    pub fn synthesize(&self, request: &Request) -> Result<(Vec<f32>, Stats)> {
        let mut audio = Vec::new();
        let stats = self.stream(request, |a| {
            audio.extend_from_slice(a);
            true
        })?;
        Ok((audio, stats))
    }

    /// Speaks many utterances, at most `width` at a time; when one ends the next one takes its place. Faster in total than one after
    /// the other, because the running ones share each pass over the weights. Results are in the order of `requests`.
    pub fn synthesize_batch(&self, requests: &[Request], width: usize) -> Result<Vec<(Vec<f32>, Stats)>> {
        struct Slot<'a> {
            index: usize,
            u: Utterance<'a>,
            output: Output,
            audio: Vec<f32>,
        }
        let mut done: Vec<Option<(Vec<f32>, Stats)>> = requests.iter().map(|_| None).collect();
        let mut waiting = requests.iter().enumerate();
        let mut slots: Vec<Mutex<Slot>> = Vec::new();
        loop {
            while slots.len() < width.max(1) {
                let Some((index, r)) = waiting.next() else { break };
                let u = self.start(r, Instant::now())?;
                slots.push(Mutex::new(Slot {
                    index,
                    u,
                    output: Output::new(self.decoder.state()),
                    audio: Vec::new(),
                }));
            }
            if slots.is_empty() {
                return Ok(done.into_iter().map(Option::unwrap).collect());
            }
            let mut live: Vec<&mut Utterance> = slots.iter_mut().map(|s| &mut s.get_mut().unwrap().u).filter(|u| !u.done).collect();
            if !live.is_empty() {
                self.advance(&mut live, &self.batch_pool);
            }
            // Each utterance is decoded by one thread.
            let ready: Vec<&Mutex<Slot>> = slots
                .iter_mut()
                .filter_map(|s| s.get_mut().unwrap().u.chunk_ready().then_some(&*s))
                .collect();
            self.batch_pool.run(ready.len(), &|i| {
                let s = &mut *ready[i].lock().unwrap();
                let latents = s.u.take_chunk().unwrap_or_default();
                let audio = s.output.push(&self.decoder, &latents, &self.serial);
                if s.audio.is_empty() && !audio.is_empty() {
                    s.u.stats.first_audio_ms = s.u.began.elapsed().as_secs_f64() * 1000.0;
                }
                s.audio.extend(audio);
            });
            let mut i = 0;
            while i < slots.len() {
                if slots[i].get_mut().unwrap().u.done {
                    let mut s = slots.swap_remove(i).into_inner().unwrap();
                    s.audio.extend(s.output.finish());
                    s.u.stats.total_ms = s.u.began.elapsed().as_secs_f64() * 1000.0;
                    done[s.index] = Some((s.audio, s.u.stats));
                } else {
                    i += 1;
                }
            }
        }
    }
}

struct Utterance<'a> {
    tokens: &'a [u32],
    voice: &'a [f32],
    params: Params,
    cache: Cache,
    rng: Rng,
    std: f32,
    max_frames: usize,
    last: Option<[f32; LATENT]>,
    countdown: Option<usize>,
    done: bool,
    /// Latents not yet given to the decoder.
    ready: Vec<f32>,
    chunks: usize,
    stats: Stats,
    began: Instant,
}

impl Utterance<'_> {
    fn accept(&mut self, frame: Frame) {
        if self.countdown.is_none() && frame.eos > self.params.eos_threshold {
            self.countdown = Some(self.params.eos_countdown.max(1));
            self.stats.finished = true;
        }
        if let Some(n) = &mut self.countdown {
            *n -= 1;
            if *n == 0 {
                self.done = true; // the frame on which the countdown ends is not emitted
                return;
            }
        }
        self.ready.extend_from_slice(&frame.latent);
        self.last = Some(frame.latent);
        self.stats.frames += 1;
        self.done = self.stats.frames >= self.max_frames;
    }

    fn chunk_ready(&self) -> bool {
        let want = [1, 2]
            .get(self.chunks)
            .map_or(self.params.chunk_frames, |&n| self.params.chunk_frames.min(n))
            .max(1);
        !self.ready.is_empty() && (self.done || self.ready.len() / LATENT >= want)
    }

    fn take_chunk(&mut self) -> Option<Vec<f32>> {
        self.chunk_ready().then(|| {
            self.chunks += 1;
            std::mem::take(&mut self.ready)
        })
    }
}

/// Decoder state plus the fades: the last 40 ms are held back until it is known whether more audio follows.
struct Output {
    state: DecoderState,
    held: Vec<f32>,
    started: bool,
}

impl Output {
    fn new(state: DecoderState) -> Output {
        Output {
            state,
            held: Vec::new(),
            started: false,
        }
    }

    fn push(&mut self, decoder: &Decoder, latents: &[f32], pool: &Pool) -> Vec<f32> {
        let at = self.held.len();
        decoder.decode(latents, &mut self.state, &mut self.held, pool);
        if !self.started && self.held.len() > at {
            self.started = true;
            for (i, y) in self.held.iter_mut().take(FADE_IN).enumerate() {
                *y *= 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / FADE_IN as f32).cos();
            }
        }
        let keep = self.held.len().saturating_sub(FADE_OUT);
        self.held.drain(..keep).collect()
    }

    fn finish(&mut self) -> Vec<f32> {
        let mut tail = std::mem::take(&mut self.held);
        let last = tail.len().saturating_sub(1).max(1) as f32;
        for (i, y) in tail.iter_mut().enumerate() {
            *y *= 0.5 * (1.0 + (std::f32::consts::PI * i as f32 / last).cos());
        }
        tail
    }
}

/// xoshiro256** and Box-Muller, the same sequence as the C++ runtime: one seed gives one reading on every platform.
struct Rng([u64; 4]);

impl Rng {
    fn new(mut seed: u64) -> Rng {
        Rng(std::array::from_fn(|_| {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }))
    }
    fn uniform(&mut self) -> f64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        ((r >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }
    fn normal(&mut self, std: f32) -> [f32; LATENT] {
        let mut out = [0.0; LATENT];
        for pair in out.chunks_exact_mut(2) {
            let r = (-2.0 * self.uniform().ln()).sqrt();
            let a = std::f64::consts::TAU * self.uniform();
            pair[0] = (a.cos() * r) as f32 * std;
            pair[1] = (a.sin() * r) as f32 * std;
        }
        out
    }
}
