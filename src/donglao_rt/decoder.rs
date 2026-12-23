//! The streaming codec decoder: normalised latents -> 24 kHz audio, 1920 samples per frame. Every convolution is causal and keeps the
//! end of its input in [`DecoderState`], so any split of an utterance into calls gives the same samples.
//!
//! Signals are `[time, channels]`. After the first upsampling the work goes one frame at a time, which keeps it inside the CPU cache.
use crate::donglao_rt::gguf::Gguf;
use crate::donglao_rt::lm::LATENT;
use crate::donglao_rt::matrix::Matrix;
use crate::donglao_rt::pool::{Pool, Shards};
use crate::donglao_rt::simd::{dispatch, sin, Simd};
use crate::donglao_rt::Result;

const RATES: [usize; 4] = [16, 8, 5, 3];
const CHANNELS: [usize; 5] = [768, 384, 192, 96, 48];
pub(crate) const DILATIONS: [usize; 3] = [1, 3, 9];
pub const FRAME: usize = 1920;

/// x + sin²(αx) / α
pub(crate) struct Snake {
    alpha: Vec<f32>,
    inv: Vec<f32>,
}
impl Snake {
    pub fn load(g: &Gguf, name: &str, c: usize) -> Result<Snake> {
        let alpha = g.values(name, c)?;
        Ok(Snake {
            inv: alpha.iter().map(|a| 1.0 / (a + 1e-9)).collect(),
            alpha,
        })
    }
}

/// Depthwise convolution of 7 taps: weights `[tap][channel]`.
struct Depthwise {
    w: Vec<f32>,
    bias: Vec<f32>,
    dilation: usize,
}
impl Depthwise {
    fn load(g: &Gguf, name: &str, c: usize, dilation: usize) -> Result<Depthwise> {
        let by_channel = g.values(&format!("{name}.weight"), c * 7)?;
        let w = (0..7 * c).map(|i| by_channel[i % c * 7 + i / c]).collect();
        Ok(Depthwise {
            w,
            bias: g.values(&format!("{name}.bias"), c)?,
            dilation,
        })
    }
}

pub(crate) struct Residual {
    snake1: Snake,
    conv: Depthwise,
    snake2: Snake,
    mix: Matrix,
}
impl Residual {
    pub fn load(g: &Gguf, name: &str, c: usize, dilation: usize) -> Result<Residual> {
        Ok(Residual {
            snake1: Snake::load(g, &format!("{name}.0.alpha"), c)?,
            conv: Depthwise::load(g, &format!("{name}.1"), c, dilation)?,
            snake2: Snake::load(g, &format!("{name}.2.alpha"), c)?,
            mix: Matrix::load(g, &format!("{name}.3.weight"), Some(&format!("{name}.3.bias")), (c, c), true)?,
        })
    }
}

struct Stage {
    snake: Snake,
    /// Transposed convolution of stride s and kernel 2s as a matrix: outputs `[0, M)` belong to the next time step, `[M, 2M)` to this one.
    up: Matrix,
    bias: Vec<f32>,
    residuals: Vec<Residual>,
}

pub struct Decoder {
    mean: Vec<f32>,
    std: Vec<f32>,
    conv_in: Depthwise,
    mix_in: Matrix,
    stages: Vec<Stage>,
    snake_out: Snake,
    /// `[tap][channel]` of the last convolution, 48 -> 1.
    w_out: Vec<f32>,
    bias_out: f32,
}

pub struct DecoderState {
    conv_in: Vec<f32>,
    up: Vec<Vec<f32>>,
    residuals: Vec<Vec<f32>>,
    out: Vec<f32>,
    /// `[history | new rows]` of the convolution at work.
    line: Vec<f32>,
}

impl Decoder {
    pub fn load(g: &Gguf) -> Result<Decoder> {
        let mut stages = Vec::new();
        for (i, &rate) in RATES.iter().enumerate() {
            let (cin, c) = (CHANNELS[i], CHANNELS[i + 1]);
            let m = format!("dec.model.{}.block", i + 2);
            let mut residuals = Vec::new();
            for (j, &dilation) in DILATIONS.iter().enumerate() {
                residuals.push(Residual::load(g, &format!("{m}.{}.block", j + 2), c, dilation)?);
            }
            stages.push(Stage {
                snake: Snake::load(g, &format!("{m}.0.alpha"), cin)?,
                up: Matrix::load(g, &format!("dec.up{i}.weight"), None, (2 * c * rate, cin), i > 0)?,
                bias: g.values(&format!("dec.up{i}.bias"), c)?,
                residuals,
            });
        }
        Ok(Decoder {
            mean: g.values("dec.mean", LATENT)?,
            std: g.values("dec.std", LATENT)?,
            conv_in: Depthwise::load(g, "dec.model.0", LATENT, 1)?,
            mix_in: Matrix::load(g, "dec.model.1.weight", Some("dec.model.1.bias"), (CHANNELS[0], LATENT), true)?,
            stages,
            snake_out: Snake::load(g, "dec.model.6.alpha", CHANNELS[4])?,
            w_out: g.values("dec.model.7.weight", 7 * CHANNELS[4])?,
            bias_out: g.values("dec.model.7.bias", 1)?[0],
        })
    }

    pub fn state(&self) -> DecoderState {
        let per_residual = |&c: &usize| DILATIONS.map(|d| vec![0.0; 6 * d * c]);
        DecoderState {
            conv_in: vec![0.0; 6 * LATENT],
            up: (0..4).map(|i| vec![0.0; CHANNELS[i + 1] * RATES[i]]).collect(),
            residuals: CHANNELS[1..].iter().flat_map(per_residual).collect(),
            out: vec![0.0; 6 * CHANNELS[4]],
            line: Vec::new(),
        }
    }

    /// Decodes `[frames, 64]` latents and appends the samples to `audio`.
    pub fn decode(&self, latents: &[f32], state: &mut DecoderState, audio: &mut Vec<f32>, pool: &Pool) {
        let frames = latents.len() / LATENT;
        if frames == 0 {
            return;
        }
        let mut x: Vec<f32> = latents.to_vec();
        for row in x.chunks_exact_mut(LATENT) {
            row.iter_mut()
                .zip(&self.std)
                .zip(&self.mean)
                .for_each(|((x, s), m)| *x = *x * s + m);
        }
        let mut y = vec![0.0; x.len()];
        convolve(&x, &mut y, &self.conv_in, None, &mut state.conv_in, &mut state.line, pool);
        let mut x = vec![0.0; frames * CHANNELS[0]];
        self.mix_in.apply(&y, &mut x, pool);
        // The first upsampling matrix is the largest one: use each pass over it for all frames.
        let first = self.upsample(0, &mut x, state, pool);
        for frame in first.chunks_exact(RATES[0] * CHANNELS[1]) {
            let mut x = frame.to_vec();
            self.residuals(0, &mut x, state, pool);
            for i in 1..4 {
                x = self.upsample(i, &mut x, state, pool);
                self.residuals(i, &mut x, state, pool);
            }
            self.output(&mut x, state, audio, pool);
        }
    }

    fn upsample(&self, i: usize, x: &mut [f32], state: &mut DecoderState, pool: &Pool) -> Vec<f32> {
        let (stage, rate, c, cin) = (&self.stages[i], RATES[i], CHANNELS[i + 1], CHANNELS[i]);
        let (n, m) = (x.len() / cin, c * rate);
        rows(x, cin, pool, &|x| snake(x, &stage.snake));
        let mut taps = vec![0.0; n * 2 * m];
        stage.up.apply(x, &mut taps, pool);
        let mut out = vec![0.0; n * m];
        let tail = &mut state.up[i];
        for (t, out) in out.chunks_exact_mut(m).enumerate() {
            let previous = if t == 0 { &tail[..] } else { &taps[(t - 1) * 2 * m..][..m] };
            let now = &taps[t * 2 * m + m..][..m];
            // taps are [channel][phase], the signal is [phase][channel]
            for (r, row) in out.chunks_exact_mut(c).enumerate() {
                for (ch, y) in row.iter_mut().enumerate() {
                    *y = now[ch * rate + r] + previous[ch * rate + r] + stage.bias[ch];
                }
            }
        }
        tail.copy_from_slice(&taps[(n - 1) * 2 * m..][..m]);
        out
    }

    fn residuals(&self, i: usize, x: &mut [f32], state: &mut DecoderState, pool: &Pool) {
        residuals(
            &self.stages[i].residuals,
            x,
            &mut state.residuals[i * 3..][..3],
            &mut state.line,
            pool,
        );
    }

    fn output(&self, x: &mut [f32], state: &mut DecoderState, audio: &mut Vec<f32>, pool: &Pool) {
        let c = CHANNELS[4];
        rows(x, c, pool, &|x| snake(x, &self.snake_out));
        let line = &mut state.line;
        line.clear();
        line.extend_from_slice(&state.out);
        line.extend_from_slice(x);
        for t in 0..x.len() / c {
            // SAFETY: `line` has 6 rows more than x, and `w_out` has 7 rows.
            let mut y = 0.0;
            unsafe { dot(self.w_out.as_ptr(), line[t * c..][..7 * c].as_ptr(), 7 * c, &mut y) };
            audio.push((y + self.bias_out).tanh());
        }
        let keep = line.len() - 6 * c;
        state.out.copy_from_slice(&line[keep..]);
    }
}

/// `x += mix(snake2(conv(snake1(x))))` for each unit; `histories` holds what each convolution remembers.
pub(crate) fn residuals(units: &[Residual], x: &mut [f32], histories: &mut [Vec<f32>], line: &mut Vec<f32>, pool: &Pool) {
    let mut h = vec![0.0; x.len()];
    let mut mixed = vec![0.0; x.len()];
    for (r, history) in units.iter().zip(histories) {
        convolve(x, &mut h, &r.conv, Some((&r.snake1, &r.snake2)), history, line, pool);
        r.mix.apply(&h, &mut mixed, pool);
        x.iter_mut().zip(&mixed).for_each(|(x, m)| *x += m);
    }
}

/// Runs `f` on groups of whole rows of `x`, in parallel when there is enough of it.
pub(crate) fn rows(x: &mut [f32], c: usize, pool: &Pool, f: &(dyn Fn(&mut [f32]) + Sync)) {
    if x.len() < 16_384 {
        return f(x);
    }
    let (n, shards) = (x.len() / c, Shards::new(x));
    // SAFETY: ranges of rows are disjoint.
    pool.split(n, 1, &|r| f(unsafe { shards.slice(r.start * c, r.len() * c) }));
}

/// `y = snake2(conv(snake1(x)))`, or `conv(x)`. `history` holds the last `6 d` rows that entered the convolution.
fn convolve(
    x: &[f32],
    y: &mut [f32],
    conv: &Depthwise,
    snakes: Option<(&Snake, &Snake)>,
    history: &mut [f32],
    line: &mut Vec<f32>,
    pool: &Pool,
) {
    let c = conv.bias.len();
    let (pad, n) = (history.len(), x.len());
    line.resize(line.len().max(pad + n), 0.0);
    let line = &mut line[..pad + n];
    line[..pad].copy_from_slice(history);
    line[pad..].copy_from_slice(x);
    if let Some((s, _)) = snakes {
        rows(&mut line[pad..], c, pool, &|x| snake(x, s));
    }
    history.copy_from_slice(&line[n..]);
    let (line, out) = (&*line, Shards::new(y));
    let run = |r: std::ops::Range<usize>| {
        let (a, i) = snakes.map_or((std::ptr::null(), std::ptr::null()), |(_, s)| (s.alpha.as_ptr(), s.inv.as_ptr()));
        // SAFETY: the taps of row t are rows t, t + d, .. t + 6 d of `line`, which has 6 d rows more than y; rows are disjoint.
        unsafe {
            let y = out.slice(r.start * c, r.len() * c);
            depthwise(
                line.as_ptr().add(r.start * c),
                conv.dilation * c,
                conv.w.as_ptr(),
                conv.bias.as_ptr(),
                a,
                i,
                y.as_mut_ptr(),
                r.len(),
                c,
            )
        }
    };
    if n < 16_384 {
        run(0..n / c)
    } else {
        pool.split(n / c, 1, &run)
    }
}

#[inline(always)]
unsafe fn snake_v<S: Simd>(x: S::V, a: S::V, inv: S::V) -> S::V {
    let s = sin::<S>(S::mul(a, x));
    S::fma(S::mul(inv, s), s, x)
}

#[inline(always)]
unsafe fn snake_body<S: Simd>(x: *mut f32, n: usize, a: *const f32, inv: *const f32, c: usize) {
    for t in 0..n {
        for i in (0..c).step_by(S::L) {
            let p = x.add(t * c + i);
            S::store(p, snake_v::<S>(S::load(p), S::load(a.add(i)), S::load(inv.add(i))));
        }
    }
}
dispatch!(unsafe fn snake_raw(x: *mut f32, n: usize, a: *const f32, inv: *const f32, c: usize) = snake_body);

pub(crate) fn snake(x: &mut [f32], s: &Snake) {
    let c = s.alpha.len();
    assert!(c % 16 == 0 && x.len() % c == 0);
    // SAFETY: whole rows of `c` channels, a multiple of the vector size.
    unsafe { snake_raw(x.as_mut_ptr(), x.len() / c, s.alpha.as_ptr(), s.inv.as_ptr(), c) }
}

#[inline(always)]
unsafe fn depthwise_body<S: Simd>(
    x: *const f32,
    step: usize,
    w: *const f32,
    bias: *const f32,
    a: *const f32,
    inv: *const f32,
    y: *mut f32,
    n: usize,
    c: usize,
) {
    for t in 0..n {
        let x = x.add(t * c);
        for i in (0..c).step_by(S::L) {
            let mut acc = S::load(bias.add(i));
            for k in 0..7 {
                acc = S::fma(S::load(w.add(k * c + i)), S::load(x.add(k * step + i)), acc);
            }
            if !a.is_null() {
                acc = snake_v::<S>(acc, S::load(a.add(i)), S::load(inv.add(i)));
            }
            S::store(y.add(t * c + i), acc);
        }
    }
}
dispatch!(unsafe fn depthwise(x: *const f32, step: usize, w: *const f32, bias: *const f32, a: *const f32, inv: *const f32, y: *mut f32, n: usize, c: usize) = depthwise_body);

#[inline(always)]
unsafe fn dot_body<S: Simd>(a: *const f32, b: *const f32, n: usize, out: *mut f32) {
    let mut s = S::splat(0.0);
    for i in (0..n).step_by(S::L) {
        s = S::fma(S::load(a.add(i)), S::load(b.add(i)), s);
    }
    *out = S::sum(s);
}
dispatch!(unsafe fn dot(a: *const f32, b: *const f32, n: usize, out: *mut f32) = dot_body);
