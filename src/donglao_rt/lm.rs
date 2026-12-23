//! The acoustic model: a 6-layer causal transformer over `[bos | voice frames | phonemes | bos latent | generated latents]`, a
//! one-step flow head that turns its output and noise into the next latent frame, and an end-of-speech logit.
//!
//! One [`Lm::forward`] serves any number of utterances: each contributes a [`Segment`] of rows (its whole prompt, or its last frame)
//! and keeps its own [`Cache`]. They share every pass over the weights, which is where the time goes.
use crate::donglao_rt::gguf::Gguf;
use crate::donglao_rt::matrix::Matrix;
use crate::donglao_rt::pool::{Pool, Shards};
use crate::donglao_rt::simd::{attend, gelu, layer_norm, silu};
use crate::donglao_rt::{Error, Result};

pub const LATENT: usize = 64;

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}
impl Norm {
    fn load(g: &Gguf, name: &str, d: usize) -> Result<Norm> {
        Ok(Norm {
            gain: g.values(&format!("{name}.weight"), d)?,
            bias: g.values(&format!("{name}.bias"), d)?,
        })
    }
    fn apply(&self, x: &[f32], y: &mut [f32], eps: f32) {
        let d = self.gain.len();
        for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
            layer_norm(x, y, Some((&self.gain, &self.bias)), eps);
        }
    }
}

struct Layer {
    attn_norm: Norm,
    qkv: Matrix,
    attn_out: Matrix,
    ffn_norm: Norm,
    up: Matrix,
    down: Matrix,
}

struct HeadBlock {
    norm: Norm,
    mlp0: Matrix,
    mlp1: Matrix,
    ada: Matrix,
}

pub struct Lm {
    pub d: usize,
    heads: usize,
    head_dim: usize,
    ffn: usize,
    layers: Vec<Layer>,
    embeddings: Vec<f32>,
    pub vocab: usize,
    voice_proj: Matrix,
    bos: Vec<f32>,
    bos_latent: Vec<f32>,
    latent_in: Matrix,
    audio_cond: Vec<f32>,
    out_norm: Norm,
    eos: (Vec<f32>, f32),
    cond: Matrix,
    time_cond: Vec<f32>,
    noise_in: Matrix,
    blocks: Vec<HeadBlock>,
    final_ada: Matrix,
    final_out: Matrix,
    /// Longest prompt + generated frames, and the rotary table for it: `[positions, head_dim]`, cos and sin interleaved.
    pub context: usize,
    rope: Vec<f32>,
}

/// Keys and values of one utterance, `[layer][head][position][head_dim]`, and how many positions are filled.
pub struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
    capacity: usize,
    pub len: usize,
}

/// Rows of the input that belong to one utterance. Its cache must have room for them.
pub struct Segment<'a> {
    pub cache: &'a mut Cache,
    pub rows: usize,
    pub noise: [f32; LATENT],
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub latent: [f32; LATENT],
    pub eos: f32,
}

impl Lm {
    pub fn load(g: &Gguf, context: usize) -> Result<Lm> {
        let u = |k: &str| g.u32(&format!("donglaotts.{k}"));
        let (d, heads, head_dim, ffn) = (u("d_model")?, u("n_heads")?, u("head_dim")?, u("ffn_dim")?);
        if heads * head_dim != d || head_dim % 16 != 0 || d % 16 != 0 || u("latent_dim")? != LATENT {
            return Err(Error::new("unsupported model shape"));
        }
        let m = |name: &str, rows, cols| Matrix::load(g, &format!("{name}.weight"), None, (rows, cols), false);
        let mb = |name: &str, rows, cols| Matrix::load(g, &format!("{name}.weight"), Some(&format!("{name}.bias")), (rows, cols), false);
        let mut layers = Vec::new();
        for i in 0..u("n_layers")? {
            let n = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: Norm::load(g, &n("attn_norm"), d)?,
                qkv: m(&n("attn_qkv"), 3 * d, d)?, // 1/sqrt(head_dim) is already folded into q
                attn_out: m(&n("attn_out"), d, d)?,
                ffn_norm: Norm::load(g, &n("ffn_norm"), d)?,
                up: m(&n("ffn_up"), ffn, d)?,
                down: m(&n("ffn_down"), d, ffn)?,
            });
        }
        let mut blocks = Vec::new();
        for i in 0..u("head_blocks")? {
            let n = |s: &str| format!("head.blk.{i}.{s}");
            blocks.push(HeadBlock {
                norm: Norm::load(g, &n("ln"), d)?,
                mlp0: mb(&n("mlp0"), d, d)?,
                mlp1: mb(&n("mlp1"), d, d)?,
                ada: mb(&n("ada"), 3 * d, d)?,
            });
        }
        let period = g.f32("donglaotts.rope_max_period")? as f64;
        let mut rope = Vec::with_capacity(context * head_dim);
        for pos in 0..context {
            for i in 0..head_dim / 2 {
                let angle = pos as f64 * period.powf(-2.0 * i as f64 / head_dim as f64);
                rope.extend([angle.cos() as f32, angle.sin() as f32]);
            }
        }
        let (vocab, _, _, _) = g.matrix("tok_embd.weight")?;
        Ok(Lm {
            layers,
            blocks,
            embeddings: g.values("tok_embd.weight", vocab * d)?,
            vocab,
            voice_proj: m("voice_proj", d, LATENT)?,
            bos: g.values("bos_before_voice", d)?,
            bos_latent: g.values("bos_latent", LATENT)?,
            latent_in: m("in_proj", d, LATENT)?,
            audio_cond: g.values("audio_cond", d)?,
            out_norm: Norm::load(g, "out_norm", d)?,
            eos: (g.values("eos.weight", d)?, g.values("eos.bias", 1)?[0]),
            cond: mb("head.cond_embed", d, d)?,
            time_cond: g.values("head.tcond", d)?,
            noise_in: mb("head.in_proj", d, LATENT)?,
            final_ada: mb("head.final.ada", 2 * d, d)?,
            final_out: mb("head.final.linear", LATENT, d)?,
            d,
            heads,
            head_dim,
            ffn,
            context,
            rope,
        })
    }

    pub fn cache(&self, positions: usize) -> Cache {
        let capacity = positions.min(self.context);
        let n = self.layers.len() * self.d * capacity;
        Cache {
            k: vec![0.0; n],
            v: vec![0.0; n],
            capacity,
            len: 0,
        }
    }

    /// Input rows of a new utterance: `[bos | voice | phonemes | bos latent]`.
    pub fn prompt(&self, tokens: &[u32], voice: &[f32], pool: &Pool) -> Vec<f32> {
        let mut x = self.bos.clone();
        if !voice.is_empty() {
            x.resize(self.d + voice.len() / LATENT * self.d, 0.0);
            self.voice_proj.apply(voice, &mut x[self.d..], pool);
        }
        for &t in tokens {
            x.extend_from_slice(&self.embeddings[t as usize * self.d..][..self.d]);
        }
        self.push_latent(&self.bos_latent, &mut x, pool);
        x
    }

    /// Appends the input row of a generated frame.
    pub fn push_latent(&self, latent: &[f32], x: &mut Vec<f32>, pool: &Pool) {
        let at = x.len();
        x.resize(at + self.d, 0.0);
        self.latent_in.apply(latent, &mut x[at..], pool);
        add(&mut x[at..], &self.audio_cond);
    }

    /// Runs the rows of all segments (concatenated in `x`, which is overwritten) and returns the next frame of each.
    pub fn forward(&self, x: &mut [f32], segments: &mut [Segment], pool: &Pool) -> Vec<Frame> {
        let (d, n) = (self.d, x.len() / self.d);
        assert_eq!(n, segments.iter().map(|s| s.rows).sum::<usize>());
        assert!(
            segments.iter().all(|s| s.rows > 0 && s.cache.len + s.rows <= s.cache.capacity),
            "context window exceeded"
        );
        let mut h = vec![0.0; n * d];
        let mut wide = vec![0.0; n * self.ffn.max(3 * d)];
        for (i, layer) in self.layers.iter().enumerate() {
            layer.attn_norm.apply(x, &mut h, 1e-5);
            let qkv = &mut wide[..n * 3 * d];
            layer.qkv.apply(&h, qkv, pool);
            self.attention(i, qkv, &mut h, segments, pool);
            let out = &mut wide[..n * d];
            layer.attn_out.apply(&h, out, pool);
            add(x, out);
            layer.ffn_norm.apply(x, &mut h, 1e-5);
            let up = &mut wide[..n * self.ffn];
            layer.up.apply(&h, up, pool);
            gelu(up);
            layer.down.apply(up, &mut h, pool);
            add(x, &h);
        }
        let mut last = Vec::with_capacity(segments.len() * d);
        let mut end = 0;
        for s in segments.iter_mut() {
            s.cache.len += s.rows;
            end += s.rows;
            last.extend_from_slice(&x[(end - 1) * d..end * d]);
        }
        self.head(&last, segments, pool)
    }

    /// Stores the new keys and values, then `out = attention` for every row. `qkv` is `[n, 3 d]`.
    fn attention(&self, layer: usize, qkv: &mut [f32], out: &mut [f32], segments: &mut [Segment], pool: &Pool) {
        let (d, dim) = (self.d, self.head_dim);
        // (segment, row in the segment) of every row
        let mut rows = Vec::with_capacity(out.len() / d);
        for (si, s) in segments.iter_mut().enumerate() {
            for r in 0..s.rows {
                let row = &mut qkv[rows.len() * 3 * d..][..3 * d];
                let pos = s.cache.len + r;
                for v in row[..2 * d].chunks_exact_mut(dim) {
                    rotate(v, &self.rope[pos * dim..][..dim]);
                }
                for head in 0..self.heads {
                    let at = ((layer * self.heads + head) * s.cache.capacity + pos) * dim;
                    s.cache.k[at..at + dim].copy_from_slice(&row[d + head * dim..][..dim]);
                    s.cache.v[at..at + dim].copy_from_slice(&row[2 * d + head * dim..][..dim]);
                }
                rows.push((si, r));
            }
        }
        let caches: Vec<&Cache> = segments.iter().map(|s| &*s.cache).collect();
        let (qkv, shards) = (&*qkv, Shards::new(out));
        let work: usize = rows.iter().map(|&(s, r)| (caches[s].len + r) * d * 2).sum();
        let one = |i: usize| {
            let (n, head) = (i / self.heads, i % self.heads);
            let (s, r) = rows[n];
            let (c, seen) = (caches[s], caches[s].len + r + 1);
            let at = (layer * self.heads + head) * c.capacity * dim;
            thread_local!(static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
            SCORES.with_borrow_mut(|scores| {
                scores.resize(scores.len().max(seen + 16), 0.0);
                // SAFETY: every (row, head) writes its own `dim` values.
                let y = unsafe { shards.slice(n * d + head * dim, dim) };
                let q = &qkv[n * 3 * d + head * dim..][..dim];
                attend(q, &c.k[at..at + seen * dim], &c.v[at..at + seen * dim], &mut scores[..seen + 16], y);
            });
        };
        if work < 200_000 {
            (0..rows.len() * self.heads).for_each(one);
        } else {
            pool.split(rows.len() * self.heads, 1, &|range| range.for_each(&one));
        }
    }

    /// `latent = noise + v(z, noise)`: the flow head distilled to a single step.
    fn head(&self, last: &[f32], segments: &[Segment], pool: &Pool) -> Vec<Frame> {
        let (d, n) = (self.d, segments.len());
        let mut z = vec![0.0; n * d];
        self.out_norm.apply(last, &mut z, 1e-5);
        let mut y = vec![0.0; n * d];
        self.cond.apply(&z, &mut y, pool);
        y.chunks_exact_mut(d).for_each(|y| add(y, &self.time_cond));
        silu(&mut y);
        let noise: Vec<f32> = segments.iter().flat_map(|s| s.noise).collect();
        let (mut h, mut u, mut w) = (vec![0.0; n * d], vec![0.0; n * d], vec![0.0; n * d]);
        self.noise_in.apply(&noise, &mut h, pool);
        let mut mods = vec![0.0; n * 3 * d];
        let modulate = |u: &mut [f32], m: &[f32]| {
            let (shift, scale) = m[..2 * d].split_at(d);
            u.iter_mut()
                .zip(shift)
                .zip(scale)
                .for_each(|((u, shift), scale)| *u += *u * scale + shift);
        };
        for b in &self.blocks {
            b.ada.apply(&y, &mut mods, pool);
            b.norm.apply(&h, &mut u, 1e-6);
            u.chunks_exact_mut(d)
                .zip(mods.chunks_exact(3 * d))
                .for_each(|(u, m)| modulate(u, m));
            b.mlp0.apply(&u, &mut w, pool);
            silu(&mut w);
            b.mlp1.apply(&w, &mut u, pool);
            for ((h, u), m) in h.chunks_exact_mut(d).zip(u.chunks_exact(d)).zip(mods.chunks_exact(3 * d)) {
                h.iter_mut().zip(u).zip(&m[2 * d..]).for_each(|((h, u), gate)| *h += gate * u);
            }
        }
        let mods = &mut mods[..n * 2 * d];
        self.final_ada.apply(&y, mods, pool);
        for ((h, u), m) in h.chunks_exact(d).zip(u.chunks_exact_mut(d)).zip(mods.chunks_exact(2 * d)) {
            layer_norm(h, u, None, 1e-6);
            modulate(u, m);
        }
        let mut v = vec![0.0; n * LATENT];
        self.final_out.apply(&u, &mut v, pool);
        (0..n)
            .map(|i| {
                let mut latent = segments[i].noise;
                add(&mut latent, &v[i * LATENT..][..LATENT]);
                let dot: f32 = z[i * d..][..d].iter().zip(&self.eos.0).map(|(a, b)| a * b).sum();
                Frame {
                    latent,
                    eos: dot + self.eos.1,
                }
            })
            .collect()
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

fn rotate(x: &mut [f32], table: &[f32]) {
    for (x, t) in x.chunks_exact_mut(2).zip(table.chunks_exact(2)) {
        (x[0], x[1]) = (x[0] * t[0] - x[1] * t[1], x[0] * t[1] + x[1] * t[0]);
    }
}
