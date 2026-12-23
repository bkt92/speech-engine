//! Weight matrices, repacked for this CPU, and the one operation the model spends its time in: `y = x Wᵀ + b` for a few rows of x.
//!
//! The outputs are cut into panels of two vectors. A panel stores, input by input, the weights of all its outputs, so one pass over
//! it reads memory strictly forward. With one row of x the speed is that of the memory; with more rows (several utterances
//! generated together, a prompt, audio samples) every weight that was read is used once per row.
use crate::donglao_rt::gguf::{half, Gguf, Kind};
use crate::donglao_rt::pool::{Pool, Shards};
use crate::donglao_rt::simd::{dispatch, lanes, Simd};
use crate::donglao_rt::{Error, Result};

const Q8_BLOCK: usize = 32;
/// Fewer multiply-adds than this are not worth waking other threads for.
const PARALLEL: usize = 100_000;

enum Data {
    F32(Vec<f32>),
    F16(Vec<u16>),
    /// Per panel and block of 32 inputs: `scales[panel width]`; `q[32][panel width]`. Activations stay f32.
    Q8 {
        scales: Vec<f32>,
        q: Vec<i8>,
    },
}

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Outputs per panel; the last panel may have half as many.
    width: usize,
    data: Data,
    bias: Option<Vec<f32>>,
}

impl Matrix {
    /// `unpack`: hold f16/q8 weights as f32. Right for matrices that meet many rows of x per call.
    pub fn load(g: &Gguf, name: &str, bias: Option<&str>, shape: (usize, usize), unpack: bool) -> Result<Matrix> {
        let (rows, cols, kind, bytes) = g.matrix(name)?;
        if (rows, cols) != shape || rows % 16 != 0 || cols % 4 != 0 {
            return Err(Error::new(format!(
                "tensor {name} is {rows}x{cols}, expected {}x{}",
                shape.0, shape.1
            )));
        }
        if kind == Kind::I32 {
            return Err(Error::new(format!("tensor {name} holds integers")));
        }
        let bias = bias.map(|b| g.values(b, rows)).transpose()?;
        let width = 2 * lanes();
        let f32_at: Box<dyn Fn(usize, usize) -> f32> = match kind {
            Kind::F32 | Kind::I32 => Box::new(|r, c| f32::from_le_bytes(bytes[(r * cols + c) * 4..][..4].try_into().unwrap())),
            Kind::F16 => Box::new(|r, c| half(&bytes[(r * cols + c) * 2..])),
            Kind::Q8 => Box::new(|r, c| {
                let block = &bytes[(r * cols + c) / Q8_BLOCK * 34..];
                half(block) * block[2 + c % Q8_BLOCK] as i8 as f32
            }),
        };
        // Calls `f(row, col)` in panel order.
        let each = |f: &mut dyn FnMut(usize, usize)| {
            for p in (0..rows).step_by(width) {
                for c in 0..cols {
                    (p..(p + width).min(rows)).for_each(|r| f(r, c));
                }
            }
        };
        let data = match kind {
            Kind::F16 if !unpack => {
                let mut v = Vec::with_capacity(rows * cols);
                each(&mut |r, c| v.push(u16::from_le_bytes(bytes[(r * cols + c) * 2..][..2].try_into().unwrap())));
                Data::F16(v)
            }
            Kind::Q8 if !unpack => {
                let mut scales = Vec::with_capacity(rows * cols / Q8_BLOCK);
                let mut q = Vec::with_capacity(rows * cols);
                each(&mut |r, c| {
                    let block = &bytes[(r * cols + c) / Q8_BLOCK * 34..];
                    if c % Q8_BLOCK == 0 {
                        scales.push(half(block));
                    }
                    q.push(block[2 + c % Q8_BLOCK] as i8);
                });
                Data::Q8 { scales, q }
            }
            _ => {
                let mut v = Vec::with_capacity(rows * cols);
                each(&mut |r, c| v.push(f32_at(r, c)));
                Data::F32(v)
            }
        };
        Ok(Matrix {
            rows,
            cols,
            width,
            data,
            bias,
        })
    }

    /// `y[t] = W x[t] + bias` for every row t.
    pub fn apply(&self, x: &[f32], y: &mut [f32], pool: &Pool) {
        let n = x.len() / self.cols;
        assert!(
            n > 0 && x.len() == n * self.cols && y.len() == n * self.rows,
            "matrix {}x{}",
            self.rows,
            self.cols
        );
        let out = Shards::new(y);
        let panels = self.rows.div_ceil(self.width);
        // SAFETY (both closures): sizes checked above; chunks write disjoint panels or disjoint rows of y.
        let run = |panels: std::ops::Range<usize>, rows: std::ops::Range<usize>| unsafe {
            for p in panels {
                self.panel(
                    p,
                    x.as_ptr().add(rows.start * self.cols),
                    rows.len(),
                    out.ptr().add(rows.start * self.rows),
                );
            }
        };
        if self.rows * self.cols * n < PARALLEL || pool.threads() == 1 {
            run(0..panels, 0..n);
        } else if n >= 24 * pool.threads() {
            pool.split(n, 12, &|rows| run(0..panels, rows));
        } else {
            pool.split(panels, 1, &|p| run(p, 0..n));
        }
    }

    /// Outputs `p * width ..` of `n` rows. `x` is `[n, cols]`, `y` is `[n, rows]`.
    unsafe fn panel(&self, p: usize, x: *const f32, n: usize, y: *mut f32) {
        let first = p * self.width;
        let wide = self.rows - first >= self.width;
        let at = first * self.cols;
        let bias = self.bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr().add(first));
        let y = y.add(first);
        thread_local!(static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
        let width = if wide { self.width } else { self.width / 2 };
        match &self.data {
            Data::F32(w) if n == 1 => row_f32(w.as_ptr().add(at), self.cols, wide, x, y, bias),
            Data::F32(w) => rows_f32(w.as_ptr().add(at), self.cols, wide, x, n, y, self.rows, bias),
            Data::F16(w) if n == 1 => row_f16(w.as_ptr().add(at), self.cols, wide, x, y, bias),
            Data::Q8 { scales, q } if n == 1 => row_q8(scales.as_ptr().add(at / Q8_BLOCK), q.as_ptr().add(at), self.cols, wide, x, y, bias),
            _ => SCRATCH.with_borrow_mut(|s| {
                s.resize(s.len().max(width * self.cols), 0.0);
                match &self.data {
                    Data::F16(w) => unpack_f16(w.as_ptr().add(at), width * self.cols, s.as_mut_ptr()),
                    Data::Q8 { scales, q } => unpack_q8(
                        scales.as_ptr().add(at / Q8_BLOCK),
                        q.as_ptr().add(at),
                        self.cols,
                        width,
                        s.as_mut_ptr(),
                    ),
                    Data::F32(_) => unreachable!(),
                }
                rows_f32(s.as_ptr(), self.cols, wide, x, n, y, self.rows, bias)
            }),
        }
    }
}

/// `R` rows of x times one panel of `W` vectors.
#[inline(always)]
unsafe fn block<S: Simd, const R: usize, const W: usize>(
    w: *const f32,
    cols: usize,
    x: *const f32,
    y: *mut f32,
    stride: usize,
    bias: *const f32,
) {
    let mut acc = [[S::splat(0.0); W]; R];
    for c in 0..cols {
        let mut v = [S::splat(0.0); W];
        for (j, v) in v.iter_mut().enumerate() {
            *v = S::load(w.add((c * W + j) * S::L));
        }
        for (r, acc) in acc.iter_mut().enumerate() {
            let a = S::splat(*x.add(r * cols + c));
            for j in 0..W {
                acc[j] = S::fma(a, v[j], acc[j]);
            }
        }
    }
    for (r, acc) in acc.iter().enumerate() {
        finish::<S, W>(*acc, y.add(r * stride), bias);
    }
}

#[inline(always)]
unsafe fn finish<S: Simd, const W: usize>(acc: [S::V; W], y: *mut f32, bias: *const f32) {
    for (j, &a) in acc.iter().enumerate() {
        S::store(
            y.add(j * S::L),
            if bias.is_null() {
                a
            } else {
                S::add(a, S::load(bias.add(j * S::L)))
            },
        );
    }
}

#[inline(always)]
unsafe fn rows_w<S: Simd, const W: usize>(
    w: *const f32,
    cols: usize,
    x: *const f32,
    n: usize,
    y: *mut f32,
    stride: usize,
    bias: *const f32,
) {
    let mut t = 0;
    while t < n {
        let (x, y) = (x.add(t * cols), y.add(t * stride));
        let r = (n - t).min(S::MR);
        match r {
            1 => block::<S, 1, W>(w, cols, x, y, stride, bias),
            2 => block::<S, 2, W>(w, cols, x, y, stride, bias),
            3 => block::<S, 3, W>(w, cols, x, y, stride, bias),
            4 => block::<S, 4, W>(w, cols, x, y, stride, bias),
            5 => block::<S, 5, W>(w, cols, x, y, stride, bias),
            6 => block::<S, 6, W>(w, cols, x, y, stride, bias),
            7 => block::<S, 7, W>(w, cols, x, y, stride, bias),
            8 => block::<S, 8, W>(w, cols, x, y, stride, bias),
            9 => block::<S, 9, W>(w, cols, x, y, stride, bias),
            10 => block::<S, 10, W>(w, cols, x, y, stride, bias),
            11 => block::<S, 11, W>(w, cols, x, y, stride, bias),
            _ => block::<S, 12, W>(w, cols, x, y, stride, bias),
        }
        t += r;
    }
}
#[inline(always)]
unsafe fn rows_f32_body<S: Simd>(
    w: *const f32,
    cols: usize,
    wide: bool,
    x: *const f32,
    n: usize,
    y: *mut f32,
    stride: usize,
    bias: *const f32,
) {
    if wide {
        rows_w::<S, 2>(w, cols, x, n, y, stride, bias)
    } else {
        rows_w::<S, 1>(w, cols, x, n, y, stride, bias)
    }
}
dispatch!(unsafe fn rows_f32(w: *const f32, cols: usize, wide: bool, x: *const f32, n: usize, y: *mut f32, stride: usize, bias: *const f32) = rows_f32_body);

/// One row of x: four sums per output vector, so that the additions do not wait for each other.
macro_rules! single_row {
    ($name:ident, $body:ident, $inner:ident, $ty:ty, $load:ident) => {
        #[inline(always)]
        unsafe fn $inner<S: Simd, const W: usize>(w: *const $ty, cols: usize, x: *const f32, y: *mut f32, bias: *const f32) {
            let mut acc = [[S::splat(0.0); W]; 4];
            for c in (0..cols).step_by(4) {
                for (k, acc) in acc.iter_mut().enumerate() {
                    let a = S::splat(*x.add(c + k));
                    for j in 0..W {
                        acc[j] = S::fma(a, S::$load(w.add(((c + k) * W + j) * S::L)), acc[j]);
                    }
                }
            }
            let mut total = [S::splat(0.0); W];
            for j in 0..W {
                total[j] = S::add(S::add(acc[0][j], acc[1][j]), S::add(acc[2][j], acc[3][j]));
            }
            finish::<S, W>(total, y, bias);
        }
        #[inline(always)]
        unsafe fn $body<S: Simd>(w: *const $ty, cols: usize, wide: bool, x: *const f32, y: *mut f32, bias: *const f32) {
            debug_assert!(cols % 4 == 0);
            if wide {
                $inner::<S, 2>(w, cols, x, y, bias)
            } else {
                $inner::<S, 1>(w, cols, x, y, bias)
            }
        }
        dispatch!(unsafe fn $name(w: *const $ty, cols: usize, wide: bool, x: *const f32, y: *mut f32, bias: *const f32) = $body);
    };
}
single_row!(row_f32, row_f32_body, row_f32_w, f32, load);
single_row!(row_f16, row_f16_body, row_f16_w, u16, load_f16);

#[inline(always)]
unsafe fn row_q8_w<S: Simd, const W: usize>(scales: *const f32, q: *const i8, cols: usize, x: *const f32, y: *mut f32, bias: *const f32) {
    let mut total = [S::splat(0.0); W];
    for b in 0..cols / Q8_BLOCK {
        let mut acc = [[S::splat(0.0); W]; 4];
        for c in (0..Q8_BLOCK).step_by(4) {
            for (k, acc) in acc.iter_mut().enumerate() {
                let c = b * Q8_BLOCK + c + k;
                let a = S::splat(*x.add(c));
                for j in 0..W {
                    acc[j] = S::fma(a, S::load_i8(q.add((c * W + j) * S::L)), acc[j]);
                }
            }
        }
        for j in 0..W {
            let sum = S::add(S::add(acc[0][j], acc[1][j]), S::add(acc[2][j], acc[3][j]));
            total[j] = S::fma(sum, S::load(scales.add((b * W + j) * S::L)), total[j]);
        }
    }
    finish::<S, W>(total, y, bias);
}
#[inline(always)]
unsafe fn row_q8_body<S: Simd>(scales: *const f32, q: *const i8, cols: usize, wide: bool, x: *const f32, y: *mut f32, bias: *const f32) {
    if wide {
        row_q8_w::<S, 2>(scales, q, cols, x, y, bias)
    } else {
        row_q8_w::<S, 1>(scales, q, cols, x, y, bias)
    }
}
dispatch!(unsafe fn row_q8(scales: *const f32, q: *const i8, cols: usize, wide: bool, x: *const f32, y: *mut f32, bias: *const f32) = row_q8_body);

#[inline(always)]
unsafe fn unpack_f16_body<S: Simd>(w: *const u16, n: usize, out: *mut f32) {
    for i in (0..n).step_by(S::L) {
        S::store(out.add(i), S::load_f16(w.add(i)));
    }
}
dispatch!(unsafe fn unpack_f16(w: *const u16, n: usize, out: *mut f32) = unpack_f16_body);

#[inline(always)]
unsafe fn unpack_q8_body<S: Simd>(scales: *const f32, q: *const i8, cols: usize, width: usize, out: *mut f32) {
    for c in 0..cols {
        for j in (0..width).step_by(S::L) {
            let s = S::load(scales.add(c / Q8_BLOCK * width + j));
            S::store(out.add(c * width + j), S::mul(S::load_i8(q.add(c * width + j)), s));
        }
    }
}
dispatch!(unsafe fn unpack_q8(scales: *const f32, q: *const i8, cols: usize, width: usize, out: *mut f32) = unpack_q8_body);
