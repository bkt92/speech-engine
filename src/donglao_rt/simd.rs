//! One generic vector interface with an implementation per instruction set. Kernels are written once as `#[inline(always)]`
//! functions over [`Simd`]; [`dispatch!`] instantiates them inside `#[target_feature]` wrappers and picks one at run time.
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub enum Isa {
    Avx512,
    Avx2,
    Portable,
}

/// The instruction set to use on this CPU. `DTTS_ISA=avx512|avx2|portable` overrides the choice where the CPU supports it.
///
/// AVX-512 is the default only from Ice Lake and Zen 4 on (they have VBMI2). Older Xeons lower their clock for it: on a Xeon Silver
/// 4116 AVX2 was 10-15 % faster.
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let choice = std::env::var("DTTS_ISA").unwrap_or_default();
        #[cfg(target_arch = "x86_64")]
        if choice != "portable" {
            let good = is_x86_feature_detected!("avx512vbmi2") || choice == "avx512";
            if choice != "avx2" && good && is_x86_feature_detected!("avx512f") {
                return Isa::Avx512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
                return Isa::Avx2;
            }
        }
        let _ = choice;
        Isa::Portable
    })
}

/// Lanes of one vector on this CPU.
pub fn lanes() -> usize {
    if isa() == Isa::Avx512 {
        16
    } else {
        8
    }
}

/// Safety, for every method: the CPU supports the instruction set, and pointers cover `L` elements.
pub trait Simd: Copy {
    const L: usize;
    /// Rows of the matrix micro-kernel that fit in the register file.
    const MR: usize;
    type V: Copy;
    unsafe fn splat(x: f32) -> Self::V;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn load_f16(p: *const u16) -> Self::V;
    unsafe fn load_i8(p: *const i8) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    /// a * b + c
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// Flips the sign of `v` where the lowest mantissa bit of `t` is set.
    unsafe fn flip_sign_if_odd(v: Self::V, t: Self::V) -> Self::V;
    /// `v * 2^n`, where `t = n + 1.5 * 2^23` and n is in -126..=127.
    unsafe fn scale_pow2(v: Self::V, t: Self::V) -> Self::V;
    unsafe fn sum(v: Self::V) -> f32;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Simd;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Avx512;
    impl Simd for Avx512 {
        const L: usize = 16;
        const MR: usize = 12;
        type V = __m512;
        #[inline(always)]
        unsafe fn splat(x: f32) -> __m512 {
            _mm512_set1_ps(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m512 {
            _mm512_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> __m512 {
            _mm512_cvtph_ps(_mm256_loadu_si256(p.cast()))
        }
        #[inline(always)]
        unsafe fn load_i8(p: *const i8) -> __m512 {
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.cast())))
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m512) {
            _mm512_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m512, b: __m512) -> __m512 {
            _mm512_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: __m512, b: __m512) -> __m512 {
            _mm512_sub_ps(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m512, b: __m512) -> __m512 {
            _mm512_mul_ps(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m512, b: __m512) -> __m512 {
            _mm512_div_ps(a, b)
        }
        #[inline(always)]
        unsafe fn max(a: __m512, b: __m512) -> __m512 {
            _mm512_max_ps(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: __m512, b: __m512) -> __m512 {
            _mm512_min_ps(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m512, b: __m512, c: __m512) -> __m512 {
            _mm512_fmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn flip_sign_if_odd(v: __m512, t: __m512) -> __m512 {
            _mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(v),
                _mm512_slli_epi32::<31>(_mm512_castps_si512(t)),
            ))
        }
        #[inline(always)]
        unsafe fn scale_pow2(v: __m512, t: __m512) -> __m512 {
            let e = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_castps_si512(t), _mm512_set1_epi32(127)));
            _mm512_mul_ps(v, _mm512_castsi512_ps(e))
        }
        #[inline(always)]
        unsafe fn sum(v: __m512) -> f32 {
            _mm512_reduce_add_ps(v)
        }
    }

    #[derive(Clone, Copy)]
    pub struct Avx2;
    impl Simd for Avx2 {
        const L: usize = 8;
        const MR: usize = 6;
        type V = __m256;
        #[inline(always)]
        unsafe fn splat(x: f32) -> __m256 {
            _mm256_set1_ps(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m256 {
            _mm256_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn load_f16(p: *const u16) -> __m256 {
            _mm256_cvtph_ps(_mm_loadu_si128(p.cast()))
        }
        #[inline(always)]
        unsafe fn load_i8(p: *const i8) -> __m256 {
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast())))
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m256) {
            _mm256_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m256, b: __m256) -> __m256 {
            _mm256_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: __m256, b: __m256) -> __m256 {
            _mm256_sub_ps(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m256, b: __m256) -> __m256 {
            _mm256_mul_ps(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m256, b: __m256) -> __m256 {
            _mm256_div_ps(a, b)
        }
        #[inline(always)]
        unsafe fn max(a: __m256, b: __m256) -> __m256 {
            _mm256_max_ps(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: __m256, b: __m256) -> __m256 {
            _mm256_min_ps(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m256, b: __m256, c: __m256) -> __m256 {
            _mm256_fmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn flip_sign_if_odd(v: __m256, t: __m256) -> __m256 {
            _mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_slli_epi32::<31>(_mm256_castps_si256(t))))
        }
        #[inline(always)]
        unsafe fn scale_pow2(v: __m256, t: __m256) -> __m256 {
            let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_castps_si256(t), _mm256_set1_epi32(127)));
            _mm256_mul_ps(v, _mm256_castsi256_ps(e))
        }
        #[inline(always)]
        unsafe fn sum(v: __m256) -> f32 {
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            a.iter().sum()
        }
    }
}
#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Avx512};

/// Plain arrays: the compiler maps them to the baseline vectors of the target (NEON on aarch64, SSE2 on x86-64).
#[derive(Clone, Copy)]
pub struct Portable;

#[inline(always)]
fn zip(a: [f32; 8], b: [f32; 8], f: impl Fn(f32, f32) -> f32) -> [f32; 8] {
    std::array::from_fn(|i| f(a[i], b[i]))
}

impl Simd for Portable {
    const L: usize = 8;
    const MR: usize = 4;
    type V = [f32; 8];
    #[inline(always)]
    unsafe fn splat(x: f32) -> [f32; 8] {
        [x; 8]
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> [f32; 8] {
        p.cast::<[f32; 8]>().read_unaligned()
    }
    #[inline(always)]
    unsafe fn load_f16(p: *const u16) -> [f32; 8] {
        std::array::from_fn(|i| f16_to_f32(*p.add(i)))
    }
    #[inline(always)]
    unsafe fn load_i8(p: *const i8) -> [f32; 8] {
        std::array::from_fn(|i| *p.add(i) as f32)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: [f32; 8]) {
        p.cast::<[f32; 8]>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn add(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| x + y)
    }
    #[inline(always)]
    unsafe fn sub(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| x - y)
    }
    #[inline(always)]
    unsafe fn mul(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| x * y)
    }
    #[inline(always)]
    unsafe fn div(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| x / y)
    }
    #[inline(always)]
    unsafe fn max(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| if x > y { x } else { y })
    }
    #[inline(always)]
    unsafe fn min(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |x, y| if x < y { x } else { y })
    }
    #[inline(always)]
    unsafe fn fma(a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
        // A fused operation only where it is one instruction; elsewhere `mul_add` is a slow library call.
        #[cfg(target_arch = "aarch64")]
        return std::array::from_fn(|i| a[i].mul_add(b[i], c[i]));
        #[cfg(not(target_arch = "aarch64"))]
        std::array::from_fn(|i| a[i] * b[i] + c[i])
    }
    #[inline(always)]
    unsafe fn flip_sign_if_odd(v: [f32; 8], t: [f32; 8]) -> [f32; 8] {
        zip(v, t, |x, y| f32::from_bits(x.to_bits() ^ (y.to_bits() << 31)))
    }
    #[inline(always)]
    unsafe fn scale_pow2(v: [f32; 8], t: [f32; 8]) -> [f32; 8] {
        zip(v, t, |x, y| x * f32::from_bits(y.to_bits().wrapping_add(127) << 23))
    }
    #[inline(always)]
    unsafe fn sum(v: [f32; 8]) -> f32 {
        v.iter().sum()
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let magnitude = (h & 0x7fff) as u32;
    let v = if magnitude >= 0x7c00 {
        f32::from_bits((magnitude << 13) | 0x7f80_0000) // inf, nan
    } else if magnitude >= 0x0400 {
        f32::from_bits((magnitude << 13) + ((127 - 15) << 23))
    } else {
        magnitude as f32 * (1.0 / 16_777_216.0) // subnormal: units of 2^-24
    };
    f32::from_bits(v.to_bits() | sign)
}

/// `dispatch!(pub unsafe fn name(a: T, ...) = body);` defines `name`, which runs `body::<S>` for the CPU's instruction set.
macro_rules! dispatch {
    ($vis:vis unsafe fn $name:ident($($a:ident: $t:ty),* $(,)?) = $body:ident) => {
        #[allow(clippy::too_many_arguments)]
        $vis unsafe fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx2,fma,f16c")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512($($a: $t),*) { $body::<$crate::donglao_rt::simd::Avx512>($($a),*) }
                #[target_feature(enable = "avx2,fma,f16c")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2($($a: $t),*) { $body::<$crate::donglao_rt::simd::Avx2>($($a),*) }
                match $crate::donglao_rt::simd::isa() {
                    $crate::donglao_rt::simd::Isa::Avx512 => return avx512($($a),*),
                    $crate::donglao_rt::simd::Isa::Avx2 => return avx2($($a),*),
                    $crate::donglao_rt::simd::Isa::Portable => {}
                }
            }
            $body::<$crate::donglao_rt::simd::Portable>($($a),*)
        }
    };
}
pub(crate) use dispatch;

const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to the nearest integer and leaves that integer in the low bits

/// sin(x), absolute error about 1e-7 for |x| up to about 1e5: reduction by pi, then an odd polynomial of degree 9.
#[inline(always)]
pub unsafe fn sin<S: Simd>(x: S::V) -> S::V {
    let t = S::fma(x, S::splat(std::f32::consts::FRAC_1_PI), S::splat(ROUND));
    let q = S::sub(t, S::splat(ROUND));
    let r = S::sub(x, S::mul(q, S::splat(3.140625)));
    let r = S::sub(r, S::mul(q, S::splat(9.675_026e-4)));
    let r = S::sub(r, S::mul(q, S::splat(1.509_958e-7)));
    let r2 = S::mul(r, r);
    let p = S::fma(S::splat(2.604_204_6e-6), r2, S::splat(-1.980_854_1e-4));
    let p = S::fma(p, r2, S::splat(8.333_044e-3));
    let p = S::fma(p, r2, S::splat(-0.166_666_58));
    S::flip_sign_if_odd(S::fma(S::mul(r, r2), p, r), t)
}

/// e^x, relative error about 1e-7; inputs are clamped to the range of normal floats.
#[inline(always)]
pub unsafe fn exp<S: Simd>(x: S::V) -> S::V {
    let x = S::min(S::max(x, S::splat(-87.0)), S::splat(88.0));
    let t = S::fma(x, S::splat(std::f32::consts::LOG2_E), S::splat(ROUND));
    let n = S::sub(t, S::splat(ROUND));
    let r = S::sub(x, S::mul(n, S::splat(0.693_359_4)));
    let r = S::sub(r, S::mul(n, S::splat(-2.121_944_4e-4)));
    let p = S::fma(S::splat(1.987_569_1e-4), r, S::splat(1.398_2e-3));
    let p = S::fma(p, r, S::splat(8.333_452e-3));
    let p = S::fma(p, r, S::splat(4.166_579_6e-2));
    let p = S::fma(p, r, S::splat(0.166_666_65));
    let p = S::fma(p, r, S::splat(0.5));
    let one = S::splat(1.0);
    S::scale_pow2(S::fma(p, S::mul(r, r), S::add(r, one)), t)
}

#[inline(always)]
unsafe fn gelu_body<S: Simd>(p: *mut f32, n: usize) {
    // x * (1 + erf(x / sqrt 2)) / 2 with erf from Abramowitz & Stegun 7.1.26 (absolute error 1.5e-7)
    let (one, zero) = (S::splat(1.0), S::splat(0.0));
    for i in (0..n).step_by(S::L) {
        let x = S::load(p.add(i));
        let a = S::mul(S::max(x, S::sub(zero, x)), S::splat(std::f32::consts::FRAC_1_SQRT_2));
        let t = S::div(one, S::fma(a, S::splat(0.327_591_1), one));
        let q = S::fma(S::splat(1.061_405_4), t, S::splat(-1.453_152));
        let q = S::fma(q, t, S::splat(1.421_413_7));
        let q = S::fma(q, t, S::splat(-0.284_496_72));
        let q = S::mul(S::fma(q, t, S::splat(0.254_829_6)), t);
        // gelu(x) = max(x, 0) - |x| * erfc(|x| / sqrt 2) / 2
        let erfc = S::mul(q, exp::<S>(S::sub(zero, S::mul(a, a))));
        let tail = S::mul(S::mul(a, S::splat(std::f32::consts::FRAC_1_SQRT_2)), erfc);
        S::store(p.add(i), S::sub(S::max(x, zero), tail));
    }
}
dispatch!(unsafe fn gelu_raw(p: *mut f32, n: usize) = gelu_body);

#[inline(always)]
unsafe fn silu_body<S: Simd>(p: *mut f32, n: usize) {
    let one = S::splat(1.0);
    for i in (0..n).step_by(S::L) {
        let x = S::load(p.add(i));
        S::store(p.add(i), S::div(x, S::add(one, exp::<S>(S::sub(S::splat(0.0), x)))));
    }
}
dispatch!(unsafe fn silu_raw(p: *mut f32, n: usize) = silu_body);

#[inline(always)]
unsafe fn layer_norm_body<S: Simd>(x: *const f32, y: *mut f32, g: *const f32, b: *const f32, n: usize, eps: f32) {
    let mut s = S::splat(0.0);
    for i in (0..n).step_by(S::L) {
        s = S::add(s, S::load(x.add(i)));
    }
    let mean = S::splat(S::sum(s) / n as f32);
    let mut v = S::splat(0.0);
    for i in (0..n).step_by(S::L) {
        let d = S::sub(S::load(x.add(i)), mean);
        v = S::fma(d, d, v);
    }
    let inv = S::splat(1.0 / (S::sum(v) / n as f32 + eps).sqrt());
    for i in (0..n).step_by(S::L) {
        let u = S::mul(S::sub(S::load(x.add(i)), mean), inv);
        S::store(
            y.add(i),
            if g.is_null() {
                u
            } else {
                S::fma(u, S::load(g.add(i)), S::load(b.add(i)))
            },
        );
    }
}
dispatch!(unsafe fn layer_norm_raw(x: *const f32, y: *mut f32, g: *const f32, b: *const f32, n: usize, eps: f32) = layer_norm_body);

#[inline(always)]
unsafe fn attend_body<S: Simd>(q: *const f32, k: *const f32, v: *const f32, n: usize, d: usize, p: *mut f32, out: *mut f32) {
    let mut top = f32::NEG_INFINITY;
    for t in 0..n {
        let mut s = S::splat(0.0);
        for i in (0..d).step_by(S::L) {
            s = S::fma(S::load(q.add(i)), S::load(k.add(t * d + i)), s);
        }
        *p.add(t) = S::sum(s);
        top = top.max(*p.add(t));
    }
    // softmax; `p` has room for a whole number of vectors
    let padded = n.next_multiple_of(S::L);
    for t in n..padded {
        *p.add(t) = f32::NEG_INFINITY;
    }
    let mut total = 0.0;
    for t in (0..padded).step_by(S::L) {
        S::store(p.add(t), exp::<S>(S::sub(S::load(p.add(t)), S::splat(top))));
    }
    for t in 0..n {
        total += *p.add(t);
    }
    let inv = 1.0 / total;
    for i in (0..d).step_by(S::L) {
        let mut s = S::splat(0.0);
        for t in 0..n {
            s = S::fma(S::splat(*p.add(t)), S::load(v.add(t * d + i)), s);
        }
        S::store(out.add(i), S::mul(s, S::splat(inv)));
    }
}
dispatch!(unsafe fn attend_raw(q: *const f32, k: *const f32, v: *const f32, n: usize, d: usize, p: *mut f32, out: *mut f32) = attend_body);

fn check(n: usize) {
    assert!(n % 16 == 0, "vector kernels work on multiples of 16 values, got {n}");
}

pub fn gelu(x: &mut [f32]) {
    check(x.len());
    // SAFETY: `isa` only returns supported sets; the length is a multiple of the vector size.
    unsafe { gelu_raw(x.as_mut_ptr(), x.len()) }
}

pub fn silu(x: &mut [f32]) {
    check(x.len());
    // SAFETY: as in `gelu`.
    unsafe { silu_raw(x.as_mut_ptr(), x.len()) }
}

/// `y = norm(x) * gain + bias`, or `norm(x)` without an affine part.
pub fn layer_norm(x: &[f32], y: &mut [f32], affine: Option<(&[f32], &[f32])>, eps: f32) {
    let n = x.len();
    check(n);
    assert_eq!(y.len(), n);
    let (g, b) = match affine {
        Some((g, b)) => {
            assert!(g.len() == n && b.len() == n);
            (g.as_ptr(), b.as_ptr())
        }
        None => (std::ptr::null(), std::ptr::null()),
    };
    // SAFETY: all slices have `n` values, checked above.
    unsafe { layer_norm_raw(x.as_ptr(), y.as_mut_ptr(), g, b, n, eps) }
}

/// One query over `n = scratch.len() - 16` keys: `out = softmax(k q) v`. `k` and `v` are `[n, d]`.
pub fn attend(q: &[f32], k: &[f32], v: &[f32], scratch: &mut [f32], out: &mut [f32]) {
    let (d, n) = (q.len(), scratch.len() - 16);
    check(d);
    assert!(n > 0 && k.len() == n * d && v.len() == n * d && out.len() == d);
    // SAFETY: lengths checked above; `scratch` has 16 spare values for the padded softmax.
    unsafe { attend_raw(q.as_ptr(), k.as_ptr(), v.as_ptr(), n, d, scratch.as_mut_ptr(), out.as_mut_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(always)]
    unsafe fn sin_body<S: Simd>(p: *mut f32, n: usize) {
        for i in (0..n).step_by(S::L) {
            S::store(p.add(i), sin::<S>(S::load(p.add(i))));
        }
    }
    dispatch!(unsafe fn sin_raw(p: *mut f32, n: usize) = sin_body);
    #[inline(always)]
    unsafe fn exp_body<S: Simd>(p: *mut f32, n: usize) {
        for i in (0..n).step_by(S::L) {
            S::store(p.add(i), exp::<S>(S::load(p.add(i))));
        }
    }
    dispatch!(unsafe fn exp_raw(p: *mut f32, n: usize) = exp_body);

    fn grid(lo: f32, hi: f32) -> Vec<f32> {
        (0..65536).map(|i| lo + (hi - lo) * i as f32 / 65535.0).collect()
    }

    #[test]
    fn functions_match_libm() {
        let x = grid(-3000.0, 3000.0);
        let mut y = x.clone();
        unsafe { sin_raw(y.as_mut_ptr(), y.len()) };
        for (x, y) in x.iter().zip(&y) {
            assert!((y - (*x as f64).sin() as f32).abs() < 5e-7, "sin {x}: {y}");
        }
        let x = grid(-80.0, 80.0);
        let mut y = x.clone();
        unsafe { exp_raw(y.as_mut_ptr(), y.len()) };
        for (x, y) in x.iter().zip(&y) {
            assert!((y / (*x as f64).exp() as f32 - 1.0).abs() < 5e-7, "exp {x}: {y}");
        }
        let x = grid(-12.0, 12.0);
        let mut y = x.clone();
        silu(&mut y);
        for (x, y) in x.iter().zip(&y) {
            assert!((y - x / (1.0 + (-x).exp())).abs() < 2e-6, "silu {x}: {y}");
        }
        let mut z = vec![0.0f32, 1.0, -1.0, 0.5, -0.5, 3.0, -3.0, 9.0];
        z.resize(16, 0.0);
        gelu(&mut z);
        for (y, want) in z.iter().zip([
            0.0,
            0.841_344_75,
            -0.158_655_25,
            0.345_731_23,
            -0.154_268_77,
            2.995_950_3,
            -0.004_049_694,
            9.0,
        ]) {
            assert!((y - want).abs() < 1e-6, "gelu {y} {want}");
        }
    }

    #[test]
    fn half_floats() {
        for (h, f) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0x3555, 0.333_251_95),
            (0x8000, -0.0),
        ] {
            assert_eq!(f16_to_f32(h).to_bits(), f32::to_bits(f));
        }
        assert!(f16_to_f32(0x7e00).is_nan() && f16_to_f32(0x7c00) == f32::INFINITY);
    }
}
