//! The layers after the feature transformer, in integers, with vector code for AVX-512 VNNI and
//! AVX2 and a portable version that defines what they compute.
//!
//! | step      | computes                                                                  |
//! |-----------|---------------------------------------------------------------------------|
//! | transform | `x[i] = (clamp(a[i], 0, 255) · clamp(a[i + 256], 0, 255) + 256) >> 9` per side, `a` the sum of its piece and threat parts |
//! | layer 2   | `h2[j] = clamp((b2[j] + Σ x[k] · w2[j][k]) >> 7, 0, 127)`, 512 → 16       |
//! | layer 3   | `h3[j] = clamp((b3[j] + Σ h2[k] · w3[j][k]) >> 6, 0, 127)`, 16 → 32       |
//! | output    | `b4 + Σ h3[k] · w4[k]`                                                    |

use super::{HALF, L1, L2, L3, Stack, l2_index, l3_index};

/// The input of the first hidden layer: both sides' transformed accumulators.
#[repr(C, align(64))]
pub(crate) struct Input(pub [u8; L1]);

#[inline(always)]
fn clip(v: i32) -> u8 {
    v.clamp(0, 127) as u8
}

/// The portable transform, which the vector versions must match exactly. The two parts of the
/// accumulator are added as 16-bit numbers that wrap, as every sum of the first layer does.
#[allow(dead_code)]
pub(crate) fn transform_scalar(pieces: &[i16; L1], threats: &[i16; L1], out: &mut [u8; HALF]) {
    for i in 0..HALF {
        let a = i32::from(pieces[i].wrapping_add(threats[i])).clamp(0, 255);
        let b = i32::from(pieces[i + HALF].wrapping_add(threats[i + HALF])).clamp(0, 255);
        out[i] = ((a * b + 256) >> 9) as u8;
    }
}

/// The portable layer stack, which the vector versions must match exactly.
#[allow(dead_code)]
pub(crate) fn propagate_scalar(stack: &Stack, x: &Input) -> i32 {
    let mut h2 = [0u8; L2];
    for (j, out) in h2.iter_mut().enumerate() {
        let mut sum = stack.l2_bias[j];
        for k in 0..L1 {
            sum += i32::from(x.0[k]) * i32::from(stack.l2_weights[l2_index(j, k)]);
        }
        *out = clip(sum >> 7);
    }
    let mut h3 = [0u8; L3];
    for (j, out) in h3.iter_mut().enumerate() {
        let mut sum = stack.l3_bias[j];
        for (k, &h) in h2.iter().enumerate() {
            sum += i32::from(h) * i32::from(stack.l3_weights[l3_index(j, k)]);
        }
        *out = clip(sum >> 6);
    }
    output_layer(stack, &h3)
}

#[inline(always)]
fn output_layer(stack: &Stack, h3: &[u8; L3]) -> i32 {
    let products = h3.iter().zip(&stack.l4_weights).map(|(&h, &w)| i32::from(h) * i32::from(w));
    stack.l4_bias + products.sum::<i32>()
}

/// Adds the two parts of one side's accumulator, clips and multiplies them into its half of the
/// input.
#[inline(always)]
pub(crate) fn transform(pieces: &[i16; L1], threats: &[i16; L1], out: &mut [u8; HALF]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        // SAFETY: this is only compiled where the CPU has AVX-512 BW.
        unsafe { avx512::transform(pieces, threats, out) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
    {
        // SAFETY: this is only compiled where the CPU has AVX2.
        unsafe { avx2::transform(pieces, threats, out) }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        any(target_feature = "avx2", target_feature = "avx512bw")
    )))]
    transform_scalar(pieces, threats, out)
}

/// The layer stack from the joined input to the output.
#[inline(always)]
pub(crate) fn propagate(stack: &Stack, x: &Input) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vnni"))]
    {
        // SAFETY: this is only compiled where the CPU has AVX-512 BW and VNNI.
        unsafe { avx512::propagate(stack, x) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512bw", target_feature = "avx512vnni"))
    ))]
    {
        // SAFETY: this is only compiled where the CPU has AVX2.
        unsafe { avx2::propagate(stack, x) }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        any(
            target_feature = "avx2",
            all(target_feature = "avx512bw", target_feature = "avx512vnni")
        )
    )))]
    propagate_scalar(stack, x)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
mod avx512 {
    use core::arch::x86_64::*;

    use super::super::{HALF, L1};
    #[cfg(target_feature = "avx512vnni")]
    use super::super::{L2, L3, Stack};
    #[cfg(target_feature = "avx512vnni")]
    use super::{Input, output_layer};

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) fn transform(pieces: &[i16; L1], threats: &[i16; L1], out: &mut [u8; HALF]) {
        let zero = _mm512_setzero_si512();
        let max = _mm512_set1_epi16(255);
        for i in (0..HALF).step_by(32) {
            // SAFETY: i + 32 <= HALF, so the loads stay inside both arrays (HALF + i + 32 <= L1)
            // and the 32-byte store stays inside `out`.
            unsafe {
                let (p, t) = (pieces.as_ptr(), threats.as_ptr());
                let a = _mm512_add_epi16(
                    _mm512_loadu_si512(p.add(i).cast()),
                    _mm512_loadu_si512(t.add(i).cast()),
                );
                let b = _mm512_add_epi16(
                    _mm512_loadu_si512(p.add(HALF + i).cast()),
                    _mm512_loadu_si512(t.add(HALF + i).cast()),
                );
                let a = _mm512_min_epi16(_mm512_max_epi16(a, zero), max);
                let b = _mm512_min_epi16(_mm512_max_epi16(b, zero), max);
                // (a · 64 · b + 2^14) >> 15 = (a · b + 256) >> 9, the product rounded.
                let p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(a), b);
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), _mm512_cvtepi16_epi8(p));
            }
        }
    }

    #[cfg(target_feature = "avx512vnni")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) fn propagate(stack: &Stack, x: &Input) -> i32 {
        let input = |c: usize| -> __m512i {
            // SAFETY: c < L1 / 4, so the four bytes are inside the input.
            let word = unsafe { x.0.as_ptr().add(c * 4).cast::<i32>().read_unaligned() };
            _mm512_set1_epi32(word)
        };
        let l2 = |c: usize| -> __m512i {
            // SAFETY: c < L1 / 4 and the weights hold L1 / 4 groups of 64 bytes; the stack is
            // aligned to 64 bytes and these weights come first, so the load is aligned.
            unsafe { _mm512_load_si512(stack.l2_weights.as_ptr().add(c * 64).cast()) }
        };
        let mut acc = [_mm512_setzero_si512(); 4];
        for c in (0..L1 / 4).step_by(4) {
            acc[0] = _mm512_dpbusd_epi32(acc[0], input(c), l2(c));
            acc[1] = _mm512_dpbusd_epi32(acc[1], input(c + 1), l2(c + 1));
            acc[2] = _mm512_dpbusd_epi32(acc[2], input(c + 2), l2(c + 2));
            acc[3] = _mm512_dpbusd_epi32(acc[3], input(c + 3), l2(c + 3));
        }
        let sum =
            _mm512_add_epi32(_mm512_add_epi32(acc[0], acc[1]), _mm512_add_epi32(acc[2], acc[3]));
        // SAFETY: the bias holds exactly 16 values.
        let bias = unsafe { _mm512_loadu_si512(stack.l2_bias.as_ptr().cast()) };
        let s = _mm512_srai_epi32::<7>(_mm512_add_epi32(sum, bias));
        let s =
            _mm512_min_epi32(_mm512_max_epi32(s, _mm512_setzero_si512()), _mm512_set1_epi32(127));
        let mut h2 = [0u8; L2];
        // SAFETY: the 16 bytes fit `h2` exactly.
        unsafe { _mm_storeu_si128(h2.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(s)) };

        let mut lo = _mm512_setzero_si512();
        let mut hi = _mm512_setzero_si512();
        for c in 0..L2 / 4 {
            let word = i32::from_le_bytes([h2[c * 4], h2[c * 4 + 1], h2[c * 4 + 2], h2[c * 4 + 3]]);
            let xv = _mm512_set1_epi32(word);
            // SAFETY: c < 4 and the weights hold 4 groups of 128 bytes.
            let (w0, w1) = unsafe {
                let base = stack.l3_weights.as_ptr().add(c * 128);
                (_mm512_loadu_si512(base.cast()), _mm512_loadu_si512(base.add(64).cast()))
            };
            lo = _mm512_dpbusd_epi32(lo, xv, w0);
            hi = _mm512_dpbusd_epi32(hi, xv, w1);
        }
        let zero = _mm512_setzero_si512();
        let max = _mm512_set1_epi32(127);
        // SAFETY: the bias holds 32 values.
        let (b0, b1) = unsafe {
            (
                _mm512_loadu_si512(stack.l3_bias.as_ptr().cast()),
                _mm512_loadu_si512(stack.l3_bias.as_ptr().add(16).cast()),
            )
        };
        let lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(lo, b0)), zero),
            max,
        );
        let hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(hi, b1)), zero),
            max,
        );
        let mut h3 = [0u8; L3];
        // SAFETY: two stores of 16 bytes fill `h3` exactly.
        unsafe {
            _mm_storeu_si128(h3.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(lo));
            _mm_storeu_si128(h3.as_mut_ptr().add(16).cast(), _mm512_cvtepi32_epi8(hi));
        }
        output_layer(stack, &h3)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(dead_code)]
mod avx2 {
    use core::arch::x86_64::*;

    use super::super::{HALF, L1, L2, L3, Stack};
    use super::{Input, clip, output_layer};

    #[target_feature(enable = "avx2")]
    pub(super) fn transform(pieces: &[i16; L1], threats: &[i16; L1], out: &mut [u8; HALF]) {
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi16(255);
        for i in (0..HALF).step_by(32) {
            // SAFETY: i + 32 <= HALF, so the loads stay inside both arrays and the 32-byte
            // store inside `out`.
            unsafe {
                let (p, t) = (pieces.as_ptr(), threats.as_ptr());
                let load = |k: usize| {
                    _mm256_add_epi16(
                        _mm256_loadu_si256(p.add(k).cast()),
                        _mm256_loadu_si256(t.add(k).cast()),
                    )
                };
                let a0 = load(i);
                let a1 = load(i + 16);
                let b0 = load(HALF + i);
                let b1 = load(HALF + i + 16);
                let c = |v| _mm256_min_epi16(_mm256_max_epi16(v, zero), max);
                // (a · 64 · b + 2^14) >> 15 = (a · b + 256) >> 9, the product rounded.
                let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(c(a0)), c(b0));
                let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(c(a1)), c(b1));
                let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(p0, p1));
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), packed);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn propagate(stack: &Stack, x: &Input) -> i32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); 4];
        for c in (0..L1 / 4).step_by(2) {
            for (n, cc) in [c, c + 1].into_iter().enumerate() {
                // SAFETY: cc < L1 / 4: the four input bytes and the 64 bytes of weights are
                // inside their arrays.
                let (xv, w0, w1) = unsafe {
                    let word = x.0.as_ptr().add(cc * 4).cast::<i32>().read_unaligned();
                    let base = stack.l2_weights.as_ptr().add(cc * 64);
                    (
                        _mm256_set1_epi32(word),
                        _mm256_loadu_si256(base.cast()),
                        _mm256_loadu_si256(base.add(32).cast()),
                    )
                };
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w0), ones);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w1), ones);
                acc[2 * n] = _mm256_add_epi32(acc[2 * n], d0);
                acc[2 * n + 1] = _mm256_add_epi32(acc[2 * n + 1], d1);
            }
        }
        let lo = _mm256_add_epi32(acc[0], acc[2]);
        let hi = _mm256_add_epi32(acc[1], acc[3]);
        let mut sums = [0i32; L2];
        // SAFETY: two stores of eight values fill `sums` exactly.
        unsafe {
            _mm256_storeu_si256(sums.as_mut_ptr().cast(), lo);
            _mm256_storeu_si256(sums.as_mut_ptr().add(8).cast(), hi);
        }
        let mut h2 = [0u8; L2];
        for j in 0..L2 {
            h2[j] = clip((sums[j] + stack.l2_bias[j]) >> 7);
        }
        let mut acc3 = [_mm256_setzero_si256(); 4];
        for c in 0..L2 / 4 {
            let word = i32::from_le_bytes([h2[c * 4], h2[c * 4 + 1], h2[c * 4 + 2], h2[c * 4 + 3]]);
            let xv = _mm256_set1_epi32(word);
            for (q, a) in acc3.iter_mut().enumerate() {
                // SAFETY: c < 4 and q < 4: the 32 bytes are inside the 512 bytes of weights.
                let w = unsafe {
                    _mm256_loadu_si256(stack.l3_weights.as_ptr().add(c * 128 + q * 32).cast())
                };
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w), ones));
            }
        }
        let mut sums3 = [0i32; L3];
        for (q, a) in acc3.iter().enumerate() {
            // SAFETY: q < 4: each store writes eight values inside `sums3`.
            unsafe { _mm256_storeu_si256(sums3.as_mut_ptr().add(q * 8).cast(), *a) };
        }
        let mut h3 = [0u8; L3];
        for j in 0..L3 {
            h3[j] = clip((sums3[j] + stack.l3_bias[j]) >> 6);
        }
        output_layer(stack, &h3)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Network;
    use super::*;

    #[test]
    fn vector_code_matches_the_portable_code() {
        let net = Network::randomized(11);
        let mut state = 1u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for _ in 0..200 {
            let (mut pieces, mut threats) = ([0i16; L1], [0i16; L1]);
            for v in pieces.iter_mut().chain(threats.iter_mut()) {
                *v = (next() % 400) as i16 - 200;
            }
            let (mut a, mut b) = ([0u8; HALF], [0u8; HALF]);
            transform(&pieces, &threats, &mut a);
            transform_scalar(&pieces, &threats, &mut b);
            assert_eq!(a, b);
            let mut x = Input([0; L1]);
            for v in x.0.iter_mut() {
                *v = (next() % 128) as u8;
            }
            for stack in &net.stacks {
                assert_eq!(propagate(stack, &x), propagate_scalar(stack, &x));
            }
        }
    }
}
