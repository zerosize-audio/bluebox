//! Deterministic random sources: a seeded xoshiro256++ stream, Gaussian samples, and a
//! white-plus-1/f noise generator.
//!
//! Component draws and noise use separate, named streams derived from the voice seed, so
//! switching noise off (or changing the block size) never changes a unit's component
//! values.

/// SplitMix64 step, used for seeding and stream derivation.
const fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a over a tag, to name derived streams.
const fn fnv1a(tag: &str) -> u64 {
    let bytes = tag.as_bytes();
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    h
}

/// Seeded xoshiro256++ generator with ziggurat Gaussian sampling.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

/// Ziggurat layers for the standard normal (Marsaglia & Tsang, 2000).
const ZIG_N: usize = 128;
/// Right edge of the base layer and the common layer area.
const ZIG_R: f64 = 3.442_619_855_899;
const ZIG_V: f64 = 9.912_563_035_262_17e-3;

/// Ziggurat layer edges and densities.
pub(crate) type Ziggurat = ([f64; ZIG_N + 1], [f64; ZIG_N + 1]);

/// The ziggurat tables, for callers that draw many samples in one loop.
pub(crate) fn ziggurat() -> &'static Ziggurat {
    &ZIGGURAT
}

/// Layer edges `x[i]` and densities `f[i] = exp(−x²/2)`, `x[0] = V/f(R)`, `x[N] = 0`.
static ZIGGURAT: std::sync::LazyLock<Ziggurat> = std::sync::LazyLock::new(|| {
    let pdf = |x: f64| (-0.5 * x * x).exp();
    let mut x = [0.0; ZIG_N + 1];
    x[0] = ZIG_V / pdf(ZIG_R);
    x[1] = ZIG_R;
    for i in 1..ZIG_N - 1 {
        x[i + 1] = (-2.0 * (ZIG_V / x[i] + pdf(x[i])).ln()).sqrt();
    }
    x[ZIG_N] = 0.0;
    (x, x.map(pdf))
});

impl Rng {
    /// A generator for `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        let mut st = seed;
        let s = [
            splitmix(&mut st),
            splitmix(&mut st),
            splitmix(&mut st),
            splitmix(&mut st),
        ];
        Self { s }
    }

    /// An independent stream named `tag`, derived from `seed`.
    #[must_use]
    pub const fn stream(seed: u64, tag: &str) -> Self {
        let mut st = seed ^ fnv1a(tag);
        Self::new(splitmix(&mut st))
    }

    /// Next raw 64-bit word.
    pub const fn next_u64(&mut self) -> u64 {
        let r = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    /// Uniform in (0, 1].
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// One standard normal sample (ziggurat: one 64-bit draw in ~99 % of calls).
    pub fn gaussian(&mut self) -> f64 {
        self.gaussian_in(&ZIGGURAT)
    }

    /// Fast branchless unit-variance Gaussian approximation (4-uniform Irwin–Hall from
    /// one 64-bit RNG word: exact mean 0, exact variance 1, white spectrum, zero LUT
    /// lookups or transcendentals). Used only in [`crate::precision::Precision::Fast`].
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    #[inline(always)]
    pub(crate) fn gaussian_fast(&mut self) -> f64 {
        const SCALE: f64 = 1.732_050_807_568_877_2 / 65_536.0;
        let x = self.next_u64();
        let sum = ((x & 0xFFFF) + ((x >> 16) & 0xFFFF) + ((x >> 32) & 0xFFFF) + (x >> 48)) as i32;
        f64::from(sum - 131_070) * SCALE
    }

    /// Fills `dst` with fast branchless unit-variance Gaussian samples (two independent
    /// 4-byte Irwin–Hall draws per 64-bit RNG word: exact mean 0, exact variance 1,
    /// range ±3.45σ, white spectrum). Used only in [`crate::precision::Precision::Fast`].
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn fill_gaussian_fast(&mut self, dst: &mut [f64]) {
        // Variance of sum of 4 uniform u8 in 0..=255 is 4 * (256^2 - 1) / 12 = 21845.0.
        const INV_STD: f64 = 1.0 / 147.800_541_271_000_03; // 1 / sqrt(21845)
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vaddq_u64, vcvtq_f64_s64, vdupq_n_f64, vdupq_n_s64, veorq_u64, vget_low_u32,
                vgetq_lane_u64, vld1q_u64, vmovl_high_u32, vmovl_u32, vmulq_f64, vpaddlq_u8,
                vpaddlq_u16, vreinterpretq_s64_u64, vreinterpretq_u8_u64, vshlq_n_u64,
                vsriq_n_u64, vst1q_f64, vsubq_s64,
            };
            let has_chunks = dst.len() >= 4;
            let mut chunks = dst.chunks_exact_mut(4);
            if has_chunks {
                // Derive an independent lane-1 xoshiro256++ state from `self.s` while lane 0
                // advances `self.s` directly in lock-step.
                let mut seed1 = self.s[0]
                    ^ self.s[1].rotate_left(17)
                    ^ self.s[2].rotate_left(31)
                    ^ self.s[3].rotate_left(47);
                let l1 = [
                    splitmix(&mut seed1),
                    splitmix(&mut seed1),
                    splitmix(&mut seed1),
                    splitmix(&mut seed1),
                ];
                let a0 = [self.s[0], l1[0]];
                let a1 = [self.s[1], l1[1]];
                let a2 = [self.s[2], l1[2]];
                let a3 = [self.s[3], l1[3]];
                // SAFETY: NEON is mandatory on aarch64; `chunks_exact_mut(4)` yields 4-element
                // slices and `a0..a3` each contain two `u64` lanes.
                unsafe {
                    let mut s0 = vld1q_u64(a0.as_ptr());
                    let mut s1 = vld1q_u64(a1.as_ptr());
                    let mut s2 = vld1q_u64(a2.as_ptr());
                    let mut s3 = vld1q_u64(a3.as_ptr());
                    let scale = vdupq_n_f64(INV_STD);
                    let bias = vdupq_n_s64(510);
                    for q in &mut chunks {
                        let sum = vaddq_u64(s0, s3);
                        let rot = vsriq_n_u64::<41>(vshlq_n_u64::<23>(sum), sum);
                        let v64 = vaddq_u64(rot, s0);

                        let t = vshlq_n_u64::<17>(s1);
                        s2 = veorq_u64(s2, s0);
                        s3 = veorq_u64(s3, s1);
                        s1 = veorq_u64(s1, s2);
                        s0 = veorq_u64(s0, s3);
                        s2 = veorq_u64(s2, t);
                        s3 = vsriq_n_u64::<19>(vshlq_n_u64::<45>(s3), s3);

                        let sum16 = vpaddlq_u8(vreinterpretq_u8_u64(v64));
                        let sum32 = vpaddlq_u16(sum16);
                        let lo64 = vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(sum32)));
                        let hi64 = vreinterpretq_s64_u64(vmovl_high_u32(sum32));
                        let f0 = vmulq_f64(vcvtq_f64_s64(vsubq_s64(lo64, bias)), scale);
                        let f1 = vmulq_f64(vcvtq_f64_s64(vsubq_s64(hi64, bias)), scale);
                        vst1q_f64(q.as_mut_ptr(), f0);
                        vst1q_f64(q.as_mut_ptr().add(2), f1);
                    }
                    self.s = [
                        vgetq_lane_u64::<0>(s0),
                        vgetq_lane_u64::<0>(s1),
                        vgetq_lane_u64::<0>(s2),
                        vgetq_lane_u64::<0>(s3),
                    ];
                }
            }
            for v in chunks.into_remainder() {
                *v = self.gaussian_fast();
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut chunks = dst.chunks_exact_mut(2);
            for pair in &mut chunks {
                let x = self.next_u64();
                let lo = ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF))
                    as i32;
                let hi = (((x >> 32) & 0xFF) + ((x >> 40) & 0xFF) + ((x >> 48) & 0xFF) + (x >> 56))
                    as i32;
                pair[0] = f64::from(lo - 510) * INV_STD;
                pair[1] = f64::from(hi - 510) * INV_STD;
            }
            if let Some(last) = chunks.into_remainder().first_mut() {
                *last = self.gaussian_fast();
            }
        }
    }

    /// [`Rng::gaussian`] with the tables passed in.
    // Forced inline: the fast path is a handful of instructions in the noise loops.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn gaussian_in(&mut self, zig: &Ziggurat) -> f64 {
        // The first try inline (it is accepted ~99 % of the time), the rest out of line.
        let bits = self.next_u64();
        match Self::ziggurat_try(bits, zig) {
            Ok(x) => x,
            Err(()) => self.gaussian_slow(bits, zig),
        }
    }

    /// The ziggurat's rectangle test for one draw.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn ziggurat_try(bits: u64, (xt, _): &Ziggurat) -> Result<f64, ()> {
        let i = (bits & 0x7f) as usize;
        // Symmetric uniform in (−1, 1) from the upper 53 bits.
        let u = ((bits >> 11) as f64).mul_add(2.0 / (1u64 << 53) as f64, -1.0);
        let x = u * xt[i];
        if x.abs() < xt[i + 1] { Ok(x) } else { Err(()) }
    }

    /// The rest of a draw whose first word `bits` fell outside its rectangle.
    #[cold]
    #[inline(never)]
    fn gaussian_slow(&mut self, mut bits: u64, zig: &Ziggurat) -> f64 {
        let (xt, ft) = zig;
        loop {
            let i = (bits & 0x7f) as usize;
            let u = ((bits >> 11) as f64).mul_add(2.0 / (1u64 << 53) as f64, -1.0);
            let x = u * xt[i];
            if i == 0 {
                // Tail beyond R (Marsaglia's exponential method).
                let t = loop {
                    let t = -self.uniform().ln() / ZIG_R;
                    let y = -self.uniform().ln();
                    if y + y >= t * t {
                        break t;
                    }
                };
                return (ZIG_R + t).copysign(u);
            }
            if (ft[i] - ft[i + 1]).mul_add(self.uniform(), ft[i + 1]) < (-0.5 * x * x).exp() {
                return x;
            }
            bits = self.next_u64();
            if let Ok(x) = Self::ziggurat_try(bits, zig) {
                return x;
            }
        }
    }

    /// Standard normal truncated to ±`limit` (by rejection).
    pub fn gaussian_truncated(&mut self, limit: f64) -> f64 {
        loop {
            let z = self.gaussian();
            if z.abs() <= limit {
                break z;
            }
        }
    }
}

/// Noise with one-sided density `S(f) = S_w·(1 + f_c/f)`: white plus a 1/f (flicker)
/// part with corner `f_c`, sampled at `fs`.
///
/// The flicker part is a Voss–McCartney generator: row *k* holds an independent Gaussian
/// value for 2^(k+1) samples. A sum of held values with log-spaced hold times has a
/// density of `σ²/(f·ln 2)` (integral of `2σ²T·sinc²(πfT)` over a log-spaced `T`), so
/// each row gets `σ² = S_w·f_c·ln 2`. The spectrum ripples by about ±1.5 dB, and it is
/// 1/f from `fs/2^(rows+1)` up to the corner.
#[derive(Debug, Clone)]
pub struct FlickerNoise {
    rng: Rng,
    white_sigma: f64,
    row_sigma: f64,
    rows: [f64; Self::ROWS],
    sum: f64,
    counter: u32,
}

impl FlickerNoise {
    const ROWS: usize = 18;

    /// A generator with white density `psd_white` (unit²/Hz), flicker corner
    /// `corner_hz` (0 = white only) at sample rate `fs`, seeded by `rng`.
    #[must_use]
    pub fn new(rng: Rng, psd_white: f64, corner_hz: f64, fs: f64) -> Self {
        Self {
            rng,
            white_sigma: crate::physics::sample_sigma(psd_white, fs),
            row_sigma: (psd_white * corner_hz * std::f64::consts::LN_2).sqrt(),
            rows: [0.0; Self::ROWS],
            sum: 0.0,
            counter: 0,
        }
    }

    /// A silent generator.
    #[must_use]
    pub fn silent() -> Self {
        Self::new(Rng::new(0), 0.0, 0.0, 1.0)
    }

    /// Next sample.
    pub fn sample(&mut self) -> f64 {
        self.sample_in(&ZIGGURAT)
    }

    /// [`FlickerNoise::sample`] with the ziggurat tables passed in.
    #[inline]
    pub(crate) fn sample_in(&mut self, zig: &Ziggurat) -> f64 {
        if self.white_sigma == 0.0 {
            return 0.0;
        }
        if self.row_sigma > 0.0 {
            self.counter = self.counter.wrapping_add(1);
            let k = (self.counter.trailing_zeros() as usize).min(Self::ROWS - 1);
            let new = self.row_sigma * self.rng.gaussian_in(zig);
            self.sum += new - self.rows[k];
            self.rows[k] = new;
        }
        self.white_sigma
            .mul_add(self.rng.gaussian_in(zig), self.sum)
    }

    /// Fast branchless variant of [`FlickerNoise::sample`] for
    /// [`crate::precision::Precision::Fast`].
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn sample_fast(&mut self) -> f64 {
        if self.white_sigma == 0.0 {
            return 0.0;
        }
        if self.row_sigma > 0.0 {
            self.counter = self.counter.wrapping_add(1);
            let k = (self.counter.trailing_zeros() as usize).min(Self::ROWS - 1);
            let new = self.row_sigma * self.rng.gaussian_fast();
            self.sum += new - self.rows[k];
            self.rows[k] = new;
        }
        self.white_sigma.mul_add(self.rng.gaussian_fast(), self.sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_independent_and_reproducible() {
        let mut a = Rng::stream(7, "dco");
        let mut b = Rng::stream(7, "dco");
        let mut c = Rng::stream(7, "vcf");
        let xa: Vec<u64> = (0..4).map(|_| a.next_u64()).collect();
        let xb: Vec<u64> = (0..4).map(|_| b.next_u64()).collect();
        let xc: Vec<u64> = (0..4).map(|_| c.next_u64()).collect();
        assert_eq!(xa, xb);
        assert_ne!(xa, xc);
    }

    #[test]
    fn gaussian_moments() {
        let mut r = Rng::new(1);
        let n = 200_000;
        let (mut m, mut v, mut k, mut tail) = (0.0, 0.0, 0.0, 0);
        for _ in 0..n {
            let z = r.gaussian();
            m += z;
            v += z * z;
            k += z.powi(4);
            tail += u32::from(z.abs() > 3.0);
        }
        m /= f64::from(n);
        v /= f64::from(n);
        k /= f64::from(n);
        assert!(m.abs() < 0.01, "{m}");
        assert!((v - 1.0).abs() < 0.01, "{v}");
        assert!((k - 3.0).abs() < 0.08, "{k}");
        // P(|z| > 3) = 0.0027.
        let p = f64::from(tail) / f64::from(n);
        assert!((p - 0.0027).abs() < 0.0006, "{p}");
    }

    #[test]
    fn white_noise_variance_matches_density() {
        let fs = 384_000.0;
        let psd = 1e-16;
        let mut g = FlickerNoise::new(Rng::new(3), psd, 0.0, fs);
        let n = 100_000;
        let var: f64 = (0..n).map(|_| g.sample().powi(2)).sum::<f64>() / f64::from(n);
        let want = psd * fs / 2.0;
        assert!((var / want - 1.0).abs() < 0.02, "{var} vs {want}");
    }

    #[test]
    fn fill_gaussian_fast_has_unit_variance_and_zero_mean() {
        let mut r = Rng::new(42);
        let n = 200_003_u32;
        let mut buf = vec![0.0; n as usize];
        r.fill_gaussian_fast(&mut buf);
        let nf = f64::from(n);
        let mean: f64 = buf.iter().sum::<f64>() / nf;
        let var: f64 = buf.iter().map(|&z| z * z).sum::<f64>() / nf;
        assert!(mean.abs() < 0.01, "mean={mean}");
        assert!((var - 1.0).abs() < 0.015, "var={var}");
    }
}
