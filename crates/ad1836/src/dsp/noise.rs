//! A seeded Gaussian noise source (xoshiro256++ with a Box–Muller transform), so
//! converter noise is reproducible run to run.

use bluebox_math::Det as _;
/// Seeded white Gaussian noise with unit variance.
#[derive(Debug, Clone)]
pub struct Gaussian {
    s: [u64; 4],
    spare: Option<f64>,
}

const fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Gaussian {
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
        Self { s, spare: None }
    }

    const fn next_u64(&mut self) -> u64 {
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
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// One standard normal sample.
    pub fn sample(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let r = (-2.0 * self.uniform().det_ln()).sqrt();
        let th = std::f64::consts::TAU * self.uniform();
        self.spare = Some(r * th.det_sin());
        r * th.det_cos()
    }

    /// Fast zero-transcendental unit-variance Gaussian approximation (4-uniform
    /// Irwin–Hall from a single xoshiro word: exact mean 0, variance 1, white spectrum).
    #[inline]
    pub fn sample_fast(&mut self) -> f64 {
        const SCALE: f64 = 1.732_050_807_568_877_2 / 65_536.0;
        let x = self.next_u64();
        let a = (x & 0xFFFF) as f64;
        let b = ((x >> 16) & 0xFFFF) as f64;
        let c = ((x >> 32) & 0xFFFF) as f64;
        let d = (x >> 48) as f64;
        ((a + b) + (c + d) - 131_070.0) * SCALE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_variance_and_reproducible() {
        let mut g = Gaussian::new(7);
        let n = 200_000;
        let v: Vec<f64> = (0..n).map(|_| g.sample()).collect();
        let mean = v.iter().sum::<f64>() / f64::from(n);
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.01, "{mean}");
        assert!((var - 1.0).abs() < 0.02, "{var}");
        let mut h = Gaussian::new(7);
        assert_eq!(h.sample().to_bits(), v[0].to_bits());
    }
}
