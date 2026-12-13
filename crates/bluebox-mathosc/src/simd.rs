//! A two-lane f64 vector: NEON on aarch64, plain arrays elsewhere. Only what the
//! evaluation kernel needs. Every operation is lane-wise and fused multiply-adds are
//! fused on every target, so results are bit-identical across the two implementations.
//!
//! The NEON intrinsics are `unsafe` only because they are `#[target_feature]` functions;
//! this module is compiled only when the `neon` feature is statically enabled (it is part
//! of every aarch64 baseline), so every call below is sound.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod imp {
    use core::mem::MaybeUninit;

    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vfmsq_f64, vgetq_lane_f64, vld1q_f64,
        vmaxq_f64, vminq_f64, vmulq_f64, vst1q_f64, vsubq_f64,
    };

    // SAFETY (every `unsafe` block below): NEON is statically enabled, see the module
    // comment; the intrinsics are pure register arithmetic.
    #[derive(Clone, Copy)]
    pub struct F2(float64x2_t);

    impl F2 {
        #[inline]
        pub fn splat(x: f64) -> Self {
            Self(unsafe { vdupq_n_f64(x) })
        }

        /// The first two elements of `s`.
        #[inline]
        pub fn load(s: &[f64]) -> Self {
            assert!(s.len() >= 2);
            // SAFETY: the assertion guarantees two readable, initialised f64 at the
            // pointer; vld1q_f64 has no alignment requirement beyond f64's. NEON is
            // statically enabled (see the module comment).
            Self(unsafe { vld1q_f64(s.as_ptr()) })
        }

        #[inline]
        pub fn new(a: f64, b: f64) -> Self {
            Self::load(&[a, b])
        }

        /// Into the first two elements of `s` (which need not be initialised).
        #[inline]
        pub fn store(self, s: &mut [MaybeUninit<f64>]) {
            assert!(s.len() >= 2);
            // SAFETY: the assertion guarantees two writable f64 slots at the pointer
            // (MaybeUninit<f64> has f64's layout); vst1q_f64 has no alignment requirement
            // beyond f64's. NEON is statically enabled (see the module comment).
            unsafe { vst1q_f64(s.as_mut_ptr().cast::<f64>(), self.0) }
        }

        #[inline]
        pub fn to_array(self) -> [f64; 2] {
            unsafe { [vgetq_lane_f64::<0>(self.0), vgetq_lane_f64::<1>(self.0)] }
        }

        #[inline]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { vaddq_f64(self.0, o.0) })
        }

        #[inline]
        pub fn sub(self, o: Self) -> Self {
            Self(unsafe { vsubq_f64(self.0, o.0) })
        }

        #[inline]
        pub fn mul(self, o: Self) -> Self {
            Self(unsafe { vmulq_f64(self.0, o.0) })
        }

        /// `self + a·b`, fused.
        #[inline]
        pub fn fma(self, a: Self, b: Self) -> Self {
            Self(unsafe { vfmaq_f64(self.0, a.0, b.0) })
        }

        /// `self − a·b`, fused.
        #[inline]
        pub fn fms(self, a: Self, b: Self) -> Self {
            Self(unsafe { vfmsq_f64(self.0, a.0, b.0) })
        }

        /// Lane-wise clamp to `lo..=hi` (`lo ≤ hi`).
        #[inline]
        pub fn clamp(self, lo: Self, hi: Self) -> Self {
            Self(unsafe { vminq_f64(vmaxq_f64(self.0, lo.0), hi.0) })
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
mod imp {
    use core::mem::MaybeUninit;

    #[derive(Clone, Copy)]
    pub struct F2([f64; 2]);

    impl F2 {
        #[inline]
        fn map2(self, o: Self, f: impl Fn(f64, f64) -> f64) -> Self {
            Self([f(self.0[0], o.0[0]), f(self.0[1], o.0[1])])
        }

        #[inline]
        pub fn splat(x: f64) -> Self {
            Self([x, x])
        }

        /// The first two elements of `s`.
        #[inline]
        pub fn load(s: &[f64]) -> Self {
            Self([s[0], s[1]])
        }

        #[inline]
        pub fn new(a: f64, b: f64) -> Self {
            Self([a, b])
        }

        /// Into the first two elements of `s` (which need not be initialised).
        #[inline]
        pub fn store(self, s: &mut [MaybeUninit<f64>]) {
            s[0].write(self.0[0]);
            s[1].write(self.0[1]);
        }

        #[inline]
        pub fn to_array(self) -> [f64; 2] {
            self.0
        }

        #[inline]
        pub fn add(self, o: Self) -> Self {
            self.map2(o, |a, b| a + b)
        }

        #[inline]
        pub fn sub(self, o: Self) -> Self {
            self.map2(o, |a, b| a - b)
        }

        #[inline]
        pub fn mul(self, o: Self) -> Self {
            self.map2(o, |a, b| a * b)
        }

        /// `self + a·b`, fused.
        #[inline]
        pub fn fma(self, a: Self, b: Self) -> Self {
            Self([
                a.0[0].mul_add(b.0[0], self.0[0]),
                a.0[1].mul_add(b.0[1], self.0[1]),
            ])
        }

        /// `self − a·b`, fused.
        #[inline]
        pub fn fms(self, a: Self, b: Self) -> Self {
            Self([
                (-a.0[0]).mul_add(b.0[0], self.0[0]),
                (-a.0[1]).mul_add(b.0[1], self.0[1]),
            ])
        }

        /// Lane-wise clamp to `lo..=hi` (`lo ≤ hi`).
        #[inline]
        pub fn clamp(self, lo: Self, hi: Self) -> Self {
            Self([
                self.0[0].max(lo.0[0]).min(hi.0[0]),
                self.0[1].max(lo.0[1]).min(hi.0[1]),
            ])
        }
    }
}

pub use imp::F2;
