//! Transcendental functions that give the same bits on every CPU and platform.
//!
//! `f64::exp` and friends call the C runtime's libm. glibc picks its implementation at
//! load time by CPU (FMA and AVX2 variants), and those round differently in the last place,
//! so the same build hashed different audio on two x86-64 Linux machines. These methods
//! call the pure-Rust port of musl's libm instead: one implementation, one result.
//! (`sqrt`, `mul_add` and `powi` are exact or expand to plain arithmetic, so they stay.)

#![no_std]

/// Deterministic transcendental functions, named after the `f64`/`f32` methods they
/// replace with a `det_` prefix.
pub trait Det: Sized {
    /// As the `exp` method, with the same bits everywhere.
    #[must_use]
    fn det_exp(self) -> Self;
    /// As the `exp2` method, with the same bits everywhere.
    #[must_use]
    fn det_exp2(self) -> Self;
    /// As the `exp_m1` method, with the same bits everywhere.
    #[must_use]
    fn det_exp_m1(self) -> Self;
    /// As the `ln` method, with the same bits everywhere.
    #[must_use]
    fn det_ln(self) -> Self;
    /// As the `ln_1p` method, with the same bits everywhere.
    #[must_use]
    fn det_ln_1p(self) -> Self;
    /// As the `log2` method, with the same bits everywhere.
    #[must_use]
    fn det_log2(self) -> Self;
    /// As the `log10` method, with the same bits everywhere.
    #[must_use]
    fn det_log10(self) -> Self;
    /// As the `sin` method, with the same bits everywhere.
    #[must_use]
    fn det_sin(self) -> Self;
    /// As the `cos` method, with the same bits everywhere.
    #[must_use]
    fn det_cos(self) -> Self;
    /// As the `tan` method, with the same bits everywhere.
    #[must_use]
    fn det_tan(self) -> Self;
    /// As the `tanh` method, with the same bits everywhere.
    #[must_use]
    fn det_tanh(self) -> Self;
    /// As the `sinh` method, with the same bits everywhere.
    #[must_use]
    fn det_sinh(self) -> Self;
    /// As the `cosh` method, with the same bits everywhere.
    #[must_use]
    fn det_cosh(self) -> Self;
    /// As the `asin` method, with the same bits everywhere.
    #[must_use]
    fn det_asin(self) -> Self;
    /// As the `acos` method, with the same bits everywhere.
    #[must_use]
    fn det_acos(self) -> Self;
    /// As the `atan` method, with the same bits everywhere.
    #[must_use]
    fn det_atan(self) -> Self;
    /// As the `cbrt` method, with the same bits everywhere.
    #[must_use]
    fn det_cbrt(self) -> Self;
    /// As the `atanh` method, with the same bits everywhere.
    #[must_use]
    fn det_atanh(self) -> Self;
    /// As the `asinh` method, with the same bits everywhere.
    #[must_use]
    fn det_asinh(self) -> Self;
    /// As the `powf` method, with the same bits everywhere.
    #[must_use]
    fn det_powf(self, other: Self) -> Self;
    /// As the `atan2` method, with the same bits everywhere.
    #[must_use]
    fn det_atan2(self, other: Self) -> Self;
    /// As the `hypot` method, with the same bits everywhere.
    #[must_use]
    fn det_hypot(self, other: Self) -> Self;
    /// As the `sin_cos` method, with the same bits everywhere.
    #[must_use]
    fn det_sin_cos(self) -> (Self, Self);
    /// As the `log` method (any base), with the same bits everywhere.
    #[must_use]
    fn det_log(self, base: Self) -> Self;
}

impl Det for f64 {
    #[inline]
    fn det_exp(self) -> Self {
        libm::exp(self)
    }
    #[inline]
    fn det_exp2(self) -> Self {
        libm::exp2(self)
    }
    #[inline]
    fn det_exp_m1(self) -> Self {
        libm::expm1(self)
    }
    #[inline]
    fn det_ln(self) -> Self {
        libm::log(self)
    }
    #[inline]
    fn det_ln_1p(self) -> Self {
        libm::log1p(self)
    }
    #[inline]
    fn det_log2(self) -> Self {
        libm::log2(self)
    }
    #[inline]
    fn det_log10(self) -> Self {
        libm::log10(self)
    }
    #[inline]
    fn det_sin(self) -> Self {
        libm::sin(self)
    }
    #[inline]
    fn det_cos(self) -> Self {
        libm::cos(self)
    }
    #[inline]
    fn det_tan(self) -> Self {
        libm::tan(self)
    }
    #[inline]
    fn det_tanh(self) -> Self {
        libm::tanh(self)
    }
    #[inline]
    fn det_sinh(self) -> Self {
        libm::sinh(self)
    }
    #[inline]
    fn det_cosh(self) -> Self {
        libm::cosh(self)
    }
    #[inline]
    fn det_asin(self) -> Self {
        libm::asin(self)
    }
    #[inline]
    fn det_acos(self) -> Self {
        libm::acos(self)
    }
    #[inline]
    fn det_atan(self) -> Self {
        libm::atan(self)
    }
    #[inline]
    fn det_cbrt(self) -> Self {
        libm::cbrt(self)
    }
    #[inline]
    fn det_atanh(self) -> Self {
        libm::atanh(self)
    }
    #[inline]
    fn det_asinh(self) -> Self {
        libm::asinh(self)
    }
    #[inline]
    fn det_powf(self, other: Self) -> Self {
        libm::pow(self, other)
    }
    #[inline]
    fn det_atan2(self, other: Self) -> Self {
        libm::atan2(self, other)
    }
    #[inline]
    fn det_hypot(self, other: Self) -> Self {
        libm::hypot(self, other)
    }
    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        libm::sincos(self)
    }
    #[inline]
    fn det_log(self, base: Self) -> Self {
        libm::log(self) / libm::log(base)
    }
}

impl Det for f32 {
    #[inline]
    fn det_exp(self) -> Self {
        libm::expf(self)
    }
    #[inline]
    fn det_exp2(self) -> Self {
        libm::exp2f(self)
    }
    #[inline]
    fn det_exp_m1(self) -> Self {
        libm::expm1f(self)
    }
    #[inline]
    fn det_ln(self) -> Self {
        libm::logf(self)
    }
    #[inline]
    fn det_ln_1p(self) -> Self {
        libm::log1pf(self)
    }
    #[inline]
    fn det_log2(self) -> Self {
        libm::log2f(self)
    }
    #[inline]
    fn det_log10(self) -> Self {
        libm::log10f(self)
    }
    #[inline]
    fn det_sin(self) -> Self {
        libm::sinf(self)
    }
    #[inline]
    fn det_cos(self) -> Self {
        libm::cosf(self)
    }
    #[inline]
    fn det_tan(self) -> Self {
        libm::tanf(self)
    }
    #[inline]
    fn det_tanh(self) -> Self {
        libm::tanhf(self)
    }
    #[inline]
    fn det_sinh(self) -> Self {
        libm::sinhf(self)
    }
    #[inline]
    fn det_cosh(self) -> Self {
        libm::coshf(self)
    }
    #[inline]
    fn det_asin(self) -> Self {
        libm::asinf(self)
    }
    #[inline]
    fn det_acos(self) -> Self {
        libm::acosf(self)
    }
    #[inline]
    fn det_atan(self) -> Self {
        libm::atanf(self)
    }
    #[inline]
    fn det_cbrt(self) -> Self {
        libm::cbrtf(self)
    }
    #[inline]
    fn det_atanh(self) -> Self {
        libm::atanhf(self)
    }
    #[inline]
    fn det_asinh(self) -> Self {
        libm::asinhf(self)
    }
    #[inline]
    fn det_powf(self, other: Self) -> Self {
        libm::powf(self, other)
    }
    #[inline]
    fn det_atan2(self, other: Self) -> Self {
        libm::atan2f(self, other)
    }
    #[inline]
    fn det_hypot(self, other: Self) -> Self {
        libm::hypotf(self, other)
    }
    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        libm::sincosf(self)
    }
    #[inline]
    fn det_log(self, base: Self) -> Self {
        libm::logf(self) / libm::logf(base)
    }
}
