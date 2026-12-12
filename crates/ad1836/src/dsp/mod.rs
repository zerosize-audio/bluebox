//! Signal processing building blocks: filter design and the converter filters.

pub mod clip;
pub mod fir;
pub mod iir;
pub mod noise;
pub mod remez;

pub use clip::Clipper;
pub use fir::{ADC_SPEC, DAC_SPEC, Decimator, FilterKind, FilterSpec, Interpolator, Oversampling};
pub use iir::FirstOrder;
pub use noise::Gaussian;
