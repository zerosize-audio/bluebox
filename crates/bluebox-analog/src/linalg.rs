//! Small dense linear algebra for the set-up of the linear network models: LU solves and
//! the matrix exponential used for their exact discretisation.

use bluebox_math::Det as _;
use std::ops::{Index, IndexMut};

/// Row-major dense square or rectangular matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

impl Matrix {
    /// All zeros.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Identity of size `n`.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Matrix product.
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ.
    #[must_use]
    pub fn mul(&self, o: &Self) -> Self {
        assert_eq!(self.cols, o.rows, "dimension mismatch");
        let mut r = Self::zeros(self.rows, o.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self[(i, k)];
                if a == 0.0 {
                    continue;
                }
                for j in 0..o.cols {
                    r[(i, j)] += a * o[(k, j)];
                }
            }
        }
        r
    }

    /// `self · s`.
    #[must_use]
    pub fn scaled(&self, s: f64) -> Self {
        Self {
            data: self.data.iter().map(|x| x * s).collect(),
            ..self.clone()
        }
    }

    /// `self + o`.
    #[must_use]
    pub fn add(&self, o: &Self) -> Self {
        Self {
            data: self.data.iter().zip(&o.data).map(|(a, b)| a + b).collect(),
            ..self.clone()
        }
    }

    /// Infinity norm (max absolute row sum).
    #[must_use]
    pub fn norm_inf(&self) -> f64 {
        (0..self.rows)
            .map(|i| (0..self.cols).map(|j| self[(i, j)].abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }

    /// Solves `self · X = b` by LU with partial pivoting. `None` if singular.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not square.
    #[must_use]
    pub fn solve(&self, b: &Self) -> Option<Self> {
        assert_eq!(self.rows, self.cols, "square system");
        let n = self.rows;
        let mut a = self.clone();
        let mut x = b.clone();
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| a[(i, k)].abs().total_cmp(&a[(j, k)].abs()))?;
            if a[(p, k)].abs() < 1e-300 {
                return None;
            }
            if p != k {
                for j in 0..n {
                    a.data.swap(k * n + j, p * n + j);
                }
                for j in 0..x.cols {
                    x.data.swap(k * x.cols + j, p * x.cols + j);
                }
            }
            for i in k + 1..n {
                let f = a[(i, k)] / a[(k, k)];
                if f == 0.0 {
                    continue;
                }
                for j in k..n {
                    a[(i, j)] -= f * a[(k, j)];
                }
                for j in 0..x.cols {
                    x[(i, j)] -= f * x[(k, j)];
                }
            }
        }
        for k in (0..n).rev() {
            for j in 0..x.cols {
                let mut s = x[(k, j)];
                for i in k + 1..n {
                    s -= a[(k, i)] * x[(i, j)];
                }
                x[(k, j)] = s / a[(k, k)];
            }
        }
        Some(x)
    }

    /// Matrix exponential by scaling and squaring with a degree-18 Taylor series
    /// (relative error ≈ 1e-16 once the scaled norm is ≤ 0.5).
    #[must_use]
    pub fn expm(&self) -> Self {
        let n = self.rows;
        let norm = self.norm_inf();
        let s = if norm > 0.5 {
            (norm / 0.5).det_log2().ceil() as i32
        } else {
            0
        };
        let a = self.scaled(0.5f64.powi(s));
        let mut term = Self::identity(n);
        let mut sum = Self::identity(n);
        for k in 1..=18 {
            term = term.mul(&a).scaled(1.0 / f64::from(k));
            sum = sum.add(&term);
        }
        for _ in 0..s {
            sum = sum.mul(&sum);
        }
        sum
    }

    /// Sub-block copy.
    #[must_use]
    pub fn block(&self, r0: usize, c0: usize, rows: usize, cols: usize) -> Self {
        let mut m = Self::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                m[(i, j)] = self[(r0 + i, c0 + j)];
            }
        }
        m
    }
}

/// Exact discretisation of `ẋ = A x + B u` over a step `h` for inputs that are linear
/// within the step (first-order hold):
/// `x₊ = Φ x + Γ₀ u + Γ₁ (u₊ − u)`. For inputs held constant (zero-order hold) the
/// `Γ₁` term vanishes.
#[derive(Debug, Clone)]
pub struct Discretised {
    /// State transition `e^{Ah}`.
    pub phi: Matrix,
    /// `∫₀ʰ e^{Aτ} dτ · B`.
    pub gamma0: Matrix,
    /// `(1/h) ∫₀ʰ e^{Aτ}(h − τ) dτ · B`.
    pub gamma1: Matrix,
}

impl Discretised {
    /// Discretises `(a, b)` with step `h`.
    #[must_use]
    pub fn new(a: &Matrix, b: &Matrix, h: f64) -> Self {
        let n = a.rows();
        let m = b.cols();
        let size = n + 2 * m;
        let mut aug = Matrix::zeros(size, size);
        for i in 0..n {
            for j in 0..n {
                aug[(i, j)] = a[(i, j)] * h;
            }
            for j in 0..m {
                aug[(i, n + j)] = b[(i, j)] * h;
            }
        }
        for j in 0..m {
            aug[(n + j, n + m + j)] = 1.0;
        }
        let e = aug.expm();
        // With time scaled by h, the (1,3) block is ∫₀¹ e^{Ahσ}(1 − σ) dσ · Bh, which is
        // exactly Γ₁ (the 1/h of the definition cancels the time scaling).
        Self {
            phi: e.block(0, 0, n, n),
            gamma0: e.block(0, n, n, m),
            gamma1: e.block(0, n + m, n, m),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_of_rotation() {
        let mut a = Matrix::zeros(2, 2);
        a[(0, 1)] = -3.0;
        a[(1, 0)] = 3.0;
        let e = a.expm();
        assert!((e[(0, 0)] - 3.0f64.det_cos()).abs() < 1e-13);
        assert!((e[(1, 0)] - 3.0f64.det_sin()).abs() < 1e-13);
    }

    #[test]
    fn discretised_first_order_lowpass_is_exact() {
        // ẋ = -a x + a u with a ramp input.
        let a_c = 1e5;
        let h = 1e-5;
        let mut a = Matrix::zeros(1, 1);
        a[(0, 0)] = -a_c;
        let mut b = Matrix::zeros(1, 1);
        b[(0, 0)] = a_c;
        let d = Discretised::new(&a, &b, h);
        // Ramp u(t) = t/h from 0 to 1: exact x(h) with x(0) = 0.
        let ah = a_c * h;
        let exact = 1.0 - (1.0 - (-ah).det_exp()) / ah;
        let got = d.gamma1[(0, 0)];
        assert!((got - exact).abs() < 1e-14, "{got} vs {exact}");
        assert!((d.phi[(0, 0)] - (-ah).det_exp()).abs() < 1e-14);
    }

    #[test]
    fn solve_small_system() {
        let mut a = Matrix::zeros(2, 2);
        a[(0, 0)] = 0.0;
        a[(0, 1)] = 2.0;
        a[(1, 0)] = 3.0;
        a[(1, 1)] = 1.0;
        let mut b = Matrix::zeros(2, 1);
        b[(0, 0)] = 4.0;
        b[(1, 0)] = 5.0;
        let x = a.solve(&b).expect("regular");
        assert!((x[(0, 0)] - 1.0).abs() < 1e-14 && (x[(1, 0)] - 2.0).abs() < 1e-14);
    }
}
