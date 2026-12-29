//! Pure-`std` dense and sparse linear algebra, compensated summation, online moment
//! accumulators, numerical linear solvers (LU, Cholesky, Householder QR, ridge, tridiagonal,
//! Jacobi eigensolver, Padé `[13/13]` matrix exponential), OLS analytic/sandwich/cluster
//! inference, Newton–Raphson / BFGS optimization, and Dormand–Prince RK45 ODE integration.

use crate::error::{MarkovceaError, Result};
use crate::rng::{f_upper_tail, student_t_two_sided_p};

/// Matrix dimension threshold above which cache-blocked/tiled Level-3 kernels activate.
pub const BLOCK_THRESHOLD: usize = 64;
const GEMM_TILE_M: usize = 64;
const GEMM_TILE_K: usize = 64;
const GEMM_TILE_N: usize = 64;
const CHOL_BLOCK: usize = 32;
const QR_WY_BLOCK: usize = 32;

/// Dense row-major `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates an `nrows x ncols` matrix filled with `0.0`.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows.saturating_mul(ncols)],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Constructs a dense matrix from row-major storage, validating length and finiteness.
    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected =
            nrows
                .checked_mul(ncols)
                .ok_or_else(|| MarkovceaError::InvalidDimension {
                    context: String::from("Matrix::from_vec"),
                    expected: String::from("non-overflowing nrows * ncols"),
                    actual: format!("{nrows} * {ncols}"),
                })?;
        if data.len() != expected {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::from_vec"),
                expected: format!("{expected} elements ({nrows}x{ncols})"),
                actual: format!("{} elements", data.len()),
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("Matrix::from_vec[{idx}]"),
                    value: v,
                });
            }
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Returns the number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns an immutable slice of the underlying row-major storage.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable slice of the underlying row-major storage.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns entry `(row, col)` with explicit bounds checking.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("Matrix::get row"),
                index: row,
                len: self.nrows,
            });
        }
        if col >= self.ncols {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("Matrix::get col"),
                index: col,
                len: self.ncols,
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Sets entry `(row, col)` with explicit bounds and finiteness checking.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("Matrix::set({row}, {col})"),
                value,
            });
        }
        if row >= self.nrows {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("Matrix::set row"),
                index: row,
                len: self.nrows,
            });
        }
        if col >= self.ncols {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("Matrix::set col"),
                index: col,
                len: self.ncols,
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Returns an immutable slice for row `row`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.nrows {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("Matrix::row"),
                index: row,
                len: self.nrows,
            });
        }
        let start = row * self.ncols;
        Ok(&self.data[start..start + self.ncols])
    }

    /// Returns the transpose `self^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        self.transpose_into(&mut out);
        out
    }

    /// Writes `self^T` into a pre-allocated `(ncols x nrows)` matrix `out` using `32x32` cache tiles.
    pub fn transpose_into(&self, out: &mut Self) {
        let nr = self.nrows;
        let nc = self.ncols;
        if out.nrows != nc || out.ncols != nr {
            *out = Self::zeros(nc, nr);
        }
        if nr <= BLOCK_THRESHOLD && nc <= BLOCK_THRESHOLD {
            for r in 0..nr {
                let src_row = &self.data[r * nc..(r + 1) * nc];
                for (c, &val) in src_row.iter().enumerate() {
                    out.data[c * nr + r] = val;
                }
            }
            return;
        }
        const T: usize = 32;
        for rb in (0..nr).step_by(T) {
            let r_end = (rb + T).min(nr);
            for cb in (0..nc).step_by(T) {
                let c_end = (cb + T).min(nc);
                for r in rb..r_end {
                    let src_base = r * nc;
                    for c in cb..c_end {
                        out.data[c * nr + r] = self.data[src_base + c];
                    }
                }
            }
        }
    }

    /// Computes dense matrix multiplication `self * rhs` into pre-allocated `out` (zero allocations).
    ///
    /// Automatically dispatches to an L1/L2 cache-tiled (`64x64x64`) 4-row register-blocked GEMM
    /// kernel when any matrix dimension exceeds [`BLOCK_THRESHOLD`] (`64`), preserving exact
    /// IEEE-754 row-major `k`-order accumulation parity.
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        if self.ncols != rhs.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matmul_into"),
                expected: format!("lhs.ncols ({}) == rhs.nrows", self.ncols),
                actual: format!("rhs.nrows = {}", rhs.nrows),
            });
        }
        if out.nrows != self.nrows || out.ncols != rhs.ncols {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matmul_into out"),
                expected: format!("{}x{}", self.nrows, rhs.ncols),
                actual: format!("{}x{}", out.nrows, out.ncols),
            });
        }
        let m = self.nrows;
        let k_dim = self.ncols;
        let n = rhs.ncols;
        out.data.fill(0.0);
        if m == 0 || k_dim == 0 || n == 0 {
            return Ok(());
        }
        if m > BLOCK_THRESHOLD || k_dim > BLOCK_THRESHOLD || n > BLOCK_THRESHOLD {
            matmul_blocked_slices(&self.data, &rhs.data, &mut out.data, m, k_dim, n);
        } else {
            for i in 0..m {
                let row_i = i * k_dim;
                let out_row = &mut out.data[i * n..(i + 1) * n];
                for k in 0..k_dim {
                    let a = self.data[row_i + k];
                    if a == 0.0 {
                        continue;
                    }
                    let rhs_row = &rhs.data[k * n..(k + 1) * n];
                    axpy_unrolled4(out_row, a, rhs_row);
                }
            }
        }
        Ok(())
    }

    /// Multi-core blocked dense matrix multiplication `self * rhs` into pre-allocated `out`.
    ///
    /// Partitions row tiles across `std::thread::scope` and produces bit-for-bit identical
    /// IEEE-754 results to [`Matrix::matmul`] across all thread counts.
    pub fn matmul_parallel_into(&self, rhs: &Self, out: &mut Self, n_threads: usize) -> Result<()> {
        if self.ncols != rhs.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matmul_parallel_into"),
                expected: format!("lhs.ncols ({}) == rhs.nrows", self.ncols),
                actual: format!("rhs.nrows = {}", rhs.nrows),
            });
        }
        if out.nrows != self.nrows || out.ncols != rhs.ncols {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matmul_parallel_into out"),
                expected: format!("{}x{}", self.nrows, rhs.ncols),
                actual: format!("{}x{}", out.nrows, out.ncols),
            });
        }
        let m = self.nrows;
        let k_dim = self.ncols;
        let n = rhs.ncols;
        if m == 0 || k_dim == 0 || n == 0 {
            out.data.fill(0.0);
            return Ok(());
        }
        let ops = m.saturating_mul(k_dim).saturating_mul(n);
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .clamp(1, (m / GEMM_TILE_M).max(1));

        if threads <= 1 || ops < 262_144 {
            return self.matmul_into(rhs, out);
        }

        out.data.fill(0.0);
        let tiles_total = m.div_ceil(GEMM_TILE_M);
        let tiles_per_thread = tiles_total.div_ceil(threads);
        let rows_per_chunk = tiles_per_thread * GEMM_TILE_M;
        let b_slice = &rhs.data;

        std::thread::scope(|scope| {
            for (a_chunk, c_chunk) in self
                .data
                .chunks(rows_per_chunk * k_dim)
                .zip(out.data.chunks_mut(rows_per_chunk * n))
            {
                let m_chunk = c_chunk.len() / n;
                scope.spawn(move || {
                    matmul_blocked_slices(a_chunk, b_slice, c_chunk, m_chunk, k_dim, n);
                });
            }
        });
        Ok(())
    }

    /// Computes dense matrix multiplication `self * rhs` (blocked/tiled when dimensions exceed 64).
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.ncols != rhs.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matmul"),
                expected: format!("lhs.ncols ({}) == rhs.nrows", self.ncols),
                actual: format!("rhs.nrows = {}", rhs.nrows),
            });
        }
        let mut out = Self::zeros(self.nrows, rhs.ncols);
        self.matmul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Computes matrix-vector product `self * x` into a pre-allocated buffer `out` (zero allocations).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.ncols != x.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_into x"),
                expected: format!("x.len() == {}", self.ncols),
                actual: format!("x.len() == {}", x.len()),
            });
        }
        if self.nrows != out.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_into out"),
                expected: format!("out.len() == {}", self.nrows),
                actual: format!("out.len() == {}", out.len()),
            });
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            *dst = dot_kahan(row, x);
        }
        Ok(())
    }

    /// Computes SIMD-friendly 4x-unrolled matrix-vector product `self * x` into pre-allocated `out`.
    pub fn matvec_fast_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.ncols != x.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_fast_into x"),
                expected: format!("x.len() == {}", self.ncols),
                actual: format!("x.len() == {}", x.len()),
            });
        }
        if self.nrows != out.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_fast_into out"),
                expected: format!("out.len() == {}", self.nrows),
                actual: format!("out.len() == {}", out.len()),
            });
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            *dst = dot_unrolled4(row, x);
        }
        Ok(())
    }

    /// Computes matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.nrows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Multi-core matrix-vector product `self * x` into a pre-allocated buffer `out` (zero allocations).
    pub fn matvec_parallel_into(&self, x: &[f64], out: &mut [f64], n_threads: usize) -> Result<()> {
        if self.ncols != x.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_parallel_into x"),
                expected: format!("x.len() == {}", self.ncols),
                actual: format!("x.len() == {}", x.len()),
            });
        }
        if self.nrows != out.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_parallel_into out"),
                expected: format!("out.len() == {}", self.nrows),
                actual: format!("out.len() == {}", out.len()),
            });
        }
        let n = self.nrows;
        let q = self.ncols;
        if n == 0 || q == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .clamp(1, (n / 2048).max(1));

        if threads <= 1 || n < 4096 {
            return self.matvec_into(x, out);
        }

        let rows_per_chunk = n.div_ceil(threads);
        std::thread::scope(|scope| {
            for (out_chunk, row_chunk) in out
                .chunks_mut(rows_per_chunk)
                .zip(self.data.chunks(rows_per_chunk * q))
            {
                scope.spawn(move || {
                    for (dst, row) in out_chunk.iter_mut().zip(row_chunk.chunks_exact(q)) {
                        *dst = dot_kahan(row, x);
                    }
                });
            }
        });
        Ok(())
    }

    /// Multi-core SIMD-unrolled matrix-vector product `self * x` into pre-allocated `out` (zero allocations).
    pub fn matvec_fast_parallel_into(
        &self,
        x: &[f64],
        out: &mut [f64],
        n_threads: usize,
    ) -> Result<()> {
        if self.ncols != x.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_fast_parallel_into x"),
                expected: format!("x.len() == {}", self.ncols),
                actual: format!("x.len() == {}", x.len()),
            });
        }
        if self.nrows != out.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::matvec_fast_parallel_into out"),
                expected: format!("out.len() == {}", self.nrows),
                actual: format!("out.len() == {}", out.len()),
            });
        }
        let n = self.nrows;
        let q = self.ncols;
        if n == 0 || q == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .clamp(1, (n / 2048).max(1));

        if threads <= 1 || n < 4096 {
            return self.matvec_fast_into(x, out);
        }

        let rows_per_chunk = n.div_ceil(threads);
        std::thread::scope(|scope| {
            for (out_chunk, row_chunk) in out
                .chunks_mut(rows_per_chunk)
                .zip(self.data.chunks(rows_per_chunk * q))
            {
                scope.spawn(move || {
                    for (dst, row) in out_chunk.iter_mut().zip(row_chunk.chunks_exact(q)) {
                        *dst = dot_unrolled4(row, x);
                    }
                });
            }
        });
        Ok(())
    }

    /// Multi-core matrix-vector product `self * x` via `std::thread::scope`.
    ///
    /// Produces bit-for-bit identical IEEE-754 results to [`Matrix::matvec`] across all thread counts.
    pub fn matvec_parallel(&self, x: &[f64], n_threads: usize) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.nrows];
        self.matvec_parallel_into(x, &mut out, n_threads)?;
        Ok(out)
    }

    /// Computes row-vector times matrix `x^T * self` into pre-allocated `out` (zero allocations).
    pub fn vec_matmul_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.nrows != x.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::vec_matmul_into x"),
                expected: format!("x.len() == {}", self.nrows),
                actual: format!("x.len() == {}", x.len()),
            });
        }
        if self.ncols != out.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::vec_matmul_into out"),
                expected: format!("out.len() == {}", self.ncols),
                actual: format!("out.len() == {}", out.len()),
            });
        }
        out.fill(0.0);
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            axpy_unrolled4(out, xi, row);
        }
        Ok(())
    }

    /// Computes row-vector times matrix `x^T * self` (standard Markov state transition update).
    pub fn vec_matmul(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.ncols];
        self.vec_matmul_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes the matrix 1-norm `max_j sum_i |A_{ij}|`.
    pub fn norm_1(&self) -> f64 {
        let mut max_col = 0.0_f64;
        for j in 0..self.ncols {
            let mut col_sum = 0.0;
            for i in 0..self.nrows {
                col_sum += self.data[i * self.ncols + j].abs();
            }
            if col_sum > max_col {
                max_col = col_sum;
            }
        }
        max_col
    }

    /// Returns a scaled copy `factor * self`.
    pub fn scale(&self, factor: f64) -> Result<Self> {
        if !factor.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("Matrix::scale"),
                value: factor,
            });
        }
        let data = self.data.iter().map(|&v| v * factor).collect();
        Self::from_vec(self.nrows, self.ncols, data)
    }

    /// Computes element-wise `self + rhs`.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::add"),
                expected: format!("{}x{}", self.nrows, self.ncols),
                actual: format!("{}x{}", rhs.nrows, rhs.ncols),
            });
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Self::from_vec(self.nrows, self.ncols, data)
    }

    /// Computes element-wise `self - rhs`.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::sub"),
                expected: format!("{}x{}", self.nrows, self.ncols),
                actual: format!("{}x{}", rhs.nrows, rhs.ncols),
            });
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Self::from_vec(self.nrows, self.ncols, data)
    }

    /// Computes `self^T * self` (symmetric Gram matrix of size `ncols x ncols`).
    ///
    /// Automatically tiles into `64x64` L1-resident blocks when `ncols > 64`.
    pub fn gram(&self) -> Self {
        let q = self.ncols;
        let mut g = Self::zeros(q, q);
        if q == 0 || self.nrows == 0 {
            return g;
        }
        gram_accumulate_upper(&self.data, q, &mut g.data);
        for i in 0..q {
            for j in 0..i {
                g.data[i * q + j] = g.data[j * q + i];
            }
        }
        g
    }

    /// Multi-core `self^T * self` Gram matrix computation via `std::thread::scope`.
    ///
    /// Uses `std::thread::available_parallelism()` when `n_threads == 0`.
    pub fn gram_parallel(&self, n_threads: usize) -> Self {
        let q = self.ncols;
        let n = self.nrows;
        if q == 0 || n == 0 {
            return Self::zeros(q, q);
        }
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .clamp(1, (n / 1024).max(1));

        if threads <= 1 || n < 2048 {
            return self.gram();
        }

        let rows_per_chunk = n.div_ceil(threads);
        let partials: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .data
                .chunks(rows_per_chunk * q)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local = vec![0.0; q * q];
                        gram_accumulate_upper(chunk, q, &mut local);
                        local
                    })
                })
                .collect();

            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        let mut g = Self::zeros(q, q);
        let mut comp = vec![0.0; q * q];
        for part in &partials {
            for i in 0..q {
                for j in i..q {
                    let idx = i * q + j;
                    let x = part[idx];
                    let s = g.data[idx];
                    let t = s + x;
                    if s.abs() >= x.abs() {
                        comp[idx] += (s - t) + x;
                    } else {
                        comp[idx] += (x - t) + s;
                    }
                    g.data[idx] = t;
                }
            }
        }
        for i in 0..q {
            for j in i..q {
                g.data[i * q + j] += comp[i * q + j];
            }
            for j in 0..i {
                g.data[i * q + j] = g.data[j * q + i];
            }
        }
        g
    }

    /// Computes `self^T * y` for a vector `y` of length `nrows`.
    pub fn t_matvec(&self, y: &[f64]) -> Result<Vec<f64>> {
        if self.nrows != y.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::t_matvec"),
                expected: format!("y.len() == {}", self.nrows),
                actual: format!("y.len() == {}", y.len()),
            });
        }
        let q = self.ncols;
        let mut out = vec![0.0; q];
        let mut comp = vec![0.0; q];
        for (r, &yr) in y.iter().enumerate() {
            if yr == 0.0 {
                continue;
            }
            let row = &self.data[r * q..(r + 1) * q];
            for j in 0..q {
                let prod = row[j] * yr;
                let s = out[j];
                let t = s + prod;
                if s.abs() >= prod.abs() {
                    comp[j] += (s - t) + prod;
                } else {
                    comp[j] += (prod - t) + s;
                }
                out[j] = t;
            }
        }
        for (dst, &c) in out.iter_mut().zip(comp.iter()) {
            *dst += c;
        }
        Ok(out)
    }

    /// Multi-core Neumaier-compensated `self^T * y` via `std::thread::scope`.
    pub fn t_matvec_parallel(&self, y: &[f64], n_threads: usize) -> Result<Vec<f64>> {
        if self.nrows != y.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Matrix::t_matvec_parallel"),
                expected: format!("y.len() == {}", self.nrows),
                actual: format!("y.len() == {}", y.len()),
            });
        }
        let n = self.nrows;
        let q = self.ncols;
        if q == 0 {
            return Ok(Vec::new());
        }
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .clamp(1, (n / 2048).max(1));

        if threads <= 1 || n < 8192 {
            return self.t_matvec(y);
        }

        let rows_per_chunk = n.div_ceil(threads);
        let partials: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .data
                .chunks(rows_per_chunk * q)
                .zip(y.chunks(rows_per_chunk))
                .map(|(x_chunk, y_chunk)| {
                    scope.spawn(move || {
                        let mut sum = vec![0.0; q];
                        let mut comp = vec![0.0; q];
                        for (row, &yr) in x_chunk.chunks_exact(q).zip(y_chunk.iter()) {
                            if yr == 0.0 {
                                continue;
                            }
                            for j in 0..q {
                                let prod = row[j] * yr;
                                let s = sum[j];
                                let t = s + prod;
                                if s.abs() >= prod.abs() {
                                    comp[j] += (s - t) + prod;
                                } else {
                                    comp[j] += (prod - t) + s;
                                }
                                sum[j] = t;
                            }
                        }
                        for (dst, &c) in sum.iter_mut().zip(comp.iter()) {
                            *dst += c;
                        }
                        sum
                    })
                })
                .collect();

            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        let mut out = vec![0.0; q];
        let mut comp = vec![0.0; q];
        for part in &partials {
            for j in 0..q {
                let x = part[j];
                let s = out[j];
                let t = s + x;
                if s.abs() >= x.abs() {
                    comp[j] += (s - t) + x;
                } else {
                    comp[j] += (x - t) + s;
                }
                out[j] = t;
            }
        }
        for (dst, &c) in out.iter_mut().zip(comp.iter()) {
            *dst += c;
        }
        Ok(out)
    }
}

/// Compressed Sparse Row (CSR) sparse matrix for high-state-count / tunnel-state Markov chains.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Converts a dense [`Matrix`] to CSR representation, dropping entries with `|v| <= drop_tol`.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> Self {
        let nrows = dense.nrows();
        let ncols = dense.ncols();
        let tol = drop_tol.max(0.0);
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for r in 0..nrows {
            let base = r * ncols;
            for c in 0..ncols {
                let v = dense.data[base + c];
                if v.abs() > tol {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Constructs a CSR matrix from `(row, col, value)` triplets, summing duplicate coordinates.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, v) in triplets {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("CsrMatrix::from_triplets({r},{c})"),
                    value: v,
                });
            }
            if r >= nrows {
                return Err(MarkovceaError::IndexOutOfBounds {
                    context: String::from("CsrMatrix::from_triplets row"),
                    index: r,
                    len: nrows,
                });
            }
            if c >= ncols {
                return Err(MarkovceaError::IndexOutOfBounds {
                    context: String::from("CsrMatrix::from_triplets col"),
                    index: c,
                    len: ncols,
                });
            }
            if v != 0.0 {
                sorted.push((r, c, v));
            }
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx: Vec<usize> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        let mut last_coord: Option<(usize, usize)> = None;

        for (r, c, v) in sorted {
            if last_coord == Some((r, c)) {
                if let Some(last_v) = values.last_mut() {
                    *last_v += v;
                }
            } else {
                col_idx.push(c);
                values.push(v);
                row_ptr[r + 1] += 1;
                last_coord = Some((r, c));
            }
        }
        for r in 0..nrows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored non-zero elements.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("CsrMatrix::matvec"),
                expected: format!("{}", self.ncols),
                actual: format!("{}", x.len()),
            });
        }
        let mut out = vec![0.0; self.nrows];
        for (r, dst) in out.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut sum = 0.0;
            let mut comp = 0.0;
            for idx in start..end {
                let prod = self.values[idx] * x[self.col_idx[idx]];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            *dst = sum + comp;
        }
        Ok(out)
    }

    /// Sparse row-vector Markov transition update `x^T * self`.
    pub fn vec_matmul(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("CsrMatrix::vec_matmul"),
                expected: format!("{}", self.nrows),
                actual: format!("{}", x.len()),
            });
        }
        let mut out = vec![0.0; self.ncols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for idx in start..end {
                out[self.col_idx[idx]] += xr * self.values[idx];
            }
        }
        Ok(out)
    }
}

/// Online Welford accumulator for numerically stable mean and unbiased sample variance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordAccumulator {
    count: u64,
    sum: f64,
    comp: f64,
    mean: f64,
    m2: f64,
}

impl WelfordAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the accumulator with a single finite observation.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("WelfordAccumulator::push"),
                value: x,
            });
        }
        self.count += 1;
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;

        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Merges another chunk accumulator using Chan's parallel combination formula.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let na = self.count as f64;
        let nb = other.count as f64;
        let nab = na + nb;
        let mean_a = (self.sum + self.comp) / na;
        let mean_b = (other.sum + other.comp) / nb;
        let delta = mean_b - mean_a;

        let t = self.sum + other.sum;
        if self.sum.abs() >= other.sum.abs() {
            self.comp += (self.sum - t) + other.sum + other.comp;
        } else {
            self.comp += (other.sum - t) + self.sum + other.comp;
        }
        self.sum = t;
        self.mean = (self.sum + self.comp) / nab;
        self.m2 += other.m2 + delta * delta * (na * nb / nab);
        self.count += other.count;
    }

    /// Merges `n_zeros` exact `0.0` observations in `O(1)` using Chan's formula,
    /// avoiding redundant per-observation divisions on sparse non-negative losses.
    #[inline]
    pub fn merge_zeros(&mut self, n_zeros: u64) {
        if n_zeros == 0 {
            return;
        }
        if self.count == 0 {
            self.count = n_zeros;
            return;
        }
        let na = self.count as f64;
        let nb = n_zeros as f64;
        let nab = na + nb;
        let mean_a = (self.sum + self.comp) / na;
        self.mean = (self.sum + self.comp) / nab;
        self.m2 += mean_a * mean_a * (na * nb / nab);
        self.count += n_zeros;
    }

    /// Returns the number of accumulated observations.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sample mean, or `None` if empty.
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some((self.sum + self.comp) / (self.count as f64))
        }
    }

    /// Returns the unbiased sample variance (`M2 / (n - 1)`), or `None` if `count < 2`.
    pub fn variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns the unbiased sample standard deviation, or `None` if `count < 2`.
    pub fn std_dev(&self) -> Option<f64> {
        self.variance().map(f64::sqrt)
    }

    /// Returns the Monte Carlo standard error of the mean (`s / sqrt(n)`), or `None` if `count < 2`.
    pub fn standard_error(&self) -> Option<f64> {
        self.variance().map(|v| (v / (self.count as f64)).sqrt())
    }
}

/// Online bivariate Welford accumulator for paired covariance and correlation (e.g., CRN increments).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CovarianceAccumulator {
    count: u64,
    mean_x: f64,
    mean_y: f64,
    m2_x: f64,
    m2_y: f64,
    c_xy: f64,
}

impl CovarianceAccumulator {
    /// Creates an empty bivariate accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pushes a paired observation `(x, y)`.
    pub fn push(&mut self, x: f64, y: f64) -> Result<()> {
        if !x.is_finite() || !y.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("CovarianceAccumulator::push"),
                value: if !x.is_finite() { x } else { y },
            });
        }
        self.count += 1;
        let n = self.count as f64;
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;
        self.mean_x += dx / n;
        self.mean_y += dy / n;
        let dx2 = x - self.mean_x;
        let dy2 = y - self.mean_y;
        self.m2_x += dx * dx2;
        self.m2_y += dy * dy2;
        self.c_xy += dx * dy2;
        Ok(())
    }

    /// Merges another chunk bivariate accumulator using parallel Chan-Pébay formulas.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let na = self.count as f64;
        let nb = other.count as f64;
        let nab = na + nb;
        let dx = other.mean_x - self.mean_x;
        let dy = other.mean_y - self.mean_y;
        self.mean_x += dx * (nb / nab);
        self.mean_y += dy * (nb / nab);
        let factor = (na * nb) / nab;
        self.m2_x += other.m2_x + dx * dx * factor;
        self.m2_y += other.m2_y + dy * dy * factor;
        self.c_xy += other.c_xy + dx * dy * factor;
        self.count += other.count;
    }

    /// Returns the number of accumulated pairs.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sample mean of `x`, or `None` if empty.
    pub fn mean_x(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean_x)
        }
    }

    /// Returns the sample mean of `y`, or `None` if empty.
    pub fn mean_y(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean_y)
        }
    }

    /// Returns the unbiased sample variance of `x` (`M2_x / (n - 1)`), or `None` if `count < 2`.
    pub fn variance_x(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2_x / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns the unbiased sample variance of `y` (`M2_y / (n - 1)`), or `None` if `count < 2`.
    pub fn variance_y(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2_y / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns the unbiased sample covariance (`C_xy / (n - 1)`), or `None` if `count < 2`.
    pub fn covariance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.c_xy / ((self.count - 1) as f64))
        }
    }

    /// Returns the Pearson correlation coefficient, or `None` if undefined.
    pub fn correlation(&self) -> Option<f64> {
        if self.count < 2 {
            return None;
        }
        let denom = (self.m2_x.max(0.0) * self.m2_y.max(0.0)).sqrt();
        if denom == 0.0 {
            None
        } else {
            Some((self.c_xy / denom).clamp(-1.0, 1.0))
        }
    }
}

/// Output of a rank-revealing Householder QR least-squares regression solve.
#[derive(Debug, Clone, PartialEq)]
pub struct QrSolution {
    /// Estimated regression coefficients of length `q`.
    pub coefficients: Vec<f64>,
    /// Fitted values `X * beta` of length `n`.
    pub fitted: Vec<f64>,
    /// Residuals `y - X * beta` of length `n`.
    pub residuals: Vec<f64>,
    /// Numerical rank `r <= q`.
    pub rank: usize,
    /// Effective degrees of freedom (equals `rank` for unpenalized OLS).
    pub edf: f64,
    /// Residual sum of squares.
    pub rss: f64,
}

/// Reusable column-pivoted Householder QR factorization `X * Pi = Q * R`.
#[derive(Debug, Clone)]
pub struct QrFactorization {
    nrows: usize,
    ncols: usize,
    qr_col_major: Vec<f64>,
    taus: Vec<f64>,
    perm: Vec<usize>,
    rank: usize,
}

impl QrFactorization {
    /// Computes the column-pivoted Householder QR factorization of `x` (`n x q`).
    pub fn factor(x: &Matrix) -> Result<Self> {
        let n = x.nrows();
        let q = x.ncols();
        if n == 0 || q == 0 {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("QrFactorization::factor"),
            });
        }
        let mut a = vec![0.0; n * q];
        for j in 0..q {
            for i in 0..n {
                a[j * n + i] = x.data[i * q + j];
            }
        }
        let mut perm: Vec<usize> = (0..q).collect();
        let mut col_norms = vec![0.0; q];
        for (j, slot) in col_norms.iter_mut().enumerate() {
            let col = &a[j * n..(j + 1) * n];
            *slot = norm_scaled(col);
        }

        let k_max = n.min(q);
        let mut taus = vec![0.0; k_max];
        let mut orig_norms = col_norms.clone();

        if n > BLOCK_THRESHOLD && q > BLOCK_THRESHOLD {
            qr_pivoted_blocked_qp3(
                &mut a,
                n,
                q,
                k_max,
                &mut perm,
                &mut col_norms,
                &mut orig_norms,
                &mut taus,
            );
        } else {
            for k in 0..k_max {
                let mut piv = k;
                let mut max_norm = col_norms[k];
                for (j, &cn) in col_norms.iter().enumerate().skip(k + 1) {
                    if cn > max_norm {
                        max_norm = cn;
                        piv = j;
                    }
                }
                if piv != k {
                    perm.swap(k, piv);
                    col_norms.swap(k, piv);
                    orig_norms.swap(k, piv);
                    let col_k_start = k * n;
                    let col_p_start = piv * n;
                    for i in 0..n {
                        a.swap(col_k_start + i, col_p_start + i);
                    }
                }

                let col_k_base = k * n;
                let col_sub = &a[col_k_base + k..col_k_base + n];
                let x0 = col_sub[0];
                let max_sub = col_sub.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if max_sub == 0.0 {
                    taus[k] = 0.0;
                    continue;
                }
                let (norm_x, has_tail) = if !(1.0e-140..=1.0e140).contains(&max_sub) {
                    let inv_s = 1.0 / max_sub;
                    let mut tail_sq = 0.0;
                    for &v in &col_sub[1..] {
                        let sv = v * inv_s;
                        tail_sq += sv * sv;
                    }
                    let sx0 = x0 * inv_s;
                    (max_sub * (sx0 * sx0 + tail_sq).sqrt(), tail_sq > 0.0)
                } else {
                    let sigma = sum_sq_unrolled4(&col_sub[1..]);
                    ((x0 * x0 + sigma).sqrt(), sigma > 0.0)
                };

                if norm_x == 0.0 {
                    taus[k] = 0.0;
                    continue;
                }

                if !has_tail {
                    taus[k] = 0.0;
                    for j in (k + 1)..q {
                        let cj = &a[j * n + k + 1..(j + 1) * n];
                        let cn = norm_scaled(cj);
                        col_norms[j] = cn;
                        orig_norms[j] = cn;
                    }
                    continue;
                }

                let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
                let v0 = x0 - alpha;
                let tau = -v0 / alpha;
                taus[k] = tau;

                let inv_v0 = 1.0 / v0;
                for val in &mut a[col_k_base + k + 1..col_k_base + n] {
                    *val *= inv_v0;
                }
                a[col_k_base + k] = alpha;

                let (left, right) = a.split_at_mut((k + 1) * n);
                let vk_tail = &left[col_k_base + k + 1..col_k_base + n];

                for (offset_j, (cn_slot, on_slot)) in col_norms
                    .iter_mut()
                    .zip(orig_norms.iter_mut())
                    .skip(k + 1)
                    .enumerate()
                {
                    let col_j = &mut right[offset_j * n..(offset_j + 1) * n];
                    let dot = col_j[k] + dot_unrolled4(vk_tail, &col_j[k + 1..]);
                    let scale = tau * dot;
                    col_j[k] -= scale;
                    axpy_unrolled4(&mut col_j[k + 1..], -scale, vk_tail);
                    downdate_col_norm(cn_slot, on_slot, col_j[k], &col_j[k + 1..]);
                }
            }
        }

        let r00 = a[0].abs();
        let rank = if r00 == 0.0 {
            0
        } else {
            let tol = 1.0e-12 * (n.max(q) as f64) * r00;
            let mut r = 0;
            for k in 0..k_max {
                if a[k * n + k].abs() > tol {
                    r += 1;
                } else {
                    break;
                }
            }
            r
        };

        Ok(Self {
            nrows: n,
            ncols: q,
            qr_col_major: a,
            taus,
            perm,
            rank,
        })
    }

    /// Numerical rank `r <= min(nrows, ncols)`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of rows `n`.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `q`.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Column pivot permutation mapping active column position `j` to original column `perm[j]`.
    pub fn permutation(&self) -> &[usize] {
        &self.perm
    }

    /// Applies `Q^T` in-place to `w` (length `n`), avoiding heap allocations.
    pub fn apply_qt_in_place(&self, w: &mut [f64]) -> Result<()> {
        if w.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::apply_qt_in_place"),
                expected: format!("{}", self.nrows),
                actual: format!("{}", w.len()),
            });
        }
        let n = self.nrows;
        for (k, &tau) in self.taus.iter().enumerate() {
            if tau == 0.0 {
                continue;
            }
            let vk_tail = &self.qr_col_major[k * n + k + 1..(k + 1) * n];
            let dot = w[k] + dot_unrolled4(vk_tail, &w[k + 1..]);
            let scale = tau * dot;
            w[k] -= scale;
            axpy_unrolled4(&mut w[k + 1..], -scale, vk_tail);
        }
        Ok(())
    }

    /// Computes `Q^T * y` (length `n`).
    pub fn apply_qt(&self, y: &[f64]) -> Result<Vec<f64>> {
        if y.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::apply_qt"),
                expected: format!("{}", self.nrows),
                actual: format!("{}", y.len()),
            });
        }
        let mut w = y.to_vec();
        self.apply_qt_in_place(&mut w)?;
        Ok(w)
    }

    /// Applies thin `Q[:, 0..rank] * z` into a pre-allocated buffer `w` of length `n` (zero allocations).
    pub fn apply_q_thin_into(&self, z: &[f64], w: &mut [f64]) -> Result<()> {
        if z.len() != self.rank {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::apply_q_thin_into z"),
                expected: format!("{}", self.rank),
                actual: format!("{}", z.len()),
            });
        }
        if w.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::apply_q_thin_into w"),
                expected: format!("{}", self.nrows),
                actual: format!("{}", w.len()),
            });
        }
        let n = self.nrows;
        w[..self.rank].copy_from_slice(z);
        w[self.rank..].fill(0.0);
        for (k, &tau) in self.taus.iter().enumerate().rev() {
            if tau == 0.0 {
                continue;
            }
            let vk_tail = &self.qr_col_major[k * n + k + 1..(k + 1) * n];
            let dot = w[k] + dot_unrolled4(vk_tail, &w[k + 1..]);
            let scale = tau * dot;
            w[k] -= scale;
            axpy_unrolled4(&mut w[k + 1..], -scale, vk_tail);
        }
        Ok(())
    }

    /// Applies thin `Q[:, 0..rank] * z` for a vector `z` of length `rank`.
    pub fn apply_q_thin(&self, z: &[f64]) -> Result<Vec<f64>> {
        let mut w = vec![0.0; self.nrows];
        self.apply_q_thin_into(z, &mut w)?;
        Ok(w)
    }

    /// Projects `y` orthogonally onto the rank-`r` column space of `X` into `out` using workspace `work_qty`.
    pub fn project_into(&self, y: &[f64], work_qty: &mut [f64], out: &mut [f64]) -> Result<()> {
        if y.len() != self.nrows || work_qty.len() != self.nrows || out.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::project_into"),
                expected: format!("len == {}", self.nrows),
                actual: format!("y={}, work={}, out={}", y.len(), work_qty.len(), out.len()),
            });
        }
        work_qty.copy_from_slice(y);
        self.apply_qt_in_place(work_qty)?;
        self.apply_q_thin_into(&work_qty[..self.rank], out)
    }

    /// Projects `y` orthogonally onto the rank-`r` column space of `X`: `Q[:, 0..r] (Q[:, 0..r]^T y)`.
    pub fn project(&self, y: &[f64]) -> Result<Vec<f64>> {
        let qty = self.apply_qt(y)?;
        self.apply_q_thin(&qty[..self.rank])
    }

    /// Solves the least-squares problem `min ||X beta - y||_2` using this factorization.
    pub fn solve(&self, y: &[f64]) -> Result<QrSolution> {
        if y.len() != self.nrows {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrFactorization::solve"),
                expected: format!("{}", self.nrows),
                actual: format!("{}", y.len()),
            });
        }
        for (i, &val) in y.iter().enumerate() {
            if !val.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("QrFactorization::solve y[{i}]"),
                    value: val,
                });
            }
        }
        let qty = self.apply_qt(y)?;
        let fitted = self.apply_q_thin(&qty[..self.rank])?;

        let r = self.rank;
        let n = self.nrows;
        let mut beta_perm = vec![0.0; self.ncols];
        for i in (0..r).rev() {
            let mut sum = qty[i];
            for (j, &bp) in beta_perm.iter().enumerate().take(r).skip(i + 1) {
                sum -= self.qr_col_major[j * n + i] * bp;
            }
            let diag = self.qr_col_major[i * n + i];
            if diag.abs() == 0.0 {
                return Err(MarkovceaError::SingularMatrix {
                    context: String::from("QrFactorization::solve back-substitution"),
                });
            }
            beta_perm[i] = sum / diag;
        }

        let mut coefficients = vec![0.0; self.ncols];
        for j in 0..self.ncols {
            coefficients[self.perm[j]] = beta_perm[j];
        }

        let mut residuals = vec![0.0; n];
        let mut rss_sum = 0.0;
        let mut rss_comp = 0.0;
        for i in 0..n {
            let res = y[i] - fitted[i];
            residuals[i] = res;
            let sq = res * res;
            let t = rss_sum + sq;
            if rss_sum.abs() >= sq.abs() {
                rss_comp += (rss_sum - t) + sq;
            } else {
                rss_comp += (sq - t) + rss_sum;
            }
            rss_sum = t;
        }
        let rss = rss_sum + rss_comp;

        Ok(QrSolution {
            coefficients,
            fitted,
            residuals,
            rank: r,
            edf: r as f64,
            rss,
        })
    }

    /// Computes the permuted inverse upper-triangular factor `Pi * R_{1:r, 1:r}^{-1}` of shape `q x r`
    /// and the unscaled pseudoinverse covariance `(X^T X)^+ = Pi R_r^{-1} R_r^{-T} Pi^T` of shape `q x q`.
    pub fn unscaled_cov_and_factor(&self) -> Result<(Matrix, Matrix)> {
        let r = self.rank;
        let q = self.ncols;
        let n = self.nrows;
        let mut r_inv = Matrix::zeros(r, r);
        for col in 0..r {
            for i in (0..=col).rev() {
                let mut sum = if i == col { 1.0 } else { 0.0 };
                for k in (i + 1)..=col {
                    sum -= self.qr_col_major[k * n + i] * r_inv.data[k * r + col];
                }
                let diag = self.qr_col_major[i * n + i];
                if diag.abs() == 0.0 {
                    return Err(MarkovceaError::SingularMatrix {
                        context: String::from("QrFactorization::unscaled_cov_and_factor"),
                    });
                }
                r_inv.data[i * r + col] = sum / diag;
            }
        }
        let mut pi_rinv = Matrix::zeros(q, r);
        for p_row in 0..r {
            let orig_row = self.perm[p_row];
            for col in 0..r {
                pi_rinv.data[orig_row * r + col] = r_inv.data[p_row * r + col];
            }
        }
        let xtx_inv = pi_rinv.matmul(&pi_rinv.transpose())?;
        Ok((xtx_inv, pi_rinv))
    }

    /// Computes the diagonal hat-matrix leverages `h_i = ||Q_{i, 1:r}||_2^2` (length `n`).
    pub fn leverages(&self) -> Result<Vec<f64>> {
        let n = self.nrows;
        let r = self.rank;
        let mut h = vec![0.0; n];
        let mut e = vec![0.0; r];
        let mut q_col = vec![0.0; n];
        for j in 0..r {
            e[j] = 1.0;
            self.apply_q_thin_into(&e, &mut q_col)?;
            for (hi, &qij) in h.iter_mut().zip(q_col.iter()) {
                *hi += qij * qij;
            }
            e[j] = 0.0;
        }
        Ok(h)
    }
}

/// Covariance estimator family for linear regression inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandwichType {
    /// Classical homoskedastic OLS covariance `s^2 (X^T X)^{-1}` (`s^2 = RSS / (n - r)`).
    Classical,
    /// White (1980) heteroskedasticity-consistent HC0 (`e_i^2`).
    Hc0,
    /// Hinkley (1977) finite-sample DOF-adjusted HC1 (`n / (n - r) * e_i^2`).
    Hc1,
    /// Leverage-adjusted HC2 (`e_i^2 / (1 - h_i)`).
    Hc2,
    /// MacKinnon & White (1985) jackknife-like HC3 (`e_i^2 / (1 - h_i)^2`).
    Hc3,
}

/// Complete OLS statistical inference output: point estimates, analytic/sandwich/cluster SEs,
/// Student-t test statistics, exact two-sided p-values, and F-test diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsInference {
    /// Estimated coefficients `beta` (length `q`).
    pub coefficients: Vec<f64>,
    /// Standard errors of `beta` (length `q`).
    pub standard_errors: Vec<f64>,
    /// Student-t test statistics `beta_j / SE_j` (`0.0` for dropped rank-deficient columns).
    pub t_stats: Vec<f64>,
    /// Two-sided Student-t p-values evaluated at `df_t` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Covariance matrix of `beta` (`q x q`).
    pub vcov: Matrix,
    /// Fitted values `X * beta` (length `n`).
    pub fitted: Vec<f64>,
    /// Residuals `y - X * beta` (length `n`).
    pub residuals: Vec<f64>,
    /// Numerical rank `r`.
    pub rank: usize,
    /// Residual degrees of freedom `n - r`.
    pub residual_df: f64,
    /// Degrees of freedom used for `t` and `F` reference distributions (`n - r`, or `G - 1` clustered).
    pub inference_df: f64,
    /// Unadjusted `R^2`.
    pub r_squared: f64,
    /// DOF-adjusted `R^2`.
    pub adj_r_squared: f64,
    /// Overall model F-statistic (testing non-intercept slopes if column 0 is unit intercept).
    pub f_statistic: Option<f64>,
    /// Exact p-value of `f_statistic`.
    pub f_p_value: Option<f64>,
}

/// Computes full OLS point estimates, classical or HC0/HC1/HC2/HC3 sandwich standard errors,
/// exact Student-t statistics, p-values, and F-test diagnostics via Householder QR.
pub fn ols_inference(x: &Matrix, y: &[f64], vcov_type: SandwichType) -> Result<OlsInference> {
    let qr = QrFactorization::factor(x)?;
    let sol = qr.solve(y)?;
    let n = x.nrows();
    let q = x.ncols();
    let r = sol.rank;
    if n <= r || r == 0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("ols_inference"),
            detail: format!("require n > rank > 0 for SE estimation, got n={n}, rank={r}"),
        });
    }
    let df_res = (n - r) as f64;
    let (xtx_inv, _) = qr.unscaled_cov_and_factor()?;

    let vcov = match vcov_type {
        SandwichType::Classical => {
            let s2 = sol.rss / df_res;
            xtx_inv.scale(s2)?
        }
        SandwichType::Hc0 | SandwichType::Hc1 | SandwichType::Hc2 | SandwichType::Hc3 => {
            let leverages = if matches!(vcov_type, SandwichType::Hc2 | SandwichType::Hc3) {
                Some(qr.leverages()?)
            } else {
                None
            };
            let hc1_scale = if vcov_type == SandwichType::Hc1 {
                (n as f64) / df_res
            } else {
                1.0
            };
            let mut meat = Matrix::zeros(q, q);
            for i in 0..n {
                let ei = sol.residuals[i];
                let mut wi = ei * ei * hc1_scale;
                if let Some(ref h) = leverages {
                    let one_minus_h = (1.0 - h[i]).max(1.0e-12);
                    wi /= match vcov_type {
                        SandwichType::Hc2 => one_minus_h,
                        SandwichType::Hc3 => one_minus_h * one_minus_h,
                        _ => 1.0,
                    };
                }
                if wi == 0.0 {
                    continue;
                }
                let row = x.row(i)?;
                for (a, &ra) in row.iter().enumerate() {
                    let wxa = wi * ra;
                    for (b, &rb) in row.iter().enumerate().skip(a) {
                        meat.data[a * q + b] += wxa * rb;
                    }
                }
            }
            for a in 0..q {
                for b in 0..a {
                    meat.data[a * q + b] = meat.data[b * q + a];
                }
            }
            xtx_inv.matmul(&meat)?.matmul(&xtx_inv)?
        }
    };

    finalize_ols_inference(
        x,
        y,
        sol,
        vcov,
        df_res,
        df_res,
        vcov_type != SandwichType::Classical,
    )
}

/// Computes OLS point estimates with Liang–Zeger cluster-robust sandwich standard errors
/// (incorporating Cameron–Gelbach–Miller `G/(G-1) * (n-1)/(n-r)` small-sample correction
/// and `df = G - 1` Student-t p-values).
pub fn ols_cluster_inference(x: &Matrix, y: &[f64], cluster_ids: &[usize]) -> Result<OlsInference> {
    let n = x.nrows();
    let q = x.ncols();
    if cluster_ids.len() != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("ols_cluster_inference::cluster_ids"),
            expected: format!("{n}"),
            actual: format!("{}", cluster_ids.len()),
        });
    }
    let qr = QrFactorization::factor(x)?;
    let sol = qr.solve(y)?;
    let r = sol.rank;
    if n <= r || r == 0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("ols_cluster_inference"),
            detail: format!("require n > rank > 0, got n={n}, rank={r}"),
        });
    }

    // Group cluster score sums u_g = sum_{i in g} x_i * e_i deterministically by sorted cluster ID
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| cluster_ids[i]);

    let mut meat = Matrix::zeros(q, q);
    let mut n_clusters: usize = 0;
    let mut pos = 0usize;
    let mut u_g = vec![0.0; q];

    while pos < n {
        let cid = cluster_ids[order[pos]];
        u_g.fill(0.0);
        while pos < n && cluster_ids[order[pos]] == cid {
            let row_idx = order[pos];
            let ei = sol.residuals[row_idx];
            let row = x.row(row_idx)?;
            for j in 0..q {
                u_g[j] += row[j] * ei;
            }
            pos += 1;
        }
        n_clusters += 1;
        for a in 0..q {
            for b in a..q {
                meat.data[a * q + b] += u_g[a] * u_g[b];
            }
        }
    }
    if n_clusters < 2 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("ols_cluster_inference"),
            detail: format!("require >= 2 distinct clusters, got {n_clusters}"),
        });
    }
    for a in 0..q {
        for b in 0..a {
            meat.data[a * q + b] = meat.data[b * q + a];
        }
    }

    let g_f = n_clusters as f64;
    let df_res = (n - r) as f64;
    let cgm_adj = (g_f / (g_f - 1.0)) * (((n - 1) as f64) / df_res);
    let (xtx_inv, _) = qr.unscaled_cov_and_factor()?;
    let vcov = xtx_inv.matmul(&meat)?.matmul(&xtx_inv)?.scale(cgm_adj)?;

    finalize_ols_inference(x, y, sol, vcov, df_res, g_f - 1.0, true)
}

fn finalize_ols_inference(
    x: &Matrix,
    y: &[f64],
    sol: QrSolution,
    vcov: Matrix,
    df_res: f64,
    df_inf: f64,
    use_wald_f: bool,
) -> Result<OlsInference> {
    let n = x.nrows();
    let q = x.ncols();
    let r = sol.rank;

    let mut standard_errors = vec![0.0; q];
    let mut t_stats = vec![0.0; q];
    let mut p_values = vec![1.0; q];
    for j in 0..q {
        let var_j = vcov.data[j * q + j].max(0.0);
        let se = var_j.sqrt();
        standard_errors[j] = se;
        if se > 0.0 {
            let t = sol.coefficients[j] / se;
            t_stats[j] = t;
            p_values[j] = student_t_two_sided_p(t.abs(), df_inf)?;
        }
    }

    let intercept_col =
        (0..q).find(|&col| (0..n).all(|i| (x.data[i * q + col] - 1.0).abs() <= 1.0e-12));
    let has_intercept = intercept_col.is_some();
    let y_mean = kahan_sum(y) / (n as f64);
    let mut tss_sum = 0.0;
    let mut tss_comp = 0.0;
    for &yi in y {
        let d = if has_intercept { yi - y_mean } else { yi };
        let sq = d * d;
        let t = tss_sum + sq;
        if tss_sum.abs() >= sq.abs() {
            tss_comp += (tss_sum - t) + sq;
        } else {
            tss_comp += (sq - t) + tss_sum;
        }
        tss_sum = t;
    }
    let tss = tss_sum + tss_comp;
    let r_squared = if tss > 0.0 {
        (1.0 - sol.rss / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let total_df = if has_intercept {
        (n - 1) as f64
    } else {
        n as f64
    };
    let adj_r_squared = if tss > 0.0 && df_res > 0.0 && total_df > 0.0 {
        1.0 - (sol.rss / df_res) / (tss / total_df)
    } else {
        r_squared
    };

    let (f_statistic, f_p_value) = if use_wald_f {
        // Heteroskedasticity- or cluster-robust Wald F-test for joint slope significance:
        // F = (1 / q_test) * beta_test^T * V_test^{-1} * beta_test ~ F(q_test, df_inf)
        let test_cols: Vec<usize> = (0..q)
            .filter(|&j| Some(j) != intercept_col && standard_errors[j] > 0.0)
            .collect();
        let qt = test_cols.len();
        if qt == 0 || (qt as f64) > df_inf {
            (None, None)
        } else {
            let mut v_sub = Matrix::zeros(qt, qt);
            let mut b_sub = Vec::with_capacity(qt);
            for (a, &ja) in test_cols.iter().enumerate() {
                b_sub.push(sol.coefficients[ja]);
                for (b, &jb) in test_cols.iter().enumerate() {
                    v_sub.data[a * qt + b] = vcov.data[ja * q + jb];
                }
            }
            let v_inv_b = match cholesky_lower(&v_sub) {
                Ok(chol) => cholesky_solve(&chol, &b_sub).ok(),
                Err(_) => lu_solve(&v_sub, &b_sub).ok(),
            };
            if let Some(sol_vb) = v_inv_b {
                let quad = dot_kahan(&b_sub, &sol_vb);
                if quad.is_finite() && quad >= 0.0 {
                    let df_num = qt as f64;
                    let f_val = quad / df_num;
                    let p_val = f_upper_tail(f_val, df_num, df_inf)?;
                    (Some(f_val), Some(p_val))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        }
    } else {
        let df_num = if has_intercept {
            (r.saturating_sub(1)) as f64
        } else {
            r as f64
        };
        if df_num > 0.0 && sol.rss > 0.0 && tss >= sol.rss {
            let mss = (tss - sol.rss).max(0.0);
            let f_val = (mss / df_num) / (sol.rss / df_res);
            let p_val = f_upper_tail(f_val, df_num, df_inf)?;
            (Some(f_val), Some(p_val))
        } else {
            (None, None)
        }
    };

    Ok(OlsInference {
        coefficients: sol.coefficients,
        standard_errors,
        t_stats,
        p_values,
        vcov,
        fitted: sol.fitted,
        residuals: sol.residuals,
        rank: r,
        residual_df: df_res,
        inference_df: df_inf,
        r_squared,
        adj_r_squared,
        f_statistic,
        f_p_value,
    })
}

/// Output of a penalized (ridge / GAM spline) linear regression solve.
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeSolution {
    /// Penalized coefficient vector of length `q`.
    pub coefficients: Vec<f64>,
    /// Fitted values `Phi * beta` of length `n`.
    pub fitted: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Effective degrees of freedom `tr((G + P)^{-1} G)`.
    pub edf: f64,
    /// Generalized Cross-Validation score `N * RSS / (N - edf)^2`.
    pub gcv: f64,
}

/// Output of a fast `O(q^3)` precomputed-Gram ridge evaluation (for GCV optimization).
#[derive(Debug, Clone, PartialEq)]
pub struct GramRidgeEval {
    /// Penalized coefficient vector `beta` of length `q`.
    pub coefficients: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Effective degrees of freedom `tr((G + P)^{-1} G)`.
    pub edf: f64,
    /// Generalized Cross-Validation score `N * RSS / (N - edf)^2`.
    pub gcv: f64,
}

/// Neumaier improved Kahan–Babuška compensated summation over an `f64` slice.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Compensated dot product of two equal-length slices.
pub fn dot_kahan(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// 4x-unrolled dot product with four independent accumulators for NEON / AVX2 auto-vectorization.
#[inline]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..len].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..len].as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut rem = 0.0;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        rem += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Overflow/underflow-safe Euclidean norm `||a||_2` (fast path avoids scaling on normal magnitudes).
#[inline]
fn norm_scaled(a: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in a {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    if !(1.0e-140..=1.0e140).contains(&max_abs) {
        let inv = 1.0 / max_abs;
        let mut s = 0.0;
        for &v in a {
            let sv = v * inv;
            s += sv * sv;
        }
        max_abs * s.sqrt()
    } else {
        sum_sq_unrolled4(a).sqrt()
    }
}

/// 4x-unrolled squared Euclidean norm `sum_i a[i]^2` for NEON / AVX2 auto-vectorization.
#[inline]
pub fn sum_sq_unrolled4(a: &[f64]) -> f64 {
    let (chunks, rem_slice) = a.as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for c in chunks {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    let mut rem = 0.0;
    for &x in rem_slice {
        rem += x * x;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// 4x-unrolled `dst[i] += alpha * src[i]` slice update for NEON / AVX2 auto-vectorization.
#[inline]
pub fn axpy_unrolled4(dst: &mut [f64], alpha: f64, src: &[f64]) {
    let len = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..len].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..len].as_chunks::<4>();
    for (cd, cs) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        cd[0] += alpha * cs[0];
        cd[1] += alpha * cs[1];
        cd[2] += alpha * cs[2];
        cd[3] += alpha * cs[3];
    }
    for (d_val, &s_val) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d_val += alpha * s_val;
    }
}

/// Numerically stable `log(sum(exp(x_i)))`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("log_sum_exp"),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("log_sum_exp"),
                value: v,
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &v in values {
        let e = (v - max_val).exp();
        let t = sum + e;
        if sum.abs() >= e.abs() {
            comp += (sum - t) + e;
        } else {
            comp += (e - t) + sum;
        }
        sum = t;
    }
    Ok(max_val + (sum + comp).ln())
}

/// Evaluates `(1 - exp(-x)) / x` accurately across all finite `x`, including `x -> 0`.
pub fn expm1_div(x: f64) -> f64 {
    if x.abs() <= 1.0e-8 {
        1.0 + x * (-0.5 + x * (1.0 / 6.0 + x * (-1.0 / 24.0 + x * (1.0 / 120.0))))
    } else {
        -(-x).exp_m1() / x
    }
}

/// Computes the lower-triangular Cholesky factor `L` such that `L * L^T = A` into pre-allocated `out`.
///
/// Automatically dispatches to right-looking cache-blocked Cholesky (`32x32` panel + tiled SYRK)
/// when `n > BLOCK_THRESHOLD` (`64`).
pub fn cholesky_lower_into(a: &Matrix, out: &mut Matrix) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("cholesky_lower"),
        });
    }
    if n != a.ncols() {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("cholesky_lower"),
            expected: format!("square matrix ({n}x{n})"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }
    if out.nrows != n || out.ncols != n {
        *out = Matrix::zeros(n, n);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let aij = a.data[i * n + j];
            let aji = a.data[j * n + i];
            let scale = 1.0 + aij.abs().max(aji.abs());
            if (aij - aji).abs() > 1.0e-10 * scale {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("cholesky_lower[{i},{j}]"),
                    detail: format!("matrix must be symmetric ({aij} != {aji})"),
                });
            }
        }
    }

    out.data.fill(0.0);
    if n <= BLOCK_THRESHOLD {
        for i in 0..n {
            let sum_diag = sum_sq_unrolled4(&out.data[i * n..i * n + i]);
            let diag = a.data[i * n + i] - sum_diag;
            if !diag.is_finite() || diag <= 0.0 {
                return Err(MarkovceaError::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: diag,
                });
            }
            let lii = diag.sqrt();
            out.data[i * n + i] = lii;

            for j in (i + 1)..n {
                let sum_off =
                    dot_unrolled4(&out.data[j * n..j * n + i], &out.data[i * n..i * n + i]);
                let aji = 0.5 * (a.data[j * n + i] + a.data[i * n + j]);
                out.data[j * n + i] = (aji - sum_off) / lii;
            }
        }
        return Ok(());
    }

    // Blocked right-looking Cholesky (CHOL_BLOCK = 32) for n > 64:
    // Copy symmetrized lower triangle into `out`, then factor diagonal panels and apply tiled SYRK.
    for i in 0..n {
        out.data[i * n + i] = a.data[i * n + i];
        for j in 0..i {
            out.data[i * n + j] = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
        }
    }

    let l = &mut out.data;
    let mut k0 = 0usize;
    while k0 < n {
        let b = CHOL_BLOCK.min(n - k0);
        let k1 = k0 + b;

        // 1. Unblocked Cholesky on diagonal b x b block [k0..k1, k0..k1]
        for i in k0..k1 {
            let row_i = i * n;
            let sum_diag = sum_sq_unrolled4(&l[row_i + k0..row_i + i]);
            let diag = l[row_i + i] - sum_diag;
            if !diag.is_finite() || diag <= 0.0 {
                return Err(MarkovceaError::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: diag,
                });
            }
            let lii = diag.sqrt();
            l[row_i + i] = lii;

            for j in (i + 1)..k1 {
                let row_j = j * n;
                let sum_off = dot_unrolled4(&l[row_j + k0..row_j + i], &l[row_i + k0..row_i + i]);
                l[row_j + i] = (l[row_j + i] - sum_off) / lii;
            }
        }

        if k1 < n {
            // 2. Triangular solve on panel L21: L21 * L11^T = A21
            for r in k1..n {
                let row_r = r * n;
                for c in k0..k1 {
                    let row_c = c * n;
                    let s = dot_unrolled4(&l[row_r + k0..row_r + c], &l[row_c + k0..row_c + c]);
                    l[row_r + c] = (l[row_r + c] - s) / l[row_c + c];
                }
            }

            // 3. Cache-tiled symmetric rank-b update (SYRK): A22 -= L21 * L21^T (lower triangle)
            const T: usize = 32;
            let mut rb = k1;
            while rb < n {
                let r_end = (rb + T).min(n);
                let mut cb = k1;
                while cb <= rb {
                    let c_end = (cb + T).min(n);
                    let mut r = rb;
                    while r < r_end {
                        let c_limit = c_end.min(r + 1);
                        let row_r = r * n;
                        if r + 3 < r_end && c_end <= r {
                            let r0 = r * n;
                            let r1 = (r + 1) * n;
                            let r2 = (r + 2) * n;
                            let r3 = (r + 3) * n;
                            for c in cb..c_end {
                                let row_c = c * n;
                                let mut s0 = 0.0;
                                let mut s1 = 0.0;
                                let mut s2 = 0.0;
                                let mut s3 = 0.0;
                                for k in k0..k1 {
                                    let lc = l[row_c + k];
                                    s0 += l[r0 + k] * lc;
                                    s1 += l[r1 + k] * lc;
                                    s2 += l[r2 + k] * lc;
                                    s3 += l[r3 + k] * lc;
                                }
                                l[r0 + c] -= s0;
                                l[r1 + c] -= s1;
                                l[r2 + c] -= s2;
                                l[r3 + c] -= s3;
                            }
                            r += 4;
                        } else {
                            for c in cb..c_limit {
                                let row_c = c * n;
                                let s = dot_unrolled4(
                                    &l[row_r + k0..row_r + k1],
                                    &l[row_c + k0..row_c + k1],
                                );
                                l[row_r + c] -= s;
                            }
                            r += 1;
                        }
                    }
                    cb += T;
                }
                rb += T;
            }
        }
        k0 = k1;
    }
    Ok(())
}

/// Computes the lower-triangular Cholesky factor `L` such that `L * L^T = A`.
///
/// Validates square shape, symmetry, and strict positive definiteness. Automatically uses
/// blocked right-looking Cholesky when `n > 64`.
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    let mut l = Matrix::zeros(a.nrows(), a.ncols());
    cholesky_lower_into(a, &mut l)?;
    Ok(l)
}

/// Solves `(L * L^T) * x = b` into pre-allocated `x_out` using scratch `y_buf` (zero allocations).
pub fn cholesky_solve_into(
    l: &Matrix,
    b: &[f64],
    y_buf: &mut [f64],
    x_out: &mut [f64],
) -> Result<()> {
    let n = l.nrows();
    if n == 0 || n != l.ncols() || b.len() != n || y_buf.len() != n || x_out.len() != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("cholesky_solve_into"),
            expected: format!("square L ({n}x{n}) and len == {n}"),
            actual: format!(
                "L={}x{}, b={}, y={}, x={}",
                l.nrows(),
                l.ncols(),
                b.len(),
                y_buf.len(),
                x_out.len()
            ),
        });
    }
    for i in 0..n {
        let row_i = i * n;
        let s = b[i] - dot_unrolled4(&l.data[row_i..row_i + i], &y_buf[..i]);
        let diag = l.data[row_i + i];
        if diag == 0.0 {
            return Err(MarkovceaError::SingularMatrix {
                context: String::from("cholesky_solve forward"),
            });
        }
        y_buf[i] = s / diag;
    }
    for i in (0..n).rev() {
        let mut s = y_buf[i];
        for (k, &xk) in x_out.iter().enumerate().skip(i + 1) {
            s -= l.data[k * n + i] * xk;
        }
        let diag = l.data[i * n + i];
        x_out[i] = s / diag;
    }
    Ok(())
}

/// Solves `(L * L^T) * x = b` given a lower-triangular Cholesky factor `L`.
pub fn cholesky_solve(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.nrows();
    if n == 0 || n != l.ncols() || b.len() != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("cholesky_solve"),
            expected: format!("square L ({n}x{n}) and b.len() == {n}"),
            actual: format!("L={}x{}, b.len()={}", l.nrows(), l.ncols(), b.len()),
        });
    }
    let mut y = vec![0.0; n];
    let mut x = vec![0.0; n];
    cholesky_solve_into(l, b, &mut y, &mut x)?;
    Ok(x)
}

/// Solves `(L * L^T) * X = B` for multiple right-hand-side columns in `B` (zero inner-loop allocations).
pub fn cholesky_solve_matrix(l: &Matrix, b: &Matrix) -> Result<Matrix> {
    let n = l.nrows();
    if n == 0 || n != l.ncols() || b.nrows() != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("cholesky_solve_matrix"),
            expected: format!("square L ({n}x{n}) and B.nrows() == {n}"),
            actual: format!(
                "L={}x{}, B={}x{}",
                l.nrows(),
                l.ncols(),
                b.nrows(),
                b.ncols()
            ),
        });
    }
    let m = b.ncols();
    let mut x = Matrix::zeros(n, m);
    let mut col_b = vec![0.0; n];
    let mut y_buf = vec![0.0; n];
    let mut col_x = vec![0.0; n];
    for j in 0..m {
        for (i, cb) in col_b.iter_mut().enumerate() {
            *cb = b.data[i * m + j];
        }
        cholesky_solve_into(l, &col_b, &mut y_buf, &mut col_x)?;
        for (i, &cx) in col_x.iter().enumerate() {
            x.data[i * m + j] = cx;
        }
    }
    Ok(x)
}

/// Internal scaled partial-pivoting LU factorization `P * A = L * U`.
struct LuFactor {
    n: usize,
    lu: Vec<f64>,
    perm: Vec<usize>,
}

impl LuFactor {
    fn factor(a: &Matrix) -> Result<Self> {
        let n = a.nrows();
        if n == 0 {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("lu_factor"),
            });
        }
        if n != a.ncols() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("lu_factor"),
                expected: format!("square matrix ({n}x{n})"),
                actual: format!("{}x{}", a.nrows(), a.ncols()),
            });
        }
        let mut lu = a.data.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut scale = vec![0.0; n];
        for (i, sc) in scale.iter_mut().enumerate() {
            let mut max_row = 0.0_f64;
            for j in 0..n {
                let v = lu[i * n + j].abs();
                if v > max_row {
                    max_row = v;
                }
            }
            if max_row == 0.0 {
                return Err(MarkovceaError::SingularMatrix {
                    context: format!("lu_factor zero row {i}"),
                });
            }
            *sc = max_row;
        }

        for k in 0..n {
            let mut piv_row = k;
            let mut best_ratio = 0.0_f64;
            for (r, &sr) in scale.iter().enumerate().skip(k) {
                let ratio = lu[r * n + k].abs() / sr;
                if ratio > best_ratio {
                    best_ratio = ratio;
                    piv_row = r;
                }
            }
            if best_ratio <= 1.0e-15 {
                return Err(MarkovceaError::SingularMatrix {
                    context: format!("lu_factor pivot {k}"),
                });
            }
            if piv_row != k {
                perm.swap(k, piv_row);
                scale.swap(k, piv_row);
                for j in 0..n {
                    lu.swap(k * n + j, piv_row * n + j);
                }
            }
            let pivot = lu[k * n + k];
            let (top_rows, bot_rows) = lu.split_at_mut((k + 1) * n);
            let pivot_tail = &top_rows[k * n + k + 1..(k + 1) * n];
            for row_r in bot_rows.chunks_exact_mut(n) {
                let factor = row_r[k] / pivot;
                row_r[k] = factor;
                if factor != 0.0 {
                    axpy_unrolled4(&mut row_r[k + 1..], -factor, pivot_tail);
                }
            }
        }
        Ok(Self { n, lu, perm })
    }

    fn solve_vec_into(&self, b: &[f64], y: &mut [f64], x: &mut [f64]) -> Result<()> {
        let n = self.n;
        if b.len() != n || y.len() != n || x.len() != n {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("lu_solve"),
                expected: format!("{n}"),
                actual: format!("b={}, y={}, x={}", b.len(), y.len(), x.len()),
            });
        }
        for (i, &v) in b.iter().enumerate() {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("lu_solve b[{i}]"),
                    value: v,
                });
            }
        }
        for i in 0..n {
            let mut sum = b[self.perm[i]];
            let row_i = i * n;
            sum -= dot_unrolled4(&self.lu[row_i..row_i + i], &y[..i]);
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            let row_i = i * n;
            for (k, &xk) in x.iter().enumerate().skip(i + 1) {
                sum -= self.lu[row_i + k] * xk;
            }
            let diag = self.lu[row_i + i];
            if diag.abs() == 0.0 {
                return Err(MarkovceaError::SingularMatrix {
                    context: format!("lu_solve back-sub row {i}"),
                });
            }
            let val = sum / diag;
            if !val.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("lu_solve x[{i}]"),
                    value: val,
                });
            }
            x[i] = val;
        }
        Ok(())
    }

    fn solve_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0; self.n];
        let mut x = vec![0.0; self.n];
        self.solve_vec_into(b, &mut y, &mut x)?;
        Ok(x)
    }

    fn solve_mat(&self, b: &Matrix) -> Result<Matrix> {
        let n = self.n;
        if b.nrows() != n {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("lu_solve_matrix"),
                expected: format!("B.nrows() == {n}"),
                actual: format!("B.nrows() == {}", b.nrows()),
            });
        }
        let m = b.ncols();
        let mut out = Matrix::zeros(n, m);
        let mut col_b = vec![0.0; n];
        let mut y_buf = vec![0.0; n];
        let mut col_x = vec![0.0; n];
        for j in 0..m {
            for (i, cb) in col_b.iter_mut().enumerate() {
                *cb = b.data[i * m + j];
            }
            self.solve_vec_into(&col_b, &mut y_buf, &mut col_x)?;
            for (i, &cx) in col_x.iter().enumerate() {
                out.data[i * m + j] = cx;
            }
        }
        Ok(out)
    }
}

/// Solves a dense square linear system `A * x = b` via LU factorization with scaled partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let lu = LuFactor::factor(a)?;
    lu.solve_vec(b)
}

/// Solves a dense square multi-RHS linear system `A * X = B` via LU factorization.
pub fn lu_solve_matrix(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let lu = LuFactor::factor(a)?;
    lu.solve_mat(b)
}

/// Solves a tridiagonal linear system via the Thomas algorithm (`O(n)`).
///
/// `diag` has length `n`; `sub` and `sup` have length `n - 1`.
pub fn solve_tridiagonal(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = diag.len();
    if n == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("solve_tridiagonal"),
        });
    }
    if rhs.len() != n || sub.len() + 1 != n || sup.len() + 1 != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("solve_tridiagonal"),
            expected: format!("diag/rhs len {n}, sub/sup len {}", n.saturating_sub(1)),
            actual: format!(
                "diag={}, rhs={}, sub={}, sup={}",
                diag.len(),
                rhs.len(),
                sub.len(),
                sup.len()
            ),
        });
    }
    let mut max_scale = 0.0_f64;
    for &d in diag {
        max_scale = max_scale.max(d.abs());
    }
    for &s in sub {
        max_scale = max_scale.max(s.abs());
    }
    for &s in sup {
        max_scale = max_scale.max(s.abs());
    }
    let piv_tol = 1.0e-15 * max_scale.max(1.0e-300);

    if n == 1 {
        if diag[0].abs() <= piv_tol {
            return Err(MarkovceaError::SingularMatrix {
                context: String::from("solve_tridiagonal n=1"),
            });
        }
        return Ok(vec![rhs[0] / diag[0]]);
    }

    let mut c_prime = vec![0.0; n - 1];
    let mut d_prime = vec![0.0; n];

    let mut b0 = diag[0];
    if b0.abs() <= piv_tol {
        return Err(MarkovceaError::SingularMatrix {
            context: String::from("solve_tridiagonal pivot 0"),
        });
    }
    c_prime[0] = sup[0] / b0;
    d_prime[0] = rhs[0] / b0;

    for i in 1..n {
        b0 = diag[i] - sub[i - 1] * c_prime[i - 1];
        if b0.abs() <= piv_tol {
            return Err(MarkovceaError::SingularMatrix {
                context: format!("solve_tridiagonal pivot {i}"),
            });
        }
        if i + 1 < n {
            c_prime[i] = sup[i] / b0;
        }
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / b0;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    Ok(x)
}

/// Computes eigenvalues (descending) and orthonormal eigenvectors of a symmetric matrix
/// using cyclic Jacobi rotations (`A = V * diag(lambda) * V^T`).
pub fn symmetric_eigen_jacobi(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if n == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("symmetric_eigen_jacobi"),
        });
    }
    if n != a.ncols() {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("symmetric_eigen_jacobi"),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }
    let mut d = Matrix::zeros(n, n);
    let mut norm_scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let avg = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            d.data[i * n + j] = avg;
            norm_scale = norm_scale.max(avg.abs());
        }
    }
    let mut v = Matrix::identity(n);
    if norm_scale == 0.0 {
        return Ok((vec![0.0; n], v));
    }
    let stop_tol = 1.0e-14 * norm_scale;
    let max_sweeps = 100;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.data[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= stop_tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.data[p * n + q];
                let app = d.data[p * n + p];
                let aqq = d.data[q * n + q];
                let pair_scale = (app.abs() + aqq.abs()).max(norm_scale * 1.0e-15);
                if apq.abs() <= 1.0e-15 * pair_scale {
                    continue;
                }
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d.data[p * n + p] = app - t * apq;
                d.data[q * n + q] = aqq + t * apq;
                d.data[p * n + q] = 0.0;
                d.data[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d.data[r * n + p];
                        let arq = d.data[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        d.data[r * n + p] = new_rp;
                        d.data[p * n + r] = new_rp;
                        d.data[r * n + q] = new_rq;
                        d.data[q * n + r] = new_rq;
                    }
                    let vrp = v.data[r * n + p];
                    let vrq = v.data[r * n + q];
                    v.data[r * n + p] = c * vrp - s * vrq;
                    v.data[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d.data[i * n + i], i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut eigvals = Vec::with_capacity(n);
    let mut eigvecs = Matrix::zeros(n, n);
    for (new_col, &(val, old_col)) in pairs.iter().enumerate() {
        eigvals.push(val);
        for r in 0..n {
            eigvecs.data[r * n + new_col] = v.data[r * n + old_col];
        }
    }
    Ok((eigvals, eigvecs))
}

/// Solves the linear least-squares problem `min_beta ||X * beta - y||_2` via column-pivoted
/// Householder QR factorization.
pub fn qr_least_squares(x: &Matrix, y: &[f64]) -> Result<QrSolution> {
    let qr = QrFactorization::factor(x)?;
    qr.solve(y)
}

/// Solves `(G + P) * beta = v` directly from precomputed Gram matrix `G = Phi^T Phi`,
/// right-hand side `v = Phi^T y`, and `y_norm2 = ||y||_2^2` in `O(q^3)`.
pub fn ridge_solve_from_gram(
    gram: &Matrix,
    penalty: &Matrix,
    rhs: &[f64],
    y_norm2: f64,
    n_obs: usize,
) -> Result<GramRidgeEval> {
    let q = gram.nrows();
    if q == 0 || gram.ncols() != q || penalty.nrows() != q || penalty.ncols() != q || rhs.len() != q
    {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("ridge_solve_from_gram"),
            expected: format!("{q}x{q} gram/penalty and rhs len {q}"),
            actual: format!(
                "G={}x{}, P={}x{}, rhs={}",
                gram.nrows(),
                gram.ncols(),
                penalty.nrows(),
                penalty.ncols(),
                rhs.len()
            ),
        });
    }
    let a = gram.add(penalty)?;

    // Symmetric diagonal equilibration D A D to improve conditioning when penalty scales span decades
    let mut diag_scale = vec![1.0; q];
    for (i, ds) in diag_scale.iter_mut().enumerate() {
        let aii = a.data[i * q + i];
        if aii > 0.0 && aii.is_finite() {
            *ds = 1.0 / aii.sqrt();
        }
    }
    let mut a_eq = Matrix::zeros(q, q);
    let mut g_eq = Matrix::zeros(q, q);
    let mut rhs_eq = vec![0.0; q];
    for (i, &di) in diag_scale.iter().enumerate() {
        rhs_eq[i] = di * rhs[i];
        for (j, &dj) in diag_scale.iter().enumerate() {
            a_eq.data[i * q + j] = di * a.data[i * q + j] * dj;
            g_eq.data[i * q + j] = di * gram.data[i * q + j] * dj;
        }
    }

    let (beta_eq, a_eq_inv_g_eq) = match cholesky_lower(&a_eq) {
        Ok(chol) => {
            let b_eq = cholesky_solve(&chol, &rhs_eq)?;
            let inv_g = cholesky_solve_matrix(&chol, &g_eq)?;
            (b_eq, inv_g)
        }
        Err(_) => match LuFactor::factor(&a_eq) {
            Ok(lu) => {
                let b_eq = lu.solve_vec(&rhs_eq)?;
                let inv_g = lu.solve_mat(&g_eq)?;
                (b_eq, inv_g)
            }
            Err(_) => {
                let mut a_reg = a_eq;
                for i in 0..q {
                    a_reg.data[i * q + i] += 1.0e-11;
                }
                let chol = cholesky_lower(&a_reg)?;
                let b_eq = cholesky_solve(&chol, &rhs_eq)?;
                let inv_g = cholesky_solve_matrix(&chol, &g_eq)?;
                (b_eq, inv_g)
            }
        },
    };

    let mut beta = vec![0.0; q];
    for i in 0..q {
        beta[i] = diag_scale[i] * beta_eq[i];
    }

    // tr(A^{-1} G) = tr(D A_eq^{-1} D G) = tr(A_eq^{-1} (D G D))
    let mut edf = 0.0;
    for i in 0..q {
        edf += a_eq_inv_g_eq.data[i * q + i];
    }
    edf = edf.clamp(0.0, (n_obs as f64).min(q as f64));

    let g_beta = gram.matvec(&beta)?;
    let v_dot_beta = dot_kahan(rhs, &beta);
    let beta_g_beta = dot_kahan(&beta, &g_beta);
    let rss = (y_norm2 - 2.0 * v_dot_beta + beta_g_beta).max(0.0);

    let n_f = n_obs as f64;
    let denom = n_f - edf;
    let gcv = if denom > 1.0e-12 {
        n_f * rss / (denom * denom)
    } else {
        f64::INFINITY
    };

    Ok(GramRidgeEval {
        coefficients: beta,
        rss,
        edf,
        gcv,
    })
}

/// Solves the penalized least-squares system `(Phi^T Phi + P) beta = Phi^T y` and computes exact
/// `edf = tr((G + P)^{-1} G)` and GCV score.
pub fn ridge_solve(phi: &Matrix, penalty: &Matrix, y: &[f64]) -> Result<RidgeSolution> {
    let n = phi.nrows();
    let q = phi.ncols();
    if n == 0 || q == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("ridge_solve"),
        });
    }
    if y.len() != n {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("ridge_solve y"),
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if penalty.nrows() != q || penalty.ncols() != q {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("ridge_solve penalty"),
            expected: format!("{q}x{q}"),
            actual: format!("{}x{}", penalty.nrows(), penalty.ncols()),
        });
    }
    let gram = phi.gram();
    let rhs = phi.t_matvec(y)?;
    let y_norm2 = dot_kahan(y, y);
    let eval = ridge_solve_from_gram(&gram, penalty, &rhs, y_norm2, n)?;

    let fitted = phi.matvec(&eval.coefficients)?;
    let mut sq_res = Vec::with_capacity(n);
    for i in 0..n {
        let r = y[i] - fitted[i];
        sq_res.push(r * r);
    }
    let rss = kahan_sum(&sq_res);
    let n_f = n as f64;
    let denom = n_f - eval.edf;
    let gcv = if denom > 1.0e-12 {
        n_f * rss / (denom * denom)
    } else {
        f64::INFINITY
    };

    Ok(RidgeSolution {
        coefficients: eval.coefficients,
        fitted,
        rss,
        edf: eval.edf,
        gcv,
    })
}

/// Computes the matrix exponential `exp(A)` using scaling-and-squaring Padé `[13/13]` (Higham 2005).
pub fn matrix_exp(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    if n == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("matrix_exp"),
        });
    }
    if n != a.ncols() {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("matrix_exp"),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }

    const THETA_13: f64 = 5.371_920_351_148_152;
    const B: [f64; 14] = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ];

    let norm1 = a.norm_1();
    let s: u32 = if norm1 > THETA_13 {
        let log_val = (norm1 / THETA_13).log2().ceil();
        if log_val <= 0.0 {
            0
        } else if log_val > 60.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("matrix_exp"),
                detail: format!("matrix norm {norm1:.3e} too large for scaling-and-squaring"),
            });
        } else {
            log_val as u32
        }
    } else {
        0
    };

    let scale = 2.0_f64.powi(-(s as i32));
    let b = a.scale(scale)?;
    let b2 = b.matmul(&b)?;
    let b4 = b2.matmul(&b2)?;
    let b6 = b2.matmul(&b4)?;
    let eye = Matrix::identity(n);

    let mut u_hi = Matrix::zeros(n, n);
    let mut u_lo = Matrix::zeros(n, n);
    let mut v_hi = Matrix::zeros(n, n);
    let mut v_lo = Matrix::zeros(n, n);
    let nn = n * n;
    for idx in 0..nn {
        let e2 = b2.data[idx];
        let e4 = b4.data[idx];
        let e6 = b6.data[idx];
        let ei = eye.data[idx];
        u_hi.data[idx] = B[13] * e6 + B[11] * e4 + B[9] * e2;
        u_lo.data[idx] = B[7] * e6 + B[5] * e4 + B[3] * e2 + B[1] * ei;
        v_hi.data[idx] = B[12] * e6 + B[10] * e4 + B[8] * e2;
        v_lo.data[idx] = B[6] * e6 + B[4] * e4 + B[2] * e2 + B[0] * ei;
    }

    let u_inner = b6.matmul(&u_hi)?.add(&u_lo)?;
    let u = b.matmul(&u_inner)?;
    let v = b6.matmul(&v_hi)?.add(&v_lo)?;

    let lhs = v.sub(&u)?;
    let rhs = v.add(&u)?;
    let mut r = lu_solve_matrix(&lhs, &rhs)?;
    if s > 0 {
        let mut r_next = Matrix::zeros(n, n);
        for _ in 0..s {
            r.matmul_into(&r, &mut r_next)?;
            std::mem::swap(&mut r, &mut r_next);
        }
    }
    Ok(r)
}

/// Bracketed safeguarded scalar Newton–Raphson root-finder for `f(x) = 0` on `[lo, hi]`.
pub fn newton_raphson_1d<F>(
    mut lo: f64,
    mut hi: f64,
    tol: f64,
    max_iter: usize,
    mut f_and_df: F,
) -> Result<f64>
where
    F: FnMut(f64) -> (f64, f64),
{
    if !lo.is_finite() || !hi.is_finite() || lo > hi || !tol.is_finite() || tol <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("newton_raphson_1d"),
            detail: format!("require finite lo <= hi and tol > 0, got [{lo}, {hi}], tol={tol}"),
        });
    }
    let (mut f_lo, _) = f_and_df(lo);
    if !f_lo.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("newton_raphson_1d f(lo)"),
            value: f_lo,
        });
    }
    if f_lo.abs() <= tol {
        return Ok(lo);
    }
    let (f_hi, _) = f_and_df(hi);
    if !f_hi.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("newton_raphson_1d f(hi)"),
            value: f_hi,
        });
    }
    if f_hi.abs() <= tol {
        return Ok(hi);
    }
    if (f_lo > 0.0 && f_hi > 0.0) || (f_lo < 0.0 && f_hi < 0.0) {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("newton_raphson_1d"),
            detail: format!("root not bracketed: f({lo})={f_lo:.3e}, f({hi})={f_hi:.3e}"),
        });
    }

    let mut x = 0.5 * (lo + hi);
    let mut last_res = f64::INFINITY;
    for _ in 0..max_iter {
        let (fx, dfx) = f_and_df(x);
        if !fx.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("newton_raphson_1d f(x)"),
                value: fx,
            });
        }
        last_res = fx.abs();
        if last_res <= tol || (hi - lo) <= tol * (1.0 + x.abs()) {
            return Ok(x);
        }
        if (fx > 0.0 && f_lo > 0.0) || (fx < 0.0 && f_lo < 0.0) {
            lo = x;
            f_lo = fx;
        } else {
            hi = x;
        }
        let x_new = if dfx.is_finite() && dfx.abs() > 1.0e-30 {
            let cand = x - fx / dfx;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        let step = (x_new - x).abs();
        x = x_new;
        if step <= tol * (1.0 + x.abs()) && (hi - lo) <= 10.0 * tol * (1.0 + x.abs()) {
            return Ok(x);
        }
    }
    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("newton_raphson_1d"),
        iterations: max_iter,
        residual: last_res,
    })
}

/// Output of unconstrained quasi-Newton BFGS minimization.
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsResult {
    /// Minimizing parameter vector `x*`.
    pub minimizer: Vec<f64>,
    /// Objective value `f(x*)`.
    pub objective: f64,
    /// Gradient Euclidean norm `||grad f(x*)||_2` at termination.
    pub grad_norm: f64,
    /// Number of BFGS outer iterations executed.
    pub iterations: usize,
}

/// Unconstrained quasi-Newton BFGS minimization with Armijo backtracking line search.
pub fn bfgs_minimize<F>(
    x0: &[f64],
    grad_tol: f64,
    max_iter: usize,
    mut eval_f_grad: F,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let d = x0.len();
    if d == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("bfgs_minimize::x0"),
        });
    }
    for (i, &val) in x0.iter().enumerate() {
        if !val.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("bfgs_minimize::x0[{i}]"),
                value: val,
            });
        }
    }
    if !grad_tol.is_finite() || grad_tol <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("bfgs_minimize::grad_tol"),
            detail: format!("grad_tol must be finite and > 0, got {grad_tol}"),
        });
    }

    let mut x = x0.to_vec();
    let (mut f_val, mut grad) = eval_f_grad(&x)?;
    if !f_val.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("bfgs_minimize::f(x0)"),
            value: f_val,
        });
    }
    if grad.len() != d {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("bfgs_minimize::grad"),
            expected: format!("{d}"),
            actual: format!("{}", grad.len()),
        });
    }
    for (i, &gv) in grad.iter().enumerate() {
        if !gv.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("bfgs_minimize::grad(x0)[{i}]"),
                value: gv,
            });
        }
    }
    let mut h_inv = Matrix::identity(d);
    let mut p = vec![0.0; d];
    let mut x_trial = vec![0.0; d];
    let mut s = vec![0.0; d];
    let mut y = vec![0.0; d];
    let mut hg = vec![0.0; d];
    let mut hy = vec![0.0; d];

    for iter in 0..max_iter {
        let g_norm = dot_kahan(&grad, &grad).sqrt();
        if g_norm <= grad_tol {
            return Ok(BfgsResult {
                minimizer: x,
                objective: f_val,
                grad_norm: g_norm,
                iterations: iter,
            });
        }

        h_inv.matvec_into(&grad, &mut hg)?;
        for j in 0..d {
            p[j] = -hg[j];
        }
        let mut dir_deriv = dot_kahan(&grad, &p);
        if dir_deriv >= 0.0 {
            h_inv.as_mut_slice().fill(0.0);
            for i in 0..d {
                h_inv.data[i * d + i] = 1.0;
            }
            for j in 0..d {
                p[j] = -grad[j];
            }
            dir_deriv = -dot_kahan(&grad, &grad);
        }

        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ls in 0..45 {
            for j in 0..d {
                x_trial[j] = x[j] + step * p[j];
            }
            if let Ok((f_try, g_try)) = eval_f_grad(&x_trial) {
                if f_try.is_finite()
                    && g_try.len() == d
                    && g_try.iter().all(|v| v.is_finite())
                    && f_try <= f_val + 1.0e-4 * step * dir_deriv
                {
                    accepted = Some((f_try, g_try));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((f_next, g_next)) = accepted else {
            if g_norm <= grad_tol {
                return Ok(BfgsResult {
                    minimizer: x,
                    objective: f_val,
                    grad_norm: g_norm,
                    iterations: iter,
                });
            }
            return Err(MarkovceaError::ConvergenceFailed {
                algorithm: String::from("bfgs_minimize line search"),
                iterations: iter,
                residual: g_norm,
            });
        };

        for j in 0..d {
            s[j] = x_trial[j] - x[j];
            y[j] = g_next[j] - grad[j];
        }
        let sy = dot_kahan(&s, &y);
        let s_norm = dot_kahan(&s, &s).sqrt();

        x.copy_from_slice(&x_trial);
        f_val = f_next;
        grad = g_next;

        if s_norm <= 1.0e-15 * (1.0 + dot_kahan(&x, &x).sqrt()) {
            let g_norm_end = dot_kahan(&grad, &grad).sqrt();
            if g_norm_end <= grad_tol {
                return Ok(BfgsResult {
                    minimizer: x,
                    objective: f_val,
                    grad_norm: g_norm_end,
                    iterations: iter + 1,
                });
            }
            return Err(MarkovceaError::ConvergenceFailed {
                algorithm: String::from("bfgs_minimize step underflow"),
                iterations: iter + 1,
                residual: g_norm_end,
            });
        }

        if sy > 1.0e-14 * s_norm * dot_kahan(&y, &y).sqrt() {
            let rho = 1.0 / sy;
            h_inv.matvec_into(&y, &mut hy)?;
            let yhy = dot_kahan(&y, &hy);
            let coef = rho * (1.0 + rho * yhy);
            for i in 0..d {
                for j in 0..d {
                    let updated = h_inv.data[i * d + j] - rho * (s[i] * hy[j] + hy[i] * s[j])
                        + coef * s[i] * s[j];
                    h_inv.data[i * d + j] = updated;
                }
            }
        }
    }

    let g_norm = dot_kahan(&grad, &grad).sqrt();
    if g_norm <= grad_tol {
        return Ok(BfgsResult {
            minimizer: x,
            objective: f_val,
            grad_norm: g_norm,
            iterations: max_iter,
        });
    }
    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("bfgs_minimize"),
        iterations: max_iter,
        residual: g_norm,
    })
}

/// Output of adaptive Dormand–Prince RK45 ODE integration.
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Result {
    /// Final state vector `y(t_end)`.
    pub y_end: Vec<f64>,
    /// Number of accepted adaptive steps.
    pub accepted_steps: usize,
    /// Number of rejected adaptive steps.
    pub rejected_steps: usize,
}

/// Adaptive Dormand–Prince 5(4) Runge–Kutta ODE solver integrating `dy/dt = rhs(t, y)`
/// from `t0` to `t_end` (e.g., inhomogeneous continuous-time Kolmogorov forward ODEs).
pub fn dormand_prince_rk45<F>(
    t0: f64,
    t_end: f64,
    y0: &[f64],
    rtol: f64,
    atol: f64,
    mut rhs: F,
) -> Result<Rk45Result>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<()>,
{
    if !t0.is_finite() || !t_end.is_finite() || t_end < t0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("dormand_prince_rk45::time"),
            detail: format!("require finite t0 <= t_end, got [{t0}, {t_end}]"),
        });
    }
    if y0.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("dormand_prince_rk45::y0"),
        });
    }
    for (i, &val) in y0.iter().enumerate() {
        if !val.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("dormand_prince_rk45::y0[{i}]"),
                value: val,
            });
        }
    }
    if !rtol.is_finite() || !atol.is_finite() || rtol <= 0.0 || atol <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("dormand_prince_rk45::tolerances"),
            detail: format!("require rtol > 0 and atol > 0, got rtol={rtol}, atol={atol}"),
        });
    }
    let d = y0.len();
    let mut y = y0.to_vec();
    if (t_end - t0).abs() == 0.0 {
        return Ok(Rk45Result {
            y_end: y,
            accepted_steps: 0,
            rejected_steps: 0,
        });
    }

    let mut t = t0;
    let mut h = ((t_end - t0) * 0.05).min(t_end - t0);
    let mut k1 = vec![0.0; d];
    let mut k2 = vec![0.0; d];
    let mut k3 = vec![0.0; d];
    let mut k4 = vec![0.0; d];
    let mut k5 = vec![0.0; d];
    let mut k6 = vec![0.0; d];
    let mut k7 = vec![0.0; d];
    let mut y_tmp = vec![0.0; d];
    let mut y5 = vec![0.0; d];

    rhs(t, &y, &mut k1)?;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let max_steps = 100_000usize;

    for _ in 0..max_steps {
        if t >= t_end {
            return Ok(Rk45Result {
                y_end: y,
                accepted_steps,
                rejected_steps,
            });
        }
        if t + h > t_end {
            h = t_end - t;
        }

        for i in 0..d {
            y_tmp[i] = y[i] + h * (0.2 * k1[i]);
        }
        rhs(t + 0.2 * h, &y_tmp, &mut k2)?;

        for i in 0..d {
            y_tmp[i] = y[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
        }
        rhs(t + 0.3 * h, &y_tmp, &mut k3)?;

        for i in 0..d {
            y_tmp[i] =
                y[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
        }
        rhs(t + 0.8 * h, &y_tmp, &mut k4)?;

        for i in 0..d {
            y_tmp[i] = y[i]
                + h * ((19_372.0 / 6_561.0) * k1[i] - (25_360.0 / 2_187.0) * k2[i]
                    + (64_448.0 / 6_561.0) * k3[i]
                    - (212.0 / 729.0) * k4[i]);
        }
        rhs(t + (8.0 / 9.0) * h, &y_tmp, &mut k5)?;

        for i in 0..d {
            y_tmp[i] = y[i]
                + h * ((9_017.0 / 3_168.0) * k1[i] - (355.0 / 33.0) * k2[i]
                    + (46_732.0 / 5_247.0) * k3[i]
                    + (49.0 / 176.0) * k4[i]
                    - (5_103.0 / 18_656.0) * k5[i]);
        }
        rhs(t + h, &y_tmp, &mut k6)?;

        for i in 0..d {
            y5[i] = y[i]
                + h * ((35.0 / 384.0) * k1[i]
                    + (500.0 / 1_113.0) * k3[i]
                    + (125.0 / 192.0) * k4[i]
                    - (2_187.0 / 6_784.0) * k5[i]
                    + (11.0 / 84.0) * k6[i]);
        }
        rhs(t + h, &y5, &mut k7)?;

        let mut err_sq = 0.0;
        for i in 0..d {
            let err_i = h
                * ((71.0 / 57_600.0) * k1[i] - (71.0 / 16_695.0) * k3[i]
                    + (71.0 / 1_920.0) * k4[i]
                    - (17_253.0 / 339_200.0) * k5[i]
                    + (22.0 / 525.0) * k6[i]
                    - (1.0 / 40.0) * k7[i]);
            let sc = atol + rtol * y[i].abs().max(y5[i].abs());
            let ratio = err_i / sc;
            err_sq += ratio * ratio;
        }
        let err_norm = (err_sq / (d as f64)).sqrt();
        if !err_norm.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("dormand_prince_rk45::err_norm"),
                value: err_norm,
            });
        }

        if err_norm <= 1.0 {
            t += h;
            y.copy_from_slice(&y5);
            k1.copy_from_slice(&k7); // FSAL property
            accepted_steps += 1;
            let fac = if err_norm == 0.0 {
                5.0
            } else {
                (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= fac;
        } else {
            rejected_steps += 1;
            let fac = (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5);
            h *= fac;
            if h <= 1.0e-15 * (1.0 + t.abs()) {
                return Err(MarkovceaError::ConvergenceFailed {
                    algorithm: String::from("dormand_prince_rk45 step underflow"),
                    iterations: accepted_steps + rejected_steps,
                    residual: err_norm,
                });
            }
        }
    }

    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("dormand_prince_rk45 max_steps"),
        iterations: max_steps,
        residual: t_end - t,
    })
}

// ============================================================================
// Blocked Level-3 Kernels (GEMM, Gram, Column-Pivoted QP3, Compact-WY QR)
// ============================================================================

/// L1/L2 cache-tiled (`64x64x64`) 4-row register-blocked dense matrix multiplication
/// `C += A * B` (row-major `m x k_dim` times `k_dim x n` into pre-zeroed `m x n`).
fn matmul_blocked_slices(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k_dim: usize, n: usize) {
    let mut ib = 0usize;
    while ib < m {
        let i_end = (ib + GEMM_TILE_M).min(m);
        let mut kb = 0usize;
        while kb < k_dim {
            let k_end = (kb + GEMM_TILE_K).min(k_dim);
            let mut jb = 0usize;
            while jb < n {
                let j_end = (jb + GEMM_TILE_N).min(n);
                let mut i = ib;
                while i + 4 <= i_end {
                    let a0_base = i * k_dim;
                    let a1_base = (i + 1) * k_dim;
                    let a2_base = (i + 2) * k_dim;
                    let a3_base = (i + 3) * k_dim;
                    let (c_top, c_rest1) = c[i * n..(i + 4) * n].split_at_mut(n);
                    let (c_row1, c_rest2) = c_rest1.split_at_mut(n);
                    let (c_row2, c_row3) = c_rest2.split_at_mut(n);
                    let c0 = &mut c_top[jb..j_end];
                    let c1 = &mut c_row1[jb..j_end];
                    let c2 = &mut c_row2[jb..j_end];
                    let c3 = &mut c_row3[jb..j_end];

                    for k in kb..k_end {
                        let av0 = a[a0_base + k];
                        let av1 = a[a1_base + k];
                        let av2 = a[a2_base + k];
                        let av3 = a[a3_base + k];
                        if av0 == 0.0 && av1 == 0.0 && av2 == 0.0 && av3 == 0.0 {
                            continue;
                        }
                        let b_tile = &b[k * n + jb..k * n + j_end];
                        let (bc, b_rem) = b_tile.as_chunks::<4>();
                        let (c0c, c0r) = c0.as_chunks_mut::<4>();
                        let (c1c, c1r) = c1.as_chunks_mut::<4>();
                        let (c2c, c2r) = c2.as_chunks_mut::<4>();
                        let (c3c, c3r) = c3.as_chunks_mut::<4>();
                        for ((((d0, d1), d2), d3), bv) in c0c
                            .iter_mut()
                            .zip(c1c.iter_mut())
                            .zip(c2c.iter_mut())
                            .zip(c3c.iter_mut())
                            .zip(bc.iter())
                        {
                            let b0 = bv[0];
                            let b1 = bv[1];
                            let b2 = bv[2];
                            let b3 = bv[3];
                            d0[0] += av0 * b0;
                            d0[1] += av0 * b1;
                            d0[2] += av0 * b2;
                            d0[3] += av0 * b3;
                            d1[0] += av1 * b0;
                            d1[1] += av1 * b1;
                            d1[2] += av1 * b2;
                            d1[3] += av1 * b3;
                            d2[0] += av2 * b0;
                            d2[1] += av2 * b1;
                            d2[2] += av2 * b2;
                            d2[3] += av2 * b3;
                            d3[0] += av3 * b0;
                            d3[1] += av3 * b1;
                            d3[2] += av3 * b2;
                            d3[3] += av3 * b3;
                        }
                        for ((((d0, d1), d2), d3), &bv) in c0r
                            .iter_mut()
                            .zip(c1r.iter_mut())
                            .zip(c2r.iter_mut())
                            .zip(c3r.iter_mut())
                            .zip(b_rem.iter())
                        {
                            *d0 += av0 * bv;
                            *d1 += av1 * bv;
                            *d2 += av2 * bv;
                            *d3 += av3 * bv;
                        }
                    }
                    i += 4;
                }
                while i < i_end {
                    let row_i = i * k_dim;
                    let c_tile = &mut c[i * n + jb..i * n + j_end];
                    for k in kb..k_end {
                        let av = a[row_i + k];
                        if av == 0.0 {
                            continue;
                        }
                        let b_tile = &b[k * n + jb..k * n + j_end];
                        axpy_unrolled4(c_tile, av, b_tile);
                    }
                    i += 1;
                }
                jb += GEMM_TILE_N;
            }
            kb += GEMM_TILE_K;
        }
        ib += GEMM_TILE_M;
    }
}

/// Accumulates upper-triangular `data^T * data` into `g` (`q x q`), using `64x64` L1-resident
/// blocks whenever `q > BLOCK_THRESHOLD`.
fn gram_accumulate_upper(data: &[f64], q: usize, g: &mut [f64]) {
    if q <= BLOCK_THRESHOLD {
        for row in data.chunks_exact(q) {
            for (i, &ri) in row.iter().enumerate() {
                if ri == 0.0 {
                    continue;
                }
                let dst = &mut g[i * q + i..(i + 1) * q];
                let src = &row[i..];
                axpy_unrolled4(dst, ri, src);
            }
        }
        return;
    }
    let n = data.len() / q;
    const RB: usize = 64;
    let mut rb = 0usize;
    while rb < n {
        let r_end = (rb + RB).min(n);
        let mut ib = 0usize;
        while ib < q {
            let i_end = (ib + GEMM_TILE_M).min(q);
            let mut jb = ib;
            while jb < q {
                let j_end = (jb + GEMM_TILE_N).min(q);
                for r in rb..r_end {
                    let row = &data[r * q..(r + 1) * q];
                    for i in ib..i_end {
                        let ri = row[i];
                        if ri == 0.0 {
                            continue;
                        }
                        let j_start = jb.max(i);
                        if j_start < j_end {
                            let dst = &mut g[i * q + j_start..i * q + j_end];
                            let src = &row[j_start..j_end];
                            axpy_unrolled4(dst, ri, src);
                        }
                    }
                }
                jb += GEMM_TILE_N;
            }
            ib += GEMM_TILE_M;
        }
        rb += RB;
    }
}

/// LAPACK `DGEQP3`-style O(1) column-norm downdate with automatic exact recomputation guard.
#[inline]
fn downdate_col_norm(cur_norm: &mut f64, orig_norm: &mut f64, top_val: f64, tail: &[f64]) {
    let cn = *cur_norm;
    if cn == 0.0 {
        return;
    }
    let ratio = top_val.abs() / cn;
    let temp = (1.0 - ratio * ratio).max(0.0);
    let scale_ratio = if *orig_norm > 0.0 {
        cn / *orig_norm
    } else {
        0.0
    };
    let check = temp * scale_ratio * scale_ratio;
    if check <= 1.0e-4 || !temp.is_finite() {
        let exact = norm_scaled(tail);
        *cur_norm = exact;
        *orig_norm = exact;
    } else {
        *cur_norm = cn * temp.sqrt();
    }
}

/// LAPACK `DGEQP3` (Quintana-Ortí, Sun & Bischof 1998) blocked Level-3 column-pivoted
/// Householder QR factorization for dense matrices with `nrows > 64 && ncols > 64`.
#[allow(clippy::too_many_arguments)]
fn qr_pivoted_blocked_qp3(
    a: &mut [f64],
    n: usize,
    q: usize,
    k_max: usize,
    perm: &mut [usize],
    col_norms: &mut [f64],
    orig_norms: &mut [f64],
    taus: &mut [f64],
) {
    let mut f_mat = vec![0.0; q * QR_WY_BLOCK];
    let mut v_dot = vec![0.0; QR_WY_BLOCK];

    let mut k0 = 0usize;
    while k0 < k_max {
        let b_max = QR_WY_BLOCK.min(k_max - k0);
        let mut s_done = 0usize;

        while s_done < b_max {
            let k = k0 + s_done;
            let mut piv = k;
            let mut max_norm = col_norms[k];
            for (j, &cn) in col_norms.iter().enumerate().skip(k + 1) {
                if cn > max_norm {
                    max_norm = cn;
                    piv = j;
                }
            }
            if piv != k {
                perm.swap(k, piv);
                col_norms.swap(k, piv);
                orig_norms.swap(k, piv);
                let col_k_start = k * n;
                let col_p_start = piv * n;
                for i in 0..n {
                    a.swap(col_k_start + i, col_p_start + i);
                }
                for r in 0..s_done {
                    f_mat.swap(k * QR_WY_BLOCK + r, piv * QR_WY_BLOCK + r);
                }
            }

            // Apply delayed updates from previous `s_done` panel reflectors to column `k`
            if s_done > 0 {
                let (left_panel, rest) = a.split_at_mut(k * n);
                let col_k = &mut rest[..n];
                let f_row = &f_mat[k * QR_WY_BLOCK..k * QR_WY_BLOCK + s_done];
                for (r, &f_kr) in f_row.iter().enumerate() {
                    if f_kr == 0.0 {
                        continue;
                    }
                    let kr = k0 + r;
                    let vr = &left_panel[kr * n..(kr + 1) * n];
                    if kr >= k {
                        col_k[kr] -= f_kr;
                    }
                    let start = (kr + 1).max(k);
                    if start < n {
                        axpy_unrolled4(&mut col_k[start..n], -f_kr, &vr[start..n]);
                    }
                }
            }

            // Compute Householder reflector for column `k`
            let col_k_base = k * n;
            let col_sub = &a[col_k_base + k..col_k_base + n];
            let x0 = col_sub[0];
            let max_sub = col_sub.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let (tau, active_tail) = if max_sub == 0.0 {
                (0.0, false)
            } else {
                let (norm_x, has_tail) = if !(1.0e-140..=1.0e140).contains(&max_sub) {
                    let inv_s = 1.0 / max_sub;
                    let mut tail_sq = 0.0;
                    for &v in &col_sub[1..] {
                        let sv = v * inv_s;
                        tail_sq += sv * sv;
                    }
                    let sx0 = x0 * inv_s;
                    (max_sub * (sx0 * sx0 + tail_sq).sqrt(), tail_sq > 0.0)
                } else {
                    let sigma = sum_sq_unrolled4(&col_sub[1..]);
                    ((x0 * x0 + sigma).sqrt(), sigma > 0.0)
                };
                if norm_x == 0.0 || !has_tail {
                    (0.0, false)
                } else {
                    let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
                    let v0 = x0 - alpha;
                    let tau_k = -v0 / alpha;
                    let inv_v0 = 1.0 / v0;
                    for val in &mut a[col_k_base + k + 1..col_k_base + n] {
                        *val *= inv_v0;
                    }
                    a[col_k_base + k] = alpha;
                    (tau_k, true)
                }
            };
            taus[k] = tau;

            // Compute column `s_done` of F: F[j, s_done] = tau * (A_cur[:, j]^T v_k) for j > k
            if active_tail && k + 1 < q {
                let (left_all, right_cols) = a.split_at_mut((k + 1) * n);
                let vk_tail = &left_all[col_k_base + k + 1..col_k_base + n];

                // v_dot[r] = v_r^T * v_k for r in 0..s_done
                for (r, slot) in v_dot.iter_mut().enumerate().take(s_done) {
                    let kr = k0 + r;
                    let vr = &left_all[kr * n..(kr + 1) * n];
                    *slot = vr[k] + dot_unrolled4(&vr[k + 1..n], vk_tail);
                }

                // F[j, s_done] = tau * (a_orig[:, j]^T v_k - sum_{r < s_done} F[j, r] * v_dot[r])
                for j in (k + 1)..q {
                    let col_j = &mut right_cols[(j - (k + 1)) * n..(j - k) * n];
                    let mut raw_dot = col_j[k] + dot_unrolled4(&col_j[k + 1..n], vk_tail);
                    let f_j = &mut f_mat[j * QR_WY_BLOCK..(j + 1) * QR_WY_BLOCK];
                    for (r, &vd) in v_dot.iter().enumerate().take(s_done) {
                        raw_dot -= f_j[r] * vd;
                    }
                    let fj_s = tau * raw_dot;
                    f_j[s_done] = fj_s;

                    // Update row `k` of column `j` with ALL panel reflectors 0..=s_done
                    let mut row_k_val = col_j[k];
                    for (r, &f_jr) in f_j.iter().enumerate().take(s_done) {
                        let kr = k0 + r;
                        row_k_val -= left_all[kr * n + k] * f_jr;
                    }
                    row_k_val -= fj_s;
                    col_j[k] = row_k_val;
                }
            } else {
                for j in (k + 1)..q {
                    f_mat[j * QR_WY_BLOCK + s_done] = 0.0;
                    if s_done > 0 {
                        let (left_all, right_cols) = a.split_at_mut((k + 1) * n);
                        let col_j = &mut right_cols[(j - (k + 1)) * n..(j - k) * n];
                        let f_j = &f_mat[j * QR_WY_BLOCK..j * QR_WY_BLOCK + s_done];
                        let mut row_k_val = col_j[k];
                        for (r, &f_jr) in f_j.iter().enumerate() {
                            let kr = k0 + r;
                            row_k_val -= left_all[kr * n + k] * f_jr;
                        }
                        col_j[k] = row_k_val;
                    }
                }
            }

            s_done += 1;

            // Downdate trailing column norms; if any column needs exact recomputation, flush panel early
            let mut need_recompute = false;
            for j in (k + 1)..q {
                let cn = col_norms[j];
                if cn == 0.0 {
                    continue;
                }
                let r_kj = a[j * n + k].abs();
                let ratio = r_kj / cn;
                let temp = (1.0 - ratio * ratio).max(0.0);
                let scale_ratio = if orig_norms[j] > 0.0 {
                    cn / orig_norms[j]
                } else {
                    0.0
                };
                if temp * scale_ratio * scale_ratio <= 1.0e-4 || !temp.is_finite() {
                    need_recompute = true;
                    break;
                }
                col_norms[j] = cn * temp.sqrt();
            }
            if need_recompute {
                break;
            }
        }

        // Level-3 trailing update: A[k1..n, k1..q] -= V_panel[k1..n, 0..s_done] * F[k1..q, 0..s_done]^T
        let k1 = k0 + s_done;
        if k1 < q && k1 < n && s_done > 0 {
            let (left_all, right_cols) = a.split_at_mut(k1 * n);
            const ROW_TILE: usize = 64;
            let mut rb = k1;
            while rb < n {
                let r_end = (rb + ROW_TILE).min(n);
                for j_off in 0..(q - k1) {
                    let j = k1 + j_off;
                    let col_j_tile = &mut right_cols[j_off * n + rb..j_off * n + r_end];
                    let f_j = &f_mat[j * QR_WY_BLOCK..j * QR_WY_BLOCK + s_done];
                    for (r, &f_jr) in f_j.iter().enumerate() {
                        if f_jr == 0.0 {
                            continue;
                        }
                        let kr = k0 + r;
                        let v_tile = &left_all[kr * n + rb..kr * n + r_end];
                        axpy_unrolled4(col_j_tile, -f_jr, v_tile);
                    }
                }
                rb += ROW_TILE;
            }
        }

        // Recompute any downdated column norms whose accuracy dropped below threshold
        if k1 < q && k1 < n {
            for j in k1..q {
                let cn = col_norms[j];
                let r_prev = a[j * n + (k1 - 1)].abs();
                let need = cn == 0.0
                    || !cn.is_finite()
                    || (orig_norms[j] > 0.0 && (cn / orig_norms[j]).powi(2) <= 1.0e-3)
                    || r_prev >= 0.99 * cn;
                if need {
                    let exact = norm_scaled(&a[j * n + k1..(j + 1) * n]);
                    col_norms[j] = exact;
                    orig_norms[j] = exact;
                }
            }
        }

        k0 = k1;
    }
}

/// Pre-allocated scratch buffers for zero-allocation Compact-WY blocked Householder QR
/// (`DLARFT` + `DLARFB`).
#[derive(Debug, Clone, Default)]
pub(crate) struct QrBlockScratch {
    t_wy: Vec<f64>,
    w_buf: Vec<f64>,
    z_buf: Vec<f64>,
}

impl QrBlockScratch {
    pub(crate) fn new(max_cols: usize) -> Self {
        Self {
            t_wy: vec![0.0; QR_WY_BLOCK * QR_WY_BLOCK],
            w_buf: vec![0.0; max_cols * QR_WY_BLOCK],
            z_buf: vec![0.0; QR_WY_BLOCK],
        }
    }

    fn ensure_capacity(&mut self, max_cols: usize) {
        if self.t_wy.len() < QR_WY_BLOCK * QR_WY_BLOCK {
            self.t_wy.resize(QR_WY_BLOCK * QR_WY_BLOCK, 0.0);
        }
        let need_w = max_cols.saturating_mul(QR_WY_BLOCK);
        if self.w_buf.len() < need_w {
            self.w_buf.resize(need_w, 0.0);
        }
        if self.z_buf.len() < QR_WY_BLOCK {
            self.z_buf.resize(QR_WY_BLOCK, 0.0);
        }
    }
}

/// Builds the `b x b` upper-triangular Compact-WY factor `T_wy` (LAPACK `DLARFT`)
/// for panel columns `k0..k0+b` of column-major `a` (`m x _`), with active row bound `m_act`.
#[allow(clippy::too_many_arguments)]
fn build_compact_wy_t(
    a: &[f64],
    m: usize,
    m_act: usize,
    k0: usize,
    b: usize,
    taus: &[f64],
    t_wy: &mut [f64],
    z_buf: &mut [f64],
) {
    t_wy[..b * b].fill(0.0);
    for i in 0..b {
        let tau_i = taus[k0 + i];
        if tau_i == 0.0 {
            continue;
        }
        t_wy[i * b + i] = tau_i;
        if i == 0 {
            continue;
        }
        let ki = k0 + i;
        let vi_tail = &a[ki * m + ki + 1..ki * m + m_act];
        for (r, z_slot) in z_buf.iter_mut().enumerate().take(i) {
            let kr = k0 + r;
            let vr_col = &a[kr * m..kr * m + m_act];
            let dot = vr_col[ki] + dot_unrolled4(&vr_col[ki + 1..m_act], vi_tail);
            *z_slot = -tau_i * dot;
        }
        // T[0..i, i] = T[0..i, 0..i] * z[0..i]
        for r in 0..i {
            let mut sum = 0.0;
            for (c, &zc) in z_buf.iter().enumerate().take(i).skip(r) {
                sum += t_wy[r * b + c] * zc;
            }
            t_wy[r * b + i] = sum;
        }
    }
}

/// Applies Compact-WY block reflector `Q_panel^T = I - V * T_wy^T * V^T` (LAPACK `DLARFB`)
/// from the left to `n_rhs` column-major vectors in `c` (`m x n_rhs`), spanning rows `k0..m_act`.
#[allow(clippy::too_many_arguments)]
fn apply_compact_wy_qt_to_cols(
    v_panel_a: &[f64],
    m: usize,
    m_act: usize,
    k0: usize,
    b: usize,
    t_wy: &[f64],
    c: &mut [f64],
    n_rhs: usize,
    w_buf: &mut [f64],
) {
    if n_rhs == 0 || b == 0 {
        return;
    }
    // 1. W = V^T * C  (stored as n_rhs rows of length b: w_buf[col * b + i])
    for col in 0..n_rhs {
        let c_col = &c[col * m..col * m + m_act];
        let w_row = &mut w_buf[col * b..(col + 1) * b];
        for (i, w_slot) in w_row.iter_mut().enumerate().take(b) {
            let ki = k0 + i;
            let vi_tail = &v_panel_a[ki * m + ki + 1..ki * m + m_act];
            *w_slot = c_col[ki] + dot_unrolled4(vi_tail, &c_col[ki + 1..m_act]);
        }
        // 2. W[col, :] = T_wy^T * W[col, :] (lower-triangular multiply in-place, reverse i)
        for i in (0..b).rev() {
            let mut sum = 0.0;
            for (r, &wr) in w_row.iter().enumerate().take(i + 1) {
                sum += t_wy[r * b + i] * wr;
            }
            w_row[i] = sum;
        }
    }

    // 3. C -= V * W (cache-tiled over rows of V and C so V stays L1-resident across all RHS cols)
    let k1 = (k0 + b).min(m_act);
    for col in 0..n_rhs {
        let c_col = &mut c[col * m..col * m + k1];
        let w_row = &w_buf[col * b..(col + 1) * b];
        for (i, &wi) in w_row.iter().enumerate().take(b) {
            if wi == 0.0 {
                continue;
            }
            let ki = k0 + i;
            c_col[ki] -= wi;
            if ki + 1 < k1 {
                let vi = &v_panel_a[ki * m + ki + 1..ki * m + k1];
                axpy_unrolled4(&mut c_col[ki + 1..k1], -wi, vi);
            }
        }
    }

    if k1 < m_act {
        const ROW_TILE: usize = 64;
        let mut rb = k1;
        while rb < m_act {
            let r_end = (rb + ROW_TILE).min(m_act);
            for col in 0..n_rhs {
                let c_tile = &mut c[col * m + rb..col * m + r_end];
                let w_row = &w_buf[col * b..(col + 1) * b];
                for (i, &wi) in w_row.iter().enumerate().take(b) {
                    if wi == 0.0 {
                        continue;
                    }
                    let ki = k0 + i;
                    let v_tile = &v_panel_a[ki * m + rb..ki * m + r_end];
                    axpy_unrolled4(c_tile, -wi, v_tile);
                }
            }
            rb += ROW_TILE;
        }
    }
}

/// Unpivoted Householder QR factorization in-place on column-major `m x n` matrix `a`,
/// dispatching to Compact-WY blocked Level-3 QR when `m > 64 && n >= 32`.
///
/// If `active_base_opt` is `Some(base)`, column `k` is known to be identically zero below row
/// `(base + k + 1).min(m)` (e.g., Wood §6.2.1 augmented QR with bottom diagonal jitter block).
/// Optionally records the Compact-WY `T_wy` blocks in `saved_t_blocks` for fast batch `Q^T` application.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpivoted_qr_in_place_with_scratch(
    a: &mut [f64],
    m: usize,
    n: usize,
    taus: &mut [f64],
    active_base_opt: Option<usize>,
    scratch: &mut QrBlockScratch,
    mut saved_t_blocks: Option<&mut Vec<f64>>,
) {
    let k_max = m.min(n);
    if k_max == 0 {
        return;
    }
    let use_blocked = m > BLOCK_THRESHOLD && k_max >= QR_WY_BLOCK;
    if !use_blocked {
        for k in 0..k_max {
            let m_act = active_base_opt.map_or(m, |base| (base + k + 1).min(m));
            let col_base = k * m;
            let sub = &a[col_base + k..col_base + m_act];
            let x0 = sub[0];
            let max_sub = sub.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_sub == 0.0 {
                taus[k] = 0.0;
                continue;
            }
            let (norm_x, has_tail) = if !(1.0e-140..=1.0e140).contains(&max_sub) {
                let inv_s = 1.0 / max_sub;
                let mut tail_sq = 0.0;
                for &v in &sub[1..] {
                    let sv = v * inv_s;
                    tail_sq += sv * sv;
                }
                let sx0 = x0 * inv_s;
                (max_sub * (sx0 * sx0 + tail_sq).sqrt(), tail_sq > 0.0)
            } else {
                let sigma = sum_sq_unrolled4(&sub[1..]);
                ((x0 * x0 + sigma).sqrt(), sigma > 0.0)
            };
            if norm_x == 0.0 || !has_tail {
                taus[k] = 0.0;
                continue;
            }

            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
            let v0 = x0 - alpha;
            let tau = -v0 / alpha;
            taus[k] = tau;

            let inv_v0 = 1.0 / v0;
            for val in &mut a[col_base + k + 1..col_base + m_act] {
                *val *= inv_v0;
            }
            a[col_base + k] = alpha;

            if k + 1 < n {
                let (left, right) = a.split_at_mut((k + 1) * m);
                let vk_tail = &left[col_base + k + 1..col_base + m_act];
                for col_j in right.chunks_exact_mut(m) {
                    let dot = col_j[k] + dot_unrolled4(vk_tail, &col_j[k + 1..m_act]);
                    let scale = tau * dot;
                    col_j[k] -= scale;
                    axpy_unrolled4(&mut col_j[k + 1..m_act], -scale, vk_tail);
                }
            }
        }
        return;
    }

    // Blocked Compact-WY Householder QR (LAPACK DGEQRF: panel + DLARFT + DLARFB)
    scratch.ensure_capacity(n);
    if let Some(ref mut saved) = saved_t_blocks {
        saved.clear();
    }

    let mut k0 = 0usize;
    while k0 < k_max {
        let b = QR_WY_BLOCK.min(k_max - k0);
        let k1 = k0 + b;
        let m_panel = active_base_opt.map_or(m, |base| (base + k1).min(m));

        // 1. Panel unblocked Householder factorization on columns k0..k1
        for k in k0..k1 {
            let m_act = active_base_opt.map_or(m, |base| (base + k + 1).min(m));
            let col_base = k * m;
            let sub = &a[col_base + k..col_base + m_act];
            let x0 = sub[0];
            let max_sub = sub.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_sub == 0.0 {
                taus[k] = 0.0;
                continue;
            }
            let (norm_x, has_tail) = if !(1.0e-140..=1.0e140).contains(&max_sub) {
                let inv_s = 1.0 / max_sub;
                let mut tail_sq = 0.0;
                for &v in &sub[1..] {
                    let sv = v * inv_s;
                    tail_sq += sv * sv;
                }
                let sx0 = x0 * inv_s;
                (max_sub * (sx0 * sx0 + tail_sq).sqrt(), tail_sq > 0.0)
            } else {
                let sigma = sum_sq_unrolled4(&sub[1..]);
                ((x0 * x0 + sigma).sqrt(), sigma > 0.0)
            };
            if norm_x == 0.0 || !has_tail {
                taus[k] = 0.0;
                continue;
            }

            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
            let v0 = x0 - alpha;
            let tau = -v0 / alpha;
            taus[k] = tau;

            let inv_v0 = 1.0 / v0;
            for val in &mut a[col_base + k + 1..col_base + m_act] {
                *val *= inv_v0;
            }
            a[col_base + k] = alpha;

            if k + 1 < k1 {
                let (left, right) = a.split_at_mut((k + 1) * m);
                let vk_tail = &left[col_base + k + 1..col_base + m_act];
                let panel_rem = k1 - (k + 1);
                for col_j in right[..panel_rem * m].chunks_exact_mut(m) {
                    let dot = col_j[k] + dot_unrolled4(vk_tail, &col_j[k + 1..m_act]);
                    let scale = tau * dot;
                    col_j[k] -= scale;
                    axpy_unrolled4(&mut col_j[k + 1..m_act], -scale, vk_tail);
                }
            }
        }

        // 2. Build Compact-WY upper-triangular block reflector T_wy (b x b)
        let need_t = k1 < n || saved_t_blocks.is_some();
        if need_t {
            build_compact_wy_t(
                a,
                m,
                m_panel,
                k0,
                b,
                taus,
                &mut scratch.t_wy,
                &mut scratch.z_buf,
            );
            if let Some(ref mut saved) = saved_t_blocks {
                saved.extend_from_slice(&scratch.t_wy[..b * b]);
            }
        }

        // 3. Apply Q_panel^T to trailing columns k1..n via Level-3 DLARFB
        if k1 < n {
            let (left, right) = a.split_at_mut(k1 * m);
            let n_trail = n - k1;
            apply_compact_wy_qt_to_cols(
                left,
                m,
                m_panel,
                k0,
                b,
                &scratch.t_wy,
                right,
                n_trail,
                &mut scratch.w_buf,
            );
        }

        k0 = k1;
    }
}

/// Unpivoted Householder QR factorization in-place on column-major `m x n` matrix `a`.
///
/// Stores upper-triangular/trapezoidal `R` in the upper triangle of `a`, normalized
/// Householder tail vectors below the diagonal, and scalar factors in `taus[..m.min(n)]`.
/// Automatically uses Compact-WY blocked Level-3 QR when `m > 64 && n >= 32`.
pub(crate) fn unpivoted_qr_in_place(a: &mut [f64], m: usize, n: usize, taus: &mut [f64]) {
    let mut scratch = QrBlockScratch::default();
    unpivoted_qr_in_place_with_scratch(a, m, n, taus, None, &mut scratch, None);
}

/// Applies `Q^T` from [`unpivoted_qr_in_place`] in-place to `w` (length `m`).
#[inline]
pub(crate) fn apply_qt_unpivoted_in_place(a: &[f64], m: usize, taus: &[f64], w: &mut [f64]) {
    for (k, &tau) in taus.iter().enumerate() {
        if tau == 0.0 {
            continue;
        }
        let vk_tail = &a[k * m + k + 1..(k + 1) * m];
        let dot = w[k] + dot_unrolled4(vk_tail, &w[k + 1..]);
        let scale = tau * dot;
        w[k] -= scale;
        axpy_unrolled4(&mut w[k + 1..], -scale, vk_tail);
    }
}

/// Precomputed square-root factor `B` (`nrows x block_ncols`) of a symmetric PSD penalty block
/// `S = B^T B` occupying columns `col_offset..col_offset + block_ncols` of the design matrix.
#[derive(Debug, Clone)]
pub(crate) struct QrPenaltyRoot {
    /// Starting column in the full design matrix `Phi`.
    pub(crate) col_offset: usize,
    /// Number of columns in this penalty block.
    pub(crate) block_ncols: usize,
    /// Number of active positive-eigenvalue rows in `rows_row_major`.
    pub(crate) nrows: usize,
    /// Row-major storage (`nrows x block_ncols`) where row `i` is `sqrt(lambda_i) * v_i^T`.
    pub(crate) rows_row_major: Vec<f64>,
}

impl QrPenaltyRoot {
    /// Builds a compressed PSD square root of local symmetric penalty matrix `s_local` (`d x d`).
    pub(crate) fn from_local_penalty(s_local: &Matrix, col_offset: usize) -> Result<Self> {
        let d = s_local.nrows();
        if d == 0 || d != s_local.ncols() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("QrPenaltyRoot::from_local_penalty"),
                expected: format!("{d}x{d} non-empty square penalty"),
                actual: format!("{}x{}", s_local.nrows(), s_local.ncols()),
            });
        }
        let (eigvals, eigvecs) = symmetric_eigen_jacobi(s_local)?;
        let max_ev = eigvals.first().copied().unwrap_or(0.0).max(0.0);
        if max_ev <= 0.0 {
            return Ok(Self {
                col_offset,
                block_ncols: d,
                nrows: 0,
                rows_row_major: Vec::new(),
            });
        }
        let tol = 1.0e-14 * max_ev;
        let mut nrows = 0usize;
        let mut rows_row_major = Vec::new();
        for (c, &ev) in eigvals.iter().enumerate() {
            if ev > tol {
                let s = ev.sqrt();
                for r in 0..d {
                    rows_row_major.push(s * eigvecs.data[r * d + c]);
                }
                nrows += 1;
            }
        }
        Ok(Self {
            col_offset,
            block_ncols: d,
            nrows,
            rows_row_major,
        })
    }
}

/// Parallel Tall-Skinny QR (TSQR) reduction of `Phi (N x q)` and associated target matrices
/// `(E, C)` plus optional auxiliary orthonormal columns `X_extra` (e.g. linear-mean `Q_lin`).
///
/// Reduces `N`-row penalized least squares to an exact `k_eff x q` triangular system (`k_eff = min(N, q)`)
/// preserving `cond(Phi)` instead of squaring to `cond(Phi)^2`, with exact cancellation-free
/// orthogonal remainder vectors `u_e, u_c` of length `N - k_eff`.
#[derive(Debug, Clone)]
pub(crate) struct TallSkinnyQr {
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) k_eff: usize,
    /// Column-major upper-triangular/trapezoidal factor `R` (`k_eff x ncols`).
    pub(crate) r_col_major: Vec<f64>,
    /// Projected E targets (`n_targets * k_eff`), column-major.
    pub(crate) z_e: Vec<f64>,
    /// Projected C targets (`n_targets * k_eff`), column-major.
    pub(crate) z_c: Vec<f64>,
    /// Orthogonal remainder for E (`n_targets * (nrows - k_eff)`), column-major.
    pub(crate) u_e: Vec<f64>,
    /// Orthogonal remainder for C (`n_targets * (nrows - k_eff)`), column-major.
    pub(crate) u_c: Vec<f64>,
    /// Projected auxiliary columns `Q^T X_extra` (`n_extra * k_eff`), column-major.
    pub(crate) z_extra: Vec<f64>,
}

impl TallSkinnyQr {
    /// Computes the parallel TSQR reduction via `std::thread::scope`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_parallel(
        phi: &Matrix,
        targets_e: &[f64],
        targets_c: &[f64],
        n_targets: usize,
        extra_cols: &[f64],
        n_extra: usize,
        n_threads: usize,
    ) -> Result<Self> {
        let n = phi.nrows();
        let q = phi.ncols();
        if n == 0 || q == 0 {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("TallSkinnyQr::reduce_parallel"),
            });
        }
        let k_eff = n.min(q);
        let threads = if n_threads == 0 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        } else {
            n_threads
        };
        let max_chunks = if n >= 2 * q && n >= 2048 {
            (n / (2 * q).max(1024)).max(1)
        } else {
            1
        };
        let n_chunks = threads.clamp(1, max_chunks);

        let phi_slice = phi.as_slice();
        let process_chunk = |start: usize, end: usize| -> ChunkQrOut {
            let m = end - start;
            let kl = m.min(q);
            let mut a_loc = vec![0.0; m * q];
            for r in 0..m {
                let row = &phi_slice[(start + r) * q..(start + r + 1) * q];
                for j in 0..q {
                    a_loc[j * m + r] = row[j];
                }
            }
            let mut taus = vec![0.0; kl];
            unpivoted_qr_in_place(&mut a_loc, m, q, &mut taus);

            let mut r_blk = vec![0.0; kl * q];
            for j in 0..q {
                let rows_up = (j + 1).min(kl);
                for i in 0..rows_up {
                    r_blk[j * kl + i] = a_loc[j * m + i];
                }
            }

            let rem_len = m - kl;
            let mut ze_loc = vec![0.0; n_targets * kl];
            let mut zc_loc = vec![0.0; n_targets * kl];
            let mut ue_loc = vec![0.0; n_targets * rem_len];
            let mut uc_loc = vec![0.0; n_targets * rem_len];
            let mut buf = vec![0.0; m];

            for t in 0..n_targets {
                buf.copy_from_slice(&targets_e[t * n + start..t * n + end]);
                apply_qt_unpivoted_in_place(&a_loc, m, &taus, &mut buf);
                ze_loc[t * kl..(t + 1) * kl].copy_from_slice(&buf[..kl]);
                if rem_len > 0 {
                    ue_loc[t * rem_len..(t + 1) * rem_len].copy_from_slice(&buf[kl..]);
                }

                buf.copy_from_slice(&targets_c[t * n + start..t * n + end]);
                apply_qt_unpivoted_in_place(&a_loc, m, &taus, &mut buf);
                zc_loc[t * kl..(t + 1) * kl].copy_from_slice(&buf[..kl]);
                if rem_len > 0 {
                    uc_loc[t * rem_len..(t + 1) * rem_len].copy_from_slice(&buf[kl..]);
                }
            }

            let mut zx_loc = vec![0.0; n_extra * kl];
            for e_idx in 0..n_extra {
                buf.copy_from_slice(&extra_cols[e_idx * n + start..e_idx * n + end]);
                apply_qt_unpivoted_in_place(&a_loc, m, &taus, &mut buf);
                zx_loc[e_idx * kl..(e_idx + 1) * kl].copy_from_slice(&buf[..kl]);
            }

            ChunkQrOut {
                kl,
                rem_len,
                r_blk,
                ze_loc,
                zc_loc,
                ue_loc,
                uc_loc,
                zx_loc,
            }
        };

        if n_chunks == 1 {
            let c0 = process_chunk(0, n);
            return Ok(Self {
                nrows: n,
                ncols: q,
                k_eff,
                r_col_major: c0.r_blk,
                z_e: c0.ze_loc,
                z_c: c0.zc_loc,
                u_e: c0.ue_loc,
                u_c: c0.uc_loc,
                z_extra: c0.zx_loc,
            });
        }

        let rows_per = n.div_ceil(n_chunks);
        let ranges: Vec<(usize, usize)> = (0..n_chunks)
            .filter_map(|cid| {
                let s = cid * rows_per;
                if s >= n {
                    None
                } else {
                    Some((s, (s + rows_per).min(n)))
                }
            })
            .collect();

        let chunks: Vec<Result<ChunkQrOut>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .map(|&(s, e)| scope.spawn(move || process_chunk(s, e)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| MarkovceaError::InvalidParameter {
                        context: String::from("TallSkinnyQr worker"),
                        detail: String::from("worker thread panicked"),
                    })
                })
                .collect()
        });

        let mut parts = Vec::with_capacity(chunks.len());
        for c in chunks {
            parts.push(c?);
        }

        let stack_rows: usize = parts.iter().map(|p| p.kl).sum();
        let mut r_stack = vec![0.0; stack_rows * q];
        let mut row_off = 0usize;
        for part in &parts {
            let kl = part.kl;
            for j in 0..q {
                let dst = &mut r_stack[j * stack_rows + row_off..j * stack_rows + row_off + kl];
                let src = &part.r_blk[j * kl..(j + 1) * kl];
                dst.copy_from_slice(src);
            }
            row_off += kl;
        }
        let mut taus_top = vec![0.0; k_eff];
        unpivoted_qr_in_place(&mut r_stack, stack_rows, q, &mut taus_top);

        let mut r_global = vec![0.0; k_eff * q];
        for j in 0..q {
            let rows_up = (j + 1).min(k_eff);
            for i in 0..rows_up {
                r_global[j * k_eff + i] = r_stack[j * stack_rows + i];
            }
        }

        let rem_total = n - k_eff;
        let top_rem = stack_rows - k_eff;
        let mut z_e = vec![0.0; n_targets * k_eff];
        let mut z_c = vec![0.0; n_targets * k_eff];
        let mut u_e = vec![0.0; n_targets * rem_total];
        let mut u_c = vec![0.0; n_targets * rem_total];
        let mut stack_buf = vec![0.0; stack_rows];

        for t in 0..n_targets {
            let mut ro = 0usize;
            for part in &parts {
                let kl = part.kl;
                stack_buf[ro..ro + kl].copy_from_slice(&part.ze_loc[t * kl..(t + 1) * kl]);
                ro += kl;
            }
            apply_qt_unpivoted_in_place(&r_stack, stack_rows, &taus_top, &mut stack_buf);
            z_e[t * k_eff..(t + 1) * k_eff].copy_from_slice(&stack_buf[..k_eff]);

            let ue_dst = &mut u_e[t * rem_total..(t + 1) * rem_total];
            let mut uo = 0usize;
            if top_rem > 0 {
                ue_dst[..top_rem].copy_from_slice(&stack_buf[k_eff..]);
                uo += top_rem;
            }
            for part in &parts {
                let rl = part.rem_len;
                if rl > 0 {
                    ue_dst[uo..uo + rl].copy_from_slice(&part.ue_loc[t * rl..(t + 1) * rl]);
                    uo += rl;
                }
            }

            let mut ro = 0usize;
            for part in &parts {
                let kl = part.kl;
                stack_buf[ro..ro + kl].copy_from_slice(&part.zc_loc[t * kl..(t + 1) * kl]);
                ro += kl;
            }
            apply_qt_unpivoted_in_place(&r_stack, stack_rows, &taus_top, &mut stack_buf);
            z_c[t * k_eff..(t + 1) * k_eff].copy_from_slice(&stack_buf[..k_eff]);

            let uc_dst = &mut u_c[t * rem_total..(t + 1) * rem_total];
            let mut uo = 0usize;
            if top_rem > 0 {
                uc_dst[..top_rem].copy_from_slice(&stack_buf[k_eff..]);
                uo += top_rem;
            }
            for part in &parts {
                let rl = part.rem_len;
                if rl > 0 {
                    uc_dst[uo..uo + rl].copy_from_slice(&part.uc_loc[t * rl..(t + 1) * rl]);
                    uo += rl;
                }
            }
        }

        let mut z_extra = vec![0.0; n_extra * k_eff];
        for e_idx in 0..n_extra {
            let mut ro = 0usize;
            for part in &parts {
                let kl = part.kl;
                stack_buf[ro..ro + kl].copy_from_slice(&part.zx_loc[e_idx * kl..(e_idx + 1) * kl]);
                ro += kl;
            }
            apply_qt_unpivoted_in_place(&r_stack, stack_rows, &taus_top, &mut stack_buf);
            z_extra[e_idx * k_eff..(e_idx + 1) * k_eff].copy_from_slice(&stack_buf[..k_eff]);
        }

        Ok(Self {
            nrows: n,
            ncols: q,
            k_eff,
            r_col_major: r_global,
            z_e,
            z_c,
            u_e,
            u_c,
            z_extra,
        })
    }

    /// Computes exact cancellation-free orthogonal residual sum of squares
    /// `|| (I - Q Q^T) (wtp * E_t - C_t) ||_2^2`.
    pub(crate) fn rss_perp_for_wtp(&self, t_idx: usize, wtp: f64) -> f64 {
        let rem = self.nrows - self.k_eff;
        if rem == 0 {
            return 0.0;
        }
        let ue = &self.u_e[t_idx * rem..(t_idx + 1) * rem];
        let uc = &self.u_c[t_idx * rem..(t_idx + 1) * rem];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let (ue_c, ue_r) = ue.as_chunks::<4>();
        let (uc_c, uc_r) = uc.as_chunks::<4>();
        for (a, b) in ue_c.iter().zip(uc_c.iter()) {
            let d0 = wtp * a[0] - b[0];
            let d1 = wtp * a[1] - b[1];
            let d2 = wtp * a[2] - b[2];
            let d3 = wtp * a[3] - b[3];
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }
        let mut rem_s = 0.0;
        for (&a, &b) in ue_r.iter().zip(uc_r.iter()) {
            let d = wtp * a - b;
            rem_s += d * d;
        }
        ((s0 + s1) + (s2 + s3)) + rem_s
    }

    /// Writes `z_lam = wtp * z_e[t_idx] - z_c[t_idx]` into `out` (length `k_eff`).
    #[inline]
    pub(crate) fn fill_z_for_wtp(&self, t_idx: usize, wtp: f64, out: &mut [f64]) {
        let k = self.k_eff;
        let ze = &self.z_e[t_idx * k..(t_idx + 1) * k];
        let zc = &self.z_c[t_idx * k..(t_idx + 1) * k];
        for i in 0..k {
            out[i] = wtp * ze[i] - zc[i];
        }
    }

    /// Exports the `k_eff x ncols` upper-triangular/trapezoidal factor `R` as a dense row-major [`Matrix`].
    pub(crate) fn r_as_matrix(&self) -> Matrix {
        let k = self.k_eff;
        let q = self.ncols;
        let mut r_mat = Matrix::zeros(k, q);
        for j in 0..q {
            let rows_up = (j + 1).min(k);
            for i in 0..rows_up {
                r_mat.data[i * q + j] = self.r_col_major[j * k + i];
            }
        }
        r_mat
    }
}

struct ChunkQrOut {
    kl: usize,
    rem_len: usize,
    r_blk: Vec<f64>,
    ze_loc: Vec<f64>,
    zc_loc: Vec<f64>,
    ue_loc: Vec<f64>,
    uc_loc: Vec<f64>,
    zx_loc: Vec<f64>,
}

/// Result of a single QR-reduced penalized least-squares evaluation at trial penalties `etas`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QrRidgeMetrics {
    pub(crate) edf: f64,
    pub(crate) gcv: f64,
}

/// Reusable zero-allocation workspace for Wood (2017, §6.2.1) augmented-QR penalized least squares
/// `M = [R; sqrt(eta_1) B_1; ...; sqrt(jitter) I_q] = U T`.
///
/// Exploits Compact-WY blocked Householder QR (`m_rows > 64 && q >= 32`), active-row zero-tail
/// truncation, and cached batch `U_top^T` extraction so repeated GCV evaluations perform zero
/// heap allocations and zero redundant Householder passes.
#[derive(Debug, Clone)]
pub(crate) struct QrRidgeWorkspace {
    k_eff: usize,
    q: usize,
    pen_rows: usize,
    m_rows: usize,
    /// Copy of `tsqr.r_col_major` (`k_eff x q`, upper-triangular) for fast `U_top = R * T^{-1}`.
    r_col_major: Vec<f64>,
    m_col_major: Vec<f64>,
    taus: Vec<f64>,
    u_top_t_z: Vec<f64>,
    fit_z: Vec<f64>,
    col_beta: Vec<f64>,
    rhs_col: Vec<f64>,
    /// Pre-allocated scratch for upper-triangular row-major `U_top` (`k_eff x q`).
    u_top_row_major: Vec<f64>,
    /// Pre-allocated column-major workspace (`m_rows x k_eff`) for fallback Householder `U^T * [I_{k_eff}; 0]`.
    u_top_work: Vec<f64>,
    /// Cached row-major `U_top^T` (`q x k_eff`) for the current factorization.
    u_top_t: Vec<f64>,
    /// Cached `||U_top||_F^2` for the current factorization.
    edf_smooth_cached: f64,
    /// Whether `u_top_t` and `edf_smooth_cached` are up to date for the current `m_col_major`.
    u_top_ready: bool,
    /// Whether Compact-WY `t_wy_blocks` were populated during the last `factor_augmented`.
    used_blocked_wy: bool,
    /// Saved Compact-WY `T_wy` blocks for fast batch `U^T` application.
    t_wy_blocks: Vec<f64>,
    /// Pre-allocated scratch for blocked Compact-WY QR (`DLARFT`/`DLARFB`).
    qr_scratch: QrBlockScratch,
}

impl QrRidgeWorkspace {
    /// Allocates a workspace sized for `tsqr` and `pen_roots`.
    pub(crate) fn new(tsqr: &TallSkinnyQr, pen_roots: &[QrPenaltyRoot]) -> Self {
        let k_eff = tsqr.k_eff;
        let q = tsqr.ncols;
        let pen_rows: usize = pen_roots.iter().map(|b| b.nrows).sum();
        let m_rows = k_eff + pen_rows + q;
        let n_blocks = q.div_ceil(QR_WY_BLOCK);
        Self {
            k_eff,
            q,
            pen_rows,
            m_rows,
            r_col_major: tsqr.r_col_major.clone(),
            m_col_major: vec![0.0; m_rows * q],
            taus: vec![0.0; q],
            u_top_t_z: vec![0.0; q],
            fit_z: vec![0.0; k_eff],
            col_beta: vec![0.0; q],
            rhs_col: vec![0.0; q],
            u_top_row_major: vec![0.0; k_eff * q],
            u_top_work: vec![0.0; m_rows * k_eff],
            u_top_t: vec![0.0; q * k_eff],
            edf_smooth_cached: 0.0,
            u_top_ready: false,
            used_blocked_wy: false,
            t_wy_blocks: Vec::with_capacity(n_blocks * QR_WY_BLOCK * QR_WY_BLOCK),
            qr_scratch: QrBlockScratch::new(q.max(k_eff)),
        }
    }

    /// Factorizes the augmented system `M(etas) = U T` in-place (zero heap allocations).
    pub(crate) fn factor_augmented(
        &mut self,
        tsqr: &TallSkinnyQr,
        pen_roots: &[QrPenaltyRoot],
        etas: &[f64],
        jitter_sqrt: f64,
    ) {
        let k_eff = self.k_eff;
        let q = self.q;
        let m_rows = self.m_rows;
        self.m_col_major.fill(0.0);

        for j in 0..q {
            let col_dst = &mut self.m_col_major[j * m_rows..j * m_rows + k_eff];
            let col_src = &tsqr.r_col_major[j * k_eff..(j + 1) * k_eff];
            col_dst.copy_from_slice(col_src);
        }

        let mut row_off = k_eff;
        for (blk, &eta) in pen_roots.iter().zip(etas.iter()) {
            let nr = blk.nrows;
            if nr == 0 {
                continue;
            }
            if eta > 0.0 {
                let s_eta = eta.sqrt();
                let d = blk.block_ncols;
                for r in 0..nr {
                    let src_row = &blk.rows_row_major[r * d..(r + 1) * d];
                    for (local_c, &val) in src_row.iter().enumerate() {
                        let global_c = blk.col_offset + local_c;
                        self.m_col_major[global_c * m_rows + row_off + r] = s_eta * val;
                    }
                }
            }
            row_off += nr;
        }

        if jitter_sqrt > 0.0 {
            for j in 0..q {
                self.m_col_major[j * m_rows + row_off + j] = jitter_sqrt;
            }
        }

        let active_base = k_eff + self.pen_rows;
        self.used_blocked_wy = m_rows > BLOCK_THRESHOLD && q >= QR_WY_BLOCK;
        unpivoted_qr_in_place_with_scratch(
            &mut self.m_col_major,
            m_rows,
            q,
            &mut self.taus,
            Some(active_base),
            &mut self.qr_scratch,
            if self.used_blocked_wy {
                Some(&mut self.t_wy_blocks)
            } else {
                None
            },
        );
        self.u_top_ready = false;
    }

    /// Ensures `self.u_top_t` (`q x k_eff`, row-major) and `self.edf_smooth_cached` are computed
    /// for the current factorization.
    ///
    /// Fast path: because `R` (`k_eff x q`) and `T` (`q x q`) are both upper triangular and
    /// `U_top * T = R`, `U_top = R * T^{-1}` is upper triangular and solvable in `O(q^3 / 6)`
    /// contiguous dot products whenever `T` is well-conditioned (`min(|T_ii|)/max(|T_ii|) > 1e-5`
    /// and every row norm `||U_top[i, :]||_2 <= 1 + 1e-7`). Falls back seamlessly to exact
    /// blocked Compact-WY Householder `U^T * [I_{k_eff}; 0]` if `T` is ill-conditioned.
    fn ensure_u_top_t(&mut self) {
        if self.u_top_ready {
            return;
        }
        let k_eff = self.k_eff;
        let q = self.q;
        let m_rows = self.m_rows;

        // Check diagonal conditioning of T before attempting triangular U_top = R * T^{-1}
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..q {
            let d = self.m_col_major[j * m_rows + j].abs();
            if d < min_diag {
                min_diag = d;
            }
            if d > max_diag {
                max_diag = d;
            }
        }

        let mut fast_ok = max_diag > 0.0 && min_diag > 1.0e-5 * max_diag;
        if fast_ok {
            self.u_top_row_major.fill(0.0);
            let mut edf_acc = 0.0;
            'rows: for i in 0..k_eff {
                let row_u = &mut self.u_top_row_major[i * q..(i + 1) * q];
                let mut row_sq = 0.0;
                for j in i..q {
                    let t_col = &self.m_col_major[j * m_rows..j * m_rows + q];
                    let rhs = self.r_col_major[j * k_eff + i];
                    let dot = if j > i {
                        dot_unrolled4(&row_u[i..j], &t_col[i..j])
                    } else {
                        0.0
                    };
                    let val = (rhs - dot) / t_col[j];
                    if !val.is_finite() || val.abs() > 1.0 + 1.0e-7 {
                        fast_ok = false;
                        break 'rows;
                    }
                    row_u[j] = val;
                    row_sq += val * val;
                }
                if row_sq > 1.0 + 1.0e-6 {
                    fast_ok = false;
                    break 'rows;
                }
                edf_acc += row_sq;
            }
            if fast_ok {
                self.u_top_t.fill(0.0);
                for i in 0..k_eff {
                    let row_u = &self.u_top_row_major[i * q..(i + 1) * q];
                    for (j, &val) in row_u.iter().enumerate().take(q).skip(i) {
                        self.u_top_t[j * k_eff + i] = val;
                    }
                }
                self.edf_smooth_cached = edf_acc;
                self.u_top_ready = true;
                return;
            }
        }

        // Exact orthogonal Householder fallback when T is ill-conditioned
        let active_base = k_eff + self.pen_rows;
        self.u_top_work.fill(0.0);
        for i in 0..k_eff {
            self.u_top_work[i * m_rows + i] = 1.0;
        }

        if self.used_blocked_wy {
            self.qr_scratch.ensure_capacity(k_eff);
            let mut k0 = 0usize;
            let mut t_off = 0usize;
            while k0 < q {
                let b = QR_WY_BLOCK.min(q - k0);
                let k1 = k0 + b;
                let m_panel = (active_base + k1).min(m_rows);
                let t_slice = &self.t_wy_blocks[t_off..t_off + b * b];
                apply_compact_wy_qt_to_cols(
                    &self.m_col_major,
                    m_rows,
                    m_panel,
                    k0,
                    b,
                    t_slice,
                    &mut self.u_top_work,
                    k_eff,
                    &mut self.qr_scratch.w_buf,
                );
                t_off += b * b;
                k0 = k1;
            }
        } else {
            for (k, &tau) in self.taus.iter().enumerate() {
                if tau == 0.0 {
                    continue;
                }
                let m_act = (active_base + k + 1).min(m_rows);
                let vk_tail = &self.m_col_major[k * m_rows + k + 1..k * m_rows + m_act];
                for col_w in self.u_top_work.chunks_exact_mut(m_rows) {
                    let dot = col_w[k] + dot_unrolled4(vk_tail, &col_w[k + 1..m_act]);
                    if dot != 0.0 {
                        let scale = tau * dot;
                        col_w[k] -= scale;
                        axpy_unrolled4(&mut col_w[k + 1..m_act], -scale, vk_tail);
                    }
                }
            }
        }

        // Pack row-major U_top^T (q x k_eff) and accumulate exact ||U_top||_F^2
        for r in 0..q {
            let dst_row = &mut self.u_top_t[r * k_eff..(r + 1) * k_eff];
            for (i, slot) in dst_row.iter_mut().enumerate().take(k_eff) {
                *slot = self.u_top_work[i * m_rows + r];
            }
        }
        self.edf_smooth_cached = sum_sq_unrolled4(&self.u_top_t);
        self.u_top_ready = true;
    }

    /// Evaluates exact `(rss, edf, gcv)` for `z_lam` and `rss_perp` using the factorized `U T`.
    ///
    /// When `extra_rank > 0` and `n_extra > 0` (GP linear-mean smoother `H_lin + H_gp (I - H_lin)`),
    /// subtracts the exact overlap trace `tr(H_gp H_lin) = ||U_top^T C_Q||_F^2`.
    pub(crate) fn evaluate_current(
        &mut self,
        n_obs: usize,
        z_lam: &[f64],
        rss_perp: f64,
        extra_rank: f64,
        c_q: &[f64],
        n_extra: usize,
    ) -> QrRidgeMetrics {
        self.ensure_u_top_t();
        let k_eff = self.k_eff;
        let q = self.q;

        // 1. u_top_t_z = U_top^T * z_lam (q x k_eff matvec)
        for r in 0..q {
            let row = &self.u_top_t[r * k_eff..(r + 1) * k_eff];
            self.u_top_t_z[r] = dot_unrolled4(row, z_lam);
        }

        // 2. fit_z = U_top * u_top_t_z => ||z_lam - fit_z||^2
        self.fit_z.fill(0.0);
        for r in 0..q {
            let c = self.u_top_t_z[r];
            if c != 0.0 {
                let row = &self.u_top_t[r * k_eff..(r + 1) * k_eff];
                axpy_unrolled4(&mut self.fit_z, c, row);
            }
        }
        let mut diff_sq = 0.0;
        for (&zl, &fz) in z_lam.iter().take(k_eff).zip(self.fit_z.iter()) {
            let d = zl - fz;
            diff_sq += d * d;
        }
        let rss = (rss_perp + diff_sq).max(0.0);

        // 3. Cached edf_smooth = ||U_top||_F^2 and optional exact GP overlap ||U_top^T C_Q||_F^2
        let edf_smooth = self.edf_smooth_cached;
        let total_edf = if extra_rank > 0.0 && n_extra > 0 {
            let mut overlap = 0.0;
            for c in 0..n_extra {
                let c_col = &c_q[c * k_eff..(c + 1) * k_eff];
                for r in 0..q {
                    let v = dot_unrolled4(&self.u_top_t[r * k_eff..(r + 1) * k_eff], c_col);
                    overlap += v * v;
                }
            }
            (extra_rank + edf_smooth - overlap).clamp(extra_rank, ((n_obs as f64) - 1.0).max(0.0))
        } else {
            edf_smooth.clamp(0.0, (n_obs as f64).min(q as f64))
        };

        let n_f = n_obs as f64;
        let denom = n_f - total_edf;
        let gcv = if denom > 1.0e-12 {
            n_f * rss / (denom * denom)
        } else {
            f64::INFINITY
        };

        QrRidgeMetrics {
            edf: total_edf,
            gcv,
        }
    }

    /// Back-solves `T * beta = rhs_q` (where `T` is the `q x q` upper triangle in `m_col_major`).
    pub(crate) fn solve_t_back(&self, rhs_q: &[f64], beta_out: &mut [f64]) -> Result<()> {
        let q = self.q;
        let m_rows = self.m_rows;
        beta_out[..q].fill(0.0);
        for i in (0..q).rev() {
            let mut sum = rhs_q[i];
            for (j, &bj) in beta_out.iter().enumerate().take(q).skip(i + 1) {
                sum -= self.m_col_major[j * m_rows + i] * bj;
            }
            let diag = self.m_col_major[i * m_rows + i];
            if diag.abs() <= 1.0e-300 {
                return Err(MarkovceaError::SingularMatrix {
                    context: String::from("QrRidgeWorkspace::solve_t_back"),
                });
            }
            beta_out[i] = sum / diag;
        }
        Ok(())
    }

    /// Writes the current optimal `beta` into pre-allocated `beta_out` (zero heap allocations).
    pub(crate) fn current_beta_into(&self, beta_out: &mut [f64]) -> Result<()> {
        self.solve_t_back(&self.u_top_t_z, beta_out)
    }

    /// Computes the exact linear map `L_q = T^{-1} U_top^T` (`q x k_eff`, row-major) mapping
    /// `Q^T e` (in `R^{k_eff}`) directly to coefficient perturbation `Delta beta = L_q (Q^T e)`.
    pub(crate) fn extract_beta_from_qt_map(&mut self) -> Result<Matrix> {
        self.ensure_u_top_t();
        let k_eff = self.k_eff;
        let q = self.q;
        let m_rows = self.m_rows;
        let mut out = Matrix::zeros(q, k_eff);
        for i in 0..k_eff {
            for r in 0..q {
                self.rhs_col[r] = self.u_top_t[r * k_eff + i];
            }
            self.col_beta.fill(0.0);
            for r in (0..q).rev() {
                let mut sum = self.rhs_col[r];
                for j in (r + 1)..q {
                    sum -= self.m_col_major[j * m_rows + r] * self.col_beta[j];
                }
                let diag = self.m_col_major[r * m_rows + r];
                if diag.abs() <= 1.0e-300 {
                    return Err(MarkovceaError::SingularMatrix {
                        context: String::from("QrRidgeWorkspace::extract_beta_from_qt_map"),
                    });
                }
                self.col_beta[r] = sum / diag;
            }
            for (r, &cb) in self.col_beta.iter().enumerate() {
                out.data[r * k_eff + i] = cb;
            }
        }
        Ok(out)
    }
}
