//! Pure-Rust batch kernels for Mann-Kendall trend detection, Sen/Theil-Sen slopes,
//! autocorrelated variance adjustments (Yue-Wang and Hamed-Rao), correlated seasonal/grouped
//! statistics, and partial Mann-Kendall tests.
//!
//! This module provides:
//! - The 9 v1 Fortran-order `f64` batch kernels (`mk_score_var_batch`, `sen_slope_batch`, etc.).
//! - Zero-copy strided `f64`/`f32` views (`FloatSlice`, `Matrix2D`, `Tensor3D`, `Series1D`) and
//!   3 fused v2 batch kernels (`mk_batch_v2`, `mk_grouped_batch_v2`, `mk_partial_batch_v2`) with
//!   L1 column tiling, in-kernel NaN compression, pure-Rust radix-2 FFT autocorrelation, and
//!   full-precision Cody `erfc` p-values.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Pairwise-slope count threshold above which Sen slope switches from materialized
/// quickselect (`O(n^2)`) to `O(n log^2 n)` inversion-bracket selection (`O(n)` memory).
const DIRECT_SLOPE_COUNT_THRESHOLD: usize = 12_000; // Empirical crossover around n ~ 155

/// Maximum active inversion count before exact candidate enumeration in slope selection.
const FINAL_ENUM_LIMIT: u64 = 4_096;

/// Number of uniform inversion samples drawn per narrowing round in slope selection.
const SAMPLE_COUNT: usize = 63;

/// Number of series per L1 cache tile when gathering C-order or strided inputs.
const TILE_COLS: usize = 16;

/// Minimum series length for `O(n log n)` radix-2 FFT autocorrelation.
const FFT_MIN_N: usize = 128;

/// Minimum lag count for `O(n log n)` radix-2 FFT autocorrelation.
const FFT_MIN_LAG: usize = 64;

/// Errors returned by `mann_kendall` batch kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MannKendallError {
    /// Input slice length does not match `ntime * nseries`.
    InputLengthMismatch,
    /// Output slice length does not match `nseries`.
    OutputLengthMismatch,
    /// Paired response and covariate batches do not have matching dimensions.
    PairedShapeMismatch,
    /// Requested dimensions overflow `usize` arithmetic.
    SizeOverflow,
    /// Strided array view exceeds underlying slice bounds or overflows index arithmetic.
    InvalidBounds,
    /// Unsupported Mann-Kendall `test_kind` code.
    InvalidTestKind,
    /// Unsupported slope `method_kind` code (expected `0` or `1`).
    InvalidMethodKind,
    /// Seasonal `period` must be a positive integer (`>= 1`).
    InvalidPeriod,
    /// Autocorrelation `lag` is out of bounds (`lag >= n_valid`) for a clean series.
    LagOutOfBounds,
    /// Partial Mann-Kendall covariate shape does not match `ntime` or `(ntime, nseries)`.
    CovariateShapeMismatch,
}

impl MannKendallError {
    /// Return a human-readable error message suitable for Python exceptions.
    pub fn message(self) -> &'static str {
        match self {
            Self::InputLengthMismatch => "input slice length does not match ntime * nseries",
            Self::OutputLengthMismatch => "output slice length does not match nseries",
            Self::PairedShapeMismatch => "response and covariate must share the same 2D shape",
            Self::SizeOverflow => "array dimensions overflow address space",
            Self::InvalidBounds => "strided array view exceeds underlying slice bounds",
            Self::InvalidTestKind => "unsupported Mann-Kendall test_kind",
            Self::InvalidMethodKind => "unsupported slope method_kind (expected 0 or 1)",
            Self::InvalidPeriod => "period must be a positive integer",
            Self::LagOutOfBounds => "autocorrelation lag is out of bounds for axis 0",
            Self::CovariateShapeMismatch => {
                "covariate shape must match (ntime,) or (ntime, nseries)"
            }
        }
    }
}

impl fmt::Display for MannKendallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl Error for MannKendallError {}

// ============================================================================
// Zero-Copy Strided Views & v2 Output Descriptors
// ============================================================================

/// Borrowed slice of `f64` or `f32` elements for zero-copy strided batch kernels.
#[derive(Clone, Copy, Debug)]
pub enum FloatSlice<'a> {
    /// 64-bit IEEE-754 floating-point buffer.
    F64(&'a [f64]),
    /// 32-bit IEEE-754 floating-point buffer.
    F32(&'a [f32]),
}

impl<'a> FloatSlice<'a> {
    /// Return the total number of elements in the backing slice.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    /// Return `true` if the backing slice is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Self::F64(s) => s[idx],
            Self::F32(s) => s[idx] as f64,
        }
    }
}

fn validate_strided_span(
    slice_len: usize,
    offset: usize,
    axes: &[(usize, isize)],
) -> Result<(), MannKendallError> {
    if axes.iter().any(|&(len, _)| len == 0) {
        return Ok(());
    }
    let mut min_off = offset as isize;
    let mut max_off = offset as isize;
    if isize::try_from(offset).is_err() {
        return Err(MannKendallError::SizeOverflow);
    }
    for &(len, stride) in axes {
        let span = isize::try_from(len - 1)
            .ok()
            .and_then(|n| n.checked_mul(stride))
            .ok_or(MannKendallError::SizeOverflow)?;
        if span >= 0 {
            max_off = max_off.checked_add(span).ok_or(MannKendallError::SizeOverflow)?;
        } else {
            min_off = min_off.checked_add(span).ok_or(MannKendallError::SizeOverflow)?;
        }
    }
    if min_off < 0 || (max_off as usize) >= slice_len {
        return Err(MannKendallError::InvalidBounds);
    }
    Ok(())
}

/// Zero-copy strided 2D `(ntime, nseries)` view over a borrowed `f64` or `f32` slice.
#[derive(Clone, Copy, Debug)]
pub struct Matrix2D<'a> {
    /// Underlying element buffer (`f64` or `f32`).
    pub data: FloatSlice<'a>,
    /// Element offset of `(0, 0)` within `data`.
    pub offset: usize,
    /// Number of time steps (axis 0).
    pub ntime: usize,
    /// Number of series (axis 1).
    pub nseries: usize,
    /// Stride in elements along the time axis.
    pub row_stride: isize,
    /// Stride in elements along the series axis.
    pub col_stride: isize,
}

impl<'a> Matrix2D<'a> {
    /// Construct and bounds-check a strided 2D `(ntime, nseries)` view.
    pub fn new(
        data: FloatSlice<'a>,
        offset: usize,
        ntime: usize,
        nseries: usize,
        row_stride: isize,
        col_stride: isize,
    ) -> Result<Self, MannKendallError> {
        let view = Self {
            data,
            offset,
            ntime,
            nseries,
            row_stride,
            col_stride,
        };
        view.validate()?;
        Ok(view)
    }

    /// Construct a contiguous Fortran-order `(ntime, nseries)` `f64` view.
    pub fn from_f_contiguous_f64(
        data: &'a [f64],
        ntime: usize,
        nseries: usize,
    ) -> Result<Self, MannKendallError> {
        let total = checked_matrix_len(ntime, nseries)?;
        if data.len() != total {
            return Err(MannKendallError::InputLengthMismatch);
        }
        Self::new(
            FloatSlice::F64(data),
            0,
            ntime,
            nseries,
            1,
            ntime as isize,
        )
    }

    /// Construct a contiguous C-order `(ntime, nseries)` `f64` view.
    pub fn from_c_contiguous_f64(
        data: &'a [f64],
        ntime: usize,
        nseries: usize,
    ) -> Result<Self, MannKendallError> {
        let total = checked_matrix_len(ntime, nseries)?;
        if data.len() != total {
            return Err(MannKendallError::InputLengthMismatch);
        }
        Self::new(
            FloatSlice::F64(data),
            0,
            ntime,
            nseries,
            nseries as isize,
            1,
        )
    }

    /// Validate that all `(t, s)` element indices lie inside `self.data`.
    pub fn validate(&self) -> Result<(), MannKendallError> {
        validate_strided_span(
            self.data.len(),
            self.offset,
            &[(self.ntime, self.row_stride), (self.nseries, self.col_stride)],
        )
    }

    #[inline]
    fn f64_col_direct(&self, col: usize) -> Option<&'a [f64]> {
        if self.row_stride == 1 {
            if let FloatSlice::F64(s) = self.data {
                let start = (self.offset as isize + (col as isize) * self.col_stride) as usize;
                return Some(&s[start..start + self.ntime]);
            }
        }
        None
    }

    #[inline]
    fn read(&self, t: usize, s: usize) -> f64 {
        let idx = (self.offset as isize
            + (t as isize) * self.row_stride
            + (s as isize) * self.col_stride) as usize;
        self.data.get_f64(idx)
    }
}

/// Zero-copy strided 3D `(ntime, ngroups, nseries)` view over a borrowed `f64` or `f32` slice.
#[derive(Clone, Copy, Debug)]
pub struct Tensor3D<'a> {
    /// Underlying element buffer (`f64` or `f32`).
    pub data: FloatSlice<'a>,
    /// Element offset of `(0, 0, 0)` within `data`.
    pub offset: usize,
    /// Number of time steps (axis 0).
    pub ntime: usize,
    /// Number of groups/stations/seasons (axis 1).
    pub ngroups: usize,
    /// Number of series (axis 2).
    pub nseries: usize,
    /// Stride in elements along the time axis.
    pub time_stride: isize,
    /// Stride in elements along the group axis.
    pub group_stride: isize,
    /// Stride in elements along the series axis.
    pub series_stride: isize,
}

impl<'a> Tensor3D<'a> {
    /// Construct and bounds-check a strided 3D `(ntime, ngroups, nseries)` view.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        data: FloatSlice<'a>,
        offset: usize,
        ntime: usize,
        ngroups: usize,
        nseries: usize,
        time_stride: isize,
        group_stride: isize,
        series_stride: isize,
    ) -> Result<Self, MannKendallError> {
        let view = Self {
            data,
            offset,
            ntime,
            ngroups,
            nseries,
            time_stride,
            group_stride,
            series_stride,
        };
        view.validate()?;
        Ok(view)
    }

    /// Validate that all `(t, g, s)` element indices lie inside `self.data`.
    pub fn validate(&self) -> Result<(), MannKendallError> {
        validate_strided_span(
            self.data.len(),
            self.offset,
            &[
                (self.ntime, self.time_stride),
                (self.ngroups, self.group_stride),
                (self.nseries, self.series_stride),
            ],
        )
    }

    #[inline]
    fn read(&self, t: usize, g: usize, s: usize) -> f64 {
        let idx = (self.offset as isize
            + (t as isize) * self.time_stride
            + (g as isize) * self.group_stride
            + (s as isize) * self.series_stride) as usize;
        self.data.get_f64(idx)
    }
}

/// Zero-copy strided 1D `(len,)` view over a borrowed `f64` or `f32` slice.
#[derive(Clone, Copy, Debug)]
pub struct Series1D<'a> {
    /// Underlying element buffer (`f64` or `f32`).
    pub data: FloatSlice<'a>,
    /// Element offset of index `0` within `data`.
    pub offset: usize,
    /// Series length.
    pub len: usize,
    /// Stride in elements.
    pub stride: isize,
}

impl<'a> Series1D<'a> {
    /// Construct and bounds-check a strided 1D `(len,)` view.
    pub fn new(
        data: FloatSlice<'a>,
        offset: usize,
        len: usize,
        stride: isize,
    ) -> Result<Self, MannKendallError> {
        let view = Self {
            data,
            offset,
            len,
            stride,
        };
        view.validate()?;
        Ok(view)
    }

    /// Validate that all element indices lie inside `self.data`.
    pub fn validate(&self) -> Result<(), MannKendallError> {
        validate_strided_span(self.data.len(), self.offset, &[(self.len, self.stride)])
    }

    #[inline]
    fn read(&self, idx: usize) -> f64 {
        let pos = (self.offset as isize + (idx as isize) * self.stride) as usize;
        self.data.get_f64(pos)
    }
}

/// Covariate input descriptor for [`mk_partial_batch_v2`].
#[derive(Clone, Copy, Debug)]
pub enum CovariateInput<'a> {
    /// Single 1D covariate of length `ntime` broadcast across all `nseries`.
    Shared1D(Series1D<'a>),
    /// Per-series 2D covariate of shape `(ntime, nseries)`.
    Paired2D(Matrix2D<'a>),
}

/// Pre-allocated output slices filled by [`mk_batch_v2`] and [`mk_grouped_batch_v2`].
pub struct MkBatchOutput<'a> {
    /// Estimated trend slope (`nseries`).
    pub trend: &'a mut [f64],
    /// Two-tailed hypothesis decision (`|z| > z_crit`, `nseries`).
    pub h: &'a mut [bool],
    /// Two-tailed p-value (`erfc(|z| / sqrt(2))`, `nseries`).
    pub p: &'a mut [f64],
    /// Normalized Mann-Kendall `z` statistic (`nseries`).
    pub z: &'a mut [f64],
    /// Kendall's tau correlation coefficient (`nseries`).
    pub tau: &'a mut [f64],
    /// Residual standard error (`std(y - fitted, ddof=0) / sqrt(n)`, `nseries`).
    pub std_error: &'a mut [f64],
}

/// Pre-allocated output slices filled by [`mk_partial_batch_v2`].
pub struct PartialBatchOutput<'a> {
    /// Estimated response trend slope (`nseries`).
    pub trend: &'a mut [f64],
    /// Two-tailed hypothesis decision (`|z| > z_crit`, `nseries`).
    pub h: &'a mut [bool],
    /// Two-tailed p-value (`erfc(|z| / sqrt(2))`, `nseries`).
    pub p: &'a mut [f64],
    /// Normalized partial Mann-Kendall `z` statistic (`nseries`).
    pub z: &'a mut [f64],
    /// Partial response Kendall's tau (`nseries`).
    pub tau: &'a mut [f64],
    /// Partial Mann-Kendall `S` score (`nseries`).
    pub s: &'a mut [f64],
    /// Conditional variance `var_s` (`nseries`).
    pub var_s: &'a mut [f64],
    /// Response trend intercept (`nseries`).
    pub intercept: &'a mut [f64],
    /// Response residual standard error (`nseries`).
    pub std_error: &'a mut [f64],
    /// Joint-valid sample count `n` (`nseries`).
    pub n: &'a mut [f64],
    /// Dropped time-step count `ntime - n` (`nseries`).
    pub n_dropped: &'a mut [f64],
}

/// Estimate scalar work for GIL release / Rayon dispatch in [`mk_batch_v2`].
#[inline]
pub fn mk_v2_work_estimate(
    ntime: usize,
    nseries: usize,
    test_kind: i32,
    method_kind: i32,
) -> usize {
    if method_kind == 0 {
        nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
    } else if test_kind == 1 || test_kind == 2 || test_kind == 6 {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize * 2)
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    }
}

/// Estimate scalar work for GIL release / Rayon dispatch in [`mk_grouped_batch_v2`].
#[inline]
pub fn mk_grouped_v2_work_estimate(
    ntime: usize,
    ngroups: usize,
    nseries: usize,
    test_kind: i32,
    method_kind: i32,
) -> usize {
    let base = if method_kind == 0 {
        nseries
            .saturating_mul(ngroups)
            .saturating_mul(ntime)
            .saturating_mul(ntime.min(256))
            / 2
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ngroups)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    };
    if test_kind == 1 {
        base.saturating_mul(ngroups.max(1))
    } else {
        base
    }
}

/// Estimate scalar work for GIL release / Rayon dispatch in [`mk_partial_batch_v2`].
#[inline]
pub fn mk_partial_v2_work_estimate(ntime: usize, nseries: usize, method_kind: i32) -> usize {
    if method_kind == 0 {
        nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize * 2)
    }
}

// ============================================================================
// Validation & Parallel Scheduling Helpers
// ============================================================================

fn checked_matrix_len(ntime: usize, nseries: usize) -> Result<usize, MannKendallError> {
    ntime
        .checked_mul(nseries)
        .ok_or(MannKendallError::SizeOverflow)
}

fn validate_single_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    outputs: &[&[f64]],
) -> Result<usize, MannKendallError> {
    let total = checked_matrix_len(ntime, nseries)?;
    if data.len() != total {
        return Err(MannKendallError::InputLengthMismatch);
    }
    for out in outputs {
        if out.len() != nseries {
            return Err(MannKendallError::OutputLengthMismatch);
        }
    }
    Ok(total)
}

fn validate_paired_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    outputs: &[&[f64]],
) -> Result<usize, MannKendallError> {
    let total = checked_matrix_len(ntime, nseries)?;
    if response.len() != total || covariate.len() != total {
        return Err(MannKendallError::PairedShapeMismatch);
    }
    for out in outputs {
        if out.len() != nseries {
            return Err(MannKendallError::OutputLengthMismatch);
        }
    }
    Ok(total)
}

#[inline]
fn coarse_chunk_cols(nseries: usize) -> usize {
    let nthreads = rayon::current_num_threads().max(1);
    (nseries / (nthreads * 4)).max(1)
}

#[inline]
fn should_parallelize(nseries: usize, work_estimate: usize) -> bool {
    nseries >= 2 && work_estimate >= PAR_WORK_THRESHOLD
}

/// Compute the total number of within-group pairwise slopes when a clean flat series
/// of length `n` is split into `period` interleaved groups.
pub fn compute_grouped_slope_count(n: usize, period: i32) -> usize {
    if n < 2 || period <= 0 {
        return 0;
    }
    let p = period as usize;
    let mut total = 0usize;
    let limit = p.min(n);
    for g in 0..limit {
        let group_count = 1 + (n - 1 - g) / p;
        if group_count > 1 {
            total = total.saturating_add(group_count * (group_count - 1) / 2);
        }
    }
    total
}

// ============================================================================
// Cody (1969 / TOMS 715) IEEE-754 Full-Precision erfc & Statistical Helpers
// ============================================================================

#[inline]
fn cody_erfc_nonneg(x: f64) -> f64 {
    const SQRPI: f64 = 5.6418958354775628695e-1;
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982231e00,
        1.87295284992346047e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];

    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.46875 {
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf
    } else if x <= 4.0 {
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq) * (x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * res
    } else if x >= 27.3 {
        0.0
    } else {
        let ysq = 1.0 / (x * x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = ysq * (xnum + P[4]) / (xden + Q[4]);
        let res = (SQRPI - res) / x;
        let ysq = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq) * (x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * res
    }
}

/// Evaluate the complementary error function `erfc(x)` to full IEEE-754 double precision
/// (`< 1e-15` relative error across the full normal and subnormal range).
#[inline]
pub fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x < 0.0 {
        2.0 - cody_erfc_nonneg(-x)
    } else {
        cody_erfc_nonneg(x)
    }
}

#[inline]
fn normal_two_tailed_p(z: f64) -> f64 {
    if z.is_nan() {
        f64::NAN
    } else {
        cody_erfc_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
    }
}

#[inline]
fn z_from_s_var(s: f64, var_s: f64, continuity_correction: bool) -> f64 {
    if continuity_correction {
        if s > 0.0 {
            (s - 1.0) / var_s.sqrt()
        } else if s < 0.0 {
            (s + 1.0) / var_s.sqrt()
        } else {
            0.0
        }
    } else {
        s / var_s.sqrt()
    }
}

#[inline]
fn population_std_shifted(vals: &[f64], shift: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let inv_n = 1.0 / (n as f64);
    let mut sum = 0.0_f64;
    for &v in vals {
        sum += v - shift;
    }
    let mean = sum * inv_n;
    let mut ss = 0.0_f64;
    for &v in vals {
        let d = (v - shift) - mean;
        ss += d * d;
    }
    (ss * inv_n).sqrt()
}

#[inline]
fn population_std(vals: &[f64]) -> f64 {
    population_std_shifted(vals, 0.0)
}

#[inline]
fn linregress_uniform_x(y: &[f64], x_scale: f64, std_x_scale: f64) -> (f64, f64, f64) {
    let n = y.len();
    let nf = n as f64;
    let x_mean = 0.5 * ((n - 1) as f64) * x_scale;
    let mut y_sum = 0.0_f64;
    for &v in y {
        y_sum += v;
    }
    let y_mean = y_sum / nf;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in y.iter().enumerate() {
        let dx = (i as f64) * x_scale - x_mean;
        num += dx * (v - y_mean);
        den += dx * dx;
    }
    let slope = num / den;
    let intercept = y_mean - slope * x_mean;

    // Residual std_error uses `std_x_scale` (normally equal to `x_scale`).
    let mut res_sum = 0.0_f64;
    let inv_n = 1.0 / nf;
    for (i, &v) in y.iter().enumerate() {
        res_sum += v - ((i as f64) * std_x_scale * slope + intercept);
    }
    let res_mean = res_sum * inv_n;
    let mut ss = 0.0_f64;
    for (i, &v) in y.iter().enumerate() {
        let d = (v - ((i as f64) * std_x_scale * slope + intercept)) - res_mean;
        ss += d * d;
    }
    let std_error = (ss * inv_n).sqrt() / nf.sqrt();
    (slope, intercept, std_error)
}

#[inline]
fn linregress_xy(x: &[f64], y: &[f64], x_fit_div: f64) -> (f64, f64, f64) {
    let n = y.len();
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        sx += xi;
        sy += yi;
    }
    let xm = sx * inv_n;
    let ym = sy * inv_n;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - xm;
        num += dx * (yi - ym);
        den += dx * dx;
    }
    let slope = num / den;
    let intercept = ym - slope * xm;

    let mut res_sum = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        res_sum += yi - ((xi / x_fit_div) * slope + intercept);
    }
    let res_mean = res_sum * inv_n;
    let mut ss = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let d = (yi - ((xi / x_fit_div) * slope + intercept)) - res_mean;
        ss += d * d;
    }
    let std_error = (ss * inv_n).sqrt() / nf.sqrt();
    (slope, intercept, std_error)
}

// ============================================================================
// Low-Level O(n log n) Order, Inversion, Tie, and Rank Primitives
// ============================================================================

#[inline]
fn cmp_no_nan(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[inline]
fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn insertion_sort_inv(work: &mut [f64]) -> i64 {
    let mut inv = 0i64;
    for i in 1..work.len() {
        let key = work[i];
        let mut j = i;
        while j > 0 && work[j - 1] > key {
            work[j] = work[j - 1];
            j -= 1;
            inv += 1;
        }
        work[j] = key;
    }
    inv
}

fn merge_sort_inv(work: &mut [f64], scratch: &mut [f64]) -> i64 {
    let len = work.len();
    if len <= 24 {
        return insertion_sort_inv(work);
    }
    let mid = len / 2;
    let mut inv = merge_sort_inv(&mut work[..mid], &mut scratch[..mid])
        + merge_sort_inv(&mut work[mid..], &mut scratch[mid..]);
    let (left, right) = work.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i] <= right[j] {
            scratch[k] = left[i];
            i += 1;
        } else {
            scratch[k] = right[j];
            j += 1;
            inv += (left.len() - i) as i64;
        }
        k += 1;
    }
    if i < left.len() {
        scratch[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        scratch[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    work.copy_from_slice(&scratch[..len]);
    inv
}

/// Compute `(tie_pairs, tie_term)` from an ascending sorted slice without NaNs.
#[inline]
fn tie_stats_from_sorted(sorted: &[f64]) -> (i64, f64) {
    let n = sorted.len();
    if n <= 1 {
        return (0, 0.0);
    }
    let mut tie_pairs = 0i64;
    let mut tie_term = 0.0_f64;
    let mut run = 1usize;
    for i in 1..n {
        if sorted[i] == sorted[i - 1] {
            run += 1;
        } else {
            if run > 1 {
                let r = run as i64;
                tie_pairs += r * (r - 1) / 2;
                let rf = run as f64;
                tie_term += rf * (rf - 1.0) * (2.0 * rf + 5.0);
            }
            run = 1;
        }
    }
    if run > 1 {
        let r = run as i64;
        tie_pairs += r * (r - 1) / 2;
        let rf = run as f64;
        tie_term += rf * (rf - 1.0) * (2.0 * rf + 5.0);
    }
    (tie_pairs, tie_term)
}

#[inline]
fn base_variance_from_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n <= 1 {
        return 0.0;
    }
    let (_, tie_term) = tie_stats_from_sorted(sorted);
    let nf = n as f64;
    (nf * (nf - 1.0) * (2.0 * nf + 5.0) - tie_term) / 18.0
}

fn s_value_quadratic_fallback(y: &[f64]) -> f64 {
    let n = y.len();
    let mut s = 0i64;
    for i in 0..n.saturating_sub(1) {
        let yi = y[i];
        for &yj in &y[i + 1..] {
            if yj > yi {
                s += 1;
            } else if yj < yi {
                s -= 1;
            }
        }
    }
    s as f64
}

fn compute_s_and_base_var(y: &[f64], sorted_work: &mut [f64], scratch: &mut [f64]) -> (f64, f64) {
    let n = y.len();
    if n <= 1 {
        return (0.0, 0.0);
    }
    if y.iter().any(|v| v.is_nan()) {
        let s = s_value_quadratic_fallback(y);
        sorted_work[..n].copy_from_slice(y);
        sorted_work[..n].sort_by(f64::total_cmp);
        return (s, base_variance_from_sorted(&sorted_work[..n]));
    }
    sorted_work[..n].copy_from_slice(y);
    let inv = merge_sort_inv(&mut sorted_work[..n], &mut scratch[..n]);
    let (tie_pairs, tie_term) = tie_stats_from_sorted(&sorted_work[..n]);
    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    let s = (total_pairs - tie_pairs - 2 * inv) as f64;
    let nf = n as f64;
    let var_s = (nf * (nf - 1.0) * (2.0 * nf + 5.0) - tie_term) / 18.0;
    (s, var_s)
}

fn merge_sort_idx_by_val_inv(values: &[f64], idx: &mut [usize], tmp: &mut [usize]) -> i64 {
    let len = idx.len();
    if len <= 24 {
        let mut inv = 0i64;
        for i in 1..len {
            let key_idx = idx[i];
            let key_v = values[key_idx];
            let mut j = i;
            while j > 0 && values[idx[j - 1]] > key_v {
                idx[j] = idx[j - 1];
                j -= 1;
                inv += 1;
            }
            idx[j] = key_idx;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_idx_by_val_inv(values, &mut idx[..mid], &mut tmp[..mid])
        + merge_sort_idx_by_val_inv(values, &mut idx[mid..], &mut tmp[mid..]);
    let (left, right) = idx.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if values[left[i]] <= values[right[j]] {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as i64;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    idx.copy_from_slice(&tmp[..len]);
    inv
}

fn compute_average_ranks(values: &[f64], indices: &mut [usize], ranks: &mut [f64]) {
    let n = values.len();
    if n == 0 {
        return;
    }
    if values.iter().any(|v| v.is_nan()) {
        for j in 0..n {
            let vj = values[j];
            let mut s = 0i64;
            for &vi in values {
                if vj > vi {
                    s += 1;
                } else if vj < vi {
                    s -= 1;
                }
            }
            ranks[j] = 0.5 * ((n as i64 + 1 + s) as f64);
        }
        return;
    }

    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    indices[..n].sort_unstable_by(|&a, &b| cmp_no_nan(values[a], values[b]));

    let mut run_start = 0usize;
    while run_start < n {
        let v = values[indices[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && values[indices[run_end + 1]] == v {
            run_end += 1;
        }
        let avg_rank = 0.5 * ((run_start + run_end + 2) as f64);
        for &orig_idx in &indices[run_start..=run_end] {
            ranks[orig_idx] = avg_rank;
        }
        run_start = run_end + 1;
    }
}

/// Compute `(S, tie_pairs, average_ranks)` in ONE stable index-sort pass.
/// Also leaves `indices[..n]` sorted ascending by `values`.
fn compute_s_ranks_and_ties(
    values: &[f64],
    indices: &mut [usize],
    idx_tmp: &mut [usize],
    ranks: &mut [f64],
) -> (f64, i64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0);
    }
    if values.iter().any(|v| v.is_nan()) {
        let s = s_value_quadratic_fallback(values);
        compute_average_ranks(values, indices, ranks);
        return (s, 0);
    }

    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    let inv = merge_sort_idx_by_val_inv(values, &mut indices[..n], &mut idx_tmp[..n]);

    let mut tie_pairs = 0i64;
    let mut run_start = 0usize;
    while run_start < n {
        let v = values[indices[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && values[indices[run_end + 1]] == v {
            run_end += 1;
        }
        let run_len = run_end - run_start + 1;
        if run_len > 1 {
            let r = run_len as i64;
            tie_pairs += r * (r - 1) / 2;
        }
        let avg_rank = 0.5 * ((run_start + run_end + 2) as f64);
        for &orig_idx in &indices[run_start..=run_end] {
            ranks[orig_idx] = avg_rank;
        }
        run_start = run_end + 1;
    }

    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    let s = (total_pairs - tie_pairs - 2 * inv) as f64;
    (s, tie_pairs)
}

fn compute_k_stat_quadratic(left: &[f64], right: &[f64]) -> f64 {
    let n = left.len();
    if n <= 1 {
        return 0.0;
    }
    let mut k = 0i64;
    for i in 0..n - 1 {
        let li = left[i];
        let ri = right[i];
        for j in i + 1..n {
            let prod = (left[j] - li) * (right[j] - ri);
            if prod > 0.0 {
                k += 1;
            } else if prod < 0.0 {
                k -= 1;
            }
        }
    }
    k as f64
}

/// Compute `K(left, right)` reusing `left_sorted_indices` (already sorted ascending by `left`).
/// Only tie-runs in `left` need secondary sorting by `right`, avoiding a full `(left, right)` sort.
fn compute_k_stat_presorted(
    left: &[f64],
    right: &[f64],
    left_sorted_indices: &[usize],
    idx_work: &mut [usize],
    r_sorted: &mut [f64],
    r_scratch: &mut [f64],
) -> f64 {
    let n = left.len();
    debug_assert_eq!(n, right.len());
    if n <= 1 {
        return 0.0;
    }
    if n <= 32 || left.iter().any(|v| v.is_nan()) || right.iter().any(|v| v.is_nan()) {
        return compute_k_stat_quadratic(left, right);
    }

    idx_work[..n].copy_from_slice(&left_sorted_indices[..n]);

    let mut t_l = 0i64;
    let mut t_lr = 0i64;
    let mut run_start = 0usize;
    while run_start < n {
        let lv = left[idx_work[run_start]];
        let mut run_end = run_start;
        while run_end + 1 < n && left[idx_work[run_end + 1]] == lv {
            run_end += 1;
        }
        let run_len = run_end - run_start + 1;
        if run_len > 1 {
            let r = run_len as i64;
            t_l += r * (r - 1) / 2;
            idx_work[run_start..=run_end].sort_unstable_by(|&a, &b| cmp_no_nan(right[a], right[b]));
            let mut sub_start = run_start;
            while sub_start <= run_end {
                let rv = right[idx_work[sub_start]];
                let mut sub_end = sub_start;
                while sub_end + 1 <= run_end && right[idx_work[sub_end + 1]] == rv {
                    sub_end += 1;
                }
                let sr = (sub_end - sub_start + 1) as i64;
                if sr > 1 {
                    t_lr += sr * (sr - 1) / 2;
                }
                sub_start = sub_end + 1;
            }
        }
        run_start = run_end + 1;
    }

    for k in 0..n {
        r_sorted[k] = right[idx_work[k]];
    }
    let inv_r = merge_sort_inv(&mut r_sorted[..n], &mut r_scratch[..n]);
    let (t_r, _) = tie_stats_from_sorted(&r_sorted[..n]);

    let ni = n as i64;
    let total_pairs = ni * (ni - 1) / 2;
    (total_pairs - t_l - t_r + t_lr - 2 * inv_r) as f64
}

#[cfg(test)]
fn compute_k_stat(
    left: &[f64],
    right: &[f64],
    indices: &mut [usize],
    r_sorted: &mut [f64],
    r_scratch: &mut [f64],
) -> f64 {
    let n = left.len();
    if n <= 32 || left.iter().any(|v| v.is_nan()) || right.iter().any(|v| v.is_nan()) {
        return compute_k_stat_quadratic(left, right);
    }
    for (pos, slot) in indices[..n].iter_mut().enumerate() {
        *slot = pos;
    }
    indices[..n].sort_unstable_by(|&a, &b| cmp_no_nan(left[a], left[b]));
    let left_sorted = indices[..n].to_vec();
    compute_k_stat_presorted(left, right, &left_sorted, indices, r_sorted, r_scratch)
}

// ============================================================================
// Exact Sen / Theil-Sen Slope Selection (Branchless Direct + O(n log^2 n) u32)
// ============================================================================

#[inline]
fn median_from_slope_buf(slopes: &mut [f64], all_finite: bool) -> f64 {
    let nslopes = slopes.len();
    if nslopes == 0 {
        return f64::NAN;
    }
    let mid = nslopes / 2;
    if all_finite {
        if nslopes % 2 == 0 {
            let (left, upper_ref, _) = slopes.select_nth_unstable_by(mid, |&a, &b| cmp_no_nan(a, b));
            let upper = *upper_ref;
            let mut lower = left[0];
            for &v in &left[1..] {
                if v > lower {
                    lower = v;
                }
            }
            0.5 * (lower + upper)
        } else {
            let (_, med_ref, _) = slopes.select_nth_unstable_by(mid, |&a, &b| cmp_no_nan(a, b));
            *med_ref
        }
    } else if nslopes % 2 == 0 {
        let (left, upper_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        let upper = *upper_ref;
        let mut lower = left[0];
        for &v in &left[1..] {
            if v.total_cmp(&lower) == Ordering::Greater {
                lower = v;
            }
        }
        0.5 * (lower + upper)
    } else {
        let (_, med_ref, _) = slopes.select_nth_unstable_by(mid, f64::total_cmp);
        *med_ref
    }
}

/// Pure branchless pairwise slope generation (vectorized FSUB + FMUL in NEON/AVX2).
fn sen_slope_direct(y: &[f64], inv_lag: &[f64], slope_work: &mut [f64], all_finite: bool) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    let mut idx = 0usize;
    for lag in 1..n {
        let factor = inv_lag[lag - 1];
        let len = n - lag;
        let hi = &y[lag..n];
        let lo = &y[..len];
        let dst = &mut slope_work[idx..idx + len];
        for i in 0..len {
            dst[i] = (hi[i] - lo[i]) * factor;
        }
        idx += len;
    }
    median_from_slope_buf(&mut slope_work[..nslopes], all_finite)
}

/// Sen slope with arbitrary increasing time coordinates `x` (used by partial MK with NaNs).
fn sen_slope_with_x(x: &[f64], y: &[f64], slope_work: &mut Vec<f64>) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    if slope_work.len() < nslopes {
        slope_work.resize(nslopes, 0.0);
    }
    let mut idx = 0usize;
    for i in 0..n - 1 {
        let xi = x[i];
        let yi = y[i];
        let len = n - 1 - i;
        let xj = &x[i + 1..n];
        let yj = &y[i + 1..n];
        let dst = &mut slope_work[idx..idx + len];
        for k in 0..len {
            dst[k] = (yj[k] - yi) / (xj[k] - xi);
        }
        idx += len;
    }
    let all_finite = y.iter().all(|v| v.is_finite()) && x.iter().all(|v| v.is_finite());
    median_from_slope_buf(&mut slope_work[..nslopes], all_finite)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn uniform_u64(state: &mut u64, upper: u64) -> u64 {
    splitmix64(state) % upper
}

fn merge_sort_idx_by_z(z: &[f64], idx: &mut [u32], tmp: &mut [u32]) -> u64 {
    let len = idx.len();
    if len <= 24 {
        let mut inv = 0u64;
        for i in 1..len {
            let key_idx = idx[i];
            let key_z = z[key_idx as usize];
            let mut j = i;
            while j > 0 && z[idx[j - 1] as usize] > key_z {
                idx[j] = idx[j - 1];
                j -= 1;
                inv += 1;
            }
            idx[j] = key_idx;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_idx_by_z(z, &mut idx[..mid], &mut tmp[..mid])
        + merge_sort_idx_by_z(z, &mut idx[mid..], &mut tmp[mid..]);
    let (left, right) = idx.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if z[left[i] as usize] <= z[right[j] as usize] {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as u64;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    idx.copy_from_slice(&tmp[..len]);
    inv
}

fn merge_sort_pairs_count(seq: &mut [(u32, u32)], tmp: &mut [(u32, u32)]) -> u64 {
    let len = seq.len();
    if len <= 24 {
        let mut inv = 0u64;
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                inv += 1;
            }
            seq[j] = key;
        }
        return inv;
    }
    let mid = len / 2;
    let mut inv = merge_sort_pairs_count(&mut seq[..mid], &mut tmp[..mid])
        + merge_sort_pairs_count(&mut seq[mid..], &mut tmp[mid..]);
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            tmp[k] = right[j];
            j += 1;
            inv += (left.len() - i) as u64;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
    inv
}

fn merge_sort_pairs_sample(
    seq: &mut [(u32, u32)],
    tmp: &mut [(u32, u32)],
    targets: &[u64],
    cursor: &mut usize,
    seen: &mut u64,
    out: &mut Vec<(u32, u32)>,
) {
    if *cursor >= targets.len() {
        return;
    }
    let len = seq.len();
    if len <= 24 {
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                while *cursor < targets.len() && targets[*cursor] <= *seen {
                    if targets[*cursor] == *seen {
                        out.push((seq[j].1, key.1));
                    }
                    *cursor += 1;
                }
                *seen += 1;
                if *cursor >= targets.len() {
                    seq[j] = key;
                    return;
                }
            }
            seq[j] = key;
        }
        return;
    }
    let mid = len / 2;
    merge_sort_pairs_sample(
        &mut seq[..mid],
        &mut tmp[..mid],
        targets,
        cursor,
        seen,
        out,
    );
    if *cursor >= targets.len() {
        return;
    }
    merge_sort_pairs_sample(
        &mut seq[mid..],
        &mut tmp[mid..],
        targets,
        cursor,
        seen,
        out,
    );
    if *cursor >= targets.len() {
        return;
    }
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            let m_inv = (left.len() - i) as u64;
            let end = *seen + m_inv;
            while *cursor < targets.len() && targets[*cursor] < end {
                if targets[*cursor] >= *seen {
                    let t = i + (targets[*cursor] - *seen) as usize;
                    out.push((left[t].1, right[j].1));
                }
                *cursor += 1;
            }
            *seen = end;
            if *cursor >= targets.len() {
                return;
            }
            tmp[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
}

fn merge_sort_pairs_collect(
    seq: &mut [(u32, u32)],
    tmp: &mut [(u32, u32)],
    out: &mut Vec<(u32, u32)>,
) {
    let len = seq.len();
    if len <= 24 {
        for i in 1..len {
            let key = seq[i];
            let mut j = i;
            while j > 0 && seq[j - 1].0 > key.0 {
                seq[j] = seq[j - 1];
                j -= 1;
                out.push((seq[j].1, key.1));
            }
            seq[j] = key;
        }
        return;
    }
    let mid = len / 2;
    merge_sort_pairs_collect(&mut seq[..mid], &mut tmp[..mid], out);
    merge_sort_pairs_collect(&mut seq[mid..], &mut tmp[mid..], out);
    let (left, right) = seq.split_at(mid);
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].0 <= right[j].0 {
            tmp[k] = left[i];
            i += 1;
        } else {
            for item in &left[i..] {
                out.push((item.1, right[j].1));
            }
            tmp[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    if i < left.len() {
        tmp[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        tmp[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    seq.copy_from_slice(&tmp[..len]);
}

#[derive(Default)]
struct SenScratch {
    slope_work: Vec<f64>,
    y_flat: Vec<f64>,
    ys: Vec<f64>,
    z: Vec<f64>,
    p_lo: Vec<u32>,
    p_hi: Vec<u32>,
    p_lo_cand: Vec<u32>,
    p_hi_cand: Vec<u32>,
    idx_tmp: Vec<u32>,
    pos_lo: Vec<u32>,
    seq: Vec<(u32, u32)>,
    seq_tmp: Vec<(u32, u32)>,
    offsets: Vec<usize>,
    flips_per_group: Vec<u64>,
    pairs: Vec<(u32, u32)>,
    cand_slopes: Vec<f64>,
}

impl SenScratch {
    fn ensure_direct(&mut self, nslopes: usize) {
        if self.slope_work.len() < nslopes {
            self.slope_work.resize(nslopes, 0.0);
        }
    }

    fn ensure_fast(&mut self, n: usize, ngroups: usize, max_group_len: usize) {
        if self.ys.len() < n {
            self.ys.resize(n, 0.0);
            self.z.resize(n, 0.0);
            self.p_lo.resize(n, 0);
            self.p_hi.resize(n, 0);
            self.p_lo_cand.resize(n, 0);
            self.p_hi_cand.resize(n, 0);
            self.idx_tmp.resize(n, 0);
        }
        if self.pos_lo.len() < max_group_len {
            self.pos_lo.resize(max_group_len, 0);
            self.seq.resize(max_group_len, (0, 0));
            self.seq_tmp.resize(max_group_len, (0, 0));
        }
        if self.offsets.len() < ngroups + 1 {
            self.offsets.resize(ngroups + 1, 0);
        }
        if self.flips_per_group.len() < ngroups {
            self.flips_per_group.resize(ngroups, 0);
        }
    }
}

fn eval_slope_cut(
    ys: &[f64],
    offsets: &[usize],
    m: f64,
    z: &mut [f64],
    p_hi_cand: &mut [u32],
    p_lo_cand: &mut [u32],
    idx_tmp: &mut [u32],
) -> (u64, u64) {
    let mut count_lt = 0u64;
    let mut count_eq = 0u64;

    for w in offsets.windows(2) {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        if len < 2 {
            if len == 1 {
                p_hi_cand[start] = 0;
                p_lo_cand[start] = 0;
            }
            continue;
        }
        for k in 0..len {
            z[start + k] = ys[start + k] - m * (k as f64);
            p_hi_cand[start + k] = k as u32;
        }
        let inv = merge_sort_idx_by_z(
            &z[start..end],
            &mut p_hi_cand[start..end],
            &mut idx_tmp[..len],
        );
        count_lt += inv;

        p_lo_cand[start..end].copy_from_slice(&p_hi_cand[start..end]);
        let mut run_start = 0usize;
        while run_start < len {
            let zv = z[start + p_hi_cand[start + run_start] as usize];
            let mut run_end = run_start;
            while run_end + 1 < len && z[start + p_hi_cand[start + run_end + 1] as usize] == zv {
                run_end += 1;
            }
            let r = (run_end - run_start + 1) as u64;
            if r > 1 {
                count_eq += r * (r - 1) / 2;
                p_lo_cand[start + run_start..=start + run_end].reverse();
            }
            run_start = run_end + 1;
        }
    }

    (count_lt, count_eq)
}

fn count_flips_between_perms(
    offsets: &[usize],
    p_lo: &[u32],
    p_hi: &[u32],
    pos_lo: &mut [u32],
    seq: &mut [(u32, u32)],
    seq_tmp: &mut [(u32, u32)],
    flips_per_group: &mut [u64],
) -> u64 {
    let mut total_flips = 0u64;
    for (g, w) in offsets.windows(2).enumerate() {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        if len < 2 {
            flips_per_group[g] = 0;
            continue;
        }
        for (pos, &elem) in p_lo[start..end].iter().enumerate() {
            pos_lo[elem as usize] = pos as u32;
        }
        for (pos, &elem) in p_hi[start..end].iter().enumerate() {
            seq[pos] = (pos_lo[elem as usize], elem);
        }
        let f = merge_sort_pairs_count(&mut seq[..len], &mut seq_tmp[..len]);
        flips_per_group[g] = f;
        total_flips += f;
    }
    total_flips
}

fn finish_with_pending(val: f64, pending: Option<f64>) -> f64 {
    match pending {
        Some(other) => 0.5 * (other + val),
        None => val,
    }
}

fn solve_single_rank_fresh(
    y_flat: &[f64],
    ngroups: usize,
    total_pairs: u64,
    target_rank: u64,
    parent: &SenScratch,
) -> f64 {
    let n = y_flat.len();
    let max_len = parent.offsets[..ngroups + 1]
        .windows(2)
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(0);
    let mut sub = SenScratch::default();
    sub.ensure_fast(n, ngroups, max_len);
    sub.ys[..n].copy_from_slice(&parent.ys[..n]);
    sub.offsets[..ngroups + 1].copy_from_slice(&parent.offsets[..ngroups + 1]);
    select_rank_range_fast(y_flat, ngroups, total_pairs, target_rank, target_rank, &mut sub)
}

fn select_rank_range_fast(
    y_flat: &[f64],
    ngroups: usize,
    total_pairs: u64,
    mut rank_lo: u64,
    mut rank_hi: u64,
    scratch: &mut SenScratch,
) -> f64 {
    // Initialize p_lo = 0..len and p_hi = len-1..0 for m_lo = -inf, m_hi = +inf.
    for (g, w) in scratch.offsets[..ngroups + 1].windows(2).enumerate() {
        let start = w[0];
        let end = w[1];
        let len = end - start;
        let len_u64 = len as u64;
        scratch.flips_per_group[g] = len_u64 * len_u64.saturating_sub(1) / 2;
        for k in 0..len {
            scratch.p_lo[start + k] = k as u32;
            scratch.p_hi[start + k] = (len - 1 - k) as u32;
        }
    }

    let mut m_lo = f64::NEG_INFINITY;
    let mut m_hi = f64::INFINITY;
    let mut count_lo = 0u64;
    let mut count_hi = total_pairs;
    let mut rng_state = 0x517cc1b727220a95_u64 ^ (total_pairs.wrapping_mul(0x9e3779b97f4a7c15));
    let mut prev_flips = u64::MAX;
    let mut pending_other: Option<f64> = None;

    for iter in 0..96 {
        // On iter 0, p_lo and p_hi are exact reverses: flips = total_pairs analytically.
        let flips = if iter == 0 {
            total_pairs
        } else {
            count_flips_between_perms(
                &scratch.offsets[..ngroups + 1],
                &scratch.p_lo,
                &scratch.p_hi,
                &mut scratch.pos_lo,
                &mut scratch.seq,
                &mut scratch.seq_tmp,
                &mut scratch.flips_per_group,
            )
        };

        if flips == 0 {
            let ans = if m_lo.is_finite() && m_hi.is_finite() {
                0.5 * (m_lo + m_hi)
            } else if m_lo.is_finite() {
                m_lo
            } else {
                m_hi
            };
            return finish_with_pending(ans, pending_other);
        }

        if flips <= FINAL_ENUM_LIMIT && flips == (count_hi - count_lo) {
            scratch.cand_slopes.clear();
            for g in 0..ngroups {
                if scratch.flips_per_group[g] == 0 {
                    continue;
                }
                let start = scratch.offsets[g];
                let end = scratch.offsets[g + 1];
                let len = end - start;
                for (pos, &elem) in scratch.p_lo[start..end].iter().enumerate() {
                    scratch.pos_lo[elem as usize] = pos as u32;
                }
                for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                    scratch.seq[pos] = (scratch.pos_lo[elem as usize], elem);
                }
                scratch.pairs.clear();
                merge_sort_pairs_collect(
                    &mut scratch.seq[..len],
                    &mut scratch.seq_tmp[..len],
                    &mut scratch.pairs,
                );
                let yg = &y_flat[start..end];
                for &(u, v) in &scratch.pairs {
                    let a = u.min(v) as usize;
                    let b = u.max(v) as usize;
                    scratch
                        .cand_slopes
                        .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                }
            }
            let k1 = (rank_lo - count_lo) as usize;
            let k2 = (rank_hi - count_lo) as usize;
            if k1 == k2 {
                let (_, &mut val, _) = scratch
                    .cand_slopes
                    .select_nth_unstable_by(k1, |&a, &b| cmp_no_nan(a, b));
                return finish_with_pending(val, pending_other);
            }
            let (_, &mut v1, right) = scratch
                .cand_slopes
                .select_nth_unstable_by(k1, |&a, &b| cmp_no_nan(a, b));
            let mut v2 = right[0];
            for &v in &right[1..] {
                if v < v2 {
                    v2 = v;
                }
            }
            return 0.5 * (v1 + v2);
        }

        if m_lo.is_finite()
            && m_hi.is_finite()
            && (m_hi - m_lo) <= 1.0e-14 * (1.0 + m_lo.abs() + m_hi.abs())
        {
            return finish_with_pending(0.5 * (m_lo + m_hi), pending_other);
        }

        let n_samples = SAMPLE_COUNT.min(flips as usize);
        scratch.cand_slopes.clear();

        if iter == 0 {
            // Direct O(1)-per-sample uniform pair sampling without inversion sorting.
            if ngroups == 1 {
                let len = scratch.offsets[1] - scratch.offsets[0];
                let yg = &y_flat[scratch.offsets[0]..scratch.offsets[1]];
                for _ in 0..n_samples {
                    let u = uniform_u64(&mut rng_state, len as u64) as usize;
                    let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                    let v = if v0 >= u { v0 + 1 } else { v0 };
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    scratch
                        .cand_slopes
                        .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                }
            } else {
                let mut targets = [0u64; SAMPLE_COUNT];
                for t in &mut targets[..n_samples] {
                    *t = uniform_u64(&mut rng_state, flips);
                }
                targets[..n_samples].sort_unstable();
                let mut group_base = 0u64;
                let mut t_idx = 0usize;
                for g in 0..ngroups {
                    let gf = scratch.flips_per_group[g];
                    let group_end = group_base + gf;
                    let t_start = t_idx;
                    while t_idx < n_samples && targets[t_idx] < group_end {
                        t_idx += 1;
                    }
                    if t_idx > t_start {
                        let start = scratch.offsets[g];
                        let end = scratch.offsets[g + 1];
                        let len = end - start;
                        let yg = &y_flat[start..end];
                        for _ in t_start..t_idx {
                            let u = uniform_u64(&mut rng_state, len as u64) as usize;
                            let v0 = uniform_u64(&mut rng_state, (len - 1) as u64) as usize;
                            let v = if v0 >= u { v0 + 1 } else { v0 };
                            let (a, b) = if u < v { (u, v) } else { (v, u) };
                            scratch
                                .cand_slopes
                                .push((yg[b] - yg[a]) * (1.0 / ((b - a) as f64)));
                        }
                    }
                    group_base = group_end;
                }
            }
        } else {
            let mut targets = [0u64; SAMPLE_COUNT];
            for t in &mut targets[..n_samples] {
                *t = uniform_u64(&mut rng_state, flips);
            }
            targets[..n_samples].sort_unstable();
            let mut n_unique = 0usize;
            for idx in 0..n_samples {
                if n_unique == 0 || targets[idx] != targets[n_unique - 1] {
                    targets[n_unique] = targets[idx];
                    n_unique += 1;
                }
            }

            let mut group_base = 0u64;
            let mut t_idx = 0usize;
            for g in 0..ngroups {
                let gf = scratch.flips_per_group[g];
                let group_end = group_base + gf;
                let t_start = t_idx;
                while t_idx < n_unique && targets[t_idx] < group_end {
                    t_idx += 1;
                }
                if t_idx > t_start {
                    let mut local_targets = [0u64; SAMPLE_COUNT];
                    let local_len = t_idx - t_start;
                    for (dst, &src) in local_targets[..local_len]
                        .iter_mut()
                        .zip(&targets[t_start..t_idx])
                    {
                        *dst = src - group_base;
                    }
                    let start = scratch.offsets[g];
                    let end = scratch.offsets[g + 1];
                    let len = end - start;
                    for (pos, &elem) in scratch.p_lo[start..end].iter().enumerate() {
                        scratch.pos_lo[elem as usize] = pos as u32;
                    }
                    for (pos, &elem) in scratch.p_hi[start..end].iter().enumerate() {
                        scratch.seq[pos] = (scratch.pos_lo[elem as usize], elem);
                    }
                    scratch.pairs.clear();
                    let mut cursor = 0usize;
                    let mut seen = 0u64;
                    merge_sort_pairs_sample(
                        &mut scratch.seq[..len],
                        &mut scratch.seq_tmp[..len],
                        &local_targets[..local_len],
                        &mut cursor,
                        &mut seen,
                        &mut scratch.pairs,
                    );
                    let yg = &y_flat[start..end];
                    for &(u, v) in &scratch.pairs {
                        let a = u.min(v) as usize;
                        let b = u.max(v) as usize;
                        let s = (yg[b] - yg[a]) * (1.0 / ((b - a) as f64));
                        if s > m_lo && s < m_hi {
                            scratch.cand_slopes.push(s);
                        }
                    }
                }
                group_base = group_end;
            }
        }

        let m = if scratch.cand_slopes.is_empty() {
            if m_lo.is_finite() && m_hi.is_finite() {
                return finish_with_pending(0.5 * (m_lo + m_hi), pending_other);
            }
            0.0
        } else {
            scratch.cand_slopes.sort_unstable_by(|&a, &b| cmp_no_nan(a, b));
            let slow_shrink = flips.saturating_mul(5) >= prev_flips.saturating_mul(4);
            let pick = if slow_shrink {
                scratch.cand_slopes.len() / 2
            } else {
                let mid_rank = 0.5 * ((rank_lo + rank_hi) as f64);
                let span = (count_hi.saturating_sub(count_lo)).max(1) as f64;
                let frac = ((mid_rank - count_lo as f64) / span).clamp(0.0, 1.0);
                ((frac * ((scratch.cand_slopes.len() - 1) as f64)).round() as usize)
                    .min(scratch.cand_slopes.len() - 1)
            };
            scratch.cand_slopes[pick]
        };
        prev_flips = flips;

        let (c_lt, c_eq) = eval_slope_cut(
            &scratch.ys,
            &scratch.offsets[..ngroups + 1],
            m,
            &mut scratch.z,
            &mut scratch.p_hi_cand,
            &mut scratch.p_lo_cand,
            &mut scratch.idx_tmp,
        );
        let c_le = c_lt + c_eq;

        if c_lt <= rank_lo && rank_hi < c_le {
            return finish_with_pending(m, pending_other);
        } else if rank_hi < c_lt {
            if c_lt < count_hi {
                m_hi = m;
                count_hi = c_lt;
                std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
            } else if m_lo.is_finite() && m_hi.is_finite() {
                m_hi = m;
            } else {
                return finish_with_pending(m, pending_other);
            }
        } else if rank_lo >= c_le {
            if c_le > count_lo {
                m_lo = m;
                count_lo = c_le;
                std::mem::swap(&mut scratch.p_lo, &mut scratch.p_lo_cand);
            } else if m_lo.is_finite() && m_hi.is_finite() {
                m_lo = m;
            } else {
                return finish_with_pending(m, pending_other);
            }
        } else if c_lt <= rank_lo && rank_lo < c_le {
            pending_other = Some(m);
            rank_lo = rank_hi;
            m_lo = m;
            count_lo = c_le;
            std::mem::swap(&mut scratch.p_lo, &mut scratch.p_lo_cand);
        } else if c_lt <= rank_hi && rank_hi < c_le {
            pending_other = Some(m);
            rank_hi = rank_lo;
            m_hi = m;
            count_hi = c_lt;
            std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
        } else {
            pending_other = Some(solve_single_rank_fresh(
                y_flat,
                ngroups,
                total_pairs,
                rank_hi,
                scratch,
            ));
            rank_hi = rank_lo;
            m_hi = m;
            count_hi = c_lt;
            std::mem::swap(&mut scratch.p_hi, &mut scratch.p_hi_cand);
        }
    }

    let fallback = if m_lo.is_finite() && m_hi.is_finite() {
        0.5 * (m_lo + m_hi)
    } else {
        0.0
    };
    finish_with_pending(fallback, pending_other)
}

fn sen_slope_fast(y: &[f64], inv_lag: &[f64], scratch: &mut SenScratch) -> f64 {
    let n = y.len();
    if n < 2 {
        return f64::NAN;
    }
    let nslopes = n * (n - 1) / 2;
    let all_finite = y.iter().all(|v| v.is_finite());
    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || !all_finite || n > u32::MAX as usize {
        scratch.ensure_direct(nslopes);
        return sen_slope_direct(y, inv_lag, &mut scratch.slope_work, all_finite);
    }

    scratch.ensure_fast(n, 1, n);
    scratch.offsets[0] = 0;
    scratch.offsets[1] = n;

    let mut y_min = y[0];
    let mut y_max = y[0];
    for &v in &y[1..] {
        if v < y_min {
            y_min = v;
        }
        if v > y_max {
            y_max = v;
        }
    }
    let y_ref = 0.5 * y_min + 0.5 * y_max;
    for (dst, &src) in scratch.ys[..n].iter_mut().zip(y.iter()) {
        *dst = src - y_ref;
    }

    let total = nslopes as u64;
    let rank_lo = (total - 1) / 2;
    let rank_hi = total / 2;
    select_rank_range_fast(y, 1, total, rank_lo, rank_hi, scratch)
}

fn grouped_sen_slope_series(
    y: &[f64],
    period: i32,
    inv_lag: &[f64],
    scratch: &mut SenScratch,
) -> f64 {
    let n = y.len();
    if n < 2 || period <= 0 {
        return f64::NAN;
    }
    let nslopes = compute_grouped_slope_count(n, period);
    if nslopes == 0 {
        return f64::NAN;
    }
    let p = period as usize;
    let ngroups = p.min(n);
    let all_finite = y.iter().all(|v| v.is_finite());

    if nslopes <= DIRECT_SLOPE_COUNT_THRESHOLD || !all_finite || n > u32::MAX as usize {
        scratch.ensure_direct(nslopes);
        let mut idx = 0usize;
        for g in 0..ngroups {
            let group_count = 1 + (n - 1 - g) / p;
            for lag in 1..group_count {
                let factor = inv_lag[lag - 1];
                for i in 0..(group_count - lag) {
                    scratch.slope_work[idx] =
                        (y[g + (i + lag) * p] - y[g + i * p]) * factor;
                    idx += 1;
                }
            }
        }
        return median_from_slope_buf(&mut scratch.slope_work[..nslopes], all_finite);
    }

    let max_group_len = 1 + (n - 1) / p;
    scratch.ensure_fast(n, ngroups, max_group_len);
    if scratch.y_flat.len() < n {
        scratch.y_flat.resize(n, 0.0);
    }

    let mut offset = 0usize;
    scratch.offsets[0] = 0;
    for g in 0..ngroups {
        let group_count = 1 + (n - 1 - g) / p;
        let mut y_min = y[g];
        let mut y_max = y[g];
        for i in 0..group_count {
            let v = y[g + i * p];
            scratch.y_flat[offset + i] = v;
            if v < y_min {
                y_min = v;
            }
            if v > y_max {
                y_max = v;
            }
        }
        let y_ref = 0.5 * y_min + 0.5 * y_max;
        for i in 0..group_count {
            scratch.ys[offset + i] = scratch.y_flat[offset + i] - y_ref;
        }
        offset += group_count;
        scratch.offsets[g + 1] = offset;
    }

    let total = nslopes as u64;
    let rank_lo = (total - 1) / 2;
    let rank_hi = total / 2;
    let y_flat = std::mem::take(&mut scratch.y_flat);
    let ans = select_rank_range_fast(&y_flat, ngroups, total, rank_lo, rank_hi, scratch);
    scratch.y_flat = y_flat;
    ans
}

// ============================================================================
// Pure-Rust O(n log n) Radix-2 Real-Input FFT & 4-Lag Unrolled Autocorrelation
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

#[derive(Default)]
struct RealFftPlan {
    m: usize,
    n2: usize,
    bitrev: Vec<u32>,
    twiddles_half: Vec<Complex>, // exp(-i 2pi k / n2) for k = 0..n2/2
    twiddles_full: Vec<Complex>, // exp(+i 2pi k / m) for k = 0..n2
    buf: Vec<Complex>,
    power: Vec<f64>,
}

impl RealFftPlan {
    fn prepare(&mut self, n: usize) {
        let m = (2 * n).next_power_of_two().max(4);
        if self.m == m {
            return;
        }
        let n2 = m / 2;
        self.m = m;
        self.n2 = n2;

        let bits = n2.trailing_zeros();
        self.bitrev.resize(n2, 0);
        for i in 0..n2 {
            self.bitrev[i] = (i as u32).reverse_bits() >> (32 - bits);
        }

        self.twiddles_half.resize(n2 / 2, Complex::default());
        let step_half = -2.0 * std::f64::consts::PI / (n2 as f64);
        for (k, slot) in self.twiddles_half.iter_mut().enumerate() {
            let (s, c) = ((k as f64) * step_half).sin_cos();
            *slot = Complex { re: c, im: s };
        }

        self.twiddles_full.resize(n2 + 1, Complex::default());
        let step_full = 2.0 * std::f64::consts::PI / (m as f64);
        for (k, slot) in self.twiddles_full.iter_mut().enumerate() {
            let (s, c) = ((k as f64) * step_full).sin_cos();
            *slot = Complex { re: c, im: s };
        }

        self.buf.resize(n2, Complex::default());
        self.power.resize(n2 + 1, 0.0);
    }

    fn fft_n2_inplace(&mut self) {
        let n2 = self.n2;
        for i in 0..n2 {
            let j = self.bitrev[i] as usize;
            if i < j {
                self.buf.swap(i, j);
            }
        }
        let mut half = 1usize;
        while half < n2 {
            let step = half * 2;
            let tw_stride = n2 / step;
            let mut base = 0usize;
            while base < n2 {
                for k in 0..half {
                    let w = self.twiddles_half[k * tw_stride];
                    let a = self.buf[base + k];
                    let b = self.buf[base + k + half];
                    let wb = Complex {
                        re: w.re * b.re - w.im * b.im,
                        im: w.re * b.im + w.im * b.re,
                    };
                    self.buf[base + k] = Complex {
                        re: a.re + wb.re,
                        im: a.im + wb.im,
                    };
                    self.buf[base + k + half] = Complex {
                        re: a.re - wb.re,
                        im: a.im - wb.im,
                    };
                }
                base += step;
            }
            half = step;
        }
    }

    /// Compute exact linear autocovariance `acov[lag] = sum_{i=0}^{n-1-lag} x[i] * x[i + lag]`
    /// for `lag = 1..=eff_lag` (stored in `out[0..eff_lag]`, i.e. `out[lag - 1]`).
    fn linear_autocov_lags(&mut self, x: &[f64], eff_lag: usize, out: &mut [f64]) {
        let n = x.len();
        self.prepare(n);
        let n2 = self.n2;

        // Pack `x[0..n]` zero-padded to `M = 2 * n2` into `n2` complex numbers.
        let full_pairs = n / 2;
        for j in 0..full_pairs {
            self.buf[j] = Complex {
                re: x[2 * j],
                im: x[2 * j + 1],
            };
        }
        if n % 2 == 1 {
            self.buf[full_pairs] = Complex {
                re: x[n - 1],
                im: 0.0,
            };
            for slot in &mut self.buf[full_pairs + 1..n2] {
                *slot = Complex::default();
            }
        } else {
            for slot in &mut self.buf[full_pairs..n2] {
                *slot = Complex::default();
            }
        }

        // Forward real-input FFT via half-size complex FFT.
        self.fft_n2_inplace();

        let z0 = self.buf[0];
        let x0 = z0.re + z0.im;
        let xn2 = z0.re - z0.im;
        self.power[0] = x0 * x0;
        self.power[n2] = xn2 * xn2;

        for k in 1..n2 / 2 {
            let zk = self.buf[k];
            let znk = self.buf[n2 - k];
            let a_re = 0.5 * (zk.re + znk.re);
            let a_im = 0.5 * (zk.im - znk.im);
            let b_re = 0.5 * (zk.im + znk.im);
            let b_im = -0.5 * (zk.re - znk.re);
            let tw = self.twiddles_full[k]; // exp(+i 2pi k / M)
            // W_M^k = conj(tw) = tw.re - i * tw.im
            let wb_re = tw.re * b_re + tw.im * b_im;
            let wb_im = tw.re * b_im - tw.im * b_re;
            let xr_k = a_re + wb_re;
            let xi_k = a_im + wb_im;
            let xr_nk = a_re - wb_re;
            let xi_nk = -a_im + wb_im;
            self.power[k] = xr_k * xr_k + xi_k * xi_k;
            self.power[n2 - k] = xr_nk * xr_nk + xi_nk * xi_nk;
        }
        if n2 >= 2 {
            let zh = self.buf[n2 / 2];
            self.power[n2 / 2] = zh.re * zh.re + zh.im * zh.im;
        }

        // Pack real-even power spectrum into conj(Z_inv) for inverse transform via forward FFT.
        self.buf[0] = Complex {
            re: 0.5 * (self.power[0] + self.power[n2]),
            im: -0.5 * (self.power[0] - self.power[n2]),
        };
        for k in 1..n2 {
            let pk = self.power[k];
            let pnk = self.power[n2 - k];
            let a_y = 0.5 * (pk + pnk);
            let diff = 0.5 * (pk - pnk);
            let tw = self.twiddles_full[k];
            let by_re = diff * tw.re;
            let by_im = diff * tw.im;
            // Z_inv[k] = (a_y - by_im) + i * by_re  => conj(Z_inv[k]) = (a_y - by_im, -by_re)
            self.buf[k] = Complex {
                re: a_y - by_im,
                im: -by_re,
            };
        }

        self.fft_n2_inplace();

        let inv_n2 = 1.0 / (n2 as f64);
        for lag in 1..=eff_lag {
            let j = lag / 2;
            let val = if lag % 2 == 0 {
                self.buf[j].re * inv_n2
            } else {
                -self.buf[j].im * inv_n2
            };
            out[lag - 1] = val;
        }
    }
}

/// 4-lag register-unrolled direct autocovariance for short series or small `eff_lag`.
fn autocov_lags_unrolled4(x: &[f64], eff_lag: usize, out: &mut [f64]) {
    let n = x.len();
    let mut lag = 1usize;
    while lag + 3 <= eff_lag {
        let l0 = lag;
        let l1 = lag + 1;
        let l2 = lag + 2;
        let l3 = lag + 3;
        let limit = n - l3;

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;

        let x_base = &x[..limit];
        let x0 = &x[l0..l0 + limit];
        let x1 = &x[l1..l1 + limit];
        let x2 = &x[l2..l2 + limit];
        let x3 = &x[l3..l3 + limit];

        for i in 0..limit {
            let xi = x_base[i];
            s0 += xi * x0[i];
            s1 += xi * x1[i];
            s2 += xi * x2[i];
            s3 += xi * x3[i];
        }
        for i in limit..n - l2 {
            let xi = x[i];
            s0 += xi * x[i + l0];
            s1 += xi * x[i + l1];
            s2 += xi * x[i + l2];
        }
        for i in n - l2..n - l1 {
            let xi = x[i];
            s0 += xi * x[i + l0];
            s1 += xi * x[i + l1];
        }
        if n > l0 {
            for i in n - l1..n - l0 {
                s0 += x[i] * x[i + l0];
            }
        }

        out[l0 - 1] = s0;
        out[l1 - 1] = s1;
        out[l2 - 1] = s2;
        out[l3 - 1] = s3;
        lag += 4;
    }
    while lag <= eff_lag {
        out[lag - 1] = dot_product(&x[..n - lag], &x[lag..n]);
        lag += 1;
    }
}

#[inline]
fn compute_autocov_lags(
    x: &[f64],
    eff_lag: usize,
    out: &mut [f64],
    fft: &mut RealFftPlan,
) {
    if eff_lag == 0 {
        return;
    }
    let n = x.len();
    if n >= FFT_MIN_N && eff_lag >= FFT_MIN_LAG {
        fft.linear_autocov_lags(x, eff_lag, out);
    } else {
        autocov_lags_unrolled4(x, eff_lag, out);
    }
}

// ============================================================================
// Variance Adjustments (Yue-Wang, Hamed-Rao, Pre-Whitening, TFPW)
// ============================================================================

struct MkWorkScratch {
    sorted: Vec<f64>,
    sort_tmp: Vec<f64>,
    centered: Vec<f64>,
    detrended: Vec<f64>,
    acov: Vec<f64>,
    indices: Vec<usize>,
    ranks: Vec<f64>,
    fft: RealFftPlan,
    sen: SenScratch,
}

impl MkWorkScratch {
    fn new(n: usize) -> Self {
        Self {
            sorted: vec![0.0; n],
            sort_tmp: vec![0.0; n],
            centered: vec![0.0; n],
            detrended: vec![0.0; n],
            acov: vec![0.0; n],
            indices: vec![0; n],
            ranks: vec![0.0; n],
            fft: RealFftPlan::default(),
            sen: SenScratch::default(),
        }
    }

    fn ensure_len(&mut self, n: usize) {
        if self.sorted.len() < n {
            self.sorted.resize(n, 0.0);
            self.sort_tmp.resize(n, 0.0);
            self.centered.resize(n, 0.0);
            self.detrended.resize(n, 0.0);
            self.acov.resize(n, 0.0);
            self.indices.resize(n, 0);
            self.ranks.resize(n, 0.0);
        }
    }
}

fn modified_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    max_lag: i32,
    centered: &mut [f64],
    detrended: &mut [f64],
    acov: &mut [f64],
    fft: &mut RealFftPlan,
) -> f64 {
    let n = y.len();
    if max_lag <= 0 {
        return base_var;
    }
    if n == 0 {
        return f64::NAN;
    }

    let mut sum_det = 0.0_f64;
    for i in 0..n {
        let d = y[i] - ((i + 1) as f64) * slope;
        detrended[i] = d;
        sum_det += d;
    }
    let nf = n as f64;
    let mean_val = sum_det / nf;
    for i in 0..n {
        centered[i] = detrended[i] - mean_val;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    compute_autocov_lags(&centered[..n], eff_lag, &mut acov[..eff_lag], fft);
    let mut n_star = 1.0_f64;
    let inv_n = 1.0 / nf;
    let inv_denom = 1.0 / denom;
    for lag in 1..=eff_lag {
        let numer = acov[lag - 1];
        n_star += 2.0 * (1.0 - (lag as f64) * inv_n) * (numer * inv_denom);
    }
    base_var * n_star
}

fn hamed_rao_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    interval: f64,
    max_lag: i32,
    indices: &mut [usize],
    ranks: &mut [f64],
    centered: &mut [f64],
    acov: &mut [f64],
    fft: &mut RealFftPlan,
) -> f64 {
    let n = y.len();
    if n < 3 || max_lag <= 0 {
        return base_var;
    }

    for i in 0..n {
        centered[i] = y[i] - ((i + 1) as f64) * slope;
    }
    compute_average_ranks(&centered[..n], &mut indices[..n], &mut ranks[..n]);
    let mean_rank = 0.5 * ((n + 1) as f64);
    for i in 0..n {
        centered[i] = ranks[i] - mean_rank;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    compute_autocov_lags(&centered[..n], eff_lag, &mut acov[..eff_lag], fft);
    let inv_denom = 1.0 / denom;
    let mut sni = 0.0_f64;
    for lag in 1..=eff_lag {
        let acf = acov[lag - 1] * inv_denom;
        if acf < -interval || acf > interval {
            let rem = (n - lag) as f64;
            let weight = rem * (rem - 1.0) * (rem - 2.0);
            sni += weight * acf;
        }
    }
    let nf = n as f64;
    let n_ns = 1.0 + 2.0 * sni / (nf * (nf - 1.0) * (nf - 2.0));
    base_var * n_ns
}

#[inline]
fn lag1_autocorr(x: &[f64], centered: &mut [f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let nf = n as f64;
    let mut sum = 0.0_f64;
    for &v in x {
        sum += v;
    }
    let mean = sum / nf;
    for i in 0..n {
        centered[i] = x[i] - mean;
    }
    let acov0 = dot_product(&centered[..n], &centered[..n]);
    if acov0 == 0.0 {
        return f64::NAN;
    }
    let acov1 = dot_product(&centered[..n - 1], &centered[1..n]);
    acov1 / acov0
}

#[inline]
fn variance_without_ties(n: usize) -> f64 {
    let nf = n as f64;
    nf * (nf - 1.0) * (2.0 * nf + 5.0) / 18.0
}

fn pre_whiten_stats_series(y: &[f64], sc: &mut MkWorkScratch) -> (f64, f64) {
    let n = y.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let acf1 = lag1_autocorr(y, &mut sc.centered);
    let stat_n = n - 1;
    if !acf1.is_finite() {
        return (0.0, variance_without_ties(stat_n));
    }
    for i in 0..stat_n {
        sc.detrended[i] = y[i + 1] - y[i] * acf1;
    }
    compute_s_and_base_var(
        &sc.detrended[..stat_n],
        &mut sc.sorted[..stat_n],
        &mut sc.sort_tmp[..stat_n],
    )
}

fn trend_free_pre_whiten_stats_series(
    y: &[f64],
    slope: f64,
    sc: &mut MkWorkScratch,
) -> (f64, f64) {
    let n = y.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    for i in 0..n {
        sc.detrended[i] = y[i] - ((i + 1) as f64) * slope;
    }
    let acf1 = lag1_autocorr(&sc.detrended[..n], &mut sc.centered);
    let stat_n = n - 1;
    if !acf1.is_finite() {
        return (0.0, variance_without_ties(stat_n));
    }
    for i in 0..stat_n {
        sc.centered[i] =
            sc.detrended[i + 1] - sc.detrended[i] * acf1 + ((i + 1) as f64) * slope;
    }
    compute_s_and_base_var(
        &sc.centered[..stat_n],
        &mut sc.sorted[..stat_n],
        &mut sc.sort_tmp[..stat_n],
    )
}

// ============================================================================
// Grouped Correlated & Partial MK Series Kernels
// ============================================================================

struct GroupedCorrScratch {
    group_work: Vec<f64>,
    rank_work: Vec<f64>,
    tie_pairs: Vec<i64>,
    sorted_indices: Vec<usize>,
    idx_tmp: Vec<usize>,
    idx_work: Vec<usize>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
}

impl GroupedCorrScratch {
    fn new(ncycles: usize, period: usize) -> Self {
        let total = ncycles * period;
        Self {
            group_work: vec![0.0; total],
            rank_work: vec![0.0; total],
            tie_pairs: vec![0; period],
            sorted_indices: vec![0; total],
            idx_tmp: vec![0; ncycles],
            idx_work: vec![0; ncycles],
            r_sorted: vec![0.0; ncycles],
            r_scratch: vec![0.0; ncycles],
        }
    }

    fn ensure(&mut self, ncycles: usize, period: usize) {
        let total = ncycles * period;
        if self.group_work.len() < total {
            self.group_work.resize(total, 0.0);
            self.rank_work.resize(total, 0.0);
            self.sorted_indices.resize(total, 0);
        }
        if self.tie_pairs.len() < period {
            self.tie_pairs.resize(period, 0);
        }
        if self.idx_tmp.len() < ncycles {
            self.idx_tmp.resize(ncycles, 0);
            self.idx_work.resize(ncycles, 0);
            self.r_sorted.resize(ncycles, 0.0);
            self.r_scratch.resize(ncycles, 0.0);
        }
    }
}

fn correlated_grouped_stats_series(
    y: &[f64],
    period: i32,
    sc: &mut GroupedCorrScratch,
) -> (f64, f64, f64) {
    let n = y.len();
    if period <= 0 {
        return (0.0, 0.0, 0.0);
    }
    let p = period as usize;
    let ncycles = n / p;
    if ncycles == 0 {
        return (0.0, 0.0, 0.0);
    }
    sc.ensure(ncycles, p);

    for gi in 0..p {
        let base = gi * ncycles;
        for c in 0..ncycles {
            sc.group_work[base + c] = y[gi + c * p];
        }
    }

    let mut s_value = 0.0_f64;
    let mut denom = 0.0_f64;
    let ni = ncycles as i64;
    let total_pairs_i64 = ni * ni.saturating_sub(1) / 2;
    let pair_denom = total_pairs_i64 as f64;

    // Single stable index-sort per group extracts S, tie_pairs, average ranks, and sorted order!
    for gi in 0..p {
        let base = gi * ncycles;
        let grp = &sc.group_work[base..base + ncycles];
        let (s_g, tp_g) = compute_s_ranks_and_ties(
            grp,
            &mut sc.sorted_indices[base..base + ncycles],
            &mut sc.idx_tmp[..ncycles],
            &mut sc.rank_work[base..base + ncycles],
        );
        sc.tie_pairs[gi] = tp_g;
        if ncycles > 1 {
            s_value += s_g;
            denom += pair_denom;
        }
    }

    let mut var_s = 0.0_f64;
    let n_real = ncycles as f64;
    let n_np1_sq = n_real * (n_real + 1.0) * (n_real + 1.0);

    for gi in 0..p {
        let bi = gi * ncycles;
        let grp_i = &sc.group_work[bi..bi + ncycles];
        let rank_i = &sc.rank_work[bi..bi + ncycles];
        let idx_i = &sc.sorted_indices[bi..bi + ncycles];

        // Analytical diagonal: K(grp_i, grp_i) = n*(n-1)/2 - tie_pairs_i (0 extra work!).
        let k_ii = if grp_i.iter().any(|v| v.is_nan()) {
            compute_k_stat_quadratic(grp_i, grp_i)
        } else {
            (total_pairs_i64 - sc.tie_pairs[gi]) as f64
        };
        let rank_sum_ii = dot_product(rank_i, rank_i);
        let gamma_ii = (k_ii + 4.0 * rank_sum_ii - n_np1_sq) / 3.0;
        var_s += gamma_ii;

        for gj in 0..gi {
            let bj = gj * ncycles;
            let grp_j = &sc.group_work[bj..bj + ncycles];
            let rank_j = &sc.rank_work[bj..bj + ncycles];

            let k_ij = compute_k_stat_presorted(
                grp_i,
                grp_j,
                idx_i,
                &mut sc.idx_work[..ncycles],
                &mut sc.r_sorted[..ncycles],
                &mut sc.r_scratch[..ncycles],
            );
            let rank_sum_ij = dot_product(rank_i, rank_j);
            let gamma_ij = (k_ij + 4.0 * rank_sum_ij - n_np1_sq) / 3.0;
            var_s += 2.0 * gamma_ij;
        }
    }

    (s_value, var_s, denom)
}

struct PartialScratch {
    indices_x: Vec<usize>,
    indices_y: Vec<usize>,
    idx_tmp: Vec<usize>,
    idx_work: Vec<usize>,
    rank_x: Vec<f64>,
    rank_y: Vec<f64>,
    r_sorted: Vec<f64>,
    r_scratch: Vec<f64>,
    sen: SenScratch,
}

impl PartialScratch {
    fn new(n: usize) -> Self {
        Self {
            indices_x: vec![0; n],
            indices_y: vec![0; n],
            idx_tmp: vec![0; n],
            idx_work: vec![0; n],
            rank_x: vec![0.0; n],
            rank_y: vec![0.0; n],
            r_sorted: vec![0.0; n],
            r_scratch: vec![0.0; n],
            sen: SenScratch::default(),
        }
    }

    fn ensure(&mut self, n: usize) {
        if self.indices_x.len() < n {
            self.indices_x.resize(n, 0);
            self.indices_y.resize(n, 0);
            self.idx_tmp.resize(n, 0);
            self.idx_work.resize(n, 0);
            self.rank_x.resize(n, 0.0);
            self.rank_y.resize(n, 0.0);
            self.r_sorted.resize(n, 0.0);
            self.r_scratch.resize(n, 0.0);
        }
    }
}

/// Optional precomputed covariate statistics for clean 1D shared covariates in `mk_partial_batch_v2`.
struct PrecomputedCovStats {
    y: Vec<f64>,
    y_score: f64,
    rank_y: Vec<f64>,
}

fn partial_stats_series_with_cov(
    x: &[f64],
    y: &[f64],
    pre_cov: Option<&PrecomputedCovStats>,
    sc: &mut PartialScratch,
) -> (f64, f64, f64) {
    let n = x.len();
    sc.ensure(n);
    let (x_score, _) = compute_s_ranks_and_ties(
        x,
        &mut sc.indices_x[..n],
        &mut sc.idx_tmp[..n],
        &mut sc.rank_x[..n],
    );

    let (y_score, rank_y_slice): (f64, &[f64]) = match pre_cov {
        Some(pc) => (pc.y_score, &pc.rank_y[..n]),
        None => {
            let (ys, _) = compute_s_ranks_and_ties(
                y,
                &mut sc.indices_y[..n],
                &mut sc.idx_tmp[..n],
                &mut sc.rank_y[..n],
            );
            (ys, &sc.rank_y[..n])
        }
    };

    let k_value = compute_k_stat_presorted(
        x,
        y,
        &sc.indices_x[..n],
        &mut sc.idx_work[..n],
        &mut sc.r_sorted[..n],
        &mut sc.r_scratch[..n],
    );

    let n_real = n as f64;
    let var_no_ties = n_real * ((n - 1) as f64) * ((2 * n + 5) as f64) / 18.0;
    let rank_dot = dot_product(&sc.rank_x[..n], rank_y_slice);
    let sigma = (k_value + 4.0 * rank_dot - n_real * (n_real + 1.0) * (n_real + 1.0)) / 3.0;
    let rho = sigma / var_no_ties;

    let s_value = x_score - rho * y_score;
    let var_s = (1.0 - rho * rho) * var_no_ties;
    let tau = x_score / (0.5 * n_real * ((n - 1) as f64));
    (s_value, var_s, tau)
}

#[inline]
fn partial_stats_series(x: &[f64], y: &[f64], sc: &mut PartialScratch) -> (f64, f64, f64) {
    partial_stats_series_with_cov(x, y, None, sc)
}

fn build_inv_lag(ntime: usize) -> Vec<f64> {
    if ntime <= 1 {
        return Vec::new();
    }
    (1..ntime).map(|lag| 1.0 / (lag as f64)).collect()
}

// ============================================================================
// Public v1 Batch Entry Points (100% ABI & Behavioral Compatibility)
// ============================================================================

/// Compute the Mann-Kendall `S` score and variance for a Fortran-order `data(ntime, nseries)` batch.
///
/// When `modified` is `false`, computes the standard tie-corrected Mann-Kendall variance.
/// When `modified` is `true`, computes the Yue-Wang lag-unlimited autocorrelation-corrected variance.
pub fn mk_score_var_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime <= 1 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(());
    }

    let inv_lag = if modified {
        build_inv_lag(ntime)
    } else {
        Vec::new()
    };

    let run_col = |col: &[f64], s_out: &mut f64, var_out: &mut f64, sc: &mut MkWorkScratch| {
        let (s, base_var) = compute_s_and_base_var(col, &mut sc.sorted, &mut sc.sort_tmp);
        *s_out = s;
        if modified {
            let slope = sen_slope_fast(col, &inv_lag, &mut sc.sen);
            *var_out = modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                (ntime - 1) as i32,
                &mut sc.centered,
                &mut sc.detrended,
                &mut sc.acov,
                &mut sc.fft,
            );
        } else {
            *var_out = base_var;
        }
    };

    let work_est = if modified {
        nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2
    } else {
        nseries
            .saturating_mul(ntime)
            .saturating_mul(ntime.max(2).ilog2() as usize)
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || MkWorkScratch::new(ntime),
                |sc, ((d_chunk, s_chunk), v_chunk)| {
                    for ((col, s_out), var_out) in d_chunk
                        .chunks_exact(ntime)
                        .zip(s_chunk.iter_mut())
                        .zip(v_chunk.iter_mut())
                    {
                        run_col(col, s_out, var_out, sc);
                    }
                },
            );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            run_col(col, s_out, var_out, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact Sen / Theil-Sen slope for each column of Fortran-order `data(ntime, nseries)`.
///
/// Columns with fewer than 2 time steps receive `f64::NAN`.
pub fn sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(SenScratch::default, |sc, (d_chunk, out_chunk)| {
                for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                    *out = sen_slope_fast(col, &inv_lag, sc);
                }
            });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = sen_slope_fast(col, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute the exact grouped Sen / Theil-Sen slope for each column of Fortran-order
/// `data(ntime, nseries)` split into `period` interleaved groups.
///
/// Columns with fewer than 2 within-group pairs (or `period <= 0`) receive `f64::NAN`.
pub fn grouped_sen_slope_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    let nslopes = compute_grouped_slope_count(ntime, period);
    if nslopes == 0 {
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let max_group_size = 1 + (ntime - 1) / (period as usize);
    let inv_lag = build_inv_lag(max_group_size);
    let work_est = nseries.saturating_mul(nslopes.min(ntime * 256));

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(SenScratch::default, |sc, (d_chunk, out_chunk)| {
                for (col, out) in d_chunk.chunks_exact(ntime).zip(out_chunk.iter_mut()) {
                    *out = grouped_sen_slope_series(col, period, &inv_lag, sc);
                }
            });
    } else {
        let mut sc = SenScratch::default();
        for (col, out) in data[..total].chunks_exact(ntime).zip(slopes.iter_mut()) {
            *out = grouped_sen_slope_series(col, period, &inv_lag, &mut sc);
        }
    }
    Ok(())
}

/// Compute correlated grouped Mann-Kendall `S` statistics, multivariate variances, and the
/// common Kendall tau denominator for a Fortran-order `data(ntime, nseries)` batch.
pub fn grouped_correlated_stats_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    period: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
) -> Result<f64, MannKendallError> {
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values])?;
    if nseries == 0 {
        return Ok(0.0);
    }
    if period <= 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }
    let p = period as usize;
    let ncycles = ntime / p;
    if ncycles == 0 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        return Ok(0.0);
    }

    let common_denom = if ncycles > 1 {
        (p as f64) * 0.5 * ((ncycles * (ncycles - 1)) as f64)
    } else {
        0.0
    };

    let work_est = nseries.saturating_mul(ntime).saturating_mul(p);
    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || GroupedCorrScratch::new(ncycles, p),
                |sc, ((d_chunk, s_chunk), v_chunk)| {
                    for ((col, s_out), var_out) in d_chunk
                        .chunks_exact(ntime)
                        .zip(s_chunk.iter_mut())
                        .zip(v_chunk.iter_mut())
                    {
                        let (s, v, _) = correlated_grouped_stats_series(col, period, sc);
                        *s_out = s;
                        *var_out = v;
                    }
                },
            );
    } else {
        let mut sc = GroupedCorrScratch::new(ncycles, p);
        for ((col, s_out), var_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
        {
            let (s, v, _) = correlated_grouped_stats_series(col, period, &mut sc);
            *s_out = s;
            *var_out = v;
        }
    }
    Ok(common_denom)
}

/// Compute partial Mann-Kendall `S`, variance, and response Kendall tau for paired
/// Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)` batches.
pub fn partial_stats_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        return Ok(());
    }

    let work_est = nseries
        .saturating_mul(ntime)
        .saturating_mul(ntime.max(2).ilog2() as usize);

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        response[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(covariate[..total].par_chunks(ntime * chunk_cols))
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(tau_values.par_chunks_mut(chunk_cols))
            .for_each_init(
                || PartialScratch::new(ntime),
                |sc, ((((rx_ch, ry_ch), s_ch), v_ch), t_ch)| {
                    for ((((rx, ry), s_out), var_out), tau_out) in rx_ch
                        .chunks_exact(ntime)
                        .zip(ry_ch.chunks_exact(ntime))
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(t_ch.iter_mut())
                    {
                        let (s, v, tau) = partial_stats_series(rx, ry, sc);
                        *s_out = s;
                        *var_out = v;
                        *tau_out = tau;
                    }
                },
            );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for ((((rx, ry), s_out), var_out), tau_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
        {
            let (s, v, tau) = partial_stats_series(rx, ry, &mut sc);
            *s_out = s;
            *var_out = v;
            *tau_out = tau;
        }
    }
    Ok(())
}

/// Compute partial Mann-Kendall `S`, variance, response Kendall tau, and exact response
/// Sen slopes for paired Fortran-order `response(ntime, nseries)` and `covariate(ntime, nseries)`.
pub fn partial_stats_sen_batch(
    response: &[f64],
    covariate: &[f64],
    ntime: usize,
    nseries: usize,
    s_values: &mut [f64],
    var_values: &mut [f64],
    tau_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    let total = validate_paired_batch(
        response,
        covariate,
        ntime,
        nseries,
        &[s_values, var_values, tau_values, slopes],
    )?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(0.0);
        tau_values.fill(0.0);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    let run_col = |rx: &[f64],
                   ry: &[f64],
                   s_out: &mut f64,
                   var_out: &mut f64,
                   tau_out: &mut f64,
                   slope_out: &mut f64,
                   sc: &mut PartialScratch| {
        let (s, v, tau) = partial_stats_series(rx, ry, sc);
        *s_out = s;
        *var_out = v;
        *tau_out = tau;
        *slope_out = sen_slope_fast(rx, &inv_lag, &mut sc.sen);
    };

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        response[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(covariate[..total].par_chunks(ntime * chunk_cols))
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(tau_values.par_chunks_mut(chunk_cols))
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(
                || PartialScratch::new(ntime),
                |sc, (((((rx_ch, ry_ch), s_ch), v_ch), t_ch), sl_ch)| {
                    for (((((rx, ry), s_out), var_out), tau_out), slope_out) in rx_ch
                        .chunks_exact(ntime)
                        .zip(ry_ch.chunks_exact(ntime))
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(t_ch.iter_mut())
                        .zip(sl_ch.iter_mut())
                    {
                        run_col(rx, ry, s_out, var_out, tau_out, slope_out, sc);
                    }
                },
            );
    } else {
        let mut sc = PartialScratch::new(ntime);
        for (((((rx, ry), s_out), var_out), tau_out), slope_out) in response[..total]
            .chunks_exact(ntime)
            .zip(covariate[..total].chunks_exact(ntime))
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(tau_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            run_col(rx, ry, s_out, var_out, tau_out, slope_out, &mut sc);
        }
    }
    Ok(())
}

/// Single-pass `(S, base_var)` via merge-sort inversion count + branchless `sen_slope_fast`.
#[inline]
fn compute_s_slope_base_var(
    col: &[f64],
    inv_lag: &[f64],
    sc: &mut MkWorkScratch,
) -> (f64, f64, f64) {
    let n = col.len();
    sc.ensure_len(n);
    let (s, bv) = compute_s_and_base_var(col, &mut sc.sorted[..n], &mut sc.sort_tmp[..n]);
    let sl = sen_slope_fast(col, inv_lag, &mut sc.sen);
    (s, sl, bv)
}

fn run_score_var_sen_with_var<F>(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    var_under_2: f64,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
    var_fn: F,
) -> Result<(), MannKendallError>
where
    F: Fn(&[f64], f64, f64, &mut MkWorkScratch) -> f64 + Sync,
{
    let total = validate_single_batch(data, ntime, nseries, &[s_values, var_values, slopes])?;
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 2 {
        s_values.fill(0.0);
        var_values.fill(var_under_2);
        slopes.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let work_est = nseries.saturating_mul(ntime).saturating_mul(ntime.min(512)) / 2;

    if should_parallelize(nseries, work_est) {
        let chunk_cols = coarse_chunk_cols(nseries);
        data[..total]
            .par_chunks(ntime * chunk_cols)
            .zip(s_values.par_chunks_mut(chunk_cols))
            .zip(var_values.par_chunks_mut(chunk_cols))
            .zip(slopes.par_chunks_mut(chunk_cols))
            .for_each_init(
                || MkWorkScratch::new(ntime),
                |sc, (((d_ch, s_ch), v_ch), sl_ch)| {
                    for (((col, s_out), var_out), slope_out) in d_ch
                        .chunks_exact(ntime)
                        .zip(s_ch.iter_mut())
                        .zip(v_ch.iter_mut())
                        .zip(sl_ch.iter_mut())
                    {
                        let (s, slope, base_var) = compute_s_slope_base_var(col, &inv_lag, sc);
                        *s_out = s;
                        *slope_out = slope;
                        *var_out = var_fn(col, base_var, slope, sc);
                    }
                },
            );
    } else {
        let mut sc = MkWorkScratch::new(ntime);
        for (((col, s_out), var_out), slope_out) in data[..total]
            .chunks_exact(ntime)
            .zip(s_values.iter_mut())
            .zip(var_values.iter_mut())
            .zip(slopes.iter_mut())
        {
            let (s, slope, base_var) = compute_s_slope_base_var(col, &inv_lag, &mut sc);
            *s_out = s;
            *slope_out = slope;
            *var_out = var_fn(col, base_var, slope, &mut sc);
        }
    }
    Ok(())
}

/// Compute Mann-Kendall `S`, variance, and exact Sen slope in one pass for a Fortran-order
/// `data(ntime, nseries)` batch.
pub fn mk_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    modified: bool,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            if modified {
                modified_variance_with_slope_lag(
                    col,
                    base_var,
                    slope,
                    (ntime - 1) as i32,
                    &mut sc.centered,
                    &mut sc.detrended,
                    &mut sc.acov,
                    &mut sc.fft,
                )
            } else {
                base_var
            }
        },
    )
}

/// Compute lag-limited Yue-Wang Mann-Kendall `S`, modified variance, and exact Sen slope
/// for a Fortran-order `data(ntime, nseries)` batch.
pub fn mk_yue_wang_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        if lag <= 0 { 0.0 } else { f64::NAN },
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            modified_variance_with_slope_lag(
                col,
                base_var,
                slope,
                lag,
                &mut sc.centered,
                &mut sc.detrended,
                &mut sc.acov,
                &mut sc.fft,
            )
        },
    )
}

/// Compute Hamed-Rao Mann-Kendall `S`, rank-autocorrelation modified variance, and exact Sen
/// slope for a Fortran-order `data(ntime, nseries)` batch.
pub fn mk_hamed_rao_score_var_sen_batch(
    data: &[f64],
    ntime: usize,
    nseries: usize,
    interval: f64,
    lag: i32,
    s_values: &mut [f64],
    var_values: &mut [f64],
    slopes: &mut [f64],
) -> Result<(), MannKendallError> {
    run_score_var_sen_with_var(
        data,
        ntime,
        nseries,
        0.0,
        s_values,
        var_values,
        slopes,
        |col, base_var, slope, sc| {
            hamed_rao_variance_with_slope_lag(
                col,
                base_var,
                slope,
                interval,
                lag,
                &mut sc.indices,
                &mut sc.ranks,
                &mut sc.centered,
                &mut sc.acov,
                &mut sc.fft,
            )
        },
    )
}

// ============================================================================
// Tiled L1 Gathering & Fused v2 Batch Kernels
// ============================================================================

#[inline]
fn effective_tile_cols(span: usize) -> usize {
    if span > 4096 {
        4
    } else if span > 1024 {
        8
    } else {
        TILE_COLS
    }
}

fn gather_tile_2d(mat: &Matrix2D<'_>, c0: usize, c1: usize, buf: &mut Vec<f64>) {
    let ntime = mat.ntime;
    let width = c1 - c0;
    let needed = width * ntime;
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
    if mat.col_stride == 1 {
        let base_off = mat.offset as isize + c0 as isize;
        match mat.data {
            FloatSlice::F64(s) => {
                for t in 0..ntime {
                    let row_start = (base_off + (t as isize) * mat.row_stride) as usize;
                    let row = &s[row_start..row_start + width];
                    for c in 0..width {
                        buf[c * ntime + t] = row[c];
                    }
                }
            }
            FloatSlice::F32(s) => {
                for t in 0..ntime {
                    let row_start = (base_off + (t as isize) * mat.row_stride) as usize;
                    let row = &s[row_start..row_start + width];
                    for c in 0..width {
                        buf[c * ntime + t] = row[c] as f64;
                    }
                }
            }
        }
    } else {
        for c in 0..width {
            let dst = &mut buf[c * ntime..(c + 1) * ntime];
            for t in 0..ntime {
                dst[t] = mat.read(t, c0 + c);
            }
        }
    }
}

fn gather_tile_3d_interleaved(tensor: &Tensor3D<'_>, c0: usize, c1: usize, buf: &mut Vec<f64>) {
    let ntime = tensor.ntime;
    let ngroups = tensor.ngroups;
    let width = c1 - c0;
    let stride_s = ntime * ngroups;
    let needed = width * stride_s;
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
    if tensor.series_stride == 1 {
        let base_off = tensor.offset as isize + c0 as isize;
        match tensor.data {
            FloatSlice::F64(s) => {
                for t in 0..ntime {
                    for g in 0..ngroups {
                        let start = (base_off
                            + (t as isize) * tensor.time_stride
                            + (g as isize) * tensor.group_stride)
                            as usize;
                        let row = &s[start..start + width];
                        let out_idx = t * ngroups + g;
                        for c in 0..width {
                            buf[c * stride_s + out_idx] = row[c];
                        }
                    }
                }
            }
            FloatSlice::F32(s) => {
                for t in 0..ntime {
                    for g in 0..ngroups {
                        let start = (base_off
                            + (t as isize) * tensor.time_stride
                            + (g as isize) * tensor.group_stride)
                            as usize;
                        let row = &s[start..start + width];
                        let out_idx = t * ngroups + g;
                        for c in 0..width {
                            buf[c * stride_s + out_idx] = row[c] as f64;
                        }
                    }
                }
            }
        }
    } else {
        for c in 0..width {
            let dst = &mut buf[c * stride_s..(c + 1) * stride_s];
            for t in 0..ntime {
                for g in 0..ngroups {
                    dst[t * ngroups + g] = tensor.read(t, g, c0 + c);
                }
            }
        }
    }
}

#[inline]
fn theil_std_error_uniform_x(y: &[f64], slope: f64, ws: &mut [f64], tmp: &mut Vec<f64>) -> f64 {
    let n = y.len();
    for i in 0..n {
        ws[i] = y[i] - (i as f64) * slope;
    }
    tmp.clear();
    tmp.extend_from_slice(&ws[..n]);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    let c = median_from_slope_buf(tmp, all_finite);
    population_std_shifted(&ws[..n], c) / (n as f64).sqrt()
}

#[inline]
fn theil_std_error_general_x(x: &[f64], y: &[f64], slope: f64, ws: &mut [f64], tmp: &mut Vec<f64>) -> f64 {
    let n = y.len();
    for i in 0..n {
        ws[i] = y[i] - x[i] * slope;
    }
    tmp.clear();
    tmp.extend_from_slice(&ws[..n]);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    let c = median_from_slope_buf(tmp, all_finite);
    population_std_shifted(&ws[..n], c) / (n as f64).sqrt()
}

#[inline]
fn median_copy(vals: &[f64], tmp: &mut Vec<f64>) -> f64 {
    tmp.clear();
    tmp.extend_from_slice(vals);
    let all_finite = tmp.iter().all(|v| v.is_finite());
    median_from_slope_buf(tmp, all_finite)
}

struct MkV2Scratch {
    mk: MkWorkScratch,
    grouped_corr: GroupedCorrScratch,
    tile_buf: Vec<f64>,
    clean_y: Vec<f64>,
    clean_idx: Vec<f64>,
    season_y: Vec<f64>,
    season_t: Vec<f64>,
    slopes_tmp: Vec<f64>,
    ws: Vec<f64>,
}

impl MkV2Scratch {
    fn new(ntime: usize, period: usize) -> Self {
        let p = period.max(1);
        let ncycles = (ntime / p).max(1);
        Self {
            mk: MkWorkScratch::new(ntime),
            grouped_corr: GroupedCorrScratch::new(ncycles, p),
            tile_buf: Vec::new(),
            clean_y: Vec::with_capacity(ntime),
            clean_idx: Vec::with_capacity(ntime),
            season_y: Vec::with_capacity(ntime),
            season_t: Vec::with_capacity(ntime),
            slopes_tmp: Vec::new(),
            ws: vec![0.0; ntime],
        }
    }
}

#[inline]
fn resolve_lag_limit(n_valid: usize, lag: i32, is_clean: bool) -> Result<Option<i32>, MannKendallError> {
    if lag == -1 {
        Ok(Some((n_valid.saturating_sub(1)) as i32))
    } else if lag < -1 {
        Ok(Some(0))
    } else if (lag as usize) >= n_valid {
        if is_clean {
            Err(MannKendallError::LagOutOfBounds)
        } else {
            Ok(None)
        }
    } else {
        Ok(Some(lag))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mk_v2_series(
    raw_col: &[f64],
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    period: usize,
    lag: i32,
    inv_lag: &[f64],
    sc: &mut MkV2Scratch,
) -> Result<(f64, bool, f64, f64, f64, f64), MannKendallError> {
    let ntime = raw_col.len();
    sc.clean_y.clear();
    sc.clean_idx.clear();
    for (t, &v) in raw_col.iter().enumerate() {
        if v.is_finite() {
            sc.clean_y.push(v);
            sc.clean_idx.push(t as f64);
        }
    }
    let n_valid = sc.clean_y.len();
    if n_valid < 3 {
        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
    }
    let is_clean = n_valid == ntime;
    let y: &[f64] = if is_clean { raw_col } else { &sc.clean_y };
    let n = y.len();

    match test_kind {
        0 | 1 | 2 | 3 | 4 => {
            sc.mk.ensure_len(n);
            let (slope, std_error) = if method_kind == 0 {
                let sl = sen_slope_fast(y, inv_lag, &mut sc.mk.sen);
                let se = theil_std_error_uniform_x(y, sl, &mut sc.ws[..n], &mut sc.slopes_tmp);
                (sl, se)
            } else {
                let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0);
                (sl, se)
            };

            let (s, var_s, stat_n) = match test_kind {
                0 => {
                    let (s, bv) = compute_s_and_base_var(
                        y,
                        &mut sc.mk.sorted[..n],
                        &mut sc.mk.sort_tmp[..n],
                    );
                    (s, bv, n)
                }
                1 => {
                    let Some(eff_lag) = resolve_lag_limit(n, lag, is_clean)? else {
                        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                    };
                    let (s, bv) = compute_s_and_base_var(
                        y,
                        &mut sc.mk.sorted[..n],
                        &mut sc.mk.sort_tmp[..n],
                    );
                    let corr_slope = if method_kind == 0 {
                        slope
                    } else {
                        sen_slope_fast(y, inv_lag, &mut sc.mk.sen)
                    };
                    let var_mod = modified_variance_with_slope_lag(
                        y,
                        bv,
                        corr_slope,
                        eff_lag,
                        &mut sc.mk.centered[..n],
                        &mut sc.mk.detrended[..n],
                        &mut sc.mk.acov,
                        &mut sc.mk.fft,
                    );
                    (s, var_mod, n)
                }
                2 => {
                    let Some(eff_lag) = resolve_lag_limit(n, lag, is_clean)? else {
                        return Ok((f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                    };
                    let (s, bv) = compute_s_and_base_var(
                        y,
                        &mut sc.mk.sorted[..n],
                        &mut sc.mk.sort_tmp[..n],
                    );
                    let corr_slope = if method_kind == 0 {
                        slope
                    } else {
                        sen_slope_fast(y, inv_lag, &mut sc.mk.sen)
                    };
                    let interval = z_crit / (n as f64).sqrt();
                    let var_hr = hamed_rao_variance_with_slope_lag(
                        y,
                        bv,
                        corr_slope,
                        interval,
                        eff_lag,
                        &mut sc.mk.indices[..n],
                        &mut sc.mk.ranks[..n],
                        &mut sc.mk.centered[..n],
                        &mut sc.mk.acov,
                        &mut sc.mk.fft,
                    );
                    (s, var_hr, n)
                }
                3 => {
                    let (s, v) = pre_whiten_stats_series(y, &mut sc.mk);
                    (s, v, n - 1)
                }
                4 => {
                    let (s, v) = trend_free_pre_whiten_stats_series(y, slope, &mut sc.mk);
                    (s, v, n - 1)
                }
                _ => unreachable!(),
            };

            let z = z_from_s_var(s, var_s, true);
            let p = normal_two_tailed_p(z);
            let h = z.abs() > z_crit;
            let tau = s / (0.5 * (stat_n as f64) * ((stat_n - 1) as f64));
            Ok((slope, h, p, z, tau, std_error))
        }
        5 => {
            // Seasonal MK: preserves original `0..ntime` indices for intra-season pairing & x_finite.
            let p_len = period;
            let pf = p_len as f64;
            let mut s_total = 0.0_f64;
            let mut var_total = 0.0_f64;
            let mut denom = 0.0_f64;

            for g in 0..p_len.min(ntime) {
                sc.season_y.clear();
                let mut idx = g;
                while idx < ntime {
                    let v = raw_col[idx];
                    if v.is_finite() {
                        sc.season_y.push(v);
                    }
                    idx += p_len;
                }
                let ng = sc.season_y.len();
                if ng == 0 {
                    continue;
                }
                sc.mk.ensure_len(ng);
                let (sg, vg) = compute_s_and_base_var(
                    &sc.season_y,
                    &mut sc.mk.sorted[..ng],
                    &mut sc.mk.sort_tmp[..ng],
                );
                s_total += sg;
                var_total += vg;
                denom += 0.5 * (ng as f64) * ((ng - 1) as f64);
            }

            let (slope, std_error) = if method_kind == 0 {
                let sl = if is_clean {
                    grouped_sen_slope_series(raw_col, p_len as i32, inv_lag, &mut sc.mk.sen)
                } else {
                    sc.slopes_tmp.clear();
                    for g in 0..p_len.min(ntime) {
                        sc.season_y.clear();
                        sc.season_t.clear();
                        let mut cyc = 0usize;
                        let mut idx = g;
                        while idx < ntime {
                            let v = raw_col[idx];
                            if v.is_finite() {
                                sc.season_y.push(v);
                                sc.season_t.push(cyc as f64);
                            }
                            cyc += 1;
                            idx += p_len;
                        }
                        let ng = sc.season_y.len();
                        for i in 0..ng.saturating_sub(1) {
                            let yi = sc.season_y[i];
                            let ti = sc.season_t[i];
                            for j in i + 1..ng {
                                sc.slopes_tmp
                                    .push((sc.season_y[j] - yi) / (sc.season_t[j] - ti));
                            }
                        }
                    }
                    if sc.slopes_tmp.is_empty() {
                        f64::NAN
                    } else {
                        let all_fin = sc.slopes_tmp.iter().all(|v| v.is_finite());
                        median_from_slope_buf(&mut sc.slopes_tmp, all_fin)
                    }
                };
                let med_y = median_copy(&sc.clean_y, &mut sc.slopes_tmp);
                let med_x = if is_clean {
                    0.5 * ((ntime - 1) as f64)
                } else {
                    median_copy(&sc.clean_idx, &mut sc.slopes_tmp)
                };
                let intercept = med_y - (med_x / pf) * sl;
                for i in 0..n_valid {
                    let xf = if is_clean {
                        i as f64
                    } else {
                        sc.clean_idx[i]
                    };
                    sc.ws[i] = sc.clean_y[i] - ((xf / pf) * sl + intercept);
                }
                let se = population_std(&sc.ws[..n_valid]) / (n_valid as f64).sqrt();
                (sl, se)
            } else if is_clean {
                let (sl, _, se) = linregress_uniform_x(raw_col, 1.0, 1.0);
                (sl, se)
            } else {
                let (sl, _, se) = linregress_xy(&sc.clean_idx, &sc.clean_y, pf);
                (sl, se)
            };

            let z = z_from_s_var(s_total, var_total, true);
            let p = normal_two_tailed_p(z);
            let h = z.abs() > z_crit;
            let tau = if denom != 0.0 {
                s_total / denom
            } else {
                f64::NAN
            };
            Ok((slope, h, p, z, tau, std_error))
        }
        6 => {
            // Correlated seasonal MK: compresses NaNs first, drops incomplete trailing cycle for S/var.
            let p_len = period;
            let pf = p_len as f64;
            let ncycles = n / p_len;
            let (s_total, var_total, denom) = if ncycles == 0 {
                (0.0, 0.0, 0.0)
            } else {
                correlated_grouped_stats_series(
                    &y[..ncycles * p_len],
                    p_len as i32,
                    &mut sc.grouped_corr,
                )
            };

            let (slope, std_error) = if method_kind == 0 {
                let sl = grouped_sen_slope_series(y, p_len as i32, inv_lag, &mut sc.mk.sen);
                let med_y = median_copy(y, &mut sc.slopes_tmp);
                let med_x = 0.5 * ((n - 1) as f64);
                let intercept = med_y - (med_x / pf) * sl;
                for i in 0..n {
                    sc.ws[i] = y[i] - (((i as f64) / pf) * sl + intercept);
                }
                let se = population_std(&sc.ws[..n]) / (n as f64).sqrt();
                (sl, se)
            } else if is_clean {
                let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0);
                (sl, se)
            } else {
                let (sl, _, se) = linregress_uniform_x(y, 1.0, 1.0 / pf);
                (sl, se)
            };

            let z = z_from_s_var(s_total, var_total, false);
            let p = normal_two_tailed_p(z);
            let h = z.abs() > z_crit;
            let tau = if denom != 0.0 {
                s_total / denom
            } else {
                f64::NAN
            };
            Ok((slope, h, p, z, tau, std_error))
        }
        _ => Err(MannKendallError::InvalidTestKind),
    }
}

/// Fused zero-copy v2 Mann-Kendall batch kernel for all 7 non-grouped test families.
///
/// Supports `f64`/`f32` inputs in C-order, Fortran-order, or arbitrary strided 2D `(ntime, nseries)`
/// layouts, performing L1 column tiling, in-kernel NaN compression, pure-Rust radix-2 FFT
/// autocorrelation, and full-precision Cody `erfc` p-values without intermediate Python copies.
///
/// `test_kind` mapping:
/// - `0`: `original`
/// - `1`: `yue_wang`
/// - `2`: `hamed_rao`
/// - `3`: `pre_whitening`
/// - `4`: `trend_free_pre_whitening`
/// - `5`: `seasonal`
/// - `6`: `correlated_seasonal`
///
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
/// `lag`: `-1` selects all available lags (`n_valid - 1`), `>= 0` sets explicit max lag.
pub fn mk_batch_v2(
    data: Matrix2D<'_>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    period: i32,
    lag: i32,
    out: MkBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if !(0..=6).contains(&test_kind) {
        return Err(MannKendallError::InvalidTestKind);
    }
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    if (test_kind == 5 || test_kind == 6) && period <= 0 {
        return Err(MannKendallError::InvalidPeriod);
    }
    data.validate()?;
    let ntime = data.ntime;
    let nseries = data.nseries;
    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.std_error.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }
    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        return Ok(());
    }

    let eff_period = if test_kind == 5 || test_kind == 6 {
        period as usize
    } else {
        1
    };
    let max_inv_len = if test_kind == 5 || test_kind == 6 {
        1 + (ntime - 1) / eff_period
    } else {
        ntime
    };
    let inv_lag = build_inv_lag(max_inv_len);

    let tile_cols = effective_tile_cols(ntime);
    let work_est = mk_v2_work_estimate(ntime, nseries, test_kind, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        se: &mut [f64],
                        sc: &mut MkV2Scratch|
     -> Result<(), MannKendallError> {
        let width = tr.len();
        if data.f64_col_direct(c0).is_some() {
            for c in 0..width {
                let col = data.f64_col_direct(c0 + c).expect("direct f64 col");
                let (sl, h_v, p_v, z_v, t_v, se_v) = eval_mk_v2_series(
                    col,
                    test_kind,
                    method_kind,
                    z_crit,
                    eff_period,
                    lag,
                    &inv_lag,
                    sc,
                )?;
                tr[c] = sl;
                hh[c] = h_v;
                pp[c] = p_v;
                zz[c] = z_v;
                tt[c] = t_v;
                se[c] = se_v;
            }
        } else {
            gather_tile_2d(&data, c0, c0 + width, &mut sc.tile_buf);
            let tile_buf = std::mem::take(&mut sc.tile_buf);
            for c in 0..width {
                let col = &tile_buf[c * ntime..(c + 1) * ntime];
                let res = eval_mk_v2_series(
                    col,
                    test_kind,
                    method_kind,
                    z_crit,
                    eff_period,
                    lag,
                    &inv_lag,
                    sc,
                );
                match res {
                    Ok((sl, h_v, p_v, z_v, t_v, se_v)) => {
                        tr[c] = sl;
                        hh[c] = h_v;
                        pp[c] = p_v;
                        zz[c] = z_v;
                        tt[c] = t_v;
                        se[c] = se_v;
                    }
                    Err(e) => {
                        sc.tile_buf = tile_buf;
                        return Err(e);
                    }
                }
            }
            sc.tile_buf = tile_buf;
        }
        Ok(())
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        out.trend
            .par_chunks_mut(par_cols)
            .zip(out.h.par_chunks_mut(par_cols))
            .zip(out.p.par_chunks_mut(par_cols))
            .zip(out.z.par_chunks_mut(par_cols))
            .zip(out.tau.par_chunks_mut(par_cols))
            .zip(out.std_error.par_chunks_mut(par_cols))
            .enumerate()
            .try_for_each_init(
                || MkV2Scratch::new(ntime, eff_period),
                |sc, (chunk_idx, (((((tr, hh), pp), zz), tt), se))| {
                    let base = chunk_idx * par_cols;
                    let mut off = 0usize;
                    while off < tr.len() {
                        let end = (off + tile_cols).min(tr.len());
                        process_tile(
                            base + off,
                            &mut tr[off..end],
                            &mut hh[off..end],
                            &mut pp[off..end],
                            &mut zz[off..end],
                            &mut tt[off..end],
                            &mut se[off..end],
                            sc,
                        )?;
                        off = end;
                    }
                    Ok(())
                },
            )?;
    } else {
        let mut sc = MkV2Scratch::new(ntime, eff_period);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.std_error[off..end],
                &mut sc,
            )?;
            off = end;
        }
    }

    Ok(())
}

struct GroupedV2Scratch {
    mk: MkWorkScratch,
    grouped_corr: GroupedCorrScratch,
    tile_buf: Vec<f64>,
    group_y: Vec<f64>,
    group_t: Vec<f64>,
    clean_rows: Vec<f64>,
    flat_y: Vec<f64>,
    flat_x: Vec<f64>,
    slopes_tmp: Vec<f64>,
    ws: Vec<f64>,
}

impl GroupedV2Scratch {
    fn new(ntime: usize, ngroups: usize) -> Self {
        let total = ntime * ngroups;
        Self {
            mk: MkWorkScratch::new(ntime),
            grouped_corr: GroupedCorrScratch::new(ntime.max(1), ngroups.max(1)),
            tile_buf: Vec::new(),
            group_y: Vec::with_capacity(ntime),
            group_t: Vec::with_capacity(ntime),
            clean_rows: Vec::with_capacity(total),
            flat_y: Vec::with_capacity(total),
            flat_x: Vec::with_capacity(total),
            slopes_tmp: Vec::new(),
            ws: vec![0.0; total],
        }
    }
}

fn eval_grouped_v2_series(
    interleaved: &[f64],
    ntime: usize,
    ngroups: usize,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    inv_lag: &[f64],
    sc: &mut GroupedV2Scratch,
) -> (f64, bool, f64, f64, f64, f64) {
    let total = ntime * ngroups;
    let gf = ngroups as f64;
    sc.flat_y.clear();
    sc.flat_x.clear();
    for (idx, &v) in interleaved[..total].iter().enumerate() {
        if v.is_finite() {
            sc.flat_y.push(v);
            sc.flat_x.push((idx as f64) / gf);
        }
    }
    let n_finite = sc.flat_y.len();
    if n_finite < 3 {
        return (f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let is_clean = n_finite == total;

    let (slope, std_error) = if method_kind == 0 {
        let sl = if is_clean {
            grouped_sen_slope_series(&interleaved[..total], ngroups as i32, inv_lag, &mut sc.mk.sen)
        } else {
            sc.slopes_tmp.clear();
            for g in 0..ngroups {
                sc.group_y.clear();
                sc.group_t.clear();
                for t in 0..ntime {
                    let v = interleaved[t * ngroups + g];
                    if v.is_finite() {
                        sc.group_y.push(v);
                        sc.group_t.push(t as f64);
                    }
                }
                let ng = sc.group_y.len();
                for i in 0..ng.saturating_sub(1) {
                    let yi = sc.group_y[i];
                    let ti = sc.group_t[i];
                    for j in i + 1..ng {
                        sc.slopes_tmp
                            .push((sc.group_y[j] - yi) / (sc.group_t[j] - ti));
                    }
                }
            }
            if sc.slopes_tmp.is_empty() {
                f64::NAN
            } else {
                let all_fin = sc.slopes_tmp.iter().all(|v| v.is_finite());
                median_from_slope_buf(&mut sc.slopes_tmp, all_fin)
            }
        };
        let med_y = median_copy(&sc.flat_y, &mut sc.slopes_tmp);
        let med_x_scaled = if is_clean {
            0.5 * ((total - 1) as f64) / gf
        } else {
            // `flat_x` already stores `flat_idx / ngroups`.
            median_copy(&sc.flat_x, &mut sc.slopes_tmp)
        };
        let intercept = med_y - med_x_scaled * sl;
        for i in 0..n_finite {
            sc.ws[i] = sc.flat_y[i] - (sc.flat_x[i] * sl + intercept);
        }
        let se = population_std(&sc.ws[..n_finite]) / (n_finite as f64).sqrt();
        (sl, se)
    } else if is_clean {
        let scale = 1.0 / gf;
        let (sl, _, se) = linregress_uniform_x(&interleaved[..total], scale, scale);
        (sl, se)
    } else {
        let (sl, _, se) = linregress_xy(&sc.flat_x, &sc.flat_y, 1.0);
        (sl, se)
    };

    let (s_total, var_total, denom, continuity) = if test_kind == 0 {
        let mut s_sum = 0.0_f64;
        let mut v_sum = 0.0_f64;
        let mut d_sum = 0.0_f64;
        for g in 0..ngroups {
            sc.group_y.clear();
            for t in 0..ntime {
                let v = interleaved[t * ngroups + g];
                if v.is_finite() {
                    sc.group_y.push(v);
                }
            }
            let ng = sc.group_y.len();
            if ng == 0 {
                continue;
            }
            sc.mk.ensure_len(ng);
            let (sg, vg) = compute_s_and_base_var(
                &sc.group_y,
                &mut sc.mk.sorted[..ng],
                &mut sc.mk.sort_tmp[..ng],
            );
            s_sum += sg;
            v_sum += vg;
            d_sum += 0.5 * (ng as f64) * ((ng - 1) as f64);
        }
        (s_sum, v_sum, d_sum, true)
    } else {
        sc.clean_rows.clear();
        if is_clean {
            let (s_val, v_val, d_val) = correlated_grouped_stats_series(
                &interleaved[..total],
                ngroups as i32,
                &mut sc.grouped_corr,
            );
            (s_val, v_val, d_val, false)
        } else {
            for t in 0..ntime {
                let row = &interleaved[t * ngroups..(t + 1) * ngroups];
                if !row.iter().any(|v| v.is_nan()) {
                    sc.clean_rows.extend_from_slice(row);
                }
            }
            if sc.clean_rows.is_empty() {
                (0.0, 0.0, 0.0, false)
            } else {
                let (s_val, v_val, d_val) = correlated_grouped_stats_series(
                    &sc.clean_rows,
                    ngroups as i32,
                    &mut sc.grouped_corr,
                );
                (s_val, v_val, d_val, false)
            }
        }
    };

    let z = z_from_s_var(s_total, var_total, continuity);
    let p = normal_two_tailed_p(z);
    let h = z.abs() > z_crit;
    let tau = if denom != 0.0 {
        s_total / denom
    } else {
        f64::NAN
    };
    (slope, h, p, z, tau, std_error)
}

/// Fused zero-copy v2 grouped Mann-Kendall batch kernel for 3D `(ntime, ngroups, nseries)` inputs.
///
/// `test_kind`: `0` (`multivariate` / `regional`), `1` (`correlated_multivariate`).
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
pub fn mk_grouped_batch_v2(
    data: Tensor3D<'_>,
    test_kind: i32,
    method_kind: i32,
    z_crit: f64,
    out: MkBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if test_kind != 0 && test_kind != 1 {
        return Err(MannKendallError::InvalidTestKind);
    }
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    data.validate()?;
    let ntime = data.ntime;
    let ngroups = data.ngroups;
    let nseries = data.nseries;
    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.std_error.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }
    if nseries == 0 {
        return Ok(());
    }
    let total_per_series = checked_matrix_len(ntime, ngroups)?;
    if total_per_series < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        return Ok(());
    }

    let inv_lag = build_inv_lag(ntime);
    let tile_cols = effective_tile_cols(total_per_series);
    let work_est = mk_grouped_v2_work_estimate(ntime, ngroups, nseries, test_kind, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        se: &mut [f64],
                        sc: &mut GroupedV2Scratch| {
        let width = tr.len();
        gather_tile_3d_interleaved(&data, c0, c0 + width, &mut sc.tile_buf);
        let tile_buf = std::mem::take(&mut sc.tile_buf);
        for c in 0..width {
            let interleaved = &tile_buf[c * total_per_series..(c + 1) * total_per_series];
            let (sl, h_v, p_v, z_v, t_v, se_v) = eval_grouped_v2_series(
                interleaved,
                ntime,
                ngroups,
                test_kind,
                method_kind,
                z_crit,
                &inv_lag,
                sc,
            );
            tr[c] = sl;
            hh[c] = h_v;
            pp[c] = p_v;
            zz[c] = z_v;
            tt[c] = t_v;
            se[c] = se_v;
        }
        sc.tile_buf = tile_buf;
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        out.trend
            .par_chunks_mut(par_cols)
            .zip(out.h.par_chunks_mut(par_cols))
            .zip(out.p.par_chunks_mut(par_cols))
            .zip(out.z.par_chunks_mut(par_cols))
            .zip(out.tau.par_chunks_mut(par_cols))
            .zip(out.std_error.par_chunks_mut(par_cols))
            .enumerate()
            .for_each_init(
                || GroupedV2Scratch::new(ntime, ngroups),
                |sc, (chunk_idx, (((((tr, hh), pp), zz), tt), se))| {
                    let base = chunk_idx * par_cols;
                    let mut off = 0usize;
                    while off < tr.len() {
                        let end = (off + tile_cols).min(tr.len());
                        process_tile(
                            base + off,
                            &mut tr[off..end],
                            &mut hh[off..end],
                            &mut pp[off..end],
                            &mut zz[off..end],
                            &mut tt[off..end],
                            &mut se[off..end],
                            sc,
                        );
                        off = end;
                    }
                },
            );
    } else {
        let mut sc = GroupedV2Scratch::new(ntime, ngroups);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.std_error[off..end],
                &mut sc,
            );
            off = end;
        }
    }

    Ok(())
}

struct PartialV2Scratch {
    partial: PartialScratch,
    tile_resp: Vec<f64>,
    tile_cov: Vec<f64>,
    joint_rx: Vec<f64>,
    joint_ry: Vec<f64>,
    resp_y: Vec<f64>,
    resp_x: Vec<f64>,
    ws: Vec<f64>,
    med_tmp: Vec<f64>,
}

impl PartialV2Scratch {
    fn new(ntime: usize) -> Self {
        Self {
            partial: PartialScratch::new(ntime),
            tile_resp: Vec::new(),
            tile_cov: Vec::new(),
            joint_rx: Vec::with_capacity(ntime),
            joint_ry: Vec::with_capacity(ntime),
            resp_y: Vec::with_capacity(ntime),
            resp_x: Vec::with_capacity(ntime),
            ws: vec![0.0; ntime],
            med_tmp: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_partial_v2_series(
    rx_raw: &[f64],
    ry_raw: &[f64],
    pre_cov: Option<&PrecomputedCovStats>,
    method_kind: i32,
    z_crit: f64,
    inv_lag: &[f64],
    sc: &mut PartialV2Scratch,
) -> (f64, bool, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let ntime = rx_raw.len();
    sc.joint_rx.clear();
    sc.joint_ry.clear();
    for i in 0..ntime {
        let vx = rx_raw[i];
        let vy = ry_raw[i];
        if vx.is_finite() && vy.is_finite() {
            sc.joint_rx.push(vx);
            sc.joint_ry.push(vy);
        }
    }
    let n_valid = sc.joint_rx.len();
    let n_dropped = (ntime - n_valid) as f64;
    if n_valid < 3 {
        return (
            f64::NAN,
            false,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            n_valid as f64,
            n_dropped,
        );
    }

    let joint_clean = n_valid == ntime;
    let (s_val, var_s, tau) = if joint_clean {
        partial_stats_series_with_cov(rx_raw, ry_raw, pre_cov, &mut sc.partial)
    } else {
        partial_stats_series_with_cov(&sc.joint_rx, &sc.joint_ry, None, &mut sc.partial)
    };
    let z = z_from_s_var(s_val, var_s, false);
    let p = normal_two_tailed_p(z);
    let h = z.is_finite() && z.abs() > z_crit;

    // Response-only finite mask with original time indices 0..ntime for trend/intercept/std_error.
    sc.resp_y.clear();
    sc.resp_x.clear();
    for (t, &v) in rx_raw.iter().enumerate() {
        if v.is_finite() {
            sc.resp_y.push(v);
            sc.resp_x.push(t as f64);
        }
    }
    let n_resp = sc.resp_y.len();
    let (trend, intercept, std_error) = if n_resp < 2 {
        (f64::NAN, f64::NAN, f64::NAN)
    } else if n_resp == ntime {
        if method_kind == 0 {
            let sl = sen_slope_fast(rx_raw, inv_lag, &mut sc.partial.sen);
            let med_y = median_copy(rx_raw, &mut sc.med_tmp);
            let med_x = 0.5 * ((ntime - 1) as f64);
            let inter = med_y - med_x * sl;
            let se = theil_std_error_uniform_x(rx_raw, sl, &mut sc.ws[..ntime], &mut sc.med_tmp);
            (sl, inter, se)
        } else {
            linregress_uniform_x(rx_raw, 1.0, 1.0)
        }
    } else if method_kind == 0 {
        let sl = sen_slope_with_x(&sc.resp_x, &sc.resp_y, &mut sc.partial.sen.slope_work);
        let med_y = median_copy(&sc.resp_y, &mut sc.med_tmp);
        let med_x = median_copy(&sc.resp_x, &mut sc.med_tmp);
        let inter = med_y - med_x * sl;
        let se = theil_std_error_general_x(
            &sc.resp_x,
            &sc.resp_y,
            sl,
            &mut sc.ws[..n_resp],
            &mut sc.med_tmp,
        );
        (sl, inter, se)
    } else {
        linregress_xy(&sc.resp_x, &sc.resp_y, 1.0)
    };

    (
        trend,
        h,
        p,
        z,
        tau,
        s_val,
        var_s,
        intercept,
        std_error,
        n_valid as f64,
        n_dropped,
    )
}

/// Fused zero-copy v2 partial Mann-Kendall batch kernel supporting 1D shared or 2D paired covariates.
///
/// `method_kind`: `0` (`theilslopes`) or `1` (`linregress`).
pub fn mk_partial_batch_v2(
    response: Matrix2D<'_>,
    covariate: CovariateInput<'_>,
    method_kind: i32,
    z_crit: f64,
    out: PartialBatchOutput<'_>,
) -> Result<(), MannKendallError> {
    if method_kind != 0 && method_kind != 1 {
        return Err(MannKendallError::InvalidMethodKind);
    }
    response.validate()?;
    let ntime = response.ntime;
    let nseries = response.nseries;

    match covariate {
        CovariateInput::Shared1D(s1) => {
            s1.validate()?;
            if s1.len != ntime {
                return Err(MannKendallError::CovariateShapeMismatch);
            }
        }
        CovariateInput::Paired2D(m2) => {
            m2.validate()?;
            if m2.ntime != ntime || m2.nseries != nseries {
                return Err(MannKendallError::CovariateShapeMismatch);
            }
        }
    }

    if out.trend.len() != nseries
        || out.h.len() != nseries
        || out.p.len() != nseries
        || out.z.len() != nseries
        || out.tau.len() != nseries
        || out.s.len() != nseries
        || out.var_s.len() != nseries
        || out.intercept.len() != nseries
        || out.std_error.len() != nseries
        || out.n.len() != nseries
        || out.n_dropped.len() != nseries
    {
        return Err(MannKendallError::OutputLengthMismatch);
    }

    if nseries == 0 {
        return Ok(());
    }
    if ntime < 3 {
        out.trend.fill(f64::NAN);
        out.h.fill(false);
        out.p.fill(f64::NAN);
        out.z.fill(f64::NAN);
        out.tau.fill(f64::NAN);
        out.s.fill(f64::NAN);
        out.var_s.fill(f64::NAN);
        out.intercept.fill(f64::NAN);
        out.std_error.fill(f64::NAN);
        // Compute exact joint-valid count even when ntime < 3.
        for c in 0..nseries {
            let mut n_val = 0usize;
            for t in 0..ntime {
                let vx = response.read(t, c);
                let vy = match covariate {
                    CovariateInput::Shared1D(s1) => s1.read(t),
                    CovariateInput::Paired2D(m2) => m2.read(t, c),
                };
                if vx.is_finite() && vy.is_finite() {
                    n_val += 1;
                }
            }
            out.n[c] = n_val as f64;
            out.n_dropped[c] = (ntime - n_val) as f64;
        }
        return Ok(());
    }

    let pre_cov: Option<PrecomputedCovStats> = match covariate {
        CovariateInput::Shared1D(s1) => {
            let mut y = Vec::with_capacity(ntime);
            for t in 0..ntime {
                y.push(s1.read(t));
            }
            if y.iter().all(|v| v.is_finite()) {
                let mut indices = vec![0usize; ntime];
                let mut idx_tmp = vec![0usize; ntime];
                let mut rank_y = vec![0.0_f64; ntime];
                let (y_score, _) =
                    compute_s_ranks_and_ties(&y, &mut indices, &mut idx_tmp, &mut rank_y);
                Some(PrecomputedCovStats { y, y_score, rank_y })
            } else {
                Some(PrecomputedCovStats {
                    y,
                    y_score: 0.0,
                    rank_y: Vec::new(),
                })
            }
        }
        CovariateInput::Paired2D(_) => None,
    };
    let pre_cov_clean = pre_cov.as_ref().filter(|pc| !pc.rank_y.is_empty());

    let inv_lag = build_inv_lag(ntime);
    let tile_cols = effective_tile_cols(ntime);
    let work_est = mk_partial_v2_work_estimate(ntime, nseries, method_kind);

    let process_tile = |c0: usize,
                        tr: &mut [f64],
                        hh: &mut [bool],
                        pp: &mut [f64],
                        zz: &mut [f64],
                        tt: &mut [f64],
                        ss: &mut [f64],
                        vv: &mut [f64],
                        ii: &mut [f64],
                        se: &mut [f64],
                        nn: &mut [f64],
                        nd: &mut [f64],
                        sc: &mut PartialV2Scratch| {
        let width = tr.len();
        let rx_direct = response.f64_col_direct(c0).is_some();
        if !rx_direct {
            gather_tile_2d(&response, c0, c0 + width, &mut sc.tile_resp);
        }
        let cov_mat = match covariate {
            CovariateInput::Paired2D(m2) => {
                if m2.f64_col_direct(c0).is_none() {
                    gather_tile_2d(&m2, c0, c0 + width, &mut sc.tile_cov);
                }
                Some(m2)
            }
            CovariateInput::Shared1D(_) => None,
        };

        let tile_resp = std::mem::take(&mut sc.tile_resp);
        let tile_cov = std::mem::take(&mut sc.tile_cov);

        for c in 0..width {
            let rx: &[f64] = if rx_direct {
                response.f64_col_direct(c0 + c).expect("direct rx")
            } else {
                &tile_resp[c * ntime..(c + 1) * ntime]
            };
            let ry: &[f64] = match (&pre_cov, cov_mat) {
                (Some(pc), None) => &pc.y,
                (None, Some(m2)) => {
                    if let Some(col) = m2.f64_col_direct(c0 + c) {
                        col
                    } else {
                        &tile_cov[c * ntime..(c + 1) * ntime]
                    }
                }
                _ => unreachable!(),
            };
            let (tr_v, h_v, p_v, z_v, t_v, s_v, v_v, i_v, se_v, n_v, nd_v) =
                eval_partial_v2_series(
                    rx,
                    ry,
                    pre_cov_clean,
                    method_kind,
                    z_crit,
                    &inv_lag,
                    sc,
                );
            tr[c] = tr_v;
            hh[c] = h_v;
            pp[c] = p_v;
            zz[c] = z_v;
            tt[c] = t_v;
            ss[c] = s_v;
            vv[c] = v_v;
            ii[c] = i_v;
            se[c] = se_v;
            nn[c] = n_v;
            nd[c] = nd_v;
        }

        sc.tile_resp = tile_resp;
        sc.tile_cov = tile_cov;
    };

    if should_parallelize(nseries, work_est) {
        let par_cols = coarse_chunk_cols(nseries).max(tile_cols);
        out.trend
            .par_chunks_mut(par_cols)
            .zip(out.h.par_chunks_mut(par_cols))
            .zip(out.p.par_chunks_mut(par_cols))
            .zip(out.z.par_chunks_mut(par_cols))
            .zip(out.tau.par_chunks_mut(par_cols))
            .zip(out.s.par_chunks_mut(par_cols))
            .zip(out.var_s.par_chunks_mut(par_cols))
            .zip(out.intercept.par_chunks_mut(par_cols))
            .zip(out.std_error.par_chunks_mut(par_cols))
            .zip(out.n.par_chunks_mut(par_cols))
            .zip(out.n_dropped.par_chunks_mut(par_cols))
            .enumerate()
            .for_each_init(
                || PartialV2Scratch::new(ntime),
                |sc, (chunk_idx, ((((((((((tr, hh), pp), zz), tt), ss), vv), ii), se), nn), nd))| {
                    let base = chunk_idx * par_cols;
                    let mut off = 0usize;
                    while off < tr.len() {
                        let end = (off + tile_cols).min(tr.len());
                        process_tile(
                            base + off,
                            &mut tr[off..end],
                            &mut hh[off..end],
                            &mut pp[off..end],
                            &mut zz[off..end],
                            &mut tt[off..end],
                            &mut ss[off..end],
                            &mut vv[off..end],
                            &mut ii[off..end],
                            &mut se[off..end],
                            &mut nn[off..end],
                            &mut nd[off..end],
                            sc,
                        );
                        off = end;
                    }
                },
            );
    } else {
        let mut sc = PartialV2Scratch::new(ntime);
        let mut off = 0usize;
        while off < nseries {
            let end = (off + tile_cols).min(nseries);
            process_tile(
                off,
                &mut out.trend[off..end],
                &mut out.h[off..end],
                &mut out.p[off..end],
                &mut out.z[off..end],
                &mut out.tau[off..end],
                &mut out.s[off..end],
                &mut out.var_s[off..end],
                &mut out.intercept[off..end],
                &mut out.std_error[off..end],
                &mut out.n[off..end],
                &mut out.n_dropped[off..end],
                &mut sc,
            );
            off = end;
        }
    }

    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_s(y: &[f64]) -> f64 {
        let mut s = 0.0_f64;
        for i in 0..y.len().saturating_sub(1) {
            for j in i + 1..y.len() {
                if y[j] > y[i] {
                    s += 1.0;
                } else if y[j] < y[i] {
                    s -= 1.0;
                }
            }
        }
        s
    }

    fn brute_force_sen_slope(y: &[f64]) -> f64 {
        let n = y.len();
        if n < 2 {
            return f64::NAN;
        }
        let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
        for lag in 1..n {
            let factor = 1.0 / (lag as f64);
            for i in 0..(n - lag) {
                slopes.push((y[i + lag] - y[i]) * factor);
            }
        }
        slopes.sort_by(f64::total_cmp);
        let m = slopes.len();
        if m % 2 == 0 {
            0.5 * (slopes[m / 2 - 1] + slopes[m / 2])
        } else {
            slopes[m / 2]
        }
    }

    fn brute_force_grouped_sen_slope(y: &[f64], period: usize) -> f64 {
        let mut slopes = Vec::new();
        for g in 0..period.min(y.len()) {
            let cnt = 1 + (y.len() - 1 - g) / period;
            for lag in 1..cnt {
                let factor = 1.0 / (lag as f64);
                for i in 0..(cnt - lag) {
                    slopes.push((y[g + (i + lag) * period] - y[g + i * period]) * factor);
                }
            }
        }
        if slopes.is_empty() {
            return f64::NAN;
        }
        slopes.sort_by(f64::total_cmp);
        let m = slopes.len();
        if m % 2 == 0 {
            0.5 * (slopes[m / 2 - 1] + slopes[m / 2])
        } else {
            slopes[m / 2]
        }
    }

    fn make_pseudo_random(n: usize, seed: u64) -> Vec<f64> {
        let mut st = seed;
        (0..n)
            .map(|i| {
                let bits = splitmix64(&mut st);
                let unit = ((bits >> 11) as f64) / ((1u64 << 53) as f64);
                (unit - 0.5) * 10.0 + 0.015 * (i as f64)
            })
            .collect()
    }

    #[test]
    fn cody_erfc_matches_reference_to_machine_precision() {
        // Precomputed exact reference values from IEEE-754 libm erfc across all 3 Cody branches.
        let cases: [(f64, f64); 14] = [
            (0.0, 1.0),
            (0.1, 8.87537083981715158e-01),
            (0.46875, 5.07386526782062086e-01),
            (0.5, 4.79500122186953481e-01),
            (1.959963984540054 * std::f64::consts::FRAC_1_SQRT_2, 4.99999999999999889e-02),
            (2.5, 4.06952017444958973e-04),
            (4.0, 1.54172579002800200e-08),
            (4.0001, 1.54045647435901483e-08),
            (7.0, 4.18382560777941480e-23),
            (10.0, 2.08848758376254457e-45),
            (20.0, 5.39586561160790118e-176),
            (26.5, 2.21090766426373425e-307),
            (27.5, 0.0),
            (-1.0, 1.8427007929497149),
        ];
        for (x, expected) in cases {
            let got = erfc_f64(x);
            if expected == 0.0 {
                assert_eq!(got, 0.0, "x={x}");
            } else {
                let rel = (got - expected).abs() / expected;
                assert!(rel <= 1e-14, "x={x}: got={got}, expected={expected}, rel={rel}");
            }
        }
        assert!(erfc_f64(f64::NAN).is_nan());
        assert_eq!(erfc_f64(f64::INFINITY), 0.0);
        assert_eq!(erfc_f64(f64::NEG_INFINITY), 2.0);
    }

    #[test]
    fn fft_autocovariance_matches_direct_dot_product_within_1e13() {
        let mut fft = RealFftPlan::default();
        for &n in &[128usize, 129, 255, 256, 257, 512, 777] {
            let mut x = make_pseudo_random(n, 0xdead_beef_cafe_0000 ^ (n as u64));
            let mean = x.iter().sum::<f64>() / (n as f64);
            for v in &mut x {
                *v -= mean;
            }
            let eff_lag = n - 1;
            let mut fft_out = vec![0.0_f64; eff_lag];
            let mut dir_out = vec![0.0_f64; eff_lag];
            fft.linear_autocov_lags(&x, eff_lag, &mut fft_out);
            autocov_lags_unrolled4(&x, eff_lag, &mut dir_out);
            let denom = dot_product(&x, &x);
            let mut max_err = 0.0_f64;
            for lag in 1..=eff_lag {
                let direct = dot_product(&x[..n - lag], &x[lag..n]);
                assert!(
                    (dir_out[lag - 1] - direct).abs() <= 1e-13 * (1.0 + denom),
                    "unrolled4 mismatch at n={n}, lag={lag}"
                );
                let err = (fft_out[lag - 1] - direct).abs() / (1.0 + denom);
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err <= 1e-13,
                "FFT autocov max rel err={max_err} exceeded 1e-13 for n={n}"
            );
        }
    }

    #[test]
    fn fast_s_and_base_var_match_quadratic_with_ties_and_neg_zero() {
        let cases = [
            vec![],
            vec![42.0],
            vec![1.0, 2.0],
            vec![5.0, 5.0, 5.0, 5.0],
            vec![-0.0, 0.0, -0.0, 1.0, 1.0, -2.0],
            vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
            vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0],
            make_pseudo_random(137, 0x1234_5678_9abc_def0),
            make_pseudo_random(600, 0xfedc_ba98_7654_3210),
        ];

        for y in &cases {
            let n = y.len();
            let mut work = vec![0.0; n];
            let mut scratch = vec![0.0; n];
            let (s, var_s) = compute_s_and_base_var(y, &mut work, &mut scratch);
            let s_ref = brute_force_s(y);
            assert_eq!(s, s_ref, "S mismatch for len={n}");

            let mut sorted = y.clone();
            sorted.sort_by(f64::total_cmp);
            let var_ref = base_variance_from_sorted(&sorted);
            assert!((var_s - var_ref).abs() <= 1e-13);

            // Also verify single-sort `compute_s_ranks_and_ties`
            let mut idx = vec![0usize; n];
            let mut idx_tmp = vec![0usize; n];
            let mut ranks = vec![0.0; n];
            let (s2, _) = compute_s_ranks_and_ties(y, &mut idx, &mut idx_tmp, &mut ranks);
            assert_eq!(s2, s_ref, "compute_s_ranks_and_ties S mismatch for len={n}");
        }
    }

    #[test]
    fn knight_k_stat_matches_quadratic_with_joint_and_separate_ties() {
        let pairs = [
            (vec![1.0, 1.0, 2.0], vec![2.0, 1.0, 1.0]),
            (vec![1.0, 1.0, 2.0], vec![1.0, 1.0, 2.0]),
            (vec![1.0, 1.0, 2.0, 2.0], vec![2.0, 2.0, 1.0, 1.0]),
            (
                make_pseudo_random(95, 11),
                make_pseudo_random(95, 22)
                    .into_iter()
                    .map(|v| (v * 3.0).round() / 3.0)
                    .collect(),
            ),
            (make_pseudo_random(250, 33), make_pseudo_random(250, 44)),
        ];

        for (l, r) in &pairs {
            let n = l.len();
            let mut indices = vec![0usize; n];
            let mut r_sorted = vec![0.0; n];
            let mut r_scratch = vec![0.0; n];
            let k_fast = compute_k_stat(l, r, &mut indices, &mut r_sorted, &mut r_scratch);
            let k_ref = compute_k_stat_quadratic(l, r);
            assert_eq!(k_fast, k_ref, "K mismatch for n={n}");
        }
    }

    #[test]
    fn fast_o_n_log2_n_sen_slope_matches_brute_force() {
        let mut cases: Vec<Vec<f64>> = vec![
            make_pseudo_random(154, 98),
            make_pseudo_random(156, 99),
            make_pseudo_random(199, 100),
            make_pseudo_random(201, 101),
            make_pseudo_random(385, 102),
            make_pseudo_random(402, 303),
            make_pseudo_random(550, 404)
                .into_iter()
                .map(|v| 1.0e9 + v * 1.0e-4)
                .collect(),
            make_pseudo_random(512, 505)
                .into_iter()
                .map(|v| (v * 2.0).round() / 3.0)
                .collect(),
            vec![7.25; 420],
            (0..450).map(|i| -0.75 * (i as f64)).collect(),
        ];
        let mut skewed = make_pseudo_random(410, 606);
        skewed[0] = -1.0e5;
        skewed[409] = 1.0e5;
        cases.push(skewed);

        for y in &cases {
            let inv_lag = build_inv_lag(y.len());
            let mut sc = SenScratch::default();
            let got = sen_slope_fast(y, &inv_lag, &mut sc);
            let expected = brute_force_sen_slope(y);
            assert!(
                (got - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                "Sen slope mismatch for n={}: got={got}, expected={expected}",
                y.len()
            );
        }
    }

    #[test]
    fn fast_grouped_sen_slope_matches_brute_force() {
        let y_big = make_pseudo_random(800, 707);
        let y_small = vec![1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 3.5, 5.0, 4.5, 6.0, 5.5, 7.0];
        for (y, period) in [(&y_small, 3), (&y_big, 2), (&y_big, 4)] {
            let max_g = 1 + (y.len() - 1) / period;
            let inv_lag = build_inv_lag(max_g);
            let mut sc = SenScratch::default();
            let got = grouped_sen_slope_series(y, period as i32, &inv_lag, &mut sc);
            let expected = brute_force_grouped_sen_slope(y, period);
            assert!(
                (got - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                "Grouped Sen mismatch (n={}, period={}): got={got}, expected={expected}",
                y.len(),
                period
            );
        }
    }

    #[test]
    fn batch_entry_points_and_edge_cases() {
        mk_score_var_batch(&[], 10, 0, false, &mut [], &mut []).unwrap();
        sen_slope_batch(&[], 10, 0, &mut []).unwrap();
        grouped_sen_slope_batch(&[], 10, 0, 4, &mut []).unwrap();
        let d0 = grouped_correlated_stats_batch(&[], 10, 0, 4, &mut [], &mut []).unwrap();
        assert_eq!(d0, 0.0);
        partial_stats_batch(&[], &[], 10, 0, &mut [], &mut [], &mut []).unwrap();
        partial_stats_sen_batch(&[], &[], 10, 0, &mut [], &mut [], &mut [], &mut []).unwrap();
        mk_score_var_sen_batch(&[], 10, 0, false, &mut [], &mut [], &mut []).unwrap();
        mk_yue_wang_score_var_sen_batch(&[], 10, 0, 2, &mut [], &mut [], &mut []).unwrap();
        mk_hamed_rao_score_var_sen_batch(&[], 10, 0, 0.5, 2, &mut [], &mut [], &mut []).unwrap();

        let data1 = [3.0, 4.0];
        let mut s = [0.0; 2];
        let mut v = [0.0; 2];
        let mut sl = [0.0; 2];
        mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 0, &mut s, &mut v, &mut sl).unwrap();
        assert_eq!(v, [0.0, 0.0]);
        assert!(sl.iter().all(|x| x.is_nan()));
        mk_yue_wang_score_var_sen_batch(&data1, 1, 2, 1, &mut s, &mut v, &mut sl).unwrap();
        assert!(v.iter().all(|x| x.is_nan()));

        let data = [1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        mk_score_var_sen_batch(&data, 6, 2, false, &mut s, &mut v, &mut sl).unwrap();
        assert_eq!(s, [14.0, 0.0]);
        assert!((v[0] - (6.0 * 5.0 * 17.0 - 2.0 * 1.0 * 9.0) / 18.0).abs() <= 1e-13);
        assert_eq!(v[1], 0.0);
        assert!((sl[0] - (4.0 / 3.0)).abs() <= 1e-13);
        assert_eq!(sl[1], 0.0);

        let linear = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut s1 = [0.0; 1];
        let mut v1 = [0.0; 1];
        let mut sl1 = [0.0; 1];
        mk_yue_wang_score_var_sen_batch(&linear, 6, 1, 2, &mut s1, &mut v1, &mut sl1).unwrap();
        assert_eq!(s1[0], 15.0);
        assert!((sl1[0] - 1.0).abs() <= 1e-13);
        assert!(v1[0].is_nan());

        let y_hr = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0];
        mk_hamed_rao_score_var_sen_batch(&y_hr, 10, 1, 0.619795, 9, &mut s1, &mut v1, &mut sl1)
            .unwrap();
        assert_eq!(s1[0], 34.0);
        assert!(v1[0].is_finite() && v1[0] > 0.0);

        let y_grp = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0];
        let mut sg = [0.0; 1];
        let mut vg = [0.0; 1];
        let denom = grouped_correlated_stats_batch(&y_grp, 8, 1, 2, &mut sg, &mut vg).unwrap();
        assert_eq!(sg[0], 12.0);
        assert_eq!(denom, 12.0);
        assert!(vg[0] > 0.0);

        let resp2 = [1.0, 3.0];
        let cov2 = [2.0, 4.0];
        let mut sp = [0.0; 1];
        let mut vp = [0.0; 1];
        let mut tp = [0.0; 1];
        let mut slp = [0.0; 1];
        partial_stats_batch(&resp2, &cov2, 2, 1, &mut sp, &mut vp, &mut tp).unwrap();
        assert_eq!((sp[0], vp[0], tp[0]), (0.0, 0.0, 0.0));
        partial_stats_sen_batch(&resp2, &cov2, 2, 1, &mut sp, &mut vp, &mut tp, &mut slp).unwrap();
        assert_eq!(sp[0], 0.0);
        assert_eq!(vp[0], 0.0);
        assert_eq!(tp[0], 1.0);
        assert_eq!(slp[0], 2.0);

        let ntime = 60;
        let nseries = 400;
        let big: Vec<f64> = (0..nseries)
            .flat_map(|c| make_pseudo_random(ntime, 1000 + c as u64))
            .collect();
        let mut s_par = vec![0.0; nseries];
        let mut v_par = vec![0.0; nseries];
        let mut sl_par = vec![0.0; nseries];
        mk_score_var_sen_batch(&big, ntime, nseries, true, &mut s_par, &mut v_par, &mut sl_par)
            .unwrap();
        assert!((s_par[0] - brute_force_s(&big[..ntime])).abs() <= 1e-13);
        assert!((sl_par[0] - brute_force_sen_slope(&big[..ntime])).abs() <= 1e-13);

        assert_eq!(
            mk_score_var_batch(&data, 6, 3, false, &mut s, &mut v),
            Err(MannKendallError::InputLengthMismatch)
        );
        assert_eq!(
            partial_stats_batch(&data, &data1, 6, 2, &mut s, &mut v, &mut sl),
            Err(MannKendallError::PairedShapeMismatch)
        );
    }

    #[test]
    fn v2_c_order_f32_and_strided_match_f_order_f64() {
        let ntime = 140;
        let nseries = 24;
        let mut f_f64 = vec![0.0_f64; ntime * nseries];
        let mut c_f64 = vec![0.0_f64; ntime * nseries];
        let mut c_f32 = vec![0.0_f32; ntime * nseries];
        for s in 0..nseries {
            let mut col = make_pseudo_random(ntime, 500 + s as u64);
            if s == 3 {
                col.fill(2.5); // constant column
            } else if s == 5 {
                col[10] = f64::NAN;
                col[40] = f64::NAN;
            } else if s == 7 {
                col.fill(f64::NAN);
                col[0] = 1.0;
                col[2] = 2.0; // n_valid = 2 < 3
            }
            for t in 0..ntime {
                let v = col[t];
                f_f64[s * ntime + t] = v;
                c_f64[t * nseries + s] = v;
                c_f32[t * nseries + s] = v as f32;
            }
        }

        let z_crit = 1.959963984540054;
        for &test_kind in &[0, 1, 2, 3, 4, 5, 6] {
            for &method_kind in &[0, 1] {
                let mut tr_f = vec![0.0; nseries];
                let mut h_f = vec![false; nseries];
                let mut p_f = vec![0.0; nseries];
                let mut z_f = vec![0.0; nseries];
                let mut tau_f = vec![0.0; nseries];
                let mut se_f = vec![0.0; nseries];
                mk_batch_v2(
                    Matrix2D::from_f_contiguous_f64(&f_f64, ntime, nseries).unwrap(),
                    test_kind,
                    method_kind,
                    z_crit,
                    12,
                    -1,
                    MkBatchOutput {
                        trend: &mut tr_f,
                        h: &mut h_f,
                        p: &mut p_f,
                        z: &mut z_f,
                        tau: &mut tau_f,
                        std_error: &mut se_f,
                    },
                )
                .unwrap();

                let mut tr_c = vec![0.0; nseries];
                let mut h_c = vec![false; nseries];
                let mut p_c = vec![0.0; nseries];
                let mut z_c = vec![0.0; nseries];
                let mut tau_c = vec![0.0; nseries];
                let mut se_c = vec![0.0; nseries];
                mk_batch_v2(
                    Matrix2D::from_c_contiguous_f64(&c_f64, ntime, nseries).unwrap(),
                    test_kind,
                    method_kind,
                    z_crit,
                    12,
                    -1,
                    MkBatchOutput {
                        trend: &mut tr_c,
                        h: &mut h_c,
                        p: &mut p_c,
                        z: &mut z_c,
                        tau: &mut tau_c,
                        std_error: &mut se_c,
                    },
                )
                .unwrap();

                assert_eq!(h_f, h_c, "h mismatch for test={test_kind}, method={method_kind}");
                for i in 0..nseries {
                    assert!(
                        (tr_f[i].is_nan() && tr_c[i].is_nan()) || (tr_f[i] - tr_c[i]).abs() <= 1e-14,
                        "trend mismatch at i={i}, test={test_kind}"
                    );
                    assert!(
                        (p_f[i].is_nan() && p_c[i].is_nan()) || (p_f[i] - p_c[i]).abs() <= 1e-14
                    );
                    assert!(
                        (z_f[i].is_nan() && z_c[i].is_nan()) || (z_f[i] - z_c[i]).abs() <= 1e-14
                    );
                    assert!(
                        (tau_f[i].is_nan() && tau_c[i].is_nan())
                            || (tau_f[i] - tau_c[i]).abs() <= 1e-14
                    );
                    assert!(
                        (se_f[i].is_nan() && se_c[i].is_nan()) || (se_f[i] - se_c[i]).abs() <= 1e-14
                    );
                }
            }
        }

        // Verify f32 C-order executes cleanly & matches widened f64 copy
        let widened_c: Vec<f64> = c_f32.iter().map(|&v| v as f64).collect();
        let mut tr32 = vec![0.0; nseries];
        let mut h32 = vec![false; nseries];
        let mut p32 = vec![0.0; nseries];
        let mut z32 = vec![0.0; nseries];
        let mut tau32 = vec![0.0; nseries];
        let mut se32 = vec![0.0; nseries];
        mk_batch_v2(
            Matrix2D::new(
                FloatSlice::F32(&c_f32),
                0,
                ntime,
                nseries,
                nseries as isize,
                1,
            )
            .unwrap(),
            0,
            0,
            z_crit,
            12,
            -1,
            MkBatchOutput {
                trend: &mut tr32,
                h: &mut h32,
                p: &mut p32,
                z: &mut z32,
                tau: &mut tau32,
                std_error: &mut se32,
            },
        )
        .unwrap();

        let mut tr64 = vec![0.0; nseries];
        let mut h64 = vec![false; nseries];
        let mut p64 = vec![0.0; nseries];
        let mut z64 = vec![0.0; nseries];
        let mut tau64 = vec![0.0; nseries];
        let mut se64 = vec![0.0; nseries];
        mk_batch_v2(
            Matrix2D::from_c_contiguous_f64(&widened_c, ntime, nseries).unwrap(),
            0,
            0,
            z_crit,
            12,
            -1,
            MkBatchOutput {
                trend: &mut tr64,
                h: &mut h64,
                p: &mut p64,
                z: &mut z64,
                tau: &mut tau64,
                std_error: &mut se64,
            },
        )
        .unwrap();
        assert_eq!(h32, h64);
        for i in 0..nseries {
            assert!(
                (tr32[i].is_nan() && tr64[i].is_nan()) || (tr32[i] - tr64[i]).abs() <= 1e-14
            );
        }

        // Verify lag OOB error on clean series vs NaN on NaN-only series
        let clean_small = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut tr_e = [0.0; 1];
        let mut h_e = [false; 1];
        let mut p_e = [0.0; 1];
        let mut z_e = [0.0; 1];
        let mut tau_e = [0.0; 1];
        let mut se_e = [0.0; 1];
        let err = mk_batch_v2(
            Matrix2D::from_f_contiguous_f64(&clean_small, 5, 1).unwrap(),
            1,
            0,
            z_crit,
            12,
            5,
            MkBatchOutput {
                trend: &mut tr_e,
                h: &mut h_e,
                p: &mut p_e,
                z: &mut z_e,
                tau: &mut tau_e,
                std_error: &mut se_e,
            },
        );
        assert_eq!(err, Err(MannKendallError::LagOutOfBounds));
    }

    #[test]
    fn v2_grouped_and_partial_match_edge_cases() {
        let z_crit = 1.959963984540054;
        // 3D (ntime=5, ngroups=2, nseries=2)
        let data3d = [
            1.0, 5.0, 2.0, 4.0,
            2.0, 4.0, 3.0, f64::NAN,
            3.0, 3.0, 4.0, 2.0,
            4.0, 2.0, 5.0, 1.0,
            5.0, 1.0, 6.0, 0.5,
        ];
        for &tk in &[0, 1] {
            let mut tr = [0.0; 2];
            let mut h = [false; 2];
            let mut p = [0.0; 2];
            let mut z = [0.0; 2];
            let mut tau = [0.0; 2];
            let mut se = [0.0; 2];
            mk_grouped_batch_v2(
                Tensor3D::new(FloatSlice::F64(&data3d), 0, 5, 2, 2, 4, 2, 1).unwrap(),
                tk,
                0,
                z_crit,
                MkBatchOutput {
                    trend: &mut tr,
                    h: &mut h,
                    p: &mut p,
                    z: &mut z,
                    tau: &mut tau,
                    std_error: &mut se,
                },
            )
            .unwrap();
            assert!((tr[0] - 1.0).abs() <= 1e-13);
            assert!(tr[1].is_finite());
        }

        // Partial v2 with 1D covariate vs broadcast 2D covariate (including NaNs)
        let resp = [
            1.0, 2.0,
            2.0, f64::NAN,
            3.0, 4.0,
            4.0, 5.0,
            5.0, 6.0,
            6.0, 7.0,
        ];
        let cov1d = [0.5, 1.0, f64::NAN, 2.0, 2.5, 3.0];
        let cov2d = [
            0.5, 0.5,
            1.0, 1.0,
            f64::NAN, f64::NAN,
            2.0, 2.0,
            2.5, 2.5,
            3.0, 3.0,
        ];

        let mut tr1 = [0.0; 2];
        let mut h1 = [false; 2];
        let mut p1 = [0.0; 2];
        let mut z1 = [0.0; 2];
        let mut tau1 = [0.0; 2];
        let mut s1 = [0.0; 2];
        let mut v1 = [0.0; 2];
        let mut i1 = [0.0; 2];
        let mut se1 = [0.0; 2];
        let mut n1 = [0.0; 2];
        let mut nd1 = [0.0; 2];
        mk_partial_batch_v2(
            Matrix2D::from_c_contiguous_f64(&resp, 6, 2).unwrap(),
            CovariateInput::Shared1D(Series1D::new(FloatSlice::F64(&cov1d), 0, 6, 1).unwrap()),
            0,
            z_crit,
            PartialBatchOutput {
                trend: &mut tr1,
                h: &mut h1,
                p: &mut p1,
                z: &mut z1,
                tau: &mut tau1,
                s: &mut s1,
                var_s: &mut v1,
                intercept: &mut i1,
                std_error: &mut se1,
                n: &mut n1,
                n_dropped: &mut nd1,
            },
        )
        .unwrap();

        let mut tr2 = [0.0; 2];
        let mut h2 = [false; 2];
        let mut p2 = [0.0; 2];
        let mut z2 = [0.0; 2];
        let mut tau2 = [0.0; 2];
        let mut s2 = [0.0; 2];
        let mut v2 = [0.0; 2];
        let mut i2 = [0.0; 2];
        let mut se2 = [0.0; 2];
        let mut n2 = [0.0; 2];
        let mut nd2 = [0.0; 2];
        mk_partial_batch_v2(
            Matrix2D::from_c_contiguous_f64(&resp, 6, 2).unwrap(),
            CovariateInput::Paired2D(Matrix2D::from_c_contiguous_f64(&cov2d, 6, 2).unwrap()),
            0,
            z_crit,
            PartialBatchOutput {
                trend: &mut tr2,
                h: &mut h2,
                p: &mut p2,
                z: &mut z2,
                tau: &mut tau2,
                s: &mut s2,
                var_s: &mut v2,
                intercept: &mut i2,
                std_error: &mut se2,
                n: &mut n2,
                n_dropped: &mut nd2,
            },
        )
        .unwrap();

        assert_eq!(n1, [5.0, 4.0]);
        assert_eq!(nd1, [1.0, 2.0]);
        assert_eq!(n1, n2);
        assert_eq!(nd1, nd2);
        assert_eq!(h1, h2);
        assert!((tr1[0] - 1.0).abs() <= 1e-13);
        assert!((tr1[1] - 1.0).abs() <= 1e-13);
        assert!((i1[0] - 1.0).abs() <= 1e-13);
        assert!((i1[1] - 2.0).abs() <= 1e-13);
        for k in 0..2 {
            assert!((s1[k] - s2[k]).abs() <= 1e-14);
            assert!((v1[k] - v2[k]).abs() <= 1e-14);
            assert!((z1[k] - z2[k]).abs() <= 1e-14 || (z1[k].is_nan() && z2[k].is_nan()));
        }
    }

    #[test]
    fn v2_fft_and_edge_case_invariants() {
        let z_crit = 1.959963984540054;
        // 1) Long n=256 series exercising FFT autocovariance in yue_wang & hamed_rao + constant/linear edge cases
        let n = 256;
        let nseries = 3;
        let mut mat = vec![0.0_f64; n * nseries];
        for t in 0..n {
            mat[t] = make_pseudo_random(n, 888)[t]; // col 0: random + trend
            mat[n + t] = 5.0; // col 1: constant (S == 0 -> z = 0, p = 1, h = false)
            mat[2 * n + t] = t as f64; // col 2: exact linear (yw denom==0 -> var_s=NaN -> z=NaN, p=NaN, h=false)
        }
        for &tk in &[1, 2, 3, 4] {
            let mut tr = [0.0; 3];
            let mut h = [false; 3];
            let mut p = [0.0; 3];
            let mut z = [0.0; 3];
            let mut tau = [0.0; 3];
            let mut se = [0.0; 3];
            mk_batch_v2(
                Matrix2D::from_f_contiguous_f64(&mat, n, nseries).unwrap(),
                tk,
                0,
                z_crit,
                12,
                -1,
                MkBatchOutput {
                    trend: &mut tr,
                    h: &mut h,
                    p: &mut p,
                    z: &mut z,
                    tau: &mut tau,
                    std_error: &mut se,
                },
            )
            .unwrap();
            assert!(tr[0].is_finite() && p[0].is_finite());
            // Constant series: S == 0 => z = 0.0, p = 1.0, h = false
            assert_eq!(z[1], 0.0, "constant z mismatch for test_kind={tk}");
            assert_eq!(p[1], 1.0, "constant p mismatch for test_kind={tk}");
            assert!(!h[1], "constant h mismatch for test_kind={tk}");
            if tk == 1 {
                // Linear yue_wang: zero detrended variance => z/p NaN, h false
                assert!(z[2].is_nan());
                assert!(p[2].is_nan());
                assert!(!h[2]);
            }
        }

        // 2) Seasonal & correlated_seasonal short/NaN trailing cycle edge case (n_valid=10, period=12 -> 0 complete cycles)
        let short_seas = [1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut tr = [0.0; 1];
        let mut h = [false; 1];
        let mut p = [0.0; 1];
        let mut z = [0.0; 1];
        let mut tau = [0.0; 1];
        let mut se = [0.0; 1];
        mk_batch_v2(
            Matrix2D::from_f_contiguous_f64(&short_seas, 11, 1).unwrap(),
            6,
            0,
            z_crit,
            12,
            -1,
            MkBatchOutput {
                trend: &mut tr,
                h: &mut h,
                p: &mut p,
                z: &mut z,
                tau: &mut tau,
                std_error: &mut se,
            },
        )
        .unwrap();
        assert!(tr[0].is_nan());
        assert!(tau[0].is_nan());
        assert!(z[0].is_nan());
        assert!(!h[0]);

        // 3) Partial v2 ntime < 3 returns n & n_dropped accurately
        let r2 = [1.0, f64::NAN, 2.0, 3.0];
        let c2 = [1.0, 2.0];
        let mut pr_tr = [0.0; 2];
        let mut pr_h = [false; 2];
        let mut pr_p = [0.0; 2];
        let mut pr_z = [0.0; 2];
        let mut pr_tau = [0.0; 2];
        let mut pr_s = [0.0; 2];
        let mut pr_v = [0.0; 2];
        let mut pr_i = [0.0; 2];
        let mut pr_se = [0.0; 2];
        let mut pr_n = [0.0; 2];
        let mut pr_nd = [0.0; 2];
        mk_partial_batch_v2(
            Matrix2D::from_c_contiguous_f64(&r2, 2, 2).unwrap(),
            CovariateInput::Shared1D(Series1D::new(FloatSlice::F64(&c2), 0, 2, 1).unwrap()),
            1,
            z_crit,
            PartialBatchOutput {
                trend: &mut pr_tr,
                h: &mut pr_h,
                p: &mut pr_p,
                z: &mut pr_z,
                tau: &mut pr_tau,
                s: &mut pr_s,
                var_s: &mut pr_v,
                intercept: &mut pr_i,
                std_error: &mut pr_se,
                n: &mut pr_n,
                n_dropped: &mut pr_nd,
            },
        )
        .unwrap();
        assert_eq!(pr_n, [2.0, 1.0]);
        assert_eq!(pr_nd, [0.0, 1.0]);
        assert!(pr_tr.iter().all(|v| v.is_nan()));
        assert!(!pr_h[0] && !pr_h[1]);
    }

    #[test]
    fn large_512x256_batch_sen_and_autocorr_no_panic() {
        // Regression test for duplicate sample targets in `merge_sort_pairs_sample` (n=512, 256 series)
        let ntime = 512usize;
        let nseries = 256usize;
        let mut f_data = Vec::with_capacity(ntime * nseries);
        for s in 0..nseries {
            f_data.extend(make_pseudo_random(ntime, 0x9001_0000 ^ (s as u64)));
        }

        let mut slopes = vec![0.0_f64; nseries];
        sen_slope_batch(&f_data, ntime, nseries, &mut slopes).unwrap();
        assert!(slopes.iter().all(|v| v.is_finite()));
        for &col_idx in &[0usize, 1, 7, 42, 255] {
            let expected = brute_force_sen_slope(&f_data[col_idx * ntime..(col_idx + 1) * ntime]);
            assert!((slopes[col_idx] - expected).abs() <= 1e-13 * (1.0 + expected.abs()));
        }

        // Direct duplicate-target stress test for `merge_sort_pairs_sample` (len <= 24 and len > 24)
        for &len in &[16usize, 64usize] {
            let mut seq: Vec<(u32, u32)> = (0..len).map(|i| ((len - 1 - i) as u32, i as u32)).collect();
            let mut tmp = vec![(0u32, 0u32); len];
            let max_inv = (len * (len - 1) / 2) as u64;
            let targets = [0u64, 0, 1, 1, 5, 5, max_inv - 1, max_inv - 1];
            let mut cursor = 0usize;
            let mut seen = 0u64;
            let mut out = Vec::new();
            merge_sort_pairs_sample(&mut seq, &mut tmp, &targets, &mut cursor, &mut seen, &mut out);
            assert_eq!(cursor, targets.len());
            assert_eq!(out.len(), targets.len());
        }

        let mut s_yw = vec![0.0_f64; nseries];
        let mut v_yw = vec![0.0_f64; nseries];
        let mut sl_yw = vec![0.0_f64; nseries];
        mk_yue_wang_score_var_sen_batch(&f_data, ntime, nseries, 200, &mut s_yw, &mut v_yw, &mut sl_yw)
            .unwrap();
        assert!(sl_yw.iter().all(|v| v.is_finite()));

        let z_crit = 1.959963984540054;
        for &tk in &[1i32, 2i32] {
            let mut tr = vec![0.0_f64; nseries];
            let mut h = vec![false; nseries];
            let mut p = vec![0.0_f64; nseries];
            let mut z = vec![0.0_f64; nseries];
            let mut tau = vec![0.0_f64; nseries];
            let mut se = vec![0.0_f64; nseries];
            mk_batch_v2(
                Matrix2D::from_f_contiguous_f64(&f_data, ntime, nseries).unwrap(),
                tk,
                0,
                z_crit,
                12,
                -1,
                MkBatchOutput {
                    trend: &mut tr,
                    h: &mut h,
                    p: &mut p,
                    z: &mut z,
                    tau: &mut tau,
                    std_error: &mut se,
                },
            )
            .unwrap();
            assert!(tr.iter().all(|v| v.is_finite()));
            for (i, &pv) in p.iter().enumerate() {
                if !pv.is_finite() {
                    assert!(z[i].is_nan(), "tk={tk}, i={i}: p={pv}, z={}, tr={}", z[i], tr[i]);
                }
            }
        }
    }
}
