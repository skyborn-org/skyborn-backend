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

use skyborn_core::PAR_WORK_THRESHOLD;

mod autocorr;
mod batch;
mod grouped;
mod partial;
mod score;
mod seasonal;
mod slope;

#[cfg(test)]
mod tests;

pub use batch::{
    grouped_correlated_stats_batch, grouped_sen_slope_batch, mk_batch_v2, mk_grouped_batch_v2,
    mk_hamed_rao_score_var_sen_batch, mk_partial_batch_v2, mk_score_var_batch,
    mk_score_var_sen_batch, mk_yue_wang_score_var_sen_batch, partial_stats_batch,
    partial_stats_sen_batch, sen_slope_batch,
};

/// Pairwise-slope count threshold above which Sen slope switches from materialized
/// quickselect (`O(n^2)`) to `O(n log^2 n)` inversion-bracket selection (`O(n)` memory).
pub(super) const DIRECT_SLOPE_COUNT_THRESHOLD: usize = 12_000; // Empirical crossover around n ~ 155

/// Maximum active inversion count before exact candidate enumeration in slope selection.
pub(super) const FINAL_ENUM_LIMIT: u64 = 4_096;

/// Number of uniform inversion samples drawn per narrowing round in slope selection.
pub(super) const SAMPLE_COUNT: usize = 63;

/// Number of series per L1 cache tile when gathering C-order or strided inputs.
pub(super) const TILE_COLS: usize = 16;

/// Minimum series length for `O(n log n)` radix-2 FFT autocorrelation.
pub(super) const FFT_MIN_N: usize = 128;

/// Minimum lag count for `O(n log n)` radix-2 FFT autocorrelation.
pub(super) const FFT_MIN_LAG: usize = 64;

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
    pub(super) fn get_f64(&self, idx: usize) -> f64 {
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
            max_off = max_off
                .checked_add(span)
                .ok_or(MannKendallError::SizeOverflow)?;
        } else {
            min_off = min_off
                .checked_add(span)
                .ok_or(MannKendallError::SizeOverflow)?;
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
        Self::new(FloatSlice::F64(data), 0, ntime, nseries, 1, ntime as isize)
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
            &[
                (self.ntime, self.row_stride),
                (self.nseries, self.col_stride),
            ],
        )
    }

    #[inline]
    pub(super) fn f64_col_direct(&self, col: usize) -> Option<&'a [f64]> {
        if self.row_stride == 1 {
            if let FloatSlice::F64(s) = self.data {
                let start = (self.offset as isize + (col as isize) * self.col_stride) as usize;
                return Some(&s[start..start + self.ntime]);
            }
        }
        None
    }

    #[inline]
    pub(super) fn read(&self, t: usize, s: usize) -> f64 {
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
    pub(super) fn read(&self, t: usize, g: usize, s: usize) -> f64 {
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
    pub(super) fn read(&self, idx: usize) -> f64 {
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

pub(super) fn checked_matrix_len(ntime: usize, nseries: usize) -> Result<usize, MannKendallError> {
    ntime
        .checked_mul(nseries)
        .ok_or(MannKendallError::SizeOverflow)
}

pub(super) fn validate_single_batch(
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

pub(super) fn validate_paired_batch(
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
pub(super) fn coarse_chunk_cols(nseries: usize) -> usize {
    let nthreads = skyborn_core::parallel::current_num_threads();
    (nseries / (nthreads * 4)).max(1)
}

#[inline]
pub(super) fn should_parallelize(nseries: usize, work_estimate: usize) -> bool {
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
#[allow(clippy::excessive_precision)]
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
pub(super) fn normal_two_tailed_p(z: f64) -> f64 {
    if z.is_nan() {
        f64::NAN
    } else {
        cody_erfc_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
    }
}

#[inline]
pub(super) fn z_from_s_var(s: f64, var_s: f64, continuity_correction: bool) -> f64 {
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

// ============================================================================
// Shared Low-Level Numerical Primitives
// ============================================================================

#[inline]
pub(super) fn cmp_no_nan(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[inline]
pub(super) fn dot_product(a: &[f64], b: &[f64]) -> f64 {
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

pub(super) fn build_inv_lag(ntime: usize) -> Vec<f64> {
    if ntime <= 1 {
        return Vec::new();
    }
    (1..ntime).map(|lag| 1.0 / (lag as f64)).collect()
}
