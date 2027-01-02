//! Curvilinear <-> rectilinear / point interpolation and spherical geodesy kernels.
//!
//! Preserves 100% numerical, tie-breaking, and sentinel-handling parity with legacy
//! `rcm_geodesy.f90`, `rcm2points.f90`, `rcm2rgrid.f90`, and `linmsg_dp.f90`.

use std::mem::MaybeUninit;

use skyborn_core::parallel::{par_for_each_index, par_for_each_init, DisjointChunksMut};
use skyborn_core::PAR_WORK_THRESHOLD;

/// Minimum target point count before trig-heavy RCM kernels enable Rayon parallelism.
pub const RCM_PAR_POINTS_THRESHOLD: usize = 256;

const RADIANS_PER_DEGREE: f64 = 0.01745329238474369;
const GEODESIC_UNITS: [f64; 5] = [1.0, 57.29577995691645, 6371220.0, 6371.2200, 0.0];

trait F64OutSlot: Send + Sync {
    fn put(&mut self, val: f64);
    /// # Safety
    /// Caller must ensure every element in `buf` has been initialized before calling.
    unsafe fn as_init_f64_slice_mut(buf: &mut [Self]) -> &mut [f64]
    where
        Self: Sized;
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }

    #[inline(always)]
    unsafe fn as_init_f64_slice_mut(buf: &mut [Self]) -> &mut [f64] {
        buf
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }

    #[inline(always)]
    unsafe fn as_init_f64_slice_mut(buf: &mut [Self]) -> &mut [f64] {
        // SAFETY: Caller guarantees every element of `buf` has been initialized.
        unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut f64, buf.len()) }
    }
}

#[inline(always)]
fn fill_slice_val<S: F64OutSlot>(dst: &mut [S], val: f64) {
    for d in dst.iter_mut() {
        d.put(val);
    }
}

/// Wrapper allowing parallel disjoint writes across `(ng, pt) -> ng * n_pts + pt`.
struct DisjointMutPtr<T>(*mut T);

impl<T> Clone for DisjointMutPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DisjointMutPtr<T> {}

// SAFETY: Callers partition target point index `pt` disjointly across tasks, and
// `(ng, pt) -> ng * n_pts + pt` maps distinct `pt` to distinct offsets.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> DisjointMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset` is in bounds and disjoint across concurrent threads.
    #[inline(always)]
    unsafe fn put_at(self, offset: usize, val: f64)
    where
        T: F64OutSlot,
    {
        // SAFETY: Caller guarantees `offset` is in bounds and disjoint across threads.
        unsafe {
            (*self.0.add(offset)).put(val);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dgcdist_core_precomp_both(
    rlat1: f64,
    rlon1: f64,
    sin1: f64,
    cos1: f64,
    rlat2: f64,
    rlon2: f64,
    sin2: f64,
    cos2: f64,
    iu: usize,
) -> f64 {
    if rlat1 == rlat2 && rlon1 == rlon2 {
        return 0.0;
    }

    let dlonr = (rlon1 - rlon2)
        .abs()
        .min((360.0 - rlon1 + rlon2).abs())
        .min((360.0 - rlon2 + rlon1).abs())
        * RADIANS_PER_DEGREE;

    let (sin_dl, cos_dl) = dlonr.sin_cos();

    let y = ((cos2 * sin_dl).powi(2) + (cos1 * sin2 - sin1 * cos2 * cos_dl).powi(2)).sqrt();
    let x = sin1 * sin2 + cos1 * cos2 * cos_dl;
    let unit = GEODESIC_UNITS
        .get(iu.saturating_sub(1))
        .copied()
        .unwrap_or(0.0);
    y.atan2(x) * unit
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dgcdist_core_precomp(
    rlat1: f64,
    rlon1: f64,
    sin1: f64,
    cos1: f64,
    rlat2: f64,
    rlon2: f64,
    iu: usize,
) -> f64 {
    if rlat1 == rlat2 && rlon1 == rlon2 {
        return 0.0;
    }

    let (sin2, cos2) = (rlat2 * RADIANS_PER_DEGREE).sin_cos();
    dgcdist_core_precomp_both(rlat1, rlon1, sin1, cos1, rlat2, rlon2, sin2, cos2, iu)
}

/// Great-circle distance between `(rlat1, rlon1)` and `(rlat2, rlon2)` in degrees,
/// matching legacy `dgcdist_core` in `rcm_geodesy.f90`.
///
/// `iu` selects output units: `1` = radians, `2` = degrees, `3` = meters, `4` = kilometers.
#[inline]
pub fn dgcdist_core(rlat1: f64, rlon1: f64, rlat2: f64, rlon2: f64, iu: usize) -> f64 {
    if rlat1 == rlat2 && rlon1 == rlon2 {
        return 0.0;
    }

    let (sin1, cos1) = (rlat1 * RADIANS_PER_DEGREE).sin_cos();
    dgcdist_core_precomp(rlat1, rlon1, sin1, cos1, rlat2, rlon2, iu)
}

#[inline(always)]
fn is_xmsg(v: f64, xmsg: f64, xmsg_is_nan: bool) -> bool {
    if xmsg_is_nan {
        v.is_nan()
    } else {
        v == xmsg
    }
}

#[inline(always)]
fn contains_xmsg(slice: &[f64], xmsg: f64, xmsg_is_nan: bool) -> bool {
    if xmsg_is_nan {
        slice.iter().any(|v| v.is_nan())
    } else {
        slice.contains(&xmsg)
    }
}

/// Fill interior missing runs of length 1 or 2 along a 1D row in place,
/// matching `dlinmsg_interior_short_gaps` in `linmsg_dp.f90`.
#[inline]
pub fn dlinmsg_interior_short_gaps(x: &mut [f64], xmsg: f64) {
    let npts = x.len();
    if npts <= 2 {
        return;
    }
    let xmsg_is_nan = xmsg.is_nan();

    let mut n = 1usize;
    while n <= npts - 2 {
        if !is_xmsg(x[n], xmsg, xmsg_is_nan) {
            n += 1;
            continue;
        }

        let gap_start = n;
        while n < npts && is_xmsg(x[n], xmsg, xmsg_is_nan) {
            n += 1;
        }

        let gap_len = n - gap_start;
        if n >= npts || gap_len > 2 {
            continue;
        }
        if is_xmsg(x[gap_start - 1], xmsg, xmsg_is_nan) || is_xmsg(x[n], xmsg, xmsg_is_nan) {
            continue;
        }

        let left = x[gap_start - 1];
        let right = x[n];
        if gap_len == 1 {
            x[gap_start] = 0.5 * (left + right);
        } else {
            let step = (right - left) / 3.0;
            x[gap_start] = left + step;
            x[gap_start + 1] = left + 2.0 * step;
        }
    }
}

#[inline]
fn is_strictly_increasing(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[1] > w[0])
}

#[inline]
fn is_strictly_decreasing(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[1] < w[0])
}

#[inline]
fn lower_bracket_increasing(x: &[f64], value: f64) -> usize {
    let n = x.len();
    if n <= 1 || value <= x[0] {
        return 0;
    }
    if value >= x[n - 1] {
        return n - 2;
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if x[mid] <= value {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn earliest_stride_candidate(x: &[f64], value: f64, stride: usize) -> usize {
    let n = x.len();
    if n <= stride {
        return 0;
    }
    let base = lower_bracket_increasing(x, value) as isize;
    let max_idx = (n - stride - 1) as isize;
    (base - (stride as isize) + 1).clamp(0, max_idx) as usize
}

fn build_stride_candidates_monotonic(
    x: &[f64],
    values: &[f64],
    stride: usize,
    increasing: bool,
) -> Vec<usize> {
    let n = x.len();
    let m = values.len();
    if m == 0 {
        return Vec::new();
    }
    if n <= stride {
        return vec![0; m];
    }
    let max_idx = (n - stride - 1) as isize;
    let mut idx = Vec::with_capacity(m);
    if increasing {
        let mut cursor = 0usize;
        for &v in values {
            let base = if v <= x[0] {
                0
            } else if v >= x[n - 1] {
                cursor = n - 2;
                n - 2
            } else {
                while cursor < n - 2 && x[cursor + 1] <= v {
                    cursor += 1;
                }
                cursor
            };
            idx.push(((base as isize) - (stride as isize) + 1).clamp(0, max_idx) as usize);
        }
    } else {
        let mut cursor = n - 2;
        for &v in values {
            let base = if v >= x[n - 1] {
                n - 2
            } else if v <= x[0] {
                cursor = 0;
                0
            } else {
                while cursor > 0 && x[cursor] > v {
                    cursor -= 1;
                }
                cursor
            };
            idx.push(((base as isize) - (stride as isize) + 1).clamp(0, max_idx) as usize);
        }
    }
    idx
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_curv_cell_local(
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    xo: f64,
    yo: f64,
    ix_lo: isize,
    ix_hi: isize,
    iy_lo: isize,
    iy_hi: isize,
    k: usize,
) -> Option<(usize, usize)> {
    if ix_lo > ix_hi || iy_lo > iy_hi {
        return None;
    }
    for iy in (iy_lo as usize)..=(iy_hi as usize) {
        let row = iy * nxi;
        let row_k = (iy + k) * nxi;
        for ix in (ix_lo as usize)..=(ix_hi as usize) {
            let x0 = xi[row + ix];
            let x1 = xi[row + ix + k];
            let y0 = yi[row + ix];
            let y1 = yi[row_k + ix];
            if xo >= x0 && xo <= x1 && yo >= y0 && yo <= y1 {
                return Some((ix, iy));
            }
        }
    }
    None
}

const CURV_BINS: usize = 16;

#[derive(Clone, Copy)]
struct CurvSpatialBbox {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl CurvSpatialBbox {
    fn from_coords(xi: &[f64], yi: &[f64]) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (&x, &y) in xi.iter().zip(yi.iter()) {
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        Self {
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }
}

fn point_bin_count(n_points: usize) -> usize {
    if n_points <= 4_096 {
        CURV_BINS
    } else if n_points <= 32_768 {
        32
    } else if n_points <= 262_144 {
        64
    } else {
        128
    }
}

struct CurvPointBins {
    bbox: CurvSpatialBbox,
    nbins: usize,
    inv_dx: f64,
    inv_dy: f64,
    offsets: Vec<usize>,
    entries: Vec<u32>,
}

impl CurvPointBins {
    fn build(xi: &[f64], yi: &[f64], bbox: CurvSpatialBbox) -> Self {
        let nbins = point_bin_count(xi.len());
        let total_bins = nbins * nbins;
        let dx = bbox.max_x - bbox.min_x;
        let dy = bbox.max_y - bbox.min_y;
        let inv_dx = if dx > 0.0 && dx.is_finite() {
            (nbins as f64) / dx
        } else {
            0.0
        };
        let inv_dy = if dy > 0.0 && dy.is_finite() {
            (nbins as f64) / dy
        } else {
            0.0
        };
        let max_bin = (nbins - 1) as f64;
        let bin_x = |x: f64| -> usize {
            if inv_dx == 0.0 {
                0
            } else {
                ((x - bbox.min_x) * inv_dx).clamp(0.0, max_bin) as usize
            }
        };
        let bin_y = |y: f64| -> usize {
            if inv_dy == 0.0 {
                0
            } else {
                ((y - bbox.min_y) * inv_dy).clamp(0.0, max_bin) as usize
            }
        };

        let mut counts = vec![0usize; total_bins];
        for (&x, &y) in xi.iter().zip(yi.iter()) {
            if x.is_nan() || y.is_nan() {
                continue;
            }
            let b = bin_y(y) * nbins + bin_x(x);
            counts[b] += 1;
        }
        let mut offsets = vec![0usize; total_bins + 1];
        for i in 0..total_bins {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let total = offsets[total_bins];
        let mut entries = vec![0u32; total];
        let mut write_pos = offsets[..total_bins].to_vec();
        for (idx, (&x, &y)) in xi.iter().zip(yi.iter()).enumerate() {
            if x.is_nan() || y.is_nan() {
                continue;
            }
            let b = bin_y(y) * nbins + bin_x(x);
            entries[write_pos[b]] = idx as u32;
            write_pos[b] += 1;
        }
        Self {
            bbox,
            nbins,
            inv_dx,
            inv_dy,
            offsets,
            entries,
        }
    }

    #[inline(always)]
    fn bin_x(&self, x: f64) -> usize {
        if self.inv_dx == 0.0 {
            0
        } else {
            ((x - self.bbox.min_x) * self.inv_dx).clamp(0.0, (self.nbins - 1) as f64) as usize
        }
    }

    #[inline(always)]
    fn bin_y(&self, y: f64) -> usize {
        if self.inv_dy == 0.0 {
            0
        } else {
            ((y - self.bbox.min_y) * self.inv_dy).clamp(0.0, (self.nbins - 1) as f64) as usize
        }
    }

    #[inline]
    fn find_exact(&self, xi: &[f64], yi: &[f64], xo: f64, yo: f64, eps: f64) -> Option<usize> {
        if xo.is_nan()
            || yo.is_nan()
            || xo + eps < self.bbox.min_x
            || xo - eps > self.bbox.max_x
            || yo + eps < self.bbox.min_y
            || yo - eps > self.bbox.max_y
        {
            return None;
        }
        if eps == 0.0 {
            let b = self.bin_y(yo) * self.nbins + self.bin_x(xo);
            for &idx_u32 in &self.entries[self.offsets[b]..self.offsets[b + 1]] {
                let idx = idx_u32 as usize;
                if xi[idx] == xo && yi[idx] == yo {
                    return Some(idx);
                }
            }
            return None;
        }
        let bx_lo = self.bin_x(xo - eps);
        let bx_hi = self.bin_x(xo + eps);
        let by_lo = self.bin_y(yo - eps);
        let by_hi = self.bin_y(yo + eps);
        let x_lo = xo - eps;
        let x_hi = xo + eps;
        let y_lo = yo - eps;
        let y_hi = yo + eps;
        if bx_lo == bx_hi && by_lo == by_hi {
            let b = by_lo * self.nbins + bx_lo;
            for &idx_u32 in &self.entries[self.offsets[b]..self.offsets[b + 1]] {
                let idx = idx_u32 as usize;
                let xv = xi[idx];
                let yv = yi[idx];
                if xv >= x_lo && xv <= x_hi && yv >= y_lo && yv <= y_hi {
                    return Some(idx);
                }
            }
            return None;
        }
        let mut best = usize::MAX;
        for by in by_lo..=by_hi {
            for bx in bx_lo..=bx_hi {
                let b = by * self.nbins + bx;
                for &idx_u32 in &self.entries[self.offsets[b]..self.offsets[b + 1]] {
                    let idx = idx_u32 as usize;
                    if idx >= best {
                        break;
                    }
                    let xv = xi[idx];
                    let yv = yi[idx];
                    if xv >= x_lo && xv <= x_hi && yv >= y_lo && yv <= y_hi {
                        best = idx;
                        break;
                    }
                }
            }
        }
        if best == usize::MAX {
            None
        } else {
            Some(best)
        }
    }

    /// Collect source point indices and inverse-distance-squared weights inside the
    /// spherical cap of radius `dlat` (degrees) around `(xo_n, yo_n)`.
    ///
    /// Returns the number of geodesic distance evaluations performed.
    #[allow(clippy::too_many_arguments)]
    fn collect_cap_candidates(
        &self,
        xi: &[f64],
        yi: &[f64],
        src_sincos: &[(f64, f64)],
        xo_n: f64,
        yo_n: f64,
        sin_yo: f64,
        cos_yo: f64,
        dlat: f64,
        sin_dlat: f64,
        cands: &mut Vec<(usize, f64)>,
    ) -> usize {
        cands.clear();
        if xo_n.is_nan() || yo_n.is_nan() || self.entries.is_empty() {
            return 0;
        }
        let y_lower = yo_n - dlat;
        let y_upper = yo_n + dlat;
        if y_upper < self.bbox.min_y || y_lower > self.bbox.max_y {
            return 0;
        }

        let by_lo = self.bin_y(y_lower);
        let by_hi = self.bin_y(y_upper);

        // When the spherical cap reaches or encloses a pole, all longitudes can fall
        // within `dlat` degrees, so scan every longitude bin in `[by_lo, by_hi]`.
        let polar_cap = yo_n.abs() + dlat >= 90.0 || cos_yo <= 0.0 || sin_dlat >= cos_yo;
        let dlon_max = if polar_cap {
            180.0
        } else {
            // Exact spherical longitude half-width `asin(sin(dlat) / cos(yo_n))` in degrees,
            // padded by a small rounding epsilon so no point inside the cap is pruned.
            ((sin_dlat / cos_yo).asin() / RADIANS_PER_DEGREE + 1e-6).min(180.0)
        };

        let mut x_ranges = [(0usize, 0usize); 3];
        let mut n_x_ranges = 0usize;
        if polar_cap || dlon_max >= 180.0 {
            x_ranges[0] = (0, self.nbins - 1);
            n_x_ranges = 1;
        } else {
            // Query up to three wrapped longitude intervals in ascending order and merge
            // overlapping/adjacent bin ranges so each `(by, bx)` bin is scanned at most once.
            for center in [xo_n - 360.0, xo_n, xo_n + 360.0] {
                let x_lo = center - dlon_max;
                let x_hi = center + dlon_max;
                if x_hi < self.bbox.min_x || x_lo > self.bbox.max_x {
                    continue;
                }
                let bx_lo = self.bin_x(x_lo);
                let bx_hi = self.bin_x(x_hi);
                if n_x_ranges > 0 && bx_lo <= x_ranges[n_x_ranges - 1].1 + 1 {
                    x_ranges[n_x_ranges - 1].1 = x_ranges[n_x_ranges - 1].1.max(bx_hi);
                } else {
                    x_ranges[n_x_ranges] = (bx_lo, bx_hi);
                    n_x_ranges += 1;
                }
            }
        }

        let mut geodesic_evals = 0usize;
        for by in by_lo..=by_hi {
            let row_base = by * self.nbins;
            for &(bx_lo, bx_hi) in &x_ranges[..n_x_ranges] {
                for bx in bx_lo..=bx_hi {
                    let b = row_base + bx;
                    for &idx_u32 in &self.entries[self.offsets[b]..self.offsets[b + 1]] {
                        let idx = idx_u32 as usize;
                        let yv = yi[idx];
                        if yv < y_lower || yv > y_upper {
                            continue;
                        }
                        let xv = xi[idx];
                        if !polar_cap {
                            let dlon = (xo_n - xv)
                                .abs()
                                .min((360.0 - xo_n + xv).abs())
                                .min((360.0 - xv + xo_n).abs());
                            if dlon > dlon_max {
                                continue;
                            }
                        }
                        geodesic_evals += 1;
                        let (sv, cv) = src_sincos[idx];
                        let dist = dgcdist_core_precomp_both(
                            yo_n, xo_n, sin_yo, cos_yo, yv, xv, sv, cv, 2,
                        );
                        if dist <= dlat && dist > 0.0 {
                            cands.push((idx, 1.0 / (dist * dist)));
                        }
                    }
                }
            }
        }
        geodesic_evals
    }
}

#[derive(Clone, Copy, Default)]
struct CellBox {
    ix: u32,
    iy: u32,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

struct CurvCellBins {
    bbox: CurvSpatialBbox,
    nbins: usize,
    inv_dx: f64,
    inv_dy: f64,
    offsets: Vec<usize>,
    entries: Vec<CellBox>,
}

impl CurvCellBins {
    fn build(
        xi: &[f64],
        yi: &[f64],
        nxi: usize,
        nyi: usize,
        k: usize,
        bbox: CurvSpatialBbox,
    ) -> Self {
        let n_cells = nxi.saturating_sub(k) * nyi.saturating_sub(k);
        let nbins = point_bin_count(n_cells);
        let total_bins = nbins * nbins;
        let dx = bbox.max_x - bbox.min_x;
        let dy = bbox.max_y - bbox.min_y;
        let inv_dx = if dx > 0.0 && dx.is_finite() {
            (nbins as f64) / dx
        } else {
            0.0
        };
        let inv_dy = if dy > 0.0 && dy.is_finite() {
            (nbins as f64) / dy
        } else {
            0.0
        };
        let mut offsets = vec![0usize; total_bins + 1];
        if nxi <= k || nyi <= k {
            return Self {
                bbox,
                nbins,
                inv_dx,
                inv_dy,
                offsets,
                entries: Vec::new(),
            };
        }
        let max_bin = (nbins - 1) as f64;
        let bin_x = |x: f64| -> usize {
            if inv_dx == 0.0 {
                0
            } else {
                ((x - bbox.min_x) * inv_dx).clamp(0.0, max_bin) as usize
            }
        };
        let bin_y = |y: f64| -> usize {
            if inv_dy == 0.0 {
                0
            } else {
                ((y - bbox.min_y) * inv_dy).clamp(0.0, max_bin) as usize
            }
        };
        let mut counts = vec![0usize; total_bins];
        for iy in 0..=(nyi - k - 1) {
            let row = iy * nxi;
            let row_k = (iy + k) * nxi;
            for ix in 0..=(nxi - k - 1) {
                let x0 = xi[row + ix];
                let x1 = xi[row + ix + k];
                let y0 = yi[row + ix];
                let y1 = yi[row_k + ix];
                if !(x0 <= x1 && y0 <= y1) {
                    continue;
                }
                let bx0 = bin_x(x0);
                let bx1 = bin_x(x1);
                let by0 = bin_y(y0);
                let by1 = bin_y(y1);
                for by in by0..=by1 {
                    let base = by * nbins;
                    for bx in bx0..=bx1 {
                        counts[base + bx] += 1;
                    }
                }
            }
        }
        for i in 0..total_bins {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let total = offsets[total_bins];
        let mut entries = vec![CellBox::default(); total];
        let mut write_pos = offsets[..total_bins].to_vec();
        for iy in 0..=(nyi - k - 1) {
            let row = iy * nxi;
            let row_k = (iy + k) * nxi;
            for ix in 0..=(nxi - k - 1) {
                let x0 = xi[row + ix];
                let x1 = xi[row + ix + k];
                let y0 = yi[row + ix];
                let y1 = yi[row_k + ix];
                if !(x0 <= x1 && y0 <= y1) {
                    continue;
                }
                let entry = CellBox {
                    ix: ix as u32,
                    iy: iy as u32,
                    x0,
                    x1,
                    y0,
                    y1,
                };
                let bx0 = bin_x(x0);
                let bx1 = bin_x(x1);
                let by0 = bin_y(y0);
                let by1 = bin_y(y1);
                for by in by0..=by1 {
                    let base = by * nbins;
                    for bx in bx0..=bx1 {
                        let b = base + bx;
                        entries[write_pos[b]] = entry;
                        write_pos[b] += 1;
                    }
                }
            }
        }
        Self {
            bbox,
            nbins,
            inv_dx,
            inv_dy,
            offsets,
            entries,
        }
    }

    #[inline(always)]
    fn bin_x(&self, x: f64) -> usize {
        if self.inv_dx == 0.0 {
            0
        } else {
            ((x - self.bbox.min_x) * self.inv_dx).clamp(0.0, (self.nbins - 1) as f64) as usize
        }
    }

    #[inline(always)]
    fn bin_y(&self, y: f64) -> usize {
        if self.inv_dy == 0.0 {
            0
        } else {
            ((y - self.bbox.min_y) * self.inv_dy).clamp(0.0, (self.nbins - 1) as f64) as usize
        }
    }

    #[inline]
    fn find_cell(&self, xo: f64, yo: f64) -> Option<(usize, usize)> {
        if xo.is_nan()
            || yo.is_nan()
            || xo < self.bbox.min_x
            || xo > self.bbox.max_x
            || yo < self.bbox.min_y
            || yo > self.bbox.max_y
        {
            return None;
        }
        let b = self.bin_y(yo) * self.nbins + self.bin_x(xo);
        for c in &self.entries[self.offsets[b]..self.offsets[b + 1]] {
            if xo >= c.x0 && xo <= c.x1 && yo >= c.y0 && yo <= c.y1 {
                return Some((c.ix as usize, c.iy as usize));
            }
        }
        None
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_exact_curv_local(
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    xo: f64,
    yo: f64,
    eps: f64,
    ix_lo: usize,
    ix_hi: usize,
    iy_lo: usize,
    iy_hi: usize,
) -> Option<(usize, usize)> {
    for iy in iy_lo..=iy_hi {
        let row = iy * nxi;
        for ix in ix_lo..=ix_hi {
            let xv = xi[row + ix];
            let yv = yi[row + ix];
            if xo >= xv - eps && xo <= xv + eps && yo >= yv - eps && yo <= yv + eps {
                return Some((ix, iy));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn drcm2points_into_slot<S: F64OutSlot>(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nxyo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    opt: i32,
    ncrit: i32,
    kval: i32,
    fo: &mut [S],
) -> Result<i32, String> {
    if xi.len() != nxi * nyi || yi.len() != nxi * nyi {
        return Err("xi and yi lengths must match nxi * nyi".to_string());
    }
    if fi.len() != nxi * nyi * ngrd {
        return Err("fi length must match nxi * nyi * ngrd".to_string());
    }
    if xo.len() != nxyo || yo.len() != nxyo {
        return Err("xo and yo lengths must match nxyo".to_string());
    }
    if fo.len() != nxyo * ngrd {
        return Err("fo length must match nxyo * ngrd".to_string());
    }

    if nxi <= 1 || nyi <= 1 || nxyo == 0 {
        fill_slice_val(fo, xmsg);
        return Ok(1);
    }
    if ngrd == 0 {
        return Ok(0);
    }

    let k = if kval <= 0 { 1usize } else { kval as usize };
    let plane = nxi * nyi;

    let chklat: Vec<f64> = (0..nyi).map(|iy| yi[iy * nxi]).collect();
    let chklon: Vec<f64> = xi[..nxi].to_vec();
    let use_fast_path =
        nxi > k && nyi > k && is_strictly_increasing(&chklon) && is_strictly_increasing(&chklat);

    let bbox = CurvSpatialBbox::from_coords(xi, yi);
    let point_bins = CurvPointBins::build(xi, yi, bbox);
    let cell_bins_eager = if use_fast_path {
        None
    } else {
        Some(CurvCellBins::build(xi, yi, nxi, nyi, k, bbox))
    };
    let cell_bins_lazy = std::sync::OnceLock::new();
    let get_cell_bins = || -> &CurvCellBins {
        if let Some(ref b) = cell_bins_eager {
            b
        } else {
            cell_bins_lazy.get_or_init(|| CurvCellBins::build(xi, yi, nxi, nyi, k, bbox))
        }
    };

    let src_sincos: Vec<(f64, f64)> = yi
        .iter()
        .map(|&y| (y * RADIANS_PER_DEGREE).sin_cos())
        .collect();

    // Intentional fix of legacy Fortran `rcm2points.f90:L375-L418` unit mismatch:
    // legacy code computed `dkm` (~555.97 km for `dlat = 5.0` deg) while calling
    // `dgcdist_core(..., iu = 2)` which returns degrees, allowing points across
    // the entire latitude band to enter the fallback average. Here we consistently
    // compare degree distance (`iu = 2`) against `dlat = 5.0` degrees.
    let dlat = 5.0_f64;
    let sin_dlat = (dlat * RADIANS_PER_DEGREE).sin();

    let xmsg_is_nan = xmsg.is_nan();

    let solve_point = |nxy: usize, out_ng: &mut [f64], cands: &mut Vec<(usize, f64)>| {
        out_ng.fill(xmsg);
        let xo_n = xo[nxy];
        let yo_n = yo[nxy];
        if xo_n.is_nan() || yo_n.is_nan() {
            return;
        }

        // Pass 1: Exact-match pass via O(1) spatial bins preserving lexicographical first match.
        if let Some(idx) = point_bins.find_exact(xi, yi, xo_n, yo_n, 0.0) {
            for (ng, dst) in out_ng.iter_mut().enumerate() {
                *dst = fi[ng * plane + idx];
            }
            if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
                return;
            }
        }

        // Pass 2: Local cell pass with spatial bin fallback.
        let cell = if use_fast_path {
            let ix_guess = earliest_stride_candidate(&chklon, xo_n, k);
            let iy_guess = earliest_stride_candidate(&chklat, yo_n, k);
            let ix_lo = (ix_guess as isize - 1).max(0);
            let ix_hi = (ix_guess as isize + 2).min((nxi - k - 1) as isize);
            let iy_lo = (iy_guess as isize - 1).max(0);
            let iy_hi = (iy_guess as isize + 2).min((nyi - k - 1) as isize);
            find_curv_cell_local(xi, yi, nxi, xo_n, yo_n, ix_lo, ix_hi, iy_lo, iy_hi, k)
                .or_else(|| get_cell_bins().find_cell(xo_n, yo_n))
        } else {
            get_cell_bins().find_cell(xo_n, yo_n)
        };

        let (sin_yo, cos_yo) = (yo_n * RADIANS_PER_DEGREE).sin_cos();

        if let Some((ix, iy)) = cell {
            let idx11 = iy * nxi + ix;
            let idx21 = iy * nxi + (ix + k);
            let idx12 = (iy + k) * nxi + ix;
            let idx22 = (iy + k) * nxi + (ix + k);

            let (w11, w21, w12, w22) = if opt.abs() == 2 {
                let wx = (xo_n - xi[idx11]) / (xi[idx21] - xi[idx11]);
                let wy = (yo_n - yi[idx11]) / (yi[idx12] - yi[idx11]);
                (
                    (1.0 - wx) * (1.0 - wy),
                    wx * (1.0 - wy),
                    (1.0 - wx) * wy,
                    wx * wy,
                )
            } else {
                let (s11, c11) = src_sincos[idx11];
                let (s21, c21) = src_sincos[idx21];
                let (s12, c12) = src_sincos[idx12];
                let (s22, c22) = src_sincos[idx22];
                let d11 = dgcdist_core_precomp_both(
                    yo_n, xo_n, sin_yo, cos_yo, yi[idx11], xi[idx11], s11, c11, 2,
                );
                let d21 = dgcdist_core_precomp_both(
                    yo_n, xo_n, sin_yo, cos_yo, yi[idx21], xi[idx21], s21, c21, 2,
                );
                let d12 = dgcdist_core_precomp_both(
                    yo_n, xo_n, sin_yo, cos_yo, yi[idx12], xi[idx12], s12, c12, 2,
                );
                let d22 = dgcdist_core_precomp_both(
                    yo_n, xo_n, sin_yo, cos_yo, yi[idx22], xi[idx22], s22, c22, 2,
                );
                (
                    (1.0 / d11).powi(2),
                    (1.0 / d21).powi(2),
                    (1.0 / d12).powi(2),
                    (1.0 / d22).powi(2),
                )
            };

            for (ng, dst) in out_ng.iter_mut().enumerate() {
                if !is_xmsg(*dst, xmsg, xmsg_is_nan) {
                    continue;
                }
                let base = ng * plane;
                let corners = [
                    (fi[base + idx11], w11),
                    (fi[base + idx21], w21),
                    (fi[base + idx12], w12),
                    (fi[base + idx22], w22),
                ];
                let mut nw = 0i32;
                let mut sumf = 0.0_f64;
                let mut sumw = 0.0_f64;
                for &(fv, wv) in &corners {
                    if !is_xmsg(fv, xmsg, xmsg_is_nan) {
                        sumf += fv * wv;
                        sumw += wv;
                        nw += 1;
                    }
                }
                if nw >= ncrit && sumw > 0.0 {
                    *dst = sumf / sumw;
                }
            }
        }

        if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
            return;
        }

        // Pass 3: Fixed 5-degree spherical-cap inverse-distance fallback via `CurvPointBins`.
        point_bins.collect_cap_candidates(
            xi,
            yi,
            &src_sincos,
            xo_n,
            yo_n,
            sin_yo,
            cos_yo,
            dlat,
            sin_dlat,
            cands,
        );

        if !cands.is_empty() {
            for (ng, dst) in out_ng.iter_mut().enumerate() {
                if !is_xmsg(*dst, xmsg, xmsg_is_nan) {
                    continue;
                }
                let base = ng * plane;
                let mut sumf = 0.0_f64;
                let mut sumw = 0.0_f64;
                for &(idx, wv) in cands.iter() {
                    let fv = fi[base + idx];
                    if !is_xmsg(fv, xmsg, xmsg_is_nan) {
                        sumf += fv * wv;
                        sumw += wv;
                    }
                }
                if sumw > 0.0 {
                    *dst = sumf / sumw;
                }
            }
        }
    };

    let use_par = nxyo >= RCM_PAR_POINTS_THRESHOLD
        || nxyo * plane >= PAR_WORK_THRESHOLD
        || nxyo * ngrd >= PAR_WORK_THRESHOLD;
    if ngrd == 1 {
        if use_par {
            let fo_ch = DisjointChunksMut::new(fo, 32);
            par_for_each_init(fo_ch.len(), Vec::new, |cands, chunk_idx| {
                let chunk = fo_ch.take(chunk_idx);
                let base = chunk_idx * 32;
                let mut val = 0.0_f64;
                for (off, dst) in chunk.iter_mut().enumerate() {
                    solve_point(base + off, std::slice::from_mut(&mut val), cands);
                    dst.put(val);
                }
            });
        } else {
            let mut cands = Vec::new();
            let mut val = 0.0_f64;
            for (nxy, dst) in fo.iter_mut().enumerate() {
                solve_point(nxy, std::slice::from_mut(&mut val), &mut cands);
                dst.put(val);
            }
        }
        return Ok(0);
    }

    if ngrd <= 32 {
        let fo_ptr = DisjointMutPtr(fo.as_mut_ptr());
        let run_pt = |nxy: usize, cands: &mut Vec<(usize, f64)>| {
            let mut local = [0.0_f64; 32];
            let local_ng = &mut local[..ngrd];
            solve_point(nxy, local_ng, cands);
            for (ng, &val) in local_ng.iter().enumerate() {
                // SAFETY: Each `nxy` writes only to `ng * nxyo + nxy`, disjoint across threads.
                unsafe {
                    fo_ptr.put_at(ng * nxyo + nxy, val);
                }
            }
        };
        if use_par {
            let nchunks = nxyo.div_ceil(32);
            par_for_each_init(nchunks, Vec::new, |cands, ci| {
                let start = ci * 32;
                let end = (start + 32).min(nxyo);
                for nxy in start..end {
                    run_pt(nxy, cands);
                }
            });
        } else {
            let mut cands = Vec::new();
            for nxy in 0..nxyo {
                run_pt(nxy, &mut cands);
            }
        }
        return Ok(0);
    }

    let mut tmp = vec![xmsg; nxyo * ngrd];
    if use_par {
        let tmp_ch = DisjointChunksMut::new(&mut tmp, ngrd);
        let nchunks = nxyo.div_ceil(16);
        par_for_each_init(nchunks, Vec::new, |cands, ci| {
            let start = ci * 16;
            let end = (start + 16).min(nxyo);
            for nxy in start..end {
                solve_point(nxy, tmp_ch.take(nxy), cands);
            }
        });
    } else {
        let mut cands = Vec::new();
        for (nxy, s) in tmp.chunks_mut(ngrd).enumerate() {
            solve_point(nxy, s, &mut cands);
        }
    }

    for nxy in 0..nxyo {
        let src = &tmp[nxy * ngrd..(nxy + 1) * ngrd];
        for ng in 0..ngrd {
            fo[ng * nxyo + nxy].put(src[ng]);
        }
    }
    Ok(0)
}

/// Interpolate one or more fields from a curvilinear source grid `(nxi, nyi, ngrd)`
/// (Fortran order) directly into an existing `(nxyo, ngrd)` Fortran-order buffer `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2points_into(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nxyo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    opt: i32,
    ncrit: i32,
    kval: i32,
    fo: &mut [f64],
) -> Result<i32, String> {
    drcm2points_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nxyo, yo, xo, xmsg, opt, ncrit, kval, fo,
    )
}

/// Uninitialized-output variant of [`drcm2points_into`] writing every element of `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2points_into_uninit(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nxyo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    opt: i32,
    ncrit: i32,
    kval: i32,
    fo: &mut [MaybeUninit<f64>],
) -> Result<i32, String> {
    drcm2points_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nxyo, yo, xo, xmsg, opt, ncrit, kval, fo,
    )
}

/// Interpolate one or more fields from a curvilinear source grid `(nxi, nyi, ngrd)`
/// (Fortran order) to an unstructured list of `nxyo` target points `(xo, yo)`.
///
/// Returns `(fo_f, ier)` where `fo_f` has Fortran-order shape `(nxyo, ngrd)`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2points(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nxyo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    opt: i32,
    ncrit: i32,
    kval: i32,
) -> Result<(Vec<f64>, i32), String> {
    let mut fo = vec![xmsg; nxyo * ngrd];
    let ier = drcm2points_into(
        ngrd, nyi, nxi, yi, xi, fi, nxyo, yo, xo, xmsg, opt, ncrit, kval, &mut fo,
    )?;
    Ok((fo, ier))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn interpolate_curv_cell_point_precomp(
    fi: &[f64],
    xi: &[f64],
    yi: &[f64],
    src_sincos: &[(f64, f64)],
    nxi: usize,
    plane: usize,
    xo: f64,
    yo: f64,
    sin_yo: f64,
    cos_yo: f64,
    ix: usize,
    iy: usize,
    k: usize,
    xmsg: f64,
    ncrit: i32,
    out: &mut [f64],
) {
    let idx11 = iy * nxi + ix;
    let idx21 = iy * nxi + (ix + k);
    let idx12 = (iy + k) * nxi + ix;
    let idx22 = (iy + k) * nxi + (ix + k);

    let (s11, c11) = src_sincos[idx11];
    let (s21, c21) = src_sincos[idx21];
    let (s12, c12) = src_sincos[idx12];
    let (s22, c22) = src_sincos[idx22];
    let d11 = dgcdist_core_precomp_both(yo, xo, sin_yo, cos_yo, yi[idx11], xi[idx11], s11, c11, 2);
    let d21 = dgcdist_core_precomp_both(yo, xo, sin_yo, cos_yo, yi[idx21], xi[idx21], s21, c21, 2);
    let d12 = dgcdist_core_precomp_both(yo, xo, sin_yo, cos_yo, yi[idx12], xi[idx12], s12, c12, 2);
    let d22 = dgcdist_core_precomp_both(yo, xo, sin_yo, cos_yo, yi[idx22], xi[idx22], s22, c22, 2);

    let w11 = if d11 == 0.0 {
        f64::MAX
    } else {
        (1.0 / d11).powi(2)
    };
    let w21 = if d21 == 0.0 {
        f64::MAX
    } else {
        (1.0 / d21).powi(2)
    };
    let w12 = if d12 == 0.0 {
        f64::MAX
    } else {
        (1.0 / d12).powi(2)
    };
    let w22 = if d22 == 0.0 {
        f64::MAX
    } else {
        (1.0 / d22).powi(2)
    };

    let xmsg_is_nan = xmsg.is_nan();
    for (ng, dst) in out.iter_mut().enumerate() {
        if !is_xmsg(*dst, xmsg, xmsg_is_nan) {
            continue;
        }
        let base = ng * plane;
        let fw11 = fi[base + idx11];
        let fw21 = fi[base + idx21];
        let fw12 = fi[base + idx12];
        let fw22 = fi[base + idx22];

        if d11 == 0.0 && !is_xmsg(fw11, xmsg, xmsg_is_nan) {
            *dst = fw11;
            continue;
        }
        if d21 == 0.0 && !is_xmsg(fw21, xmsg, xmsg_is_nan) {
            *dst = fw21;
            continue;
        }
        if d12 == 0.0 && !is_xmsg(fw12, xmsg, xmsg_is_nan) {
            *dst = fw12;
            continue;
        }
        if d22 == 0.0 && !is_xmsg(fw22, xmsg, xmsg_is_nan) {
            *dst = fw22;
            continue;
        }

        let mut nw = 0i32;
        let mut sumf = 0.0_f64;
        let mut sumw = 0.0_f64;
        for &(fv, wv) in &[(fw11, w11), (fw21, w21), (fw12, w12), (fw22, w22)] {
            if !is_xmsg(fv, xmsg, xmsg_is_nan) {
                sumf += fv * wv;
                sumw += wv;
                nw += 1;
            }
        }
        if nw >= ncrit && sumw > 0.0 {
            *dst = sumf / sumw;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drcm2rgrid_into_slot<S: F64OutSlot>(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    yo: &[f64],
    nxo: usize,
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    _opt: i32,
    fo: &mut [S],
) -> Result<i32, String> {
    if xi.len() != nxi * nyi || yi.len() != nxi * nyi {
        return Err("xi and yi lengths must match nxi * nyi".to_string());
    }
    if fi.len() != nxi * nyi * ngrd {
        return Err("fi length must match nxi * nyi * ngrd".to_string());
    }
    if xo.len() != nxo || yo.len() != nyo {
        return Err("xo and yo lengths must match nxo and nyo".to_string());
    }
    if fo.len() != nxo * nyo * ngrd {
        return Err("fo length must match nxo * nyo * ngrd".to_string());
    }

    if nxi <= 1 || nyi <= 1 || nxo <= 1 || nyo <= 1 {
        fill_slice_val(fo, xmsg);
        return Ok(1);
    }
    if ngrd == 0 {
        return Ok(0);
    }

    let k = 2usize;
    let ncrit_use = ncrit.clamp(1, 4);
    let eps = 1.0e-4_f64;
    let plane = nxi * nyi;

    let x_ref = &xi[..nxi];
    let y_ref: Vec<f64> = (0..nyi).map(|iy| yi[iy * nxi]).collect();
    let xo_inc = is_strictly_increasing(xo);
    let xo_dec = !xo_inc && is_strictly_decreasing(xo);
    let yo_inc = is_strictly_increasing(yo);
    let yo_dec = !yo_inc && is_strictly_decreasing(yo);
    let use_fast_path = nxi > k
        && nyi > k
        && is_strictly_increasing(x_ref)
        && is_strictly_increasing(&y_ref)
        && (xo_inc || xo_dec)
        && (yo_inc || yo_dec);
    let max_cell_ix = nxi.saturating_sub(k + 1);
    let max_cell_iy = nyi.saturating_sub(k + 1);

    let bbox = CurvSpatialBbox::from_coords(xi, yi);
    let (point_bins_eager, cell_bins_eager) = if use_fast_path {
        (None, None)
    } else {
        (
            Some(CurvPointBins::build(xi, yi, bbox)),
            Some(CurvCellBins::build(xi, yi, nxi, nyi, k, bbox)),
        )
    };
    let point_bins_lazy = std::sync::OnceLock::new();
    let cell_bins_lazy = std::sync::OnceLock::new();
    let get_point_bins = || -> &CurvPointBins {
        if let Some(ref b) = point_bins_eager {
            b
        } else {
            point_bins_lazy.get_or_init(|| CurvPointBins::build(xi, yi, bbox))
        }
    };
    let get_cell_bins = || -> &CurvCellBins {
        if let Some(ref b) = cell_bins_eager {
            b
        } else {
            cell_bins_lazy.get_or_init(|| CurvCellBins::build(xi, yi, nxi, nyi, k, bbox))
        }
    };

    let src_sincos: Vec<(f64, f64)> = yi
        .iter()
        .map(|&y| (y * RADIANS_PER_DEGREE).sin_cos())
        .collect();
    let yo_sincos: Vec<(f64, f64)> = yo
        .iter()
        .map(|&y| (y * RADIANS_PER_DEGREE).sin_cos())
        .collect();

    let (
        x_exact_lo,
        x_exact_hi,
        x_cell_lo,
        x_cell_hi,
        y_exact_lo,
        y_exact_hi,
        y_cell_lo,
        y_cell_hi,
    ) = if use_fast_path {
        let x_anchor = build_stride_candidates_monotonic(x_ref, xo, k, xo_inc);
        let y_anchor = build_stride_candidates_monotonic(&y_ref, yo, k, yo_inc);
        let xel: Vec<usize> = x_anchor.iter().map(|&a| a.saturating_sub(k)).collect();
        let xeh: Vec<usize> = x_anchor.iter().map(|&a| (a + 2 * k).min(nxi - 1)).collect();
        let xcl: Vec<isize> = x_anchor.iter().map(|&a| (a as isize - 1).max(0)).collect();
        let xch: Vec<isize> = x_anchor
            .iter()
            .map(|&a| (a as isize + 2).min(max_cell_ix as isize))
            .collect();

        let yel: Vec<usize> = y_anchor.iter().map(|&a| a.saturating_sub(k)).collect();
        let yeh: Vec<usize> = y_anchor.iter().map(|&a| (a + 2 * k).min(nyi - 1)).collect();
        let ycl: Vec<isize> = y_anchor.iter().map(|&a| (a as isize - 1).max(0)).collect();
        let ych: Vec<isize> = y_anchor
            .iter()
            .map(|&a| (a as isize + 2).min(max_cell_iy as isize))
            .collect();
        (xel, xeh, xcl, xch, yel, yeh, ycl, ych)
    } else {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };

    let xmsg_is_nan = xmsg.is_nan();
    let solve_point =
        |nx: usize, ny: usize, out_ng: &mut [f64], last_cell: &mut Option<(usize, usize)>| {
            out_ng.fill(xmsg);
            let xov = xo[nx];
            let yov = yo[ny];

            let mut exact_found = false;
            let mut cell_hit = None;
            if use_fast_path {
                let (ex_lo, ex_hi, ey_lo, ey_hi, cx_lo, cx_hi, cy_lo, cy_hi) =
                    if let Some((cx, cy)) = *last_cell {
                        let x_neg = if xo_dec { 3isize } else { 1isize };
                        let x_pos = if xo_dec { 1isize } else { 3isize };
                        let ix_lo = (cx as isize - x_neg).max(0);
                        let ix_hi = (cx as isize + x_pos).min(max_cell_ix as isize);
                        let iy_lo = (cy as isize - 2).max(0);
                        let iy_hi = (cy as isize + 2).min(max_cell_iy as isize);
                        (
                            ix_lo as usize,
                            ((ix_hi as usize) + k).min(nxi - 1),
                            iy_lo as usize,
                            ((iy_hi as usize) + k).min(nyi - 1),
                            ix_lo,
                            ix_hi,
                            iy_lo,
                            iy_hi,
                        )
                    } else {
                        (
                            x_exact_lo[nx],
                            x_exact_hi[nx],
                            y_exact_lo[ny],
                            y_exact_hi[ny],
                            x_cell_lo[nx],
                            x_cell_hi[nx],
                            y_cell_lo[ny],
                            y_cell_hi[ny],
                        )
                    };

                if let Some((ix_hit, iy_hit)) =
                    find_exact_curv_local(xi, yi, nxi, xov, yov, eps, ex_lo, ex_hi, ey_lo, ey_hi)
                {
                    exact_found = true;
                    let idx = iy_hit * nxi + ix_hit;
                    for (ng, dst) in out_ng.iter_mut().enumerate() {
                        *dst = fi[ng * plane + idx];
                    }
                    if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
                        *last_cell = Some((
                            ix_hit.saturating_sub(1).min(max_cell_ix),
                            iy_hit.saturating_sub(1).min(max_cell_iy),
                        ));
                        return;
                    }
                }

                if let Some((ix_hit, iy_hit)) =
                    find_curv_cell_local(xi, yi, nxi, xov, yov, cx_lo, cx_hi, cy_lo, cy_hi, k)
                {
                    if ((ix_hit as isize) > cx_lo || cx_lo == 0)
                        && ((iy_hit as isize) > cy_lo || cy_lo == 0)
                        && ((ix_hit as isize) < cx_hi || cx_hi == max_cell_ix as isize)
                    {
                        cell_hit = Some((ix_hit, iy_hit));
                    }
                }
            }

            if cell_hit.is_none() {
                if !exact_found {
                    if let Some(idx) = get_point_bins().find_exact(xi, yi, xov, yov, eps) {
                        for (ng, dst) in out_ng.iter_mut().enumerate() {
                            *dst = fi[ng * plane + idx];
                        }
                        if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
                            if use_fast_path {
                                let iy_hit = idx / nxi;
                                let ix_hit = idx % nxi;
                                *last_cell = Some((
                                    ix_hit.saturating_sub(1).min(max_cell_ix),
                                    iy_hit.saturating_sub(1).min(max_cell_iy),
                                ));
                            }
                            return;
                        }
                    }
                }
                cell_hit = get_cell_bins().find_cell(xov, yov);
            }

            if let Some((ix_hit, iy_hit)) = cell_hit {
                if use_fast_path {
                    *last_cell = Some((ix_hit, iy_hit));
                }
                let (sin_yo, cos_yo) = yo_sincos[ny];
                interpolate_curv_cell_point_precomp(
                    fi,
                    xi,
                    yi,
                    &src_sincos,
                    nxi,
                    plane,
                    xov,
                    yov,
                    sin_yo,
                    cos_yo,
                    ix_hit,
                    iy_hit,
                    k,
                    xmsg,
                    ncrit_use,
                    out_ng,
                );
            } else {
                *last_cell = None;
            }
        };

    let n_pts = nxo * nyo;
    let use_par = n_pts >= RCM_PAR_POINTS_THRESHOLD
        || n_pts * ngrd >= PAR_WORK_THRESHOLD
        || (!use_fast_path && n_pts * plane >= PAR_WORK_THRESHOLD);

    if ngrd == 1 {
        if use_par {
            let fo_ch = DisjointChunksMut::new(fo, nxo);
            par_for_each_index(fo_ch.len(), &|ny| {
                let row = fo_ch.take(ny);
                let mut val = 0.0_f64;
                let mut last_cell = None;
                for (nx, cell) in row.iter_mut().enumerate() {
                    solve_point(nx, ny, std::slice::from_mut(&mut val), &mut last_cell);
                    cell.put(val);
                }
            });
        } else {
            let mut val = 0.0_f64;
            for (ny, row) in fo.chunks_mut(nxo).enumerate() {
                let mut last_cell = None;
                for (nx, cell) in row.iter_mut().enumerate() {
                    solve_point(nx, ny, std::slice::from_mut(&mut val), &mut last_cell);
                    cell.put(val);
                }
            }
        }
    } else if ngrd <= 32 {
        let fo_ptr = DisjointMutPtr(fo.as_mut_ptr());
        let run_pt = |pt: usize, nx: usize, ny: usize, last_cell: &mut Option<(usize, usize)>| {
            let mut local = [0.0_f64; 32];
            let local_ng = &mut local[..ngrd];
            solve_point(nx, ny, local_ng, last_cell);
            for (ng, &val) in local_ng.iter().enumerate() {
                // SAFETY: Each `pt` writes only to `ng * n_pts + pt`, disjoint across threads.
                unsafe {
                    fo_ptr.put_at(ng * n_pts + pt, val);
                }
            }
        };
        if use_par {
            let nchunks = n_pts.div_ceil(64);
            par_for_each_index(nchunks, &|ci| {
                let start = ci * 64;
                let end = (start + 64).min(n_pts);
                let mut last_ny = usize::MAX;
                let mut last_cell = None;
                for pt in start..end {
                    let ny = pt / nxo;
                    let nx = pt % nxo;
                    if ny != last_ny {
                        last_ny = ny;
                        last_cell = None;
                    }
                    run_pt(pt, nx, ny, &mut last_cell);
                }
            });
        } else {
            let mut last_ny = usize::MAX;
            let mut last_cell = None;
            for pt in 0..n_pts {
                let ny = pt / nxo;
                let nx = pt % nxo;
                if ny != last_ny {
                    last_ny = ny;
                    last_cell = None;
                }
                run_pt(pt, nx, ny, &mut last_cell);
            }
        }
    } else {
        let mut tmp = vec![xmsg; n_pts * ngrd];
        if use_par {
            let tmp_ch = DisjointChunksMut::new(&mut tmp, ngrd);
            let nchunks = n_pts.div_ceil(16);
            par_for_each_index(nchunks, &|ci| {
                let start = ci * 16;
                let end = (start + 16).min(n_pts);
                let mut last_ny = usize::MAX;
                let mut last_cell = None;
                for pt in start..end {
                    let ny = pt / nxo;
                    let nx = pt % nxo;
                    if ny != last_ny {
                        last_ny = ny;
                        last_cell = None;
                    }
                    solve_point(nx, ny, tmp_ch.take(pt), &mut last_cell);
                }
            });
        } else {
            let mut last_ny = usize::MAX;
            let mut last_cell = None;
            for (pt, out_ng) in tmp.chunks_mut(ngrd).enumerate() {
                let ny = pt / nxo;
                let nx = pt % nxo;
                if ny != last_ny {
                    last_ny = ny;
                    last_cell = None;
                }
                solve_point(nx, ny, out_ng, &mut last_cell);
            }
        }
        for ny in 0..nyo {
            for nx in 0..nxo {
                let pt = ny * nxo + nx;
                let src = &tmp[pt * ngrd..(pt + 1) * ngrd];
                for ng in 0..ngrd {
                    fo[ng * n_pts + pt].put(src[ng]);
                }
            }
        }
    }

    // SAFETY: All `nxo * nyo * ngrd` elements of `fo` have been initialized in one of the branches above.
    let fo_init = unsafe { S::as_init_f64_slice_mut(fo) };

    // Row cleanup pass (`fill_missing_rows`): each `fo[:, ny, ng]` row of length `nxo` is contiguous.
    if n_pts * ngrd >= PAR_WORK_THRESHOLD {
        let fo_ch = DisjointChunksMut::new(fo_init, nxo);
        let nchunks = fo_ch.len().div_ceil(16);
        par_for_each_index(nchunks, &|ci| {
            let start = ci * 16;
            let end = (start + 16).min(fo_ch.len());
            for row_idx in start..end {
                dlinmsg_interior_short_gaps(fo_ch.take(row_idx), xmsg);
            }
        });
    } else {
        for row in fo_init.chunks_mut(nxo) {
            dlinmsg_interior_short_gaps(row, xmsg);
        }
    }

    Ok(0)
}

/// Interpolate a curvilinear source grid `(nxi, nyi, ngrd)` (Fortran order) directly
/// into an existing `(nxo, nyo, ngrd)` Fortran-order buffer `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2rgrid_into(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    yo: &[f64],
    nxo: usize,
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
    fo: &mut [f64],
) -> Result<i32, String> {
    drcm2rgrid_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nyo, yo, nxo, xo, xmsg, ncrit, opt, fo,
    )
}

/// Uninitialized-output variant of [`drcm2rgrid_into`] writing every element of `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2rgrid_into_uninit(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    yo: &[f64],
    nxo: usize,
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
    fo: &mut [MaybeUninit<f64>],
) -> Result<i32, String> {
    drcm2rgrid_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nyo, yo, nxo, xo, xmsg, ncrit, opt, fo,
    )
}

/// Interpolate a curvilinear source grid `(nxi, nyi, ngrd)` (Fortran order) to a
/// rectilinear target grid `(nxo, nyo, ngrd)` (Fortran order).
///
/// Returns `(fo_f, ier)` matching `drcm2rgrid` in `rcm2rgrid.f90`.
#[allow(clippy::too_many_arguments)]
pub fn drcm2rgrid(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    yo: &[f64],
    nxo: usize,
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
) -> Result<(Vec<f64>, i32), String> {
    let mut fo = vec![xmsg; nxo * nyo * ngrd];
    let ier = drcm2rgrid_into(
        ngrd, nyi, nxi, yi, xi, fi, nyo, yo, nxo, xo, xmsg, ncrit, opt, &mut fo,
    )?;
    Ok((fo, ier))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_exact_regular_local(
    xi: &[f64],
    yi: &[f64],
    xo: f64,
    yo: f64,
    eps: f64,
    ix_anchor: usize,
    iy_anchor: usize,
) -> Option<(usize, usize)> {
    let ix_hi = (ix_anchor + 1).min(xi.len() - 1);
    let iy_hi = (iy_anchor + 1).min(yi.len() - 1);
    for (iy, &yv) in yi.iter().enumerate().take(iy_hi + 1).skip(iy_anchor) {
        if yo >= yv - eps && yo <= yv + eps {
            for (ix, &xv) in xi.iter().enumerate().take(ix_hi + 1).skip(ix_anchor) {
                if xo >= xv - eps && xo <= xv + eps {
                    return Some((ix, iy));
                }
            }
        }
    }
    None
}

#[inline]
fn find_exact_regular_full(
    xi: &[f64],
    yi: &[f64],
    xo: f64,
    yo: f64,
    eps: f64,
) -> Option<(usize, usize)> {
    for (iy, &yv) in yi.iter().enumerate() {
        if yo >= yv - eps && yo <= yv + eps {
            for (ix, &xv) in xi.iter().enumerate() {
                if xo >= xv - eps && xo <= xv + eps {
                    return Some((ix, iy));
                }
            }
        }
    }
    None
}

#[inline]
fn find_regular_cell_full(xi: &[f64], yi: &[f64], xo: f64, yo: f64) -> Option<(usize, usize)> {
    for iy in 0..yi.len() - 1 {
        if yo >= yi[iy] && yo < yi[iy + 1] {
            for ix in 0..xi.len() - 1 {
                if xo >= xi[ix] && xo < xi[ix + 1] {
                    return Some((ix, iy));
                }
            }
        }
    }
    None
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn interpolate_regular_cell_point(
    fi: &[f64],
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    plane: usize,
    xo: f64,
    yo: f64,
    ix: usize,
    iy: usize,
    xmsg: f64,
    ncrit: i32,
    out: &mut [f64],
) {
    let idx11 = iy * nxi + ix;
    let idx21 = iy * nxi + (ix + 1);
    let idx12 = (iy + 1) * nxi + ix;
    let idx22 = (iy + 1) * nxi + (ix + 1);

    let mut idw_weights: Option<[f64; 4]> = None;
    let xmsg_is_nan = xmsg.is_nan();

    for (ng, dst) in out.iter_mut().enumerate() {
        if !is_xmsg(*dst, xmsg, xmsg_is_nan) {
            continue;
        }
        let base = ng * plane;
        let fw11 = fi[base + idx11];
        let fw21 = fi[base + idx21];
        let fw12 = fi[base + idx12];
        let fw22 = fi[base + idx22];

        if !is_xmsg(fw11, xmsg, xmsg_is_nan)
            && !is_xmsg(fw21, xmsg, xmsg_is_nan)
            && !is_xmsg(fw12, xmsg, xmsg_is_nan)
            && !is_xmsg(fw22, xmsg, xmsg_is_nan)
        {
            let sx = (xo - xi[ix]) / (xi[ix + 1] - xi[ix]);
            let sy = (yo - yi[iy]) / (yi[iy + 1] - yi[iy]);
            let bot = fw11 + sx * (fw21 - fw11);
            let top = fw12 + sx * (fw22 - fw12);
            *dst = bot + sy * (top - bot);
            continue;
        }

        let weights = *idw_weights.get_or_insert_with(|| {
            let (sin_yo, cos_yo) = (yo * RADIANS_PER_DEGREE).sin_cos();
            let d11 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[iy], xi[ix], 2);
            let d21 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[iy], xi[ix + 1], 2);
            let d12 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[iy + 1], xi[ix], 2);
            let d22 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[iy + 1], xi[ix + 1], 2);
            [
                if d11 == 0.0 {
                    f64::MAX
                } else {
                    (1.0 / d11).powi(2)
                },
                if d21 == 0.0 {
                    f64::MAX
                } else {
                    (1.0 / d21).powi(2)
                },
                if d12 == 0.0 {
                    f64::MAX
                } else {
                    (1.0 / d12).powi(2)
                },
                if d22 == 0.0 {
                    f64::MAX
                } else {
                    (1.0 / d22).powi(2)
                },
            ]
        });

        let mut sumf = 0.0_f64;
        let mut sumw = 0.0_f64;
        for &(fv, wv) in &[
            (fw11, weights[0]),
            (fw21, weights[1]),
            (fw12, weights[2]),
            (fw22, weights[3]),
        ] {
            if !is_xmsg(fv, xmsg, xmsg_is_nan) {
                sumf += fv * wv;
                sumw += wv;
            }
        }
        if ncrit >= 1 && sumw > 0.0 {
            *dst = sumf / sumw;
        }
    }
}

/// Interpolate a rectilinear source grid `(nxi, nyi, ngrd)` (Fortran order) directly
/// into an existing `(nxo, nyo, ngrd)` Fortran-order buffer `fo`.
#[allow(clippy::too_many_arguments)]
fn drgrid2rcm_into_slot<S: F64OutSlot>(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    nxo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    _opt: i32,
    fo: &mut [S],
) -> Result<i32, String> {
    if xi.len() != nxi || yi.len() != nyi {
        return Err("xi and yi lengths must match nxi and nyi".to_string());
    }
    if fi.len() != nxi * nyi * ngrd {
        return Err("fi length must match nxi * nyi * ngrd".to_string());
    }
    if xo.len() != nxo * nyo || yo.len() != nxo * nyo {
        return Err("xo and yo lengths must match nxo * nyo".to_string());
    }
    if fo.len() != nxo * nyo * ngrd {
        return Err("fo length must match nxo * nyo * ngrd".to_string());
    }

    if nxi <= 1 || nyi <= 1 || nxo <= 1 || nyo <= 1 {
        fill_slice_val(fo, xmsg);
        return Ok(1);
    }
    if ngrd == 0 {
        return Ok(0);
    }

    let eps = 1.0e-3_f64;
    let plane = nxi * nyi;
    let use_fast_path = is_strictly_increasing(xi) && is_strictly_increasing(yi);

    let xmsg_is_nan = xmsg.is_nan();
    let solve_point = |pt: usize, out_ng: &mut [f64]| {
        out_ng.fill(xmsg);
        let xov = xo[pt];
        let yov = yo[pt];

        let mut exact_found = false;
        let mut cell_hit: Option<(usize, usize)> = None;

        if use_fast_path {
            let ix_anchor = lower_bracket_increasing(xi, xov);
            let iy_anchor = lower_bracket_increasing(yi, yov);
            if let Some((ix_hit, iy_hit)) =
                find_exact_regular_local(xi, yi, xov, yov, eps, ix_anchor, iy_anchor)
            {
                exact_found = true;
                let idx = iy_hit * nxi + ix_hit;
                for (ng, dst) in out_ng.iter_mut().enumerate() {
                    *dst = fi[ng * plane + idx];
                }
                if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
                    return;
                }
            }
            if xov >= xi[ix_anchor]
                && xov < xi[ix_anchor + 1]
                && yov >= yi[iy_anchor]
                && yov < yi[iy_anchor + 1]
            {
                cell_hit = Some((ix_anchor, iy_anchor));
            }
        }

        if cell_hit.is_none() {
            if !exact_found {
                if let Some((ix_hit, iy_hit)) = find_exact_regular_full(xi, yi, xov, yov, eps) {
                    let idx = iy_hit * nxi + ix_hit;
                    for (ng, dst) in out_ng.iter_mut().enumerate() {
                        *dst = fi[ng * plane + idx];
                    }
                    if !contains_xmsg(out_ng, xmsg, xmsg_is_nan) {
                        return;
                    }
                }
            }
            cell_hit = find_regular_cell_full(xi, yi, xov, yov);
        }

        if let Some((ix_hit, iy_hit)) = cell_hit {
            interpolate_regular_cell_point(
                fi, xi, yi, nxi, plane, xov, yov, ix_hit, iy_hit, xmsg, ncrit, out_ng,
            );
        }
    };

    let n_pts = nxo * nyo;
    let use_par = n_pts >= RCM_PAR_POINTS_THRESHOLD || n_pts * ngrd >= PAR_WORK_THRESHOLD;

    if ngrd == 1 {
        if use_par {
            let fo_ch = DisjointChunksMut::new(fo, 64);
            par_for_each_index(fo_ch.len(), &|chunk_idx| {
                let chunk = fo_ch.take(chunk_idx);
                let base = chunk_idx * 64;
                let mut val = 0.0_f64;
                for (off, dst) in chunk.iter_mut().enumerate() {
                    solve_point(base + off, std::slice::from_mut(&mut val));
                    dst.put(val);
                }
            });
        } else {
            let mut val = 0.0_f64;
            for (pt, dst) in fo.iter_mut().enumerate() {
                solve_point(pt, std::slice::from_mut(&mut val));
                dst.put(val);
            }
        }
        return Ok(0);
    }

    if ngrd <= 32 {
        let fo_ptr = DisjointMutPtr(fo.as_mut_ptr());
        let run_pt = |pt: usize| {
            let mut local = [0.0_f64; 32];
            let local_ng = &mut local[..ngrd];
            solve_point(pt, local_ng);
            for (ng, &val) in local_ng.iter().enumerate() {
                // SAFETY: Each `pt` writes only to `ng * n_pts + pt`, disjoint across threads.
                unsafe {
                    fo_ptr.put_at(ng * n_pts + pt, val);
                }
            }
        };
        if use_par {
            let nchunks = n_pts.div_ceil(64);
            par_for_each_index(nchunks, &|ci| {
                let start = ci * 64;
                let end = (start + 64).min(n_pts);
                for pt in start..end {
                    run_pt(pt);
                }
            });
        } else {
            for pt in 0..n_pts {
                run_pt(pt);
            }
        }
        return Ok(0);
    }

    let mut tmp = vec![xmsg; n_pts * ngrd];
    if use_par {
        let tmp_ch = DisjointChunksMut::new(&mut tmp, ngrd);
        let nchunks = n_pts.div_ceil(16);
        par_for_each_index(nchunks, &|ci| {
            let start = ci * 16;
            let end = (start + 16).min(n_pts);
            for pt in start..end {
                solve_point(pt, tmp_ch.take(pt));
            }
        });
    } else {
        for (pt, out_ng) in tmp.chunks_mut(ngrd).enumerate() {
            solve_point(pt, out_ng);
        }
    }

    for pt in 0..n_pts {
        let src = &tmp[pt * ngrd..(pt + 1) * ngrd];
        for ng in 0..ngrd {
            fo[ng * n_pts + pt].put(src[ng]);
        }
    }
    Ok(0)
}

/// Interpolate a rectilinear source grid `(nxi, nyi, ngrd)` (Fortran order) directly
/// into an existing `(nxo, nyo, ngrd)` Fortran-order buffer `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drgrid2rcm_into(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    nxo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
    fo: &mut [f64],
) -> Result<i32, String> {
    drgrid2rcm_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nyo, nxo, yo, xo, xmsg, ncrit, opt, fo,
    )
}

/// Uninitialized-output variant of [`drgrid2rcm_into`] writing every element of `fo`.
#[allow(clippy::too_many_arguments)]
pub fn drgrid2rcm_into_uninit(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    nxo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
    fo: &mut [MaybeUninit<f64>],
) -> Result<i32, String> {
    drgrid2rcm_into_slot(
        ngrd, nyi, nxi, yi, xi, fi, nyo, nxo, yo, xo, xmsg, ncrit, opt, fo,
    )
}

/// Interpolate a rectilinear source grid `(nxi, nyi, ngrd)` (Fortran order) to a
/// curvilinear target grid `(nxo, nyo, ngrd)` (Fortran order).
///
/// Returns `(fo_f, ier)` matching `drgrid2rcm` in `rcm2rgrid.f90`.
#[allow(clippy::too_many_arguments)]
pub fn drgrid2rcm(
    ngrd: usize,
    nyi: usize,
    nxi: usize,
    yi: &[f64],
    xi: &[f64],
    fi: &[f64],
    nyo: usize,
    nxo: usize,
    yo: &[f64],
    xo: &[f64],
    xmsg: f64,
    ncrit: i32,
    opt: i32,
) -> Result<(Vec<f64>, i32), String> {
    let mut fo = vec![xmsg; nxo * nyo * ngrd];
    let ier = drgrid2rcm_into(
        ngrd, nyi, nxi, yi, xi, fi, nyo, nxo, yo, xo, xmsg, ncrit, opt, &mut fo,
    )?;
    Ok((fo, ier))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geodesy_zero_and_known_arc() {
        assert_eq!(dgcdist_core(30.0, 120.0, 30.0, 120.0, 4), 0.0);
        let deg = dgcdist_core(0.0, 0.0, 0.0, 10.0, 2);
        assert!((deg - 10.0).abs() < 1e-5);
        let km = dgcdist_core(0.0, 0.0, 0.0, 10.0, 4);
        assert!((km - 6371.2200 * (10.0 * 0.01745329238474369)).abs() < 1e-8);
    }

    #[test]
    fn short_gap_cleanup_matches_legacy_rules() {
        let xmsg = -99.0;
        let mut row = [
            xmsg, 2.0, xmsg, 4.0, xmsg, xmsg, 7.0, xmsg, xmsg, xmsg, 10.0, xmsg,
        ];
        dlinmsg_interior_short_gaps(&mut row, xmsg);
        assert_eq!(row[0], xmsg); // leading gap untouched
        assert!((row[2] - 3.0).abs() < 1e-13); // gap=1
        assert!((row[4] - 5.0).abs() < 1e-13); // gap=2
        assert!((row[5] - 6.0).abs() < 1e-13);
        assert_eq!(row[7], xmsg); // gap=3 untouched
        assert_eq!(row[8], xmsg);
        assert_eq!(row[9], xmsg);
        assert_eq!(row[11], xmsg); // trailing gap untouched
    }

    #[test]
    fn rcm_roundtrip_bilinear_and_points() {
        let nxi = 5usize;
        let nyi = 4usize;
        let mut xi = Vec::with_capacity(nxi * nyi);
        let mut yi = Vec::with_capacity(nxi * nyi);
        let mut fi = Vec::with_capacity(nxi * nyi);
        for iy in 0..nyi {
            for ix in 0..nxi {
                let lon = 100.0 + ix as f64;
                let lat = 20.0 + iy as f64;
                xi.push(lon);
                yi.push(lat);
                fi.push(2.0 * lon - 3.0 * lat);
            }
        }
        let xo_p = [101.5, 102.0];
        let yo_p = [21.5, 22.0];
        let (fo_p, ier_p) =
            drcm2points(1, nyi, nxi, &yi, &xi, &fi, 2, &yo_p, &xo_p, -99.0, 2, 1, 1).unwrap();
        assert_eq!(ier_p, 0);
        assert!((fo_p[0] - (2.0 * 101.5 - 3.0 * 21.5)).abs() < 1e-12);
        assert!((fo_p[1] - (2.0 * 102.0 - 3.0 * 22.0)).abs() < 1e-12);

        let xo_r = [100.5, 101.5, 102.5];
        let yo_r = [20.5, 21.5, 22.5];
        let (fo_r, ier_r) =
            drcm2rgrid(1, nyi, nxi, &yi, &xi, &fi, 3, &yo_r, 3, &xo_r, -99.0, 1, 1).unwrap();
        assert_eq!(ier_r, 0);
        assert!(fo_r.iter().all(|&v| v != -99.0));

        // Rectilinear -> curvilinear bilinear exactness on linear field
        let xi_1d = [100.0, 101.0, 102.0, 103.0];
        let yi_1d = [20.0, 21.0, 22.0, 23.0];
        let mut fi_r = Vec::with_capacity(16);
        for &lat in &yi_1d {
            for &lon in &xi_1d {
                fi_r.push(2.0 * lon - 3.0 * lat);
            }
        }
        let (fo_c, ier_c) = drgrid2rcm(
            1, 4, 4, &yi_1d, &xi_1d, &fi_r, nyi, nxi, &yi, &xi, -99.0, 1, 1,
        )
        .unwrap();
        assert_eq!(ier_c, 0);
        // Interior curvilinear point (ix=1, iy=1) -> (101, 21)
        let val = fo_c[nxi + 1];
        assert!((val - (2.0 * 101.0 - 3.0 * 21.0)).abs() < 1e-12);

        // Curved non-rectilinear grid (forces CurvPointBins & CurvCellBins path)
        let mut cxi = vec![0.0_f64; 10 * 10];
        let mut cyi = vec![0.0_f64; 10 * 10];
        let mut cfi = vec![0.0_f64; 10 * 10];
        for iy in 0..10 {
            for ix in 0..10 {
                let lon = -100.0 + ix as f64 + 0.3 * (iy as f64 * 0.6).sin();
                let lat = 20.0 + iy as f64 - 0.5 * (ix as f64 * 0.4).sin();
                cxi[iy * 10 + ix] = lon;
                cyi[iy * 10 + ix] = lat;
                cfi[iy * 10 + ix] = 3.0 * lon + 2.0 * lat;
            }
        }
        let xo_curv = [-98.5, -95.2, -92.1];
        let yo_curv = [21.5, 24.3, 27.1];
        let (fo_cr, ier_cr) = drcm2rgrid(
            1, 10, 10, &cyi, &cxi, &cfi, 3, &yo_curv, 3, &xo_curv, -99.0, 1, 1,
        )
        .unwrap();
        assert_eq!(ier_cr, 0);
        assert!(fo_cr.iter().all(|&v| v != -99.0 && v.is_finite()));

        let (fo_cp, ier_cp) = drcm2points(
            1, 10, 10, &cyi, &cxi, &cfi, 3, &yo_curv, &xo_curv, -99.0, 2, 1, 1,
        )
        .unwrap();
        assert_eq!(ier_cp, 0);
        for k in 0..3 {
            let xov = xo_curv[k];
            let yov = yo_curv[k];
            let mut hit = None;
            'scan: for iy in 0..9 {
                for ix in 0..9 {
                    let x0 = cxi[iy * 10 + ix];
                    let x1 = cxi[iy * 10 + ix + 1];
                    let y0 = cyi[iy * 10 + ix];
                    let y1 = cyi[(iy + 1) * 10 + ix];
                    if xov >= x0 && xov <= x1 && yov >= y0 && yov <= y1 {
                        hit = Some((ix, iy));
                        break 'scan;
                    }
                }
            }
            let (ix, iy) = hit.expect("curved test point inside grid");
            let i11 = iy * 10 + ix;
            let i21 = iy * 10 + ix + 1;
            let i12 = (iy + 1) * 10 + ix;
            let i22 = (iy + 1) * 10 + ix + 1;
            let wx = (xov - cxi[i11]) / (cxi[i21] - cxi[i11]);
            let wy = (yov - cyi[i11]) / (cyi[i12] - cyi[i11]);
            let expected = (1.0 - wx) * (1.0 - wy) * cfi[i11]
                + wx * (1.0 - wy) * cfi[i21]
                + (1.0 - wx) * wy * cfi[i12]
                + wx * wy * cfi[i22];
            assert!(
                (fo_cp[k] - expected).abs() < 1e-13,
                "curved drcm2points mismatch at {k}: {} vs {}",
                fo_cp[k],
                expected
            );
        }
    }

    #[test]
    fn rcm_nan_native_matches_sentinel() {
        let mut xi = Vec::with_capacity(36);
        let mut yi = Vec::with_capacity(36);
        let mut fi_sent = Vec::with_capacity(36);
        let mut fi_nan = Vec::with_capacity(36);
        let sent = -999.0_f64;
        for iy in 0..6 {
            for ix in 0..6 {
                xi.push(100.0 + ix as f64);
                yi.push(20.0 + iy as f64);
                let v = if ix == 2 && iy == 2 {
                    sent
                } else {
                    (ix + iy * 6) as f64
                };
                fi_sent.push(v);
                fi_nan.push(if v == sent { f64::NAN } else { v });
            }
        }
        let xo = [101.4, 102.0, 104.2, 99.0];
        let yo = [21.4, 22.0, 24.1, 18.0];
        let (p_s, _) =
            drcm2points(1, 6, 6, &yi, &xi, &fi_sent, 4, &yo, &xo, sent, 0, 1, 1).unwrap();
        let (p_n, _) =
            drcm2points(1, 6, 6, &yi, &xi, &fi_nan, 4, &yo, &xo, f64::NAN, 0, 1, 1).unwrap();
        for (a, b) in p_s.iter().zip(p_n.iter()) {
            if *a == sent {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-14);
            }
        }

        let lat1d = [20.5, 21.5, 22.5, 23.5, 24.5];
        let lon1d = [100.5, 101.5, 102.5, 103.5, 104.5];
        let (r_s, _) = drcm2rgrid(
            1, 6, 6, &yi, &xi, &fi_sent, 5, &lat1d, 5, &lon1d, sent, 1, 1,
        )
        .unwrap();
        let (r_n, _) = drcm2rgrid(
            1,
            6,
            6,
            &yi,
            &xi,
            &fi_nan,
            5,
            &lat1d,
            5,
            &lon1d,
            f64::NAN,
            1,
            1,
        )
        .unwrap();
        for (a, b) in r_s.iter().zip(r_n.iter()) {
            if *a == sent {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-14);
            }
        }

        let (g_s, _) =
            drgrid2rcm(1, 5, 5, &lat1d, &lon1d, &r_s, 6, 6, &yi, &xi, sent, 1, 1).unwrap();
        let (g_n, _) = drgrid2rcm(
            1,
            5,
            5,
            &lat1d,
            &lon1d,
            &r_n,
            6,
            6,
            &yi,
            &xi,
            f64::NAN,
            1,
            1,
        )
        .unwrap();
        for (a, b) in g_s.iter().zip(g_n.iter()) {
            if *a == sent {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-14);
            }
        }
    }

    fn brute_force_pass3_reference(
        ngrd: usize,
        yi: &[f64],
        xi: &[f64],
        fi: &[f64],
        yo_n: f64,
        xo_n: f64,
        xmsg: f64,
    ) -> Vec<f64> {
        let mut out = vec![xmsg; ngrd];
        if xo_n.is_nan() || yo_n.is_nan() {
            return out;
        }
        let xmsg_is_nan = xmsg.is_nan();
        let plane = xi.len();
        let dlat = 5.0_f64;
        let mut cands = Vec::new();
        for idx in 0..plane {
            let yv = yi[idx];
            let xv = xi[idx];
            if yv.is_nan() || xv.is_nan() {
                continue;
            }
            if yv < yo_n - dlat || yv > yo_n + dlat {
                continue;
            }
            let dist = dgcdist_core(yo_n, xo_n, yv, xv, 2);
            if dist > 0.0 && dist <= dlat {
                cands.push((idx, 1.0 / (dist * dist)));
            }
        }
        for (ng, dst) in out.iter_mut().enumerate() {
            let base = ng * plane;
            let mut sumf = 0.0_f64;
            let mut sumw = 0.0_f64;
            for &(idx, wv) in &cands {
                let fv = fi[base + idx];
                if !is_xmsg(fv, xmsg, xmsg_is_nan) {
                    sumf += fv * wv;
                    sumw += wv;
                }
            }
            if sumw > 0.0 {
                *dst = sumf / sumw;
            }
        }
        out
    }

    fn assert_close_or_xmsg(got: f64, expected: f64, xmsg: f64, label: &str) {
        if xmsg.is_nan() {
            if expected.is_nan() {
                assert!(got.is_nan(), "{label}: expected NaN, got {got}");
            } else {
                assert!(
                    (got - expected).abs() <= 1e-13,
                    "{label}: got {got} vs expected {expected} (diff={})",
                    (got - expected).abs()
                );
            }
        } else if expected == xmsg {
            assert_eq!(got, xmsg, "{label}: expected xmsg {xmsg}, got {got}");
        } else {
            assert!(
                (got - expected).abs() <= 1e-13,
                "{label}: got {got} vs expected {expected} (diff={})",
                (got - expected).abs()
            );
        }
    }

    #[test]
    fn pass3_interior_hole_boundary_out_of_range_and_nan_targets() {
        let nxi = 25usize;
        let nyi = 15usize;
        let ngrd = 3usize;
        let plane = nxi * nyi;
        let mut xi = Vec::with_capacity(plane);
        let mut yi = Vec::with_capacity(plane);
        let mut fi_sent = vec![0.0_f64; plane * ngrd];
        let mut fi_nan = vec![0.0_f64; plane * ngrd];
        let sent = -999.0_f64;

        for iy in 0..nyi {
            for ix in 0..nxi {
                let lon = 100.0 + ix as f64 * 1.5;
                let lat = 20.0 + iy as f64 * 1.5;
                let idx = iy * nxi + ix;
                xi.push(lon);
                yi.push(lat);
                for ng in 0..ngrd {
                    let in_hole = (5..=9).contains(&iy) && (8..=14).contains(&ix);
                    let extra_hole = ng == 1 && (4..=10).contains(&iy) && (7..=15).contains(&ix);
                    let val = if in_hole || extra_hole {
                        sent
                    } else {
                        lat * 0.4 + lon * 0.1 + ng as f64 * 3.0
                    };
                    fi_sent[ng * plane + idx] = val;
                    fi_nan[ng * plane + idx] = if val == sent { f64::NAN } else { val };
                }
            }
        }

        // Interior hole target, coastal boundary targets (<5 deg), out-of-range targets (>5 deg),
        // and NaN target coordinates.
        let yo = [30.5, 17.5, 43.0, 30.0, 5.0, f64::NAN, 30.0];
        let xo = [116.5, 115.0, 120.0, 96.5, 50.0, 115.0, f64::NAN];
        let nxyo = yo.len();

        let (fo_s, ier_s) = drcm2points(
            ngrd, nyi, nxi, &yi, &xi, &fi_sent, nxyo, &yo, &xo, sent, 0, 1, 1,
        )
        .unwrap();
        let (fo_n, ier_n) = drcm2points(
            ngrd,
            nyi,
            nxi,
            &yi,
            &xi,
            &fi_nan,
            nxyo,
            &yo,
            &xo,
            f64::NAN,
            0,
            1,
            1,
        )
        .unwrap();
        assert_eq!(ier_s, 0);
        assert_eq!(ier_n, 0);

        for pt in 0..nxyo {
            let exp_s = brute_force_pass3_reference(ngrd, &yi, &xi, &fi_sent, yo[pt], xo[pt], sent);
            let exp_n =
                brute_force_pass3_reference(ngrd, &yi, &xi, &fi_nan, yo[pt], xo[pt], f64::NAN);
            for ng in 0..ngrd {
                let got_s = fo_s[ng * nxyo + pt];
                let got_n = fo_n[ng * nxyo + pt];
                assert_close_or_xmsg(got_s, exp_s[ng], sent, &format!("sent pt={pt} ng={ng}"));
                assert_close_or_xmsg(got_n, exp_n[ng], f64::NAN, &format!("nan pt={pt} ng={ng}"));
            }
            // Out-of-range point (pt=4) and NaN targets (pt=5,6) must remain xmsg.
            if pt >= 4 {
                for ng in 0..ngrd {
                    assert_eq!(fo_s[ng * nxyo + pt], sent);
                    assert!(fo_n[ng * nxyo + pt].is_nan());
                }
            }
        }
    }

    #[test]
    fn pass3_antimeridian_wraparound_matches_bruteforce() {
        let sent = -999.0_f64;

        // Case A: [-180, 180] longitude convention, targets at -179.5 and 179.5 just outside lat edge
        let nxi = 72usize;
        let nyi = 10usize;
        let plane = nxi * nyi;
        let mut xi_pm = Vec::with_capacity(plane);
        let mut yi_pm = Vec::with_capacity(plane);
        let mut fi_pm = Vec::with_capacity(plane);
        for iy in 0..nyi {
            for ix in 0..nxi {
                let lon = -177.5 + ix as f64 * 5.0; // [-177.5, 177.5]
                let lat = 10.0 + iy as f64 * 2.0; // [10.0, 28.0]
                xi_pm.push(lon);
                yi_pm.push(lat);
                fi_pm.push((lon * RADIANS_PER_DEGREE).cos() * 10.0 + lat);
            }
        }
        // Targets at lat=7.5 (2.5 deg south of grid edge -> forces Pass 3) near +/-180
        let yo_pm = [7.5, 7.5, 30.5, 30.5];
        let xo_pm = [-179.5, 179.5, -179.5, 179.5];
        let (fo_pm, ier_pm) = drcm2points(
            1, nyi, nxi, &yi_pm, &xi_pm, &fi_pm, 4, &yo_pm, &xo_pm, sent, 0, 1, 1,
        )
        .unwrap();
        assert_eq!(ier_pm, 0);
        for pt in 0..4 {
            let exp =
                brute_force_pass3_reference(1, &yi_pm, &xi_pm, &fi_pm, yo_pm[pt], xo_pm[pt], sent);
            assert_ne!(
                exp[0], sent,
                "expected valid wrap-around neighbors at pt={pt}"
            );
            assert_close_or_xmsg(fo_pm[pt], exp[0], sent, &format!("pm180 pt={pt}"));
        }

        // Case B: [0, 360] longitude convention, targets at 0.5 and 359.5
        let mut xi_360 = Vec::with_capacity(plane);
        let mut yi_360 = Vec::with_capacity(plane);
        let mut fi_360 = Vec::with_capacity(plane);
        for iy in 0..nyi {
            for ix in 0..nxi {
                let lon = 2.5 + ix as f64 * 5.0; // [2.5, 357.5]
                let lat = 10.0 + iy as f64 * 2.0;
                xi_360.push(lon);
                yi_360.push(lat);
                fi_360.push((lon * RADIANS_PER_DEGREE).sin() * 10.0 + lat);
            }
        }
        let yo_360 = [7.5, 7.5, 30.5, 30.5];
        let xo_360 = [0.5, 359.5, 0.5, 359.5];
        let (fo_360, ier_360) = drcm2points(
            1, nyi, nxi, &yi_360, &xi_360, &fi_360, 4, &yo_360, &xo_360, sent, 0, 1, 1,
        )
        .unwrap();
        assert_eq!(ier_360, 0);
        for pt in 0..4 {
            let exp = brute_force_pass3_reference(
                1, &yi_360, &xi_360, &fi_360, yo_360[pt], xo_360[pt], sent,
            );
            assert_ne!(
                exp[0], sent,
                "expected valid 0/360 wrap neighbors at pt={pt}"
            );
            assert_close_or_xmsg(fo_360[pt], exp[0], sent, &format!("deg360 pt={pt}"));
        }
    }

    #[test]
    fn pass3_polar_caps_and_non_monotonic_curvilinear_match_bruteforce() {
        let sent = -999.0_f64;

        // Polar cap test (North & South poles, |yo| >= 85)
        let nxi = 36usize;
        let nyi = 6usize;
        let plane = nxi * nyi;
        for sign in [1.0_f64, -1.0_f64] {
            let mut xi = Vec::with_capacity(plane);
            let mut yi = Vec::with_capacity(plane);
            let mut fi = Vec::with_capacity(plane);
            for iy in 0..nyi {
                for ix in 0..nxi {
                    let lon = -175.0 + ix as f64 * 10.0;
                    let lat = sign * (82.0 + iy as f64 * 1.2); // 82.0 .. 88.0 (or -82 .. -88)
                    xi.push(lon);
                    yi.push(lat);
                    fi.push(lat + 0.05 * lon);
                }
            }
            // Targets poleward of grid (|yo| = 89.2, 85.5 with missing hole) -> Pass 3
            let yo = [sign * 89.2, sign * 89.8];
            let xo = [15.0, -140.0];
            let (fo, ier) =
                drcm2points(1, nyi, nxi, &yi, &xi, &fi, 2, &yo, &xo, sent, 0, 1, 1).unwrap();
            assert_eq!(ier, 0);
            for pt in 0..2 {
                let exp = brute_force_pass3_reference(1, &yi, &xi, &fi, yo[pt], xo[pt], sent);
                assert_ne!(exp[0], sent);
                assert_close_or_xmsg(fo[pt], exp[0], sent, &format!("polar sign={sign} pt={pt}"));
            }
        }

        // Non-monotonic curvilinear grid (forces CurvCellBins + Pass 3 on missing hole)
        let nm_x = 16usize;
        let nm_y = 14usize;
        let nm_plane = nm_x * nm_y;
        let mut xi = Vec::with_capacity(nm_plane);
        let mut yi = Vec::with_capacity(nm_plane);
        let mut fi = Vec::with_capacity(nm_plane);
        for iy in 0..nm_y {
            for ix in 0..nm_x {
                // Deliberately reverse & warp coordinates so grid is non-monotonic.
                let lon = 140.0 - ix as f64 * 1.4 + 0.8 * (iy as f64 * 0.5).sin();
                let lat = 45.0 - iy as f64 * 1.2 + 0.7 * (ix as f64 * 0.4).cos();
                xi.push(lon);
                yi.push(lat);
                let in_hole = (4..=9).contains(&iy) && (5..=10).contains(&ix);
                fi.push(if in_hole { sent } else { 2.0 * lat - 0.3 * lon });
            }
        }
        // Targets inside missing hole and just outside boundary
        let yo = [37.0, 27.0, 47.0];
        let xo = [130.0, 132.0, 135.0];
        let (fo, ier) =
            drcm2points(1, nm_y, nm_x, &yi, &xi, &fi, 3, &yo, &xo, sent, 0, 1, 1).unwrap();
        assert_eq!(ier, 0);
        for pt in 0..3 {
            let exp = brute_force_pass3_reference(1, &yi, &xi, &fi, yo[pt], xo[pt], sent);
            assert_ne!(exp[0], sent);
            assert_close_or_xmsg(fo[pt], exp[0], sent, &format!("nonmono pt={pt}"));
        }
    }

    #[test]
    fn pass3_geodesic_evals_bounded_by_local_cap_density_not_nxi() {
        // Keep grid spacing constant (0.5 deg) while quadrupling grid longitude width `nxi`.
        let nyi = 40usize;
        let dlat = 5.0_f64;
        let sin_dlat = (dlat * RADIANS_PER_DEGREE).sin();
        let yo_n = 30.0_f64;
        let (sin_yo, cos_yo) = (yo_n * RADIANS_PER_DEGREE).sin_cos();

        let eval_for_nxi = |nxi: usize| -> (usize, usize) {
            let plane = nxi * nyi;
            let mut xi = Vec::with_capacity(plane);
            let mut yi = Vec::with_capacity(plane);
            for iy in 0..nyi {
                for ix in 0..nxi {
                    xi.push(10.0 + ix as f64 * 0.5);
                    yi.push(20.0 + iy as f64 * 0.5);
                }
            }
            let bbox = CurvSpatialBbox::from_coords(&xi, &yi);
            let bins = CurvPointBins::build(&xi, &yi, bbox);
            let src_sincos: Vec<(f64, f64)> = yi
                .iter()
                .map(|&y| (y * RADIANS_PER_DEGREE).sin_cos())
                .collect();
            let xo_n = 10.0 + (nxi as f64 * 0.5) * 0.5;
            let mut cands = Vec::new();
            let evals = bins.collect_cap_candidates(
                &xi,
                &yi,
                &src_sincos,
                xo_n,
                yo_n,
                sin_yo,
                cos_yo,
                dlat,
                sin_dlat,
                &mut cands,
            );
            (evals, cands.len())
        };

        let (evals_80, cands_80) = eval_for_nxi(80);
        let (evals_320, cands_320) = eval_for_nxi(320);

        // Both grids have identical local cap density around the midpoint target.
        assert_eq!(cands_80, cands_320);
        assert_eq!(
            evals_80, evals_320,
            "geodesic evals must not scale with nxi: nxi=80 -> {evals_80}, nxi=320 -> {evals_320}"
        );
        // Full latitude-band scan on nxi=320 would evaluate 21 * 320 = 6,720 points.
        assert!(
            evals_320 < 1_000,
            "expected local-cap bounded evals (< 1000), got {evals_320}"
        );
    }

    fn brute_force_drcm2rgrid_reference(
        ngrd: usize,
        nyi: usize,
        nxi: usize,
        yi: &[f64],
        xi: &[f64],
        fi: &[f64],
        nyo: usize,
        yo: &[f64],
        nxo: usize,
        xo: &[f64],
        xmsg: f64,
        ncrit: i32,
    ) -> Vec<f64> {
        let k = 2usize;
        let ncrit_use = ncrit.clamp(1, 4);
        let eps = 1.0e-4_f64;
        let plane = nxi * nyi;
        let n_pts = nxo * nyo;
        let xmsg_is_nan = xmsg.is_nan();
        let src_sincos: Vec<(f64, f64)> = yi
            .iter()
            .map(|&y| (y * RADIANS_PER_DEGREE).sin_cos())
            .collect();
        let mut fo = vec![xmsg; n_pts * ngrd];

        for ny in 0..nyo {
            let yov = yo[ny];
            let (sin_yo, cos_yo) = (yov * RADIANS_PER_DEGREE).sin_cos();
            for nx in 0..nxo {
                let xov = xo[nx];
                let mut out_ng = vec![xmsg; ngrd];

                // Exact-match pass in ascending (iy, ix) order.
                'exact: for iy in 0..nyi {
                    let row = iy * nxi;
                    for ix in 0..nxi {
                        let xv = xi[row + ix];
                        let yv = yi[row + ix];
                        if xov >= xv - eps && xov <= xv + eps && yov >= yv - eps && yov <= yv + eps
                        {
                            let idx = row + ix;
                            for (ng, dst) in out_ng.iter_mut().enumerate() {
                                *dst = fi[ng * plane + idx];
                            }
                            break 'exact;
                        }
                    }
                }

                if contains_xmsg(&out_ng, xmsg, xmsg_is_nan) && nxi > k && nyi > k {
                    let mut hit = None;
                    'cell: for iy in 0..=(nyi - k - 1) {
                        let row = iy * nxi;
                        let row_k = (iy + k) * nxi;
                        for ix in 0..=(nxi - k - 1) {
                            let x0 = xi[row + ix];
                            let x1 = xi[row + ix + k];
                            let y0 = yi[row + ix];
                            let y1 = yi[row_k + ix];
                            if xov >= x0 && xov <= x1 && yov >= y0 && yov <= y1 {
                                hit = Some((ix, iy));
                                break 'cell;
                            }
                        }
                    }
                    if let Some((ix_hit, iy_hit)) = hit {
                        interpolate_curv_cell_point_precomp(
                            fi,
                            xi,
                            yi,
                            &src_sincos,
                            nxi,
                            plane,
                            xov,
                            yov,
                            sin_yo,
                            cos_yo,
                            ix_hit,
                            iy_hit,
                            k,
                            xmsg,
                            ncrit_use,
                            &mut out_ng,
                        );
                    }
                }

                let pt = ny * nxo + nx;
                for ng in 0..ngrd {
                    fo[ng * n_pts + pt] = out_ng[ng];
                }
            }
        }

        for row in fo.chunks_mut(nxo) {
            dlinmsg_interior_short_gaps(row, xmsg);
        }
        fo
    }

    #[test]
    fn curv_cell_bins_scales_adaptively_and_handles_degenerate_grids() {
        let build_rect = |nxi: usize, nyi: usize| -> CurvCellBins {
            let mut xi = Vec::with_capacity(nxi * nyi);
            let mut yi = Vec::with_capacity(nxi * nyi);
            for iy in 0..nyi {
                for ix in 0..nxi {
                    xi.push(ix as f64);
                    yi.push(iy as f64);
                }
            }
            let bbox = CurvSpatialBbox::from_coords(&xi, &yi);
            CurvCellBins::build(&xi, &yi, nxi, nyi, 2, bbox)
        };

        assert_eq!(build_rect(20, 20).nbins, 16);
        assert_eq!(build_rect(100, 100).nbins, 32);
        assert_eq!(build_rect(200, 200).nbins, 64);
        assert_eq!(build_rect(520, 520).nbins, 128);

        // Degenerate zero-span grid (inv_dx == 0.0) and NaN coordinates must not panic.
        let nxi = 6usize;
        let nyi = 6usize;
        let mut xi = vec![10.0_f64; nxi * nyi];
        let mut yi = Vec::with_capacity(nxi * nyi);
        for iy in 0..nyi {
            for _ in 0..nxi {
                yi.push(20.0 + iy as f64);
            }
        }
        xi[2 * nxi + 2] = f64::NAN;
        let bbox = CurvSpatialBbox::from_coords(&xi, &yi);
        let bins = CurvCellBins::build(&xi, &yi, nxi, nyi, 2, bbox);
        assert_eq!(bins.inv_dx, 0.0);
        assert!(bins.inv_dy > 0.0);
        assert_eq!(bins.find_cell(10.0, 22.5), Some((0, 1)));
        assert_eq!(bins.find_cell(f64::NAN, 22.5), None);
        assert_eq!(bins.find_cell(11.0, 22.5), None);

        // Degenerate grid smaller than stride k returns empty bins safely.
        let small = build_rect(2, 2);
        assert_eq!(small.nbins, 16);
        assert!(small.entries.is_empty());
        assert_eq!(small.find_cell(0.5, 0.5), None);
    }

    #[test]
    fn stride_candidates_monotonic_matches_earliest_candidate() {
        let x: Vec<f64> = (0..40).map(|i| -10.0 + i as f64 * 0.75).collect();
        let vals_inc: Vec<f64> = (-2..55).map(|i| -10.5 + i as f64 * 0.55).collect();
        let vals_dec: Vec<f64> = vals_inc.iter().rev().copied().collect();

        let got_inc = build_stride_candidates_monotonic(&x, &vals_inc, 2, true);
        let got_dec = build_stride_candidates_monotonic(&x, &vals_dec, 2, false);

        for (i, &v) in vals_inc.iter().enumerate() {
            assert_eq!(got_inc[i], earliest_stride_candidate(&x, v, 2));
        }
        for (i, &v) in vals_dec.iter().enumerate() {
            assert_eq!(got_dec[i], earliest_stride_candidate(&x, v, 2));
        }
    }

    #[test]
    fn drcm2rgrid_descending_axes_match_ascending_and_bruteforce() {
        let nxi = 40usize;
        let nyi = 35usize;
        let xmsg = -999.0_f64;
        let mut xi = Vec::with_capacity(nxi * nyi);
        let mut yi = Vec::with_capacity(nxi * nyi);
        for iy in 0..nyi {
            for ix in 0..nxi {
                let lon = 100.0 + ix as f64 * 0.5 + 0.08 * (iy as f64 * 0.2).sin();
                let lat = 15.0 + iy as f64 * 0.5 + 0.06 * (ix as f64 * 0.15).cos();
                xi.push(lon);
                yi.push(lat);
            }
        }

        let nxo = 32usize;
        let nyo = 28usize;
        let xo_asc: Vec<f64> = (0..nxo).map(|i| 99.5 + i as f64 * 0.65).collect();
        let yo_asc: Vec<f64> = (0..nyo).map(|j| 14.5 + j as f64 * 0.65).collect();
        let xo_dec: Vec<f64> = xo_asc.iter().rev().copied().collect();
        let yo_dec: Vec<f64> = yo_asc.iter().rev().copied().collect();

        // Exercise ngrd = 1, ngrd <= 32, and ngrd > 32 code paths.
        for ngrd in [1usize, 3usize, 35usize] {
            let plane = nxi * nyi;
            let mut fi = vec![0.0_f64; plane * ngrd];
            for ng in 0..ngrd {
                for iy in 0..nyi {
                    for ix in 0..nxi {
                        let idx = iy * nxi + ix;
                        let in_hole = (12..=15).contains(&iy) && (14..=18).contains(&ix);
                        fi[ng * plane + idx] = if in_hole {
                            xmsg
                        } else {
                            (xi[idx] * 0.05).sin() + (yi[idx] * 0.07).cos() + ng as f64 * 0.5
                        };
                    }
                }
            }

            let (fo_asc, ier_asc) = drcm2rgrid(
                ngrd, nyi, nxi, &yi, &xi, &fi, nyo, &yo_asc, nxo, &xo_asc, xmsg, 1, 0,
            )
            .unwrap();
            let (fo_ydec, ier_ydec) = drcm2rgrid(
                ngrd, nyi, nxi, &yi, &xi, &fi, nyo, &yo_dec, nxo, &xo_asc, xmsg, 1, 0,
            )
            .unwrap();
            let (fo_both_dec, ier_both_dec) = drcm2rgrid(
                ngrd, nyi, nxi, &yi, &xi, &fi, nyo, &yo_dec, nxo, &xo_dec, xmsg, 1, 0,
            )
            .unwrap();
            assert_eq!(ier_asc, 0);
            assert_eq!(ier_ydec, 0);
            assert_eq!(ier_both_dec, 0);

            // Descending yo must match ascending output flipped along ny.
            let n_pts = nxo * nyo;
            for ng in 0..ngrd {
                for ny in 0..nyo {
                    let ny_asc = nyo - 1 - ny;
                    for nx in 0..nxo {
                        let got = fo_ydec[ng * n_pts + ny * nxo + nx];
                        let exp = fo_asc[ng * n_pts + ny_asc * nxo + nx];
                        assert_close_or_xmsg(
                            got,
                            exp,
                            xmsg,
                            &format!("ydec ngrd={ngrd} ng={ng} ny={ny} nx={nx}"),
                        );
                    }
                }
            }

            // Both axes descending must match brute-force reference identically.
            if ngrd <= 3 {
                let ref_both_dec = brute_force_drcm2rgrid_reference(
                    ngrd, nyi, nxi, &yi, &xi, &fi, nyo, &yo_dec, nxo, &xo_dec, xmsg, 1,
                );
                for i in 0..fo_both_dec.len() {
                    assert_close_or_xmsg(
                        fo_both_dec[i],
                        ref_both_dec[i],
                        xmsg,
                        &format!("both_dec ngrd={ngrd} idx={i}"),
                    );
                }
            }
        }
    }

    #[test]
    fn drcm2rgrid_rotated_12deg_matches_bruteforce_ascending_and_descending() {
        let nxi = 60usize;
        let nyi = 60usize;
        let plane = nxi * nyi;
        let xmsg = -999.0_f64;
        let theta = 12.0_f64.to_radians();
        let (sin_t, cos_t) = theta.sin_cos();

        let mut xi = Vec::with_capacity(plane);
        let mut yi = Vec::with_capacity(plane);
        let mut fi = Vec::with_capacity(plane);
        for iy in 0..nyi {
            for ix in 0..nxi {
                let u = ix as f64 * 0.4;
                let v = iy as f64 * 0.4;
                let lon = 100.0 + u * cos_t - v * sin_t;
                let lat = 20.0 + u * sin_t + v * cos_t;
                xi.push(lon);
                yi.push(lat);
                let in_hole = (24..=28).contains(&iy) && (22..=26).contains(&ix);
                fi.push(if in_hole {
                    xmsg
                } else {
                    2.5 * lon - 1.3 * lat + (lon * 0.1).sin() * (lat * 0.1).cos()
                });
            }
        }

        let nxo = 48usize;
        let nyo = 48usize;
        let xo_asc: Vec<f64> = (0..nxo).map(|i| 94.0 + i as f64 * 0.65).collect();
        let xo_dec: Vec<f64> = xo_asc.iter().rev().copied().collect();
        let yo_asc: Vec<f64> = (0..nyo).map(|j| 19.0 + j as f64 * 0.65).collect();
        let yo_dec: Vec<f64> = yo_asc.iter().rev().copied().collect();

        for (label, xo, yo) in [
            ("rot12_asc", &xo_asc, &yo_asc),
            ("rot12_ydec", &xo_asc, &yo_dec),
            ("rot12_xydec", &xo_dec, &yo_dec),
        ] {
            let (got, ier) =
                drcm2rgrid(1, nyi, nxi, &yi, &xi, &fi, nyo, yo, nxo, xo, xmsg, 1, 0).unwrap();
            assert_eq!(ier, 0);
            let expected = brute_force_drcm2rgrid_reference(
                1, nyi, nxi, &yi, &xi, &fi, nyo, yo, nxo, xo, xmsg, 1,
            );
            let mut valid_count = 0usize;
            for i in 0..got.len() {
                if expected[i] != xmsg {
                    valid_count += 1;
                }
                assert_close_or_xmsg(got[i], expected[i], xmsg, &format!("{label} idx={i}"));
            }
            assert!(
                valid_count > (nxo * nyo) / 2,
                "{label}: expected majority valid interior points, got {valid_count}"
            );
        }
    }
}
