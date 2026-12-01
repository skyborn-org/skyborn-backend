//! Curvilinear <-> rectilinear / point interpolation and spherical geodesy kernels.
//!
//! Preserves 100% numerical, tie-breaking, and sentinel-handling parity with legacy
//! `rcm_geodesy.f90`, `rcm2points.f90`, `rcm2rgrid.f90`, and `linmsg_dp.f90`.

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Minimum target point count before trig-heavy RCM kernels enable Rayon parallelism.
pub const RCM_PAR_POINTS_THRESHOLD: usize = 256;

const RADIANS_PER_DEGREE: f64 = 0.01745329238474369;
const GEODESIC_UNITS: [f64; 5] = [1.0, 57.29577995691645, 6371220.0, 6371.2200, 0.0];

/// Wrapper allowing parallel disjoint writes across `(ng, pt) -> ng * n_pts + pt`.
#[derive(Clone, Copy)]
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Callers partition target point index `pt` disjointly across tasks, and
// `(ng, pt) -> ng * n_pts + pt` maps distinct `pt` to distinct offsets.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Same disjoint-index invariant as `Send`.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> DisjointMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset` is in bounds and disjoint across concurrent threads.
    #[inline(always)]
    unsafe fn write_at(self, offset: usize, val: T) {
        *self.0.add(offset) = val;
    }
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

    let rlat2r = rlat2 * RADIANS_PER_DEGREE;
    let dlonr = (rlon1 - rlon2)
        .abs()
        .min((360.0 - rlon1 + rlon2).abs())
        .min((360.0 - rlon2 + rlon1).abs())
        * RADIANS_PER_DEGREE;

    let (sin2, cos2) = rlat2r.sin_cos();
    let (sin_dl, cos_dl) = dlonr.sin_cos();

    let y = ((cos2 * sin_dl).powi(2) + (cos1 * sin2 - sin1 * cos2 * cos_dl).powi(2)).sqrt();
    let x = sin1 * sin2 + cos1 * cos2 * cos_dl;
    let unit = GEODESIC_UNITS.get(iu.saturating_sub(1)).copied().unwrap_or(0.0);
    y.atan2(x) * unit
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

/// Fill interior missing runs of length 1 or 2 along a 1D row in place,
/// matching `dlinmsg_interior_short_gaps` in `linmsg_dp.f90`.
#[inline]
pub fn dlinmsg_interior_short_gaps(x: &mut [f64], xmsg: f64) {
    let npts = x.len();
    if npts <= 2 {
        return;
    }

    let mut n = 1usize;
    while n <= npts - 2 {
        if x[n] != xmsg {
            n += 1;
            continue;
        }

        let gap_start = n;
        while n < npts && x[n] == xmsg {
            n += 1;
        }

        let gap_len = n - gap_start;
        if n >= npts || gap_len > 2 {
            continue;
        }
        if x[gap_start - 1] == xmsg || x[n] == xmsg {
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

fn build_stride_candidates_increasing(x: &[f64], values: &[f64], stride: usize) -> Vec<usize> {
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

#[inline]
fn find_curv_cell_full(
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    nyi: usize,
    xo: f64,
    yo: f64,
    k: usize,
) -> Option<(usize, usize)> {
    if nxi <= k || nyi <= k {
        return None;
    }
    for iy in 0..=(nyi - k - 1) {
        let row = iy * nxi;
        let row_k = (iy + k) * nxi;
        for ix in 0..=(nxi - k - 1) {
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

#[inline]
fn find_exact_curv_full(
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    nyi: usize,
    xo: f64,
    yo: f64,
    eps: f64,
) -> Option<(usize, usize)> {
    for iy in 0..nyi {
        let row = iy * nxi;
        for ix in 0..nxi {
            let xv = xi[row + ix];
            let yv = yi[row + ix];
            if xo >= xv - eps && xo <= xv + eps && yo >= yv - eps && yo <= yv + eps {
                return Some((ix, iy));
            }
        }
    }
    None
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
        fo.fill(xmsg);
        return Ok(1);
    }
    if ngrd == 0 {
        return Ok(0);
    }

    let k = if kval <= 0 { 1usize } else { kval as usize };
    let plane = nxi * nyi;

    let mut row_min_lat = vec![0.0_f64; nyi];
    let mut row_max_lat = vec![0.0_f64; nyi];
    for iy in 0..nyi {
        let row = &yi[iy * nxi..(iy + 1) * nxi];
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for &v in row {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        row_min_lat[iy] = mn;
        row_max_lat[iy] = mx;
    }

    let mut col_min_lon = vec![0.0_f64; nxi];
    let mut col_max_lon = vec![0.0_f64; nxi];
    for ix in 0..nxi {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for iy in 0..nyi {
            let v = xi[iy * nxi + ix];
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        col_min_lon[ix] = mn;
        col_max_lon[ix] = mx;
    }

    let chklat: Vec<f64> = (0..nyi).map(|iy| yi[iy * nxi]).collect();
    let chklon: Vec<f64> = xi[..nxi].to_vec();
    let use_fast_path =
        nxi > k && nyi > k && is_strictly_increasing(&chklon) && is_strictly_increasing(&chklat);

    let rearth = 6371.0_f64;
    let dlat = 5.0_f64;
    let pi = 4.0_f64 * 1.0_f64.atan();
    let dkm = dlat * (2.0 * pi * rearth) / 360.0;

    let solve_point = |nxy: usize, out_ng: &mut [f64]| {
        out_ng.fill(xmsg);
        let xo_n = xo[nxy];
        let yo_n = yo[nxy];

        // Pass 1: Exact-match pass
        'exact_outer: for iy in 0..nyi {
            if yo_n >= row_min_lat[iy] && yo_n <= row_max_lat[iy] {
                let row = iy * nxi;
                for ix in 0..nxi {
                    if xo_n >= col_min_lon[ix]
                        && xo_n <= col_max_lon[ix]
                        && xo_n == xi[row + ix]
                        && yo_n == yi[row + ix]
                    {
                        for (ng, dst) in out_ng.iter_mut().enumerate() {
                            *dst = fi[ng * plane + row + ix];
                        }
                        break 'exact_outer;
                    }
                }
            }
        }

        if !out_ng.contains(&xmsg) {
            return;
        }

        // Pass 2: Local cell pass
        let cell = if use_fast_path {
            let ix_guess = earliest_stride_candidate(&chklon, xo_n, k);
            let iy_guess = earliest_stride_candidate(&chklat, yo_n, k);
            let ix_lo = (ix_guess as isize - 1).max(0);
            let ix_hi = (ix_guess as isize + 2).min((nxi - k - 1) as isize);
            let iy_lo = (iy_guess as isize - 1).max(0);
            let iy_hi = (iy_guess as isize + 2).min((nyi - k - 1) as isize);
            find_curv_cell_local(xi, yi, nxi, xo_n, yo_n, ix_lo, ix_hi, iy_lo, iy_hi, k)
                .or_else(|| find_curv_cell_full(xi, yi, nxi, nyi, xo_n, yo_n, k))
        } else {
            find_curv_cell_full(xi, yi, nxi, nyi, xo_n, yo_n, k)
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
                let d11 = dgcdist_core_precomp(yo_n, xo_n, sin_yo, cos_yo, yi[idx11], xi[idx11], 2);
                let d21 = dgcdist_core_precomp(yo_n, xo_n, sin_yo, cos_yo, yi[idx21], xi[idx21], 2);
                let d12 = dgcdist_core_precomp(yo_n, xo_n, sin_yo, cos_yo, yi[idx12], xi[idx12], 2);
                let d22 = dgcdist_core_precomp(yo_n, xo_n, sin_yo, cos_yo, yi[idx22], xi[idx22], 2);
                (
                    (1.0 / d11).powi(2),
                    (1.0 / d21).powi(2),
                    (1.0 / d12).powi(2),
                    (1.0 / d22).powi(2),
                )
            };

            for (ng, dst) in out_ng.iter_mut().enumerate() {
                if *dst != xmsg {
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
                    if fv != xmsg {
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

        if !out_ng.contains(&xmsg) {
            return;
        }

        // Pass 3: Fixed-radius inverse-distance fallback
        let y_lower = yo_n - dlat;
        let y_upper = yo_n + dlat;
        let mut cands: Vec<(usize, f64)> = Vec::new();
        for iy in 0..nyi {
            if row_max_lat[iy] >= y_lower && row_min_lat[iy] <= y_upper {
                let row = iy * nxi;
                for ix in 0..nxi {
                    let yv = yi[row + ix];
                    if yv >= y_lower && yv <= y_upper {
                        let dist =
                            dgcdist_core_precomp(yo_n, xo_n, sin_yo, cos_yo, yv, xi[row + ix], 2);
                        if dist <= dkm && dist > 0.0 {
                            cands.push((row + ix, 1.0 / (dist * dist)));
                        }
                    }
                }
            }
        }

        if !cands.is_empty() {
            for (ng, dst) in out_ng.iter_mut().enumerate() {
                if *dst != xmsg {
                    continue;
                }
                let base = ng * plane;
                let mut sumf = 0.0_f64;
                let mut sumw = 0.0_f64;
                for &(idx, wv) in &cands {
                    let fv = fi[base + idx];
                    if fv != xmsg {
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
            fo.par_chunks_mut(1)
                .enumerate()
                .for_each(|(nxy, s)| solve_point(nxy, s));
        } else {
            for (nxy, s) in fo.chunks_mut(1).enumerate() {
                solve_point(nxy, s);
            }
        }
        return Ok(0);
    }

    if ngrd <= 32 {
        let fo_ptr = DisjointMutPtr(fo.as_mut_ptr());
        let run_pt = |nxy: usize| {
            let mut local = [0.0_f64; 32];
            let local_ng = &mut local[..ngrd];
            solve_point(nxy, local_ng);
            for (ng, &val) in local_ng.iter().enumerate() {
                // SAFETY: Each `nxy` writes only to `ng * nxyo + nxy`, disjoint across threads.
                unsafe {
                    fo_ptr.write_at(ng * nxyo + nxy, val);
                }
            }
        };
        if use_par {
            (0..nxyo).into_par_iter().for_each(run_pt);
        } else {
            for nxy in 0..nxyo {
                run_pt(nxy);
            }
        }
        return Ok(0);
    }

    let mut tmp = vec![xmsg; nxyo * ngrd];
    if use_par {
        tmp.par_chunks_mut(ngrd)
            .enumerate()
            .for_each(|(nxy, s)| solve_point(nxy, s));
    } else {
        for (nxy, s) in tmp.chunks_mut(ngrd).enumerate() {
            solve_point(nxy, s);
        }
    }

    for nxy in 0..nxyo {
        let src = &tmp[nxy * ngrd..(nxy + 1) * ngrd];
        for ng in 0..ngrd {
            fo[ng * nxyo + nxy] = src[ng];
        }
    }
    Ok(0)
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
fn interpolate_curv_cell_point(
    fi: &[f64],
    xi: &[f64],
    yi: &[f64],
    nxi: usize,
    plane: usize,
    xo: f64,
    yo: f64,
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

    let (sin_yo, cos_yo) = (yo * RADIANS_PER_DEGREE).sin_cos();
    let d11 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[idx11], xi[idx11], 2);
    let d21 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[idx21], xi[idx21], 2);
    let d12 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[idx12], xi[idx12], 2);
    let d22 = dgcdist_core_precomp(yo, xo, sin_yo, cos_yo, yi[idx22], xi[idx22], 2);

    let w11 = if d11 == 0.0 { f64::MAX } else { (1.0 / d11).powi(2) };
    let w21 = if d21 == 0.0 { f64::MAX } else { (1.0 / d21).powi(2) };
    let w12 = if d12 == 0.0 { f64::MAX } else { (1.0 / d12).powi(2) };
    let w22 = if d22 == 0.0 { f64::MAX } else { (1.0 / d22).powi(2) };

    for (ng, dst) in out.iter_mut().enumerate() {
        if *dst != xmsg {
            continue;
        }
        let base = ng * plane;
        let fw11 = fi[base + idx11];
        let fw21 = fi[base + idx21];
        let fw12 = fi[base + idx12];
        let fw22 = fi[base + idx22];

        if d11 == 0.0 && fw11 != xmsg {
            *dst = fw11;
            continue;
        }
        if d21 == 0.0 && fw21 != xmsg {
            *dst = fw21;
            continue;
        }
        if d12 == 0.0 && fw12 != xmsg {
            *dst = fw12;
            continue;
        }
        if d22 == 0.0 && fw22 != xmsg {
            *dst = fw22;
            continue;
        }

        let mut nw = 0i32;
        let mut sumf = 0.0_f64;
        let mut sumw = 0.0_f64;
        for &(fv, wv) in &[(fw11, w11), (fw21, w21), (fw12, w12), (fw22, w22)] {
            if fv != xmsg {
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
    _opt: i32,
    fo: &mut [f64],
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
        fo.fill(xmsg);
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
    let use_fast_path = is_strictly_increasing(x_ref)
        && is_strictly_increasing(&y_ref)
        && is_strictly_increasing(xo)
        && is_strictly_increasing(yo);

    let (x_exact_lo, x_exact_hi, x_cell_lo, x_cell_hi, y_exact_lo, y_exact_hi, y_cell_lo, y_cell_hi) =
        if use_fast_path {
            let x_anchor = build_stride_candidates_increasing(x_ref, xo, k);
            let y_anchor = build_stride_candidates_increasing(&y_ref, yo, k);
            let xel: Vec<usize> = x_anchor.iter().map(|&a| a.saturating_sub(k)).collect();
            let xeh: Vec<usize> = x_anchor.iter().map(|&a| (a + 2 * k).min(nxi - 1)).collect();
            let xcl: Vec<isize> = x_anchor
                .iter()
                .map(|&a| (a as isize - 1).max(0))
                .collect();
            let xch: Vec<isize> = x_anchor
                .iter()
                .map(|&a| (a as isize + 2).min((nxi as isize) - (k as isize) - 1))
                .collect();

            let yel: Vec<usize> = y_anchor.iter().map(|&a| a.saturating_sub(k)).collect();
            let yeh: Vec<usize> = y_anchor.iter().map(|&a| (a + 2 * k).min(nyi - 1)).collect();
            let ycl: Vec<isize> = y_anchor
                .iter()
                .map(|&a| (a as isize - 1).max(0))
                .collect();
            let ych: Vec<isize> = y_anchor
                .iter()
                .map(|&a| (a as isize + 2).min((nyi as isize) - (k as isize) - 1))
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

    let solve_point = |nx: usize, ny: usize, out_ng: &mut [f64]| {
        out_ng.fill(xmsg);
        let xov = xo[nx];
        let yov = yo[ny];

        let mut exact_found = false;
        if use_fast_path {
            if let Some((ix_hit, iy_hit)) = find_exact_curv_local(
                xi,
                yi,
                nxi,
                xov,
                yov,
                eps,
                x_exact_lo[nx],
                x_exact_hi[nx],
                y_exact_lo[ny],
                y_exact_hi[ny],
            ) {
                exact_found = true;
                let idx = iy_hit * nxi + ix_hit;
                for (ng, dst) in out_ng.iter_mut().enumerate() {
                    *dst = fi[ng * plane + idx];
                }
                if !out_ng.contains(&xmsg) {
                    return;
                }
            }
        }

        let mut cell_hit = if use_fast_path {
            find_curv_cell_local(
                xi,
                yi,
                nxi,
                xov,
                yov,
                x_cell_lo[nx],
                x_cell_hi[nx],
                y_cell_lo[ny],
                y_cell_hi[ny],
                k,
            )
        } else {
            None
        };

        if cell_hit.is_none() {
            if !exact_found {
                if let Some((ix_hit, iy_hit)) =
                    find_exact_curv_full(xi, yi, nxi, nyi, xov, yov, eps)
                {
                    let idx = iy_hit * nxi + ix_hit;
                    for (ng, dst) in out_ng.iter_mut().enumerate() {
                        *dst = fi[ng * plane + idx];
                    }
                    if !out_ng.contains(&xmsg) {
                        return;
                    }
                }
            }
            cell_hit = find_curv_cell_full(xi, yi, nxi, nyi, xov, yov, k);
        }

        if let Some((ix_hit, iy_hit)) = cell_hit {
            interpolate_curv_cell_point(
                fi, xi, yi, nxi, plane, xov, yov, ix_hit, iy_hit, k, xmsg, ncrit_use, out_ng,
            );
        }
    };

    let n_pts = nxo * nyo;
    let use_par = n_pts >= RCM_PAR_POINTS_THRESHOLD
        || n_pts * ngrd >= PAR_WORK_THRESHOLD
        || (!use_fast_path && n_pts * plane >= PAR_WORK_THRESHOLD);

    if ngrd == 1 {
        if use_par {
            fo.par_chunks_mut(nxo).enumerate().for_each(|(ny, row)| {
                for (nx, cell) in row.iter_mut().enumerate() {
                    solve_point(nx, ny, std::slice::from_mut(cell));
                }
            });
        } else {
            for (ny, row) in fo.chunks_mut(nxo).enumerate() {
                for (nx, cell) in row.iter_mut().enumerate() {
                    solve_point(nx, ny, std::slice::from_mut(cell));
                }
            }
        }
    } else if ngrd <= 32 {
        let fo_ptr = DisjointMutPtr(fo.as_mut_ptr());
        let run_pt = |pt: usize| {
            let ny = pt / nxo;
            let nx = pt % nxo;
            let mut local = [0.0_f64; 32];
            let local_ng = &mut local[..ngrd];
            solve_point(nx, ny, local_ng);
            for (ng, &val) in local_ng.iter().enumerate() {
                // SAFETY: Each `pt` writes only to `ng * n_pts + pt`, disjoint across threads.
                unsafe {
                    fo_ptr.write_at(ng * n_pts + pt, val);
                }
            }
        };
        if use_par {
            (0..n_pts).into_par_iter().for_each(run_pt);
        } else {
            for pt in 0..n_pts {
                run_pt(pt);
            }
        }
    } else {
        let mut tmp = vec![xmsg; n_pts * ngrd];
        if use_par {
            tmp.par_chunks_mut(ngrd).enumerate().for_each(|(pt, out_ng)| {
                let ny = pt / nxo;
                let nx = pt % nxo;
                solve_point(nx, ny, out_ng);
            });
        } else {
            for (pt, out_ng) in tmp.chunks_mut(ngrd).enumerate() {
                let ny = pt / nxo;
                let nx = pt % nxo;
                solve_point(nx, ny, out_ng);
            }
        }
        for ny in 0..nyo {
            for nx in 0..nxo {
                let pt = ny * nxo + nx;
                let src = &tmp[pt * ngrd..(pt + 1) * ngrd];
                for ng in 0..ngrd {
                    fo[ng * n_pts + pt] = src[ng];
                }
            }
        }
    }

    // Row cleanup pass (`fill_missing_rows`): each `fo[:, ny, ng]` row of length `nxo` is contiguous.
    if n_pts * ngrd >= PAR_WORK_THRESHOLD {
        fo.par_chunks_mut(nxo)
            .for_each(|row| dlinmsg_interior_short_gaps(row, xmsg));
    } else {
        for row in fo.chunks_mut(nxo) {
            dlinmsg_interior_short_gaps(row, xmsg);
        }
    }

    Ok(0)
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

    for (ng, dst) in out.iter_mut().enumerate() {
        if *dst != xmsg {
            continue;
        }
        let base = ng * plane;
        let fw11 = fi[base + idx11];
        let fw21 = fi[base + idx21];
        let fw12 = fi[base + idx12];
        let fw22 = fi[base + idx22];

        if fw11 != xmsg && fw21 != xmsg && fw12 != xmsg && fw22 != xmsg {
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
                if d11 == 0.0 { f64::MAX } else { (1.0 / d11).powi(2) },
                if d21 == 0.0 { f64::MAX } else { (1.0 / d21).powi(2) },
                if d12 == 0.0 { f64::MAX } else { (1.0 / d12).powi(2) },
                if d22 == 0.0 { f64::MAX } else { (1.0 / d22).powi(2) },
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
            if fv != xmsg {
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
    _opt: i32,
    fo: &mut [f64],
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
        fo.fill(xmsg);
        return Ok(1);
    }
    if ngrd == 0 {
        return Ok(0);
    }

    let eps = 1.0e-3_f64;
    let plane = nxi * nyi;
    let use_fast_path = is_strictly_increasing(xi) && is_strictly_increasing(yi);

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
                if !out_ng.contains(&xmsg) {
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
                    if !out_ng.contains(&xmsg) {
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
            fo.par_chunks_mut(1)
                .enumerate()
                .for_each(|(pt, slice)| solve_point(pt, slice));
        } else {
            for (pt, slice) in fo.chunks_mut(1).enumerate() {
                solve_point(pt, slice);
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
                    fo_ptr.write_at(ng * n_pts + pt, val);
                }
            }
        };
        if use_par {
            (0..n_pts).into_par_iter().for_each(run_pt);
        } else {
            for pt in 0..n_pts {
                run_pt(pt);
            }
        }
        return Ok(0);
    }

    let mut tmp = vec![xmsg; n_pts * ngrd];
    if use_par {
        tmp.par_chunks_mut(ngrd)
            .enumerate()
            .for_each(|(pt, out_ng)| solve_point(pt, out_ng));
    } else {
        for (pt, out_ng) in tmp.chunks_mut(ngrd).enumerate() {
            solve_point(pt, out_ng);
        }
    }

    for pt in 0..n_pts {
        let src = &tmp[pt * ngrd..(pt + 1) * ngrd];
        for ng in 0..ngrd {
            fo[ng * n_pts + pt] = src[ng];
        }
    }
    Ok(0)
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
        let mut row = [xmsg, 2.0, xmsg, 4.0, xmsg, xmsg, 7.0, xmsg, xmsg, xmsg, 10.0, xmsg];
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
        let (fo_c, ier_c) =
            drgrid2rcm(1, 4, 4, &yi_1d, &xi_1d, &fi_r, nyi, nxi, &yi, &xi, -99.0, 1, 1).unwrap();
        assert_eq!(ier_c, 0);
        // Interior curvilinear point (ix=1, iy=1) -> (101, 21)
        let val = fo_c[1 * nxi + 1];
        assert!((val - (2.0 * 101.0 - 3.0 * 21.0)).abs() < 1e-12);
    }
}
