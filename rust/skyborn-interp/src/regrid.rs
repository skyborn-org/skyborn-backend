//! Pure-Rust rectilinear grid regridding kernels (conservative, bilinear, nearest-neighbor).

use std::mem::MaybeUninit;

use skyborn_core::parallel::{
    par_for_each_any, par_for_each_index, par_for_each_init, par_for_each_range, DisjointChunksMut,
};
use skyborn_core::PAR_WORK_THRESHOLD;
use std::f64::consts::{FRAC_PI_2, PI};

trait F64OutSlot: Send + Sync {
    fn put(&mut self, val: f64);
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }
}

fn is_strictly_increasing(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite()) && values.windows(2).all(|w| w[1] > w[0])
}

fn validate_cell_bounds(
    bounds: &[f64],
    expected_centers: usize,
    label: &str,
) -> Result<(), String> {
    if bounds.len() != expected_centers + 1 {
        return Err(format!(
            "{label} bounds length ({}) must equal coordinate length + 1 ({})",
            bounds.len(),
            expected_centers + 1
        ));
    }
    if !is_strictly_increasing(bounds) {
        return Err(format!(
            "{label} cell bounds must be finite and strictly increasing"
        ));
    }
    Ok(())
}

fn infer_local_bounds(coords: &[f64], clip: Option<(f64, f64)>) -> Result<Vec<f64>, String> {
    let n = coords.len();
    if n == 0 {
        return Err("coordinate array must not be empty".to_string());
    }
    let mut bounds = Vec::with_capacity(n + 1);
    if n == 1 {
        if let Some((lo, hi)) = clip {
            bounds.push(lo);
            bounds.push(hi);
            return Ok(bounds);
        }
        return Err(
            "cannot infer non-periodic cell bounds for a single-point coordinate without explicit bounds"
                .to_string(),
        );
    }
    let mut lo = coords[0] - 0.5 * (coords[1] - coords[0]);
    let mut hi = coords[n - 1] + 0.5 * (coords[n - 1] - coords[n - 2]);
    if let Some((c_lo, c_hi)) = clip {
        lo = lo.clamp(c_lo, c_hi);
        hi = hi.clamp(c_lo, c_hi);
    }
    bounds.push(lo);
    for i in 1..n {
        let mut mid = 0.5 * (coords[i - 1] + coords[i]);
        if let Some((c_lo, c_hi)) = clip {
            mid = mid.clamp(c_lo, c_hi);
        }
        bounds.push(mid);
    }
    bounds.push(hi);
    Ok(bounds)
}

fn normalize_weight_rows(
    weights: &mut [f64],
    nrows: usize,
    ncols: usize,
    unmapped_to_nan: bool,
) -> Result<(), String> {
    if ncols == 0 {
        return Err("weight matrix must have at least one source column".to_string());
    }
    for i in 0..nrows {
        let row = &mut weights[i * ncols..(i + 1) * ncols];
        let row_sum: f64 = row.iter().copied().sum();
        if row_sum > 1e-15 {
            let inv = 1.0 / row_sum;
            for w in row.iter_mut() {
                *w *= inv;
            }
        } else if unmapped_to_nan {
            row.fill(0.0);
        } else {
            let uniform = 1.0 / (ncols as f64);
            row.fill(uniform);
        }
    }
    Ok(())
}

/// Area-conservative latitude weights `(ntgt, nsrc)` with optional explicit bounds,
/// local half-step edge inference clipped to `[-pi/2, pi/2]`, and `unmapped_to_nan` handling.
pub fn conservative_latitude_weights_with_options(
    src_lat: &[f64],
    tgt_lat: &[f64],
    src_bounds: Option<&[f64]>,
    tgt_bounds: Option<&[f64]>,
    unmapped_to_nan: bool,
    infer_local_bounds_flag: bool,
) -> Result<Vec<f64>, String> {
    let nsrc = src_lat.len();
    let ntgt = tgt_lat.len();
    if nsrc == 0 || ntgt == 0 {
        return Err("latitude coordinate arrays must not be empty".to_string());
    }
    if !is_strictly_increasing(src_lat) || !is_strictly_increasing(tgt_lat) {
        return Err(
            "conservative_latitude_weights requires strictly increasing coordinates".to_string(),
        );
    }

    let build_lat_bounds =
        |coords: &[f64], explicit: Option<&[f64]>, label: &str| -> Result<Vec<f64>, String> {
            if let Some(b) = explicit {
                validate_cell_bounds(b, coords.len(), label)?;
                return Ok(b.to_vec());
            }
            if infer_local_bounds_flag {
                return infer_local_bounds(coords, Some((-FRAC_PI_2, FRAC_PI_2)));
            }
            let n = coords.len();
            let mut b = Vec::with_capacity(n + 1);
            b.push(-FRAC_PI_2);
            for i in 1..n {
                b.push(0.5 * (coords[i - 1] + coords[i]));
            }
            b.push(FRAC_PI_2);
            Ok(b)
        };

    let sb = build_lat_bounds(src_lat, src_bounds, "source latitude")?;
    let tb = build_lat_bounds(tgt_lat, tgt_bounds, "target latitude")?;

    let mut weights = vec![0.0_f64; ntgt * nsrc];
    for itgt in 0..ntgt {
        let tb0 = tb[itgt];
        let tb1 = tb[itgt + 1];
        for isrc in 0..nsrc {
            let upper = tb1.min(sb[isrc + 1]);
            let lower = tb0.max(sb[isrc]);
            weights[itgt * nsrc + isrc] = if upper > lower {
                upper.sin() - lower.sin()
            } else {
                0.0
            };
        }
    }
    normalize_weight_rows(&mut weights, ntgt, nsrc, unmapped_to_nan)?;
    Ok(weights)
}

/// Area-conservative latitude weights `(ntgt, nsrc)` for strictly increasing latitudes (radians).
pub fn conservative_latitude_weights(src_lat: &[f64], tgt_lat: &[f64]) -> Result<Vec<f64>, String> {
    conservative_latitude_weights_with_options(src_lat, tgt_lat, None, None, false, false)
}

#[inline]
fn align_phase_with(mut x: f64, target: f64, period: f64) -> f64 {
    let half = 0.5 * period;
    if x > target + half {
        x -= period;
    }
    if x < target - half {
        x += period;
    }
    x
}

#[inline]
fn periodic_interval_overlap(tl: f64, tu: f64, sl: f64, su: f64, period: f64) -> f64 {
    let tw = tu - tl;
    let sw = su - sl;
    if tw <= 0.0 || sw <= 0.0 {
        return 0.0;
    }
    let tl_mod = tl.rem_euclid(period);
    let tu_mod = tl_mod + tw;
    let sl_mod = sl.rem_euclid(period);
    let su_mod = sl_mod + sw;
    let mut overlap = 0.0_f64;
    for shift in [-period, 0.0, period] {
        let upper = tu_mod.min(su_mod + shift);
        let lower = tl_mod.max(sl_mod + shift);
        if upper > lower {
            overlap += upper - lower;
        }
    }
    overlap
}

/// Area-conservative longitude weights `(ntgt, nsrc)` supporting explicit bounds,
/// periodic (`2*pi`) vs non-periodic regional overlap, and `unmapped_to_nan`.
pub fn conservative_longitude_weights_with_options(
    src_lon: &[f64],
    tgt_lon: &[f64],
    src_bounds: Option<&[f64]>,
    tgt_bounds: Option<&[f64]>,
    periodic: bool,
    unmapped_to_nan: bool,
) -> Result<Vec<f64>, String> {
    let nsrc = src_lon.len();
    let ntgt = tgt_lon.len();
    if nsrc == 0 || ntgt == 0 {
        return Err("longitude coordinate arrays must not be empty".to_string());
    }
    if !is_strictly_increasing(src_lon) || !is_strictly_increasing(tgt_lon) {
        return Err(
            "conservative_longitude_weights requires strictly increasing coordinates".to_string(),
        );
    }

    let mut weights = vec![0.0_f64; ntgt * nsrc];

    if !periodic {
        let sb = match src_bounds {
            Some(b) => {
                validate_cell_bounds(b, nsrc, "source longitude")?;
                b.to_vec()
            }
            None => infer_local_bounds(src_lon, None)?,
        };
        let tb = match tgt_bounds {
            Some(b) => {
                validate_cell_bounds(b, ntgt, "target longitude")?;
                b.to_vec()
            }
            None => infer_local_bounds(tgt_lon, None)?,
        };
        for itgt in 0..ntgt {
            let tl = tb[itgt];
            let tu = tb[itgt + 1];
            for isrc in 0..nsrc {
                let upper = tu.min(sb[isrc + 1]);
                let lower = tl.max(sb[isrc]);
                weights[itgt * nsrc + isrc] = if upper > lower { upper - lower } else { 0.0 };
            }
        }
        normalize_weight_rows(&mut weights, ntgt, nsrc, unmapped_to_nan)?;
        return Ok(weights);
    }

    let period = 2.0 * PI;
    let periodic_bounds = |vals: &[f64],
                           explicit: Option<&[f64]>,
                           label: &str|
     -> Result<(Vec<f64>, Vec<f64>), String> {
        if let Some(b) = explicit {
            validate_cell_bounds(b, vals.len(), label)?;
            let lower = b[..vals.len()].to_vec();
            let upper = b[1..].to_vec();
            return Ok((lower, upper));
        }
        let n = vals.len();
        if n == 1 {
            return Ok((vec![vals[0] - PI], vec![vals[0] + PI]));
        }
        let mods: Vec<f64> = vals.iter().map(|&v| v.rem_euclid(period)).collect();
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        for i in 0..n {
            let xp = align_phase_with(mods[(i + 1) % n], mods[i], period);
            let xm = align_phase_with(mods[(i + n - 1) % n], mods[i], period);
            upper.push(0.5 * (mods[i] + xp));
            lower.push(0.5 * (xm + mods[i]));
        }
        Ok((lower, upper))
    };

    let (src_lower, src_upper) = periodic_bounds(src_lon, src_bounds, "source longitude")?;
    let (tgt_lower, tgt_upper) = periodic_bounds(tgt_lon, tgt_bounds, "target longitude")?;

    let use_legacy_align = src_bounds.is_none() && tgt_bounds.is_none();
    for itgt in 0..ntgt {
        let tl = tgt_lower[itgt];
        let tu = tgt_upper[itgt];
        for isrc in 0..nsrc {
            weights[itgt * nsrc + isrc] = if use_legacy_align {
                let y0 = align_phase_with(src_lower[isrc], tl, period);
                let y1 = align_phase_with(src_upper[isrc], tl, period);
                let upper = tu.min(y1);
                let lower = tl.max(y0);
                let overlap = upper - lower;
                if overlap > 0.0 {
                    overlap
                } else {
                    0.0
                }
            } else {
                periodic_interval_overlap(tl, tu, src_lower[isrc], src_upper[isrc], period)
            };
        }
    }
    normalize_weight_rows(&mut weights, ntgt, nsrc, unmapped_to_nan)?;
    Ok(weights)
}

/// Area-conservative periodic longitude weights `(ntgt, nsrc)` for strictly increasing longitudes (radians).
pub fn conservative_longitude_weights(
    src_lon: &[f64],
    tgt_lon: &[f64],
) -> Result<Vec<f64>, String> {
    conservative_longitude_weights_with_options(src_lon, tgt_lon, None, None, true, false)
}

enum WeightPlan {
    Sparse {
        row_off: Vec<usize>,
        cols: Vec<usize>,
        vals: Vec<f64>,
        row_sums: Vec<f64>,
    },
    Dense {
        row_sums: Vec<f64>,
        lb: Vec<usize>,
        le: Vec<usize>,
        has_neg: bool,
    },
}

impl WeightPlan {
    fn build(weights: &[f64], nrows: usize, ncols: usize) -> Self {
        let mut nnz = 0usize;
        let mut row_sums = vec![0.0_f64; nrows];
        let mut has_neg = false;
        let mut lb = Vec::with_capacity(nrows);
        let mut le = Vec::with_capacity(nrows);
        for (i, row) in weights.chunks_exact(ncols).enumerate() {
            let mut s = ncols;
            let mut e = 0usize;
            for (j, &w) in row.iter().enumerate() {
                if w > 0.0 {
                    if s == ncols {
                        s = j;
                    }
                    e = j + 1;
                } else if w < 0.0 {
                    has_neg = true;
                }
            }
            if s == ncols {
                s = 0;
                e = ncols;
            }
            let mut sum = 0.0_f64;
            for &w in &row[s..e] {
                sum += w;
                if w != 0.0 {
                    nnz += 1;
                }
            }
            row_sums[i] = sum;
            lb.push(s);
            le.push(e);
        }

        // Use sparse CSR when nonzeros inside `[lb[i]..le[i])` are <= 30% of matrix entries.
        if nnz * 10 <= nrows * ncols * 3 {
            let mut row_off = Vec::with_capacity(nrows + 1);
            let mut cols = Vec::with_capacity(nnz);
            let mut vals = Vec::with_capacity(nnz);
            row_off.push(0);
            for (i, row) in weights.chunks_exact(ncols).enumerate() {
                let s = lb[i];
                let e = le[i];
                for (j, &w) in row.iter().enumerate().take(e).skip(s) {
                    if w != 0.0 {
                        cols.push(j);
                        vals.push(w);
                    }
                }
                row_off.push(cols.len());
            }
            Self::Sparse {
                row_off,
                cols,
                vals,
                row_sums,
            }
        } else {
            Self::Dense {
                row_sums,
                lb,
                le,
                has_neg,
            }
        }
    }
}

/// Pass 1 (no NaNs): `tmp_total[lon0..lon1, ntgt_lat] = field[lon0..lon1, nsrc_lat] * lat_weights^T`.
#[allow(clippy::too_many_arguments)]
fn pass1_nonan(
    field_rows: &[f64],
    lat_weights: &[f64],
    lat_plan: &WeightPlan,
    nsrc_lat: usize,
    ntgt_lat: usize,
    nlon_chunk: usize,
    tmp_total_rows: &mut [f64],
) {
    match lat_plan {
        WeightPlan::Sparse {
            row_off,
            cols,
            vals,
            ..
        } => {
            let mut lon = 0usize;
            while lon + 4 <= nlon_chunk {
                let r0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                let r1 = &field_rows[(lon + 1) * nsrc_lat..(lon + 2) * nsrc_lat];
                let r2 = &field_rows[(lon + 2) * nsrc_lat..(lon + 3) * nsrc_lat];
                let r3 = &field_rows[(lon + 3) * nsrc_lat..(lon + 4) * nsrc_lat];
                let t_base = lon * ntgt_lat;
                for itgt_lat in 0..ntgt_lat {
                    let s = row_off[itgt_lat];
                    let e = row_off[itgt_lat + 1];
                    let mut a0 = 0.0_f64;
                    let mut a1 = 0.0_f64;
                    let mut a2 = 0.0_f64;
                    let mut a3 = 0.0_f64;
                    for p in s..e {
                        let c = cols[p];
                        let w = vals[p];
                        a0 += w * r0[c];
                        a1 += w * r1[c];
                        a2 += w * r2[c];
                        a3 += w * r3[c];
                    }
                    tmp_total_rows[t_base + itgt_lat] = a0;
                    tmp_total_rows[t_base + ntgt_lat + itgt_lat] = a1;
                    tmp_total_rows[t_base + 2 * ntgt_lat + itgt_lat] = a2;
                    tmp_total_rows[t_base + 3 * ntgt_lat + itgt_lat] = a3;
                }
                lon += 4;
            }
            while lon < nlon_chunk {
                let r0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                let dst = &mut tmp_total_rows[lon * ntgt_lat..(lon + 1) * ntgt_lat];
                for itgt_lat in 0..ntgt_lat {
                    let s = row_off[itgt_lat];
                    let e = row_off[itgt_lat + 1];
                    let mut acc = 0.0_f64;
                    for p in s..e {
                        acc += vals[p] * r0[cols[p]];
                    }
                    dst[itgt_lat] = acc;
                }
                lon += 1;
            }
        }
        WeightPlan::Dense {
            lb, le, has_neg, ..
        } => {
            if *has_neg {
                // Keep exact per-row `lb[j]..le[j]` bounds while unrolling 4 longitudes in L1.
                let mut lon = 0usize;
                while lon + 4 <= nlon_chunk {
                    let a0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                    let a1 = &field_rows[(lon + 1) * nsrc_lat..(lon + 2) * nsrc_lat];
                    let a2 = &field_rows[(lon + 2) * nsrc_lat..(lon + 3) * nsrc_lat];
                    let a3 = &field_rows[(lon + 3) * nsrc_lat..(lon + 4) * nsrc_lat];
                    let t_base = lon * ntgt_lat;
                    for j in 0..ntgt_lat {
                        let bj = &lat_weights[j * nsrc_lat..(j + 1) * nsrc_lat];
                        let mut c0 = 0.0_f64;
                        let mut c1 = 0.0_f64;
                        let mut c2 = 0.0_f64;
                        let mut c3 = 0.0_f64;
                        for k in lb[j]..le[j] {
                            let w = bj[k];
                            c0 += a0[k] * w;
                            c1 += a1[k] * w;
                            c2 += a2[k] * w;
                            c3 += a3[k] * w;
                        }
                        tmp_total_rows[t_base + j] = c0;
                        tmp_total_rows[t_base + ntgt_lat + j] = c1;
                        tmp_total_rows[t_base + 2 * ntgt_lat + j] = c2;
                        tmp_total_rows[t_base + 3 * ntgt_lat + j] = c3;
                    }
                    lon += 4;
                }
                while lon < nlon_chunk {
                    let a0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                    let dst = &mut tmp_total_rows[lon * ntgt_lat..(lon + 1) * ntgt_lat];
                    for j in 0..ntgt_lat {
                        let bj = &lat_weights[j * nsrc_lat..(j + 1) * nsrc_lat];
                        let mut c0 = 0.0_f64;
                        for k in lb[j]..le[j] {
                            c0 += a0[k] * bj[k];
                        }
                        dst[j] = c0;
                    }
                    lon += 1;
                }
                return;
            }
            // Register-tiled 4x4 microkernel: 4 field rows x 4 lat_weights rows (all weights outside lb..le are 0).
            let mut lon = 0usize;
            while lon + 4 <= nlon_chunk {
                let a0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                let a1 = &field_rows[(lon + 1) * nsrc_lat..(lon + 2) * nsrc_lat];
                let a2 = &field_rows[(lon + 2) * nsrc_lat..(lon + 3) * nsrc_lat];
                let a3 = &field_rows[(lon + 3) * nsrc_lat..(lon + 4) * nsrc_lat];
                let t_base = lon * ntgt_lat;

                let mut j = 0usize;
                while j + 4 <= ntgt_lat {
                    let b0 = &lat_weights[j * nsrc_lat..(j + 1) * nsrc_lat];
                    let b1 = &lat_weights[(j + 1) * nsrc_lat..(j + 2) * nsrc_lat];
                    let b2 = &lat_weights[(j + 2) * nsrc_lat..(j + 3) * nsrc_lat];
                    let b3 = &lat_weights[(j + 3) * nsrc_lat..(j + 4) * nsrc_lat];
                    let k_start = lb[j].min(lb[j + 1]).min(lb[j + 2]).min(lb[j + 3]);
                    let k_end = le[j].max(le[j + 1]).max(le[j + 2]).max(le[j + 3]);
                    let mut c00 = 0.0_f64;
                    let mut c01 = 0.0_f64;
                    let mut c02 = 0.0_f64;
                    let mut c03 = 0.0_f64;
                    let mut c10 = 0.0_f64;
                    let mut c11 = 0.0_f64;
                    let mut c12 = 0.0_f64;
                    let mut c13 = 0.0_f64;
                    let mut c20 = 0.0_f64;
                    let mut c21 = 0.0_f64;
                    let mut c22 = 0.0_f64;
                    let mut c23 = 0.0_f64;
                    let mut c30 = 0.0_f64;
                    let mut c31 = 0.0_f64;
                    let mut c32 = 0.0_f64;
                    let mut c33 = 0.0_f64;
                    for k in k_start..k_end {
                        let av0 = a0[k];
                        let av1 = a1[k];
                        let av2 = a2[k];
                        let av3 = a3[k];
                        let bv0 = b0[k];
                        let bv1 = b1[k];
                        let bv2 = b2[k];
                        let bv3 = b3[k];
                        c00 += av0 * bv0;
                        c01 += av0 * bv1;
                        c02 += av0 * bv2;
                        c03 += av0 * bv3;
                        c10 += av1 * bv0;
                        c11 += av1 * bv1;
                        c12 += av1 * bv2;
                        c13 += av1 * bv3;
                        c20 += av2 * bv0;
                        c21 += av2 * bv1;
                        c22 += av2 * bv2;
                        c23 += av2 * bv3;
                        c30 += av3 * bv0;
                        c31 += av3 * bv1;
                        c32 += av3 * bv2;
                        c33 += av3 * bv3;
                    }
                    tmp_total_rows[t_base + j] = c00;
                    tmp_total_rows[t_base + j + 1] = c01;
                    tmp_total_rows[t_base + j + 2] = c02;
                    tmp_total_rows[t_base + j + 3] = c03;
                    tmp_total_rows[t_base + ntgt_lat + j] = c10;
                    tmp_total_rows[t_base + ntgt_lat + j + 1] = c11;
                    tmp_total_rows[t_base + ntgt_lat + j + 2] = c12;
                    tmp_total_rows[t_base + ntgt_lat + j + 3] = c13;
                    tmp_total_rows[t_base + 2 * ntgt_lat + j] = c20;
                    tmp_total_rows[t_base + 2 * ntgt_lat + j + 1] = c21;
                    tmp_total_rows[t_base + 2 * ntgt_lat + j + 2] = c22;
                    tmp_total_rows[t_base + 2 * ntgt_lat + j + 3] = c23;
                    tmp_total_rows[t_base + 3 * ntgt_lat + j] = c30;
                    tmp_total_rows[t_base + 3 * ntgt_lat + j + 1] = c31;
                    tmp_total_rows[t_base + 3 * ntgt_lat + j + 2] = c32;
                    tmp_total_rows[t_base + 3 * ntgt_lat + j + 3] = c33;
                    j += 4;
                }
                while j < ntgt_lat {
                    let bj = &lat_weights[j * nsrc_lat..(j + 1) * nsrc_lat];
                    let mut c0 = 0.0_f64;
                    let mut c1 = 0.0_f64;
                    let mut c2 = 0.0_f64;
                    let mut c3 = 0.0_f64;
                    for k in lb[j]..le[j] {
                        let w = bj[k];
                        c0 += a0[k] * w;
                        c1 += a1[k] * w;
                        c2 += a2[k] * w;
                        c3 += a3[k] * w;
                    }
                    tmp_total_rows[t_base + j] = c0;
                    tmp_total_rows[t_base + ntgt_lat + j] = c1;
                    tmp_total_rows[t_base + 2 * ntgt_lat + j] = c2;
                    tmp_total_rows[t_base + 3 * ntgt_lat + j] = c3;
                    j += 1;
                }
                lon += 4;
            }
            while lon < nlon_chunk {
                let a0 = &field_rows[lon * nsrc_lat..(lon + 1) * nsrc_lat];
                let dst = &mut tmp_total_rows[lon * ntgt_lat..(lon + 1) * ntgt_lat];
                for j in 0..ntgt_lat {
                    let bj = &lat_weights[j * nsrc_lat..(j + 1) * nsrc_lat];
                    let mut c0 = 0.0_f64;
                    for k in lb[j]..le[j] {
                        c0 += a0[k] * bj[k];
                    }
                    dst[j] = c0;
                }
                lon += 1;
            }
        }
    }
}

/// Pass 2 (no NaNs): `out[tgt0..tgt1, ntgt_lat] = lon_weights[tgt0..tgt1, nsrc_lon] * tmp_total[nsrc_lon, ntgt_lat]`.
#[allow(clippy::too_many_arguments)]
fn pass2_nonan<S: F64OutSlot>(
    tmp_total: &[f64],
    lon_weights: &[f64],
    lon_plan: &WeightPlan,
    lat_sums: &[f64],
    nsrc_lon: usize,
    ntgt_lat: usize,
    tgt_start: usize,
    tgt_count: usize,
    out_rows: &mut [S],
    row_scratch: &mut Vec<f64>,
) {
    let normalize_write = |dst: &mut [S], acc: &[f64], lon_sum: f64| {
        for (slot, (&val, &lat_sum)) in dst.iter_mut().zip(acc.iter().zip(lat_sums.iter())) {
            let denom = lon_sum * lat_sum;
            slot.put(if denom > 0.0 { val / denom } else { f64::NAN });
        }
    };

    match lon_plan {
        WeightPlan::Sparse {
            row_off,
            cols,
            vals,
            row_sums,
        } => {
            if row_scratch.len() < ntgt_lat {
                row_scratch.resize(ntgt_lat, 0.0);
            }
            let acc = &mut row_scratch[..ntgt_lat];
            for local_i in 0..tgt_count {
                let itgt_lon = tgt_start + local_i;
                let s = row_off[itgt_lon];
                let e = row_off[itgt_lon + 1];
                let dst = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                if s == e {
                    for slot in dst.iter_mut() {
                        slot.put(f64::NAN);
                    }
                    continue;
                }
                let c0 = cols[s];
                let w0 = vals[s];
                let src0 = &tmp_total[c0 * ntgt_lat..(c0 + 1) * ntgt_lat];
                for j in 0..ntgt_lat {
                    acc[j] = w0 * src0[j];
                }
                let mut p = s + 1;
                while p + 1 < e {
                    let ca = cols[p];
                    let wa = vals[p];
                    let cb = cols[p + 1];
                    let wb = vals[p + 1];
                    let sa = &tmp_total[ca * ntgt_lat..(ca + 1) * ntgt_lat];
                    let sb = &tmp_total[cb * ntgt_lat..(cb + 1) * ntgt_lat];
                    for j in 0..ntgt_lat {
                        acc[j] += wa * sa[j] + wb * sb[j];
                    }
                    p += 2;
                }
                if p < e {
                    let ca = cols[p];
                    let wa = vals[p];
                    let sa = &tmp_total[ca * ntgt_lat..(ca + 1) * ntgt_lat];
                    for j in 0..ntgt_lat {
                        acc[j] += wa * sa[j];
                    }
                }
                normalize_write(dst, acc, row_sums[itgt_lon]);
            }
        }
        WeightPlan::Dense {
            row_sums,
            lb,
            le,
            has_neg,
        } => {
            if *has_neg {
                if row_scratch.len() < ntgt_lat {
                    row_scratch.resize(ntgt_lat, 0.0);
                }
                let acc = &mut row_scratch[..ntgt_lat];
                for local_i in 0..tgt_count {
                    let itgt_lon = tgt_start + local_i;
                    let w0 = &lon_weights[itgt_lon * nsrc_lon..(itgt_lon + 1) * nsrc_lon];
                    let ls0 = row_sums[itgt_lon];
                    let dst = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                    acc.fill(0.0);
                    for k in lb[itgt_lon]..le[itgt_lon] {
                        let wk = w0[k];
                        let src = &tmp_total[k * ntgt_lat..(k + 1) * ntgt_lat];
                        for j in 0..ntgt_lat {
                            acc[j] += wk * src[j];
                        }
                    }
                    normalize_write(dst, acc, ls0);
                }
                return;
            }
            // Register-tiled 4x8 microkernel over `(4 target lon rows) x (8 target lat cols)`.
            const NR: usize = 8;
            let mut local_i = 0usize;
            while local_i + 4 <= tgt_count {
                let i0 = tgt_start + local_i;
                let w0 = &lon_weights[i0 * nsrc_lon..(i0 + 1) * nsrc_lon];
                let w1 = &lon_weights[(i0 + 1) * nsrc_lon..(i0 + 2) * nsrc_lon];
                let w2 = &lon_weights[(i0 + 2) * nsrc_lon..(i0 + 3) * nsrc_lon];
                let w3 = &lon_weights[(i0 + 3) * nsrc_lon..(i0 + 4) * nsrc_lon];
                let k_start = lb[i0].min(lb[i0 + 1]).min(lb[i0 + 2]).min(lb[i0 + 3]);
                let k_end = le[i0].max(le[i0 + 1]).max(le[i0 + 2]).max(le[i0 + 3]);
                let ls0 = row_sums[i0];
                let ls1 = row_sums[i0 + 1];
                let ls2 = row_sums[i0 + 2];
                let ls3 = row_sums[i0 + 3];

                let mut j = 0usize;
                while j + NR <= ntgt_lat {
                    let mut c0 = [0.0_f64; NR];
                    let mut c1 = [0.0_f64; NR];
                    let mut c2 = [0.0_f64; NR];
                    let mut c3 = [0.0_f64; NR];
                    for k in k_start..k_end {
                        let a0 = w0[k];
                        let a1 = w1[k];
                        let a2 = w2[k];
                        let a3 = w3[k];
                        let b = &tmp_total[k * ntgt_lat + j..k * ntgt_lat + j + NR];
                        for lane in 0..NR {
                            let bv = b[lane];
                            c0[lane] += a0 * bv;
                            c1[lane] += a1 * bv;
                            c2[lane] += a2 * bv;
                            c3[lane] += a3 * bv;
                        }
                    }
                    let d_base = local_i * ntgt_lat + j;
                    for lane in 0..NR {
                        let lat_s = lat_sums[j + lane];
                        let d0 = ls0 * lat_s;
                        let d1 = ls1 * lat_s;
                        let d2 = ls2 * lat_s;
                        let d3 = ls3 * lat_s;
                        out_rows[d_base + lane].put(if d0 > 0.0 {
                            c0[lane] / d0
                        } else {
                            f64::NAN
                        });
                        out_rows[d_base + ntgt_lat + lane].put(if d1 > 0.0 {
                            c1[lane] / d1
                        } else {
                            f64::NAN
                        });
                        out_rows[d_base + 2 * ntgt_lat + lane].put(if d2 > 0.0 {
                            c2[lane] / d2
                        } else {
                            f64::NAN
                        });
                        out_rows[d_base + 3 * ntgt_lat + lane].put(if d3 > 0.0 {
                            c3[lane] / d3
                        } else {
                            f64::NAN
                        });
                    }
                    j += NR;
                }
                while j < ntgt_lat {
                    let mut c0 = 0.0_f64;
                    let mut c1 = 0.0_f64;
                    let mut c2 = 0.0_f64;
                    let mut c3 = 0.0_f64;
                    for k in k_start..k_end {
                        let bv = tmp_total[k * ntgt_lat + j];
                        c0 += w0[k] * bv;
                        c1 += w1[k] * bv;
                        c2 += w2[k] * bv;
                        c3 += w3[k] * bv;
                    }
                    let lat_s = lat_sums[j];
                    let d_base = local_i * ntgt_lat + j;
                    out_rows[d_base].put(if ls0 * lat_s > 0.0 {
                        c0 / (ls0 * lat_s)
                    } else {
                        f64::NAN
                    });
                    out_rows[d_base + ntgt_lat].put(if ls1 * lat_s > 0.0 {
                        c1 / (ls1 * lat_s)
                    } else {
                        f64::NAN
                    });
                    out_rows[d_base + 2 * ntgt_lat].put(if ls2 * lat_s > 0.0 {
                        c2 / (ls2 * lat_s)
                    } else {
                        f64::NAN
                    });
                    out_rows[d_base + 3 * ntgt_lat].put(if ls3 * lat_s > 0.0 {
                        c3 / (ls3 * lat_s)
                    } else {
                        f64::NAN
                    });
                    j += 1;
                }
                local_i += 4;
            }
            while local_i < tgt_count {
                let itgt_lon = tgt_start + local_i;
                let w0 = &lon_weights[itgt_lon * nsrc_lon..(itgt_lon + 1) * nsrc_lon];
                let ls0 = row_sums[itgt_lon];
                let dst = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                if row_scratch.len() < ntgt_lat {
                    row_scratch.resize(ntgt_lat, 0.0);
                }
                let acc = &mut row_scratch[..ntgt_lat];
                acc.fill(0.0);
                for k in lb[itgt_lon]..le[itgt_lon] {
                    let wk = w0[k];
                    let src = &tmp_total[k * ntgt_lat..(k + 1) * ntgt_lat];
                    for j in 0..ntgt_lat {
                        acc[j] += wk * src[j];
                    }
                }
                normalize_write(dst, acc, ls0);
                local_i += 1;
            }
        }
    }
}

fn validate_na_thres(na_thres: f64) -> Result<(), String> {
    if !na_thres.is_finite() || !(0.0..=1.0).contains(&na_thres) {
        return Err(format!(
            "na_thres must be finite and between 0.0 and 1.0, got {na_thres}"
        ));
    }
    Ok(())
}

fn slice_has_nan_par(data: &[f64]) -> bool {
    const CHUNK: usize = 65_536;
    if data.len() <= CHUNK {
        return data.iter().any(|v| v.is_nan());
    }
    let n_chunks = data.len().div_ceil(CHUNK);
    par_for_each_any(n_chunks, &|cidx| {
        let s = cidx * CHUNK;
        let e = (s + CHUNK).min(data.len());
        data[s..e].iter().any(|v| v.is_nan())
    })
}

/// Fill branchless `f_val` and `f_mask` buffers for a contiguous slice of source cells.
///
/// When `strict_propagate` is true (`!skipna || na_thres == 0.0`), `f_mask` marks invalid
/// entries with `1.0` and valid entries with `0.0` so any positive-weight invalid contributor
/// is detected with zero floating-point subtraction error. Otherwise `f_mask` marks valid
/// entries with `1.0`.
fn fill_masked_buffers(
    field_rows: &[f64],
    mask_rows: Option<&[bool]>,
    strict_propagate: bool,
    f_val: &mut Vec<f64>,
    f_mask: &mut Vec<f64>,
) {
    let len = field_rows.len();
    f_val.resize(len, 0.0);
    f_mask.resize(len, 0.0);
    match mask_rows {
        Some(m) => {
            for i in 0..len {
                let v = field_rows[i];
                let valid = m[i] && !v.is_nan();
                f_val[i] = if valid { v } else { 0.0 };
                f_mask[i] = if strict_propagate {
                    if valid {
                        0.0
                    } else {
                        1.0
                    }
                } else if valid {
                    1.0
                } else {
                    0.0
                };
            }
        }
        None => {
            for i in 0..len {
                let v = field_rows[i];
                let valid = !v.is_nan();
                f_val[i] = if valid { v } else { 0.0 };
                f_mask[i] = if strict_propagate {
                    if valid {
                        0.0
                    } else {
                        1.0
                    }
                } else if valid {
                    1.0
                } else {
                    0.0
                };
            }
        }
    }
}

/// Pass 1 (masked/NaN-aware) over a contiguous chunk of `nlon` source longitude rows.
#[allow(clippy::too_many_arguments)]
fn pass1_masked_rows(
    field_rows: &[f64],
    mask_rows: Option<&[bool]>,
    lat_weights: &[f64],
    lat_plan: &WeightPlan,
    nsrc_lat: usize,
    ntgt_lat: usize,
    nlon: usize,
    strict_propagate: bool,
    tmp_total_rows: &mut [f64],
    tmp_count_rows: &mut [f64],
    f_val: &mut Vec<f64>,
    f_mask: &mut Vec<f64>,
) {
    fill_masked_buffers(field_rows, mask_rows, strict_propagate, f_val, f_mask);
    match lat_plan {
        WeightPlan::Sparse {
            row_off,
            cols,
            vals,
            ..
        } => {
            for isrc_lon in 0..nlon {
                let vr = &f_val[isrc_lon * nsrc_lat..(isrc_lon + 1) * nsrc_lat];
                let mr = &f_mask[isrc_lon * nsrc_lat..(isrc_lon + 1) * nsrc_lat];
                let dst_t = &mut tmp_total_rows[isrc_lon * ntgt_lat..(isrc_lon + 1) * ntgt_lat];
                let dst_c = &mut tmp_count_rows[isrc_lon * ntgt_lat..(isrc_lon + 1) * ntgt_lat];
                for itgt_lat in 0..ntgt_lat {
                    let s = row_off[itgt_lat];
                    let e = row_off[itgt_lat + 1];
                    let mut tot = 0.0_f64;
                    let mut cnt = 0.0_f64;
                    for p in s..e {
                        let c = cols[p];
                        let w = vals[p];
                        tot += w * vr[c];
                        cnt += w * mr[c];
                    }
                    dst_t[itgt_lat] = tot;
                    dst_c[itgt_lat] = cnt;
                }
            }
        }
        WeightPlan::Dense { .. } => {
            pass1_nonan(
                f_val,
                lat_weights,
                lat_plan,
                nsrc_lat,
                ntgt_lat,
                nlon,
                tmp_total_rows,
            );
            pass1_nonan(
                f_mask,
                lat_weights,
                lat_plan,
                nsrc_lat,
                ntgt_lat,
                nlon,
                tmp_count_rows,
            );
        }
    }
}

#[inline]
fn write_masked_row<S: F64OutSlot>(
    dst: &mut [S],
    acc: &[f64],
    cnt: &[f64],
    lat_sums: &[f64],
    lon_sum: f64,
    strict_propagate: bool,
    na_thres: f64,
) {
    let ntgt_lat = dst.len();
    if strict_propagate {
        for j in 0..ntgt_lat {
            let total_w = lon_sum * lat_sums[j];
            dst[j].put(if total_w > 0.0 && cnt[j] == 0.0 {
                acc[j] / total_w
            } else {
                f64::NAN
            });
        }
    } else if na_thres >= 1.0 {
        for j in 0..ntgt_lat {
            let c = cnt[j];
            dst[j].put(if c > 0.0 { acc[j] / c } else { f64::NAN });
        }
    } else {
        for j in 0..ntgt_lat {
            let total_w = lon_sum * lat_sums[j];
            let c = cnt[j];
            let missing_frac = if total_w > 0.0 {
                (1.0 - c / total_w).max(0.0)
            } else {
                1.0
            };
            dst[j].put(if total_w > 0.0 && c > 0.0 && missing_frac <= na_thres {
                acc[j] / c
            } else {
                f64::NAN
            });
        }
    }
}

enum TmpCountView<'a> {
    Flat(&'a [f64]),
    Chunked {
        chunks: &'a [Vec<f64>],
        lon_block: usize,
        row_has_invalid: &'a [bool],
    },
}

/// Pass 2 (masked/NaN-aware) over target longitude rows `tgt_start..tgt_start + tgt_count`.
#[allow(clippy::too_many_arguments)]
fn pass2_masked_rows<S: F64OutSlot>(
    tmp_total: &[f64],
    tmp_count: TmpCountView<'_>,
    lon_weights: &[f64],
    lon_plan: &WeightPlan,
    lat_sums: &[f64],
    nsrc_lon: usize,
    ntgt_lat: usize,
    tgt_start: usize,
    tgt_count: usize,
    strict_propagate: bool,
    na_thres: f64,
    out_rows: &mut [S],
    acc_buf: &mut Vec<f64>,
    cnt_buf: &mut Vec<f64>,
) {
    acc_buf.resize(ntgt_lat, 0.0);
    cnt_buf.resize(ntgt_lat, 0.0);
    let acc = &mut acc_buf[..ntgt_lat];
    let cnt = &mut cnt_buf[..ntgt_lat];
    let accum_src_row = |acc: &mut [f64], cnt: &mut [f64], c: usize, w: f64| {
        let st = &tmp_total[c * ntgt_lat..(c + 1) * ntgt_lat];
        match tmp_count {
            TmpCountView::Chunked {
                chunks,
                lon_block,
                row_has_invalid,
            } => {
                if !row_has_invalid[c] {
                    if strict_propagate {
                        for j in 0..ntgt_lat {
                            acc[j] += w * st[j];
                        }
                    } else {
                        for j in 0..ntgt_lat {
                            acc[j] += w * st[j];
                            cnt[j] += w * lat_sums[j];
                        }
                    }
                } else {
                    let b = c / lon_block;
                    let r = c % lon_block;
                    let sc = &chunks[b][r * ntgt_lat..(r + 1) * ntgt_lat];
                    for j in 0..ntgt_lat {
                        acc[j] += w * st[j];
                        cnt[j] += w * sc[j];
                    }
                }
            }
            TmpCountView::Flat(flat) => {
                let sc = &flat[c * ntgt_lat..(c + 1) * ntgt_lat];
                for j in 0..ntgt_lat {
                    acc[j] += w * st[j];
                    cnt[j] += w * sc[j];
                }
            }
        }
    };
    match lon_plan {
        WeightPlan::Sparse {
            row_off,
            cols,
            vals,
            row_sums,
        } => {
            for local_i in 0..tgt_count {
                let itgt_lon = tgt_start + local_i;
                let s = row_off[itgt_lon];
                let e = row_off[itgt_lon + 1];
                let dst = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                if s == e {
                    for slot in dst.iter_mut() {
                        slot.put(f64::NAN);
                    }
                    continue;
                }
                acc.fill(0.0);
                cnt.fill(0.0);
                for p in s..e {
                    accum_src_row(acc, cnt, cols[p], vals[p]);
                }
                write_masked_row(
                    dst,
                    acc,
                    cnt,
                    lat_sums,
                    row_sums[itgt_lon],
                    strict_propagate,
                    na_thres,
                );
            }
        }
        WeightPlan::Dense {
            row_sums, lb, le, ..
        } => {
            for local_i in 0..tgt_count {
                let itgt_lon = tgt_start + local_i;
                let lw = &lon_weights[itgt_lon * nsrc_lon..(itgt_lon + 1) * nsrc_lon];
                let dst = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                acc.fill(0.0);
                cnt.fill(0.0);
                for isrc_lon in lb[itgt_lon]..le[itgt_lon] {
                    accum_src_row(acc, cnt, isrc_lon, lw[isrc_lon]);
                }
                write_masked_row(
                    dst,
                    acc,
                    cnt,
                    lat_sums,
                    row_sums[itgt_lon],
                    strict_propagate,
                    na_thres,
                );
            }
        }
    }
}

/// Pass 1 & Pass 2 when a frame contains NaNs or a 2D source mask:
/// uses branchless `f_val` + `f_mask` buffers and enforces `skipna` and `na_thres`.
#[allow(clippy::too_many_arguments)]
fn run_frame_with_nans<S: F64OutSlot>(
    field_slice: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    lon_plan: &WeightPlan,
    lat_plan: &WeightPlan,
    lat_sums: &[f64],
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out_slice: &mut [S],
    f_val: &mut Vec<f64>,
    f_mask: &mut Vec<f64>,
    tmp_total: &mut Vec<f64>,
    tmp_count: &mut Vec<f64>,
    acc_buf: &mut Vec<f64>,
    cnt_buf: &mut Vec<f64>,
) {
    let tmp_plane = nsrc_lon * ntgt_lat;
    tmp_total.resize(tmp_plane, 0.0);
    tmp_count.resize(tmp_plane, 0.0);
    let strict_propagate = !skipna || na_thres == 0.0;

    pass1_masked_rows(
        field_slice,
        mask,
        lat_weights,
        lat_plan,
        nsrc_lat,
        ntgt_lat,
        nsrc_lon,
        strict_propagate,
        tmp_total,
        tmp_count,
        f_val,
        f_mask,
    );
    pass2_masked_rows(
        tmp_total,
        TmpCountView::Flat(tmp_count),
        lon_weights,
        lon_plan,
        lat_sums,
        nsrc_lon,
        ntgt_lat,
        0,
        ntgt_lon,
        strict_propagate,
        na_thres,
        out_slice,
        acc_buf,
        cnt_buf,
    );
}

/// 2D-parallel Pass 1 & Pass 2 for a single masked/NaN-bearing frame (`outer_size == 1`),
/// reusing `pass1_nonan` / `pass2_nonan` on clean source and target blocks.
#[allow(clippy::too_many_arguments)]
fn run_frame_with_nans_par2d<S: F64OutSlot>(
    field_slice: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    lon_plan: &WeightPlan,
    lat_plan: &WeightPlan,
    lat_sums: &[f64],
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out_slice: &mut [S],
) {
    let tmp_plane = nsrc_lon * ntgt_lat;
    let strict_propagate = !skipna || na_thres == 0.0;

    let mut tmp_total = vec![0.0_f64; tmp_plane];
    let mut row_has_invalid = vec![false; nsrc_lon];

    // Pass 1: partition source longitude rows into disjoint blocks.
    let lon_block = (nsrc_lon / 4).clamp(16, 64);
    let tmp_t_ch = DisjointChunksMut::new(&mut tmp_total, lon_block * ntgt_lat);
    let n_chunks = tmp_t_ch.len();
    let mut tmp_count_chunks: Vec<Vec<f64>> = vec![Vec::new(); n_chunks];
    let tmp_c_ch = DisjointChunksMut::new(&mut tmp_count_chunks, 1);
    let inv_ch = DisjointChunksMut::new(&mut row_has_invalid, lon_block);
    debug_assert_eq!(n_chunks, inv_ch.len());

    par_for_each_init(
        n_chunks,
        || (Vec::<f64>::new(), Vec::<f64>::new()),
        |(f_val, f_mask), b_idx| {
            let src_start = b_idx * lon_block;
            let dst_t = tmp_t_ch.take(b_idx);
            let dst_c_vec = tmp_c_ch.take_one(b_idx);
            let inv = inv_ch.take(b_idx);
            let nlon = inv.len();

            let f_start = src_start * nsrc_lat;
            let f_end = (src_start + nlon) * nsrc_lat;
            let field_chunk = &field_slice[f_start..f_end];
            let mask_chunk = mask.map(|m| &m[f_start..f_end]);

            let mut chunk_has_invalid = false;
            match mask_chunk {
                Some(m) => {
                    for r in 0..nlon {
                        let rs = r * nsrc_lat;
                        let re = rs + nsrc_lat;
                        let dirty = field_chunk[rs..re]
                            .iter()
                            .zip(m[rs..re].iter())
                            .any(|(&v, &ok)| !ok || v.is_nan());
                        inv[r] = dirty;
                        chunk_has_invalid |= dirty;
                    }
                }
                None => {
                    for r in 0..nlon {
                        let rs = r * nsrc_lat;
                        let re = rs + nsrc_lat;
                        let dirty = field_chunk[rs..re].iter().any(|v| v.is_nan());
                        inv[r] = dirty;
                        chunk_has_invalid |= dirty;
                    }
                }
            }

            if !chunk_has_invalid {
                pass1_nonan(
                    field_chunk,
                    lat_weights,
                    lat_plan,
                    nsrc_lat,
                    ntgt_lat,
                    nlon,
                    dst_t,
                );
            } else {
                dst_c_vec.resize(nlon * ntgt_lat, 0.0);
                pass1_masked_rows(
                    field_chunk,
                    mask_chunk,
                    lat_weights,
                    lat_plan,
                    nsrc_lat,
                    ntgt_lat,
                    nlon,
                    strict_propagate,
                    dst_t,
                    dst_c_vec,
                    f_val,
                    f_mask,
                );
            }
        },
    );

    // Pass 2: partition target longitude rows into disjoint blocks.
    let tgt_block = (ntgt_lon / 4).clamp(16, 64);
    let out_ch = DisjointChunksMut::new(out_slice, tgt_block * ntgt_lat);
    par_for_each_init(
        out_ch.len(),
        || (Vec::<f64>::new(), Vec::<f64>::new()),
        |(acc_buf, cnt_buf), b_idx| {
            let out_chunk = out_ch.take(b_idx);
            let tgt_start = b_idx * tgt_block;
            let tgt_count = out_chunk.len() / ntgt_lat;

            let block_clean = match lon_plan {
                WeightPlan::Sparse { row_off, cols, .. } => {
                    let s = row_off[tgt_start];
                    let e = row_off[tgt_start + tgt_count];
                    !cols[s..e].iter().any(|&c| row_has_invalid[c])
                }
                WeightPlan::Dense { lb, le, .. } => {
                    let mut clean = true;
                    for itgt_lon in tgt_start..tgt_start + tgt_count {
                        if row_has_invalid[lb[itgt_lon]..le[itgt_lon]]
                            .iter()
                            .any(|&v| v)
                        {
                            clean = false;
                            break;
                        }
                    }
                    clean
                }
            };

            if block_clean {
                pass2_nonan(
                    &tmp_total,
                    lon_weights,
                    lon_plan,
                    lat_sums,
                    nsrc_lon,
                    ntgt_lat,
                    tgt_start,
                    tgt_count,
                    out_chunk,
                    acc_buf,
                );
            } else {
                pass2_masked_rows(
                    &tmp_total,
                    TmpCountView::Chunked {
                        chunks: &tmp_count_chunks,
                        lon_block,
                        row_has_invalid: &row_has_invalid,
                    },
                    lon_weights,
                    lon_plan,
                    lat_sums,
                    nsrc_lon,
                    ntgt_lat,
                    tgt_start,
                    tgt_count,
                    strict_propagate,
                    na_thres,
                    out_chunk,
                    acc_buf,
                    cnt_buf,
                );
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn conservative_regrid_impl<S: F64OutSlot>(
    field: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    outer_size: usize,
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [S],
) {
    if outer_size == 0 || ntgt_lon == 0 || ntgt_lat == 0 {
        return;
    }
    if nsrc_lon == 0 || nsrc_lat == 0 {
        for slot in out.iter_mut() {
            slot.put(f64::NAN);
        }
        return;
    }

    let src_plane = nsrc_lon * nsrc_lat;
    let tmp_plane = nsrc_lon * ntgt_lat;
    let tgt_plane = ntgt_lon * ntgt_lat;
    let active_mask = mask.filter(|m| m.iter().any(|&v| !v));
    let lon_plan = WeightPlan::build(lon_weights, ntgt_lon, nsrc_lon);
    let lat_plan = WeightPlan::build(lat_weights, ntgt_lat, nsrc_lat);
    let lat_sums = match &lat_plan {
        WeightPlan::Sparse { row_sums, .. } | WeightPlan::Dense { row_sums, .. } => {
            row_sums.as_slice()
        }
    };

    // Fast batched 2D-parallel path when `outer_size` is moderate (e.g. 1..=24) and there are
    // no NaNs and no active mask.
    let work_est = outer_size * (src_plane + tgt_plane);
    let all_no_nan = active_mask.is_none()
        && work_est >= PAR_WORK_THRESHOLD
        && outer_size <= 24
        && if outer_size == 1 {
            !slice_has_nan_par(&field[..src_plane])
        } else {
            !par_for_each_any(outer_size, &|f| {
                let start = f * src_plane;
                field[start..start + src_plane].iter().any(|v| v.is_nan())
            })
        };

    if all_no_nan && work_est >= PAR_WORK_THRESHOLD {
        let mut tmp_all = vec![0.0_f64; outer_size * tmp_plane];
        let lon_block = (nsrc_lon / 4).clamp(16, 64);
        let tgt_block = (ntgt_lon / 4).clamp(16, 64);

        // Pass 1 across all `(frame, lon_block)` tiles in parallel
        let tmp_blocks_per_frame = tmp_plane.div_ceil(lon_block * ntgt_lat);
        let src_blocks_per_frame = src_plane.div_ceil(lon_block * nsrc_lat);
        debug_assert_eq!(tmp_blocks_per_frame, src_blocks_per_frame);
        let mut tmp_slices: Vec<&mut [f64]> = Vec::with_capacity(outer_size * tmp_blocks_per_frame);
        for tmp_frame in tmp_all.chunks_mut(tmp_plane) {
            tmp_slices.extend(tmp_frame.chunks_mut(lon_block * ntgt_lat));
        }
        let tmp_ch = DisjointChunksMut::from_slices(tmp_slices);
        par_for_each_index(tmp_ch.len(), &|tid| {
            let frame_idx = tid / tmp_blocks_per_frame;
            let b_idx = tid % tmp_blocks_per_frame;
            let f_start = frame_idx * src_plane + b_idx * lon_block * nsrc_lat;
            let f_end = (f_start + lon_block * nsrc_lat).min((frame_idx + 1) * src_plane);
            let tmp_chunk = tmp_ch.take(tid);
            let nlon = tmp_chunk.len() / ntgt_lat;
            pass1_nonan(
                &field[f_start..f_end],
                lat_weights,
                &lat_plan,
                nsrc_lat,
                ntgt_lat,
                nlon,
                tmp_chunk,
            );
        });

        // Pass 2 across all `(frame, tgt_lon_block)` tiles in parallel
        let out_blocks_per_frame = tgt_plane.div_ceil(tgt_block * ntgt_lat);
        let mut out_slices: Vec<&mut [S]> = Vec::with_capacity(outer_size * out_blocks_per_frame);
        for out_frame in out[..outer_size * tgt_plane].chunks_mut(tgt_plane) {
            out_slices.extend(out_frame.chunks_mut(tgt_block * ntgt_lat));
        }
        let out_ch = DisjointChunksMut::from_slices(out_slices);
        par_for_each_init(out_ch.len(), Vec::new, |row_scratch, tid| {
            let frame_idx = tid / out_blocks_per_frame;
            let b_idx = tid % out_blocks_per_frame;
            let tmp_frame = &tmp_all[frame_idx * tmp_plane..(frame_idx + 1) * tmp_plane];
            let out_chunk = out_ch.take(tid);
            let tgt_start = b_idx * tgt_block;
            let tgt_count = out_chunk.len() / ntgt_lat;
            pass2_nonan(
                tmp_frame,
                lon_weights,
                &lon_plan,
                lat_sums,
                nsrc_lon,
                ntgt_lat,
                tgt_start,
                tgt_count,
                out_chunk,
                row_scratch,
            );
        });
        return;
    }

    #[derive(Default)]
    struct FrameScratch {
        f_val: Vec<f64>,
        f_mask: Vec<f64>,
        tmp_total: Vec<f64>,
        tmp_count: Vec<f64>,
        acc_buf: Vec<f64>,
        cnt_buf: Vec<f64>,
    }

    let run_frame = |st: &mut FrameScratch, (field_slice, out_slice): (&[f64], &mut [S])| {
        if active_mask.is_none() && !field_slice.iter().any(|v| v.is_nan()) {
            st.tmp_total.resize(tmp_plane, 0.0);
            pass1_nonan(
                field_slice,
                lat_weights,
                &lat_plan,
                nsrc_lat,
                ntgt_lat,
                nsrc_lon,
                &mut st.tmp_total,
            );
            pass2_nonan(
                &st.tmp_total,
                lon_weights,
                &lon_plan,
                lat_sums,
                nsrc_lon,
                ntgt_lat,
                0,
                ntgt_lon,
                out_slice,
                &mut st.acc_buf,
            );
        } else {
            run_frame_with_nans(
                field_slice,
                lon_weights,
                lat_weights,
                &lon_plan,
                &lat_plan,
                lat_sums,
                nsrc_lon,
                nsrc_lat,
                ntgt_lon,
                ntgt_lat,
                skipna,
                na_thres,
                active_mask,
                out_slice,
                &mut st.f_val,
                &mut st.f_mask,
                &mut st.tmp_total,
                &mut st.tmp_count,
                &mut st.acc_buf,
                &mut st.cnt_buf,
            );
        }
    };

    if outer_size >= 2 && outer_size * tgt_plane >= PAR_WORK_THRESHOLD {
        let src = &field[..outer_size * src_plane];
        let out_ch = DisjointChunksMut::new(&mut out[..outer_size * tgt_plane], tgt_plane);
        par_for_each_init(out_ch.len(), FrameScratch::default, |st, idx| {
            let f_s = &src[idx * src_plane..(idx + 1) * src_plane];
            run_frame(st, (f_s, out_ch.take(idx)));
        });
    } else if outer_size == 1 && tgt_plane >= PAR_WORK_THRESHOLD {
        run_frame_with_nans_par2d(
            &field[..src_plane],
            lon_weights,
            lat_weights,
            &lon_plan,
            &lat_plan,
            lat_sums,
            nsrc_lon,
            nsrc_lat,
            ntgt_lon,
            ntgt_lat,
            skipna,
            na_thres,
            active_mask,
            &mut out[..tgt_plane],
        );
    } else {
        let mut st = FrameScratch::default();
        for pair in field[..outer_size * src_plane]
            .chunks(src_plane)
            .zip(out[..outer_size * tgt_plane].chunks_mut(tgt_plane))
        {
            run_frame(&mut st, pair);
        }
    }
}

/// NaN-aware separable 2-pass conservative regridding over `(outer, nsrc_lon, nsrc_lat)`.
#[allow(clippy::too_many_arguments)]
pub fn conservative_regrid(
    field: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    outer_size: usize,
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    out: &mut [f64],
) {
    conservative_regrid_impl(
        field,
        lon_weights,
        lat_weights,
        outer_size,
        nsrc_lon,
        nsrc_lat,
        ntgt_lon,
        ntgt_lat,
        true,
        1.0,
        None,
        out,
    );
}

/// NaN-aware separable 2-pass conservative regridding with `skipna`, `na_thres`, and optional 2D mask.
#[allow(clippy::too_many_arguments)]
pub fn conservative_regrid_with_options(
    field: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    outer_size: usize,
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [f64],
) -> Result<(), String> {
    validate_na_thres(na_thres)?;
    if let Some(m) = mask {
        if m.len() != nsrc_lon * nsrc_lat {
            return Err(format!(
                "mask length ({}) must equal source grid size ({})",
                m.len(),
                nsrc_lon * nsrc_lat
            ));
        }
    }
    conservative_regrid_impl(
        field,
        lon_weights,
        lat_weights,
        outer_size,
        nsrc_lon,
        nsrc_lat,
        ntgt_lon,
        ntgt_lat,
        skipna,
        na_thres,
        mask,
        out,
    );
    Ok(())
}

/// NaN-aware separable 2-pass conservative regridding writing directly into uninitialized memory.
#[allow(clippy::too_many_arguments)]
pub fn conservative_regrid_uninit(
    field: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    outer_size: usize,
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    out: &mut [MaybeUninit<f64>],
) {
    conservative_regrid_impl(
        field,
        lon_weights,
        lat_weights,
        outer_size,
        nsrc_lon,
        nsrc_lat,
        ntgt_lon,
        ntgt_lat,
        true,
        1.0,
        None,
        out,
    );
}

/// NaN-aware separable 2-pass conservative regridding writing into uninitialized memory
/// with `skipna`, `na_thres`, and optional 2D mask.
#[allow(clippy::too_many_arguments)]
pub fn conservative_regrid_uninit_with_options(
    field: &[f64],
    lon_weights: &[f64],
    lat_weights: &[f64],
    outer_size: usize,
    nsrc_lon: usize,
    nsrc_lat: usize,
    ntgt_lon: usize,
    ntgt_lat: usize,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    validate_na_thres(na_thres)?;
    if let Some(m) = mask {
        if m.len() != nsrc_lon * nsrc_lat {
            return Err(format!(
                "mask length ({}) must equal source grid size ({})",
                m.len(),
                nsrc_lon * nsrc_lat
            ));
        }
    }
    conservative_regrid_impl(
        field,
        lon_weights,
        lat_weights,
        outer_size,
        nsrc_lon,
        nsrc_lat,
        ntgt_lon,
        ntgt_lat,
        skipna,
        na_thres,
        mask,
        out,
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct BilinearBracket {
    left: usize,
    right: usize,
    frac: f64,
    unmapped: bool,
}

#[inline]
fn bracket_nonperiodic(
    x: f64,
    values: &[f64],
    unmapped_to_nan: bool,
) -> Result<BilinearBracket, String> {
    let n = values.len();
    if n == 1 {
        let unmapped = unmapped_to_nan && x != values[0];
        return Ok(BilinearBracket {
            left: 0,
            right: 0,
            frac: 0.0,
            unmapped,
        });
    }
    if x < values[0] {
        return Ok(BilinearBracket {
            left: 0,
            right: 1,
            frac: 0.0,
            unmapped: unmapped_to_nan,
        });
    }
    if x == values[0] {
        return Ok(BilinearBracket {
            left: 0,
            right: 1,
            frac: 0.0,
            unmapped: false,
        });
    }
    if x > values[n - 1] {
        return Ok(BilinearBracket {
            left: n - 2,
            right: n - 1,
            frac: 1.0,
            unmapped: unmapped_to_nan,
        });
    }
    if x == values[n - 1] {
        return Ok(BilinearBracket {
            left: n - 2,
            right: n - 1,
            frac: 1.0,
            unmapped: false,
        });
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if values[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let denom = values[lo + 1] - values[lo];
    if denom <= 0.0 {
        return Err("bilinear_regrid received invalid source or target coordinates".to_string());
    }
    Ok(BilinearBracket {
        left: lo,
        right: lo + 1,
        frac: (x - values[lo]) / denom,
        unmapped: false,
    })
}

#[inline]
fn bracket_periodic(x: f64, values: &[f64]) -> Result<BilinearBracket, String> {
    let n = values.len();
    if n == 1 {
        return Ok(BilinearBracket {
            left: 0,
            right: 0,
            frac: 0.0,
            unmapped: false,
        });
    }
    let period = 2.0 * PI;
    let base = values[0];
    let mut xm = (x - base).rem_euclid(period) + base;
    if xm >= base + period {
        xm -= period;
    }
    if xm <= values[n - 1] {
        return bracket_nonperiodic(xm, values, false);
    }
    let denom = (base + period) - values[n - 1];
    if denom <= 0.0 {
        return Ok(BilinearBracket {
            left: n - 1,
            right: 0,
            frac: 0.0,
            unmapped: false,
        });
    }
    Ok(BilinearBracket {
        left: n - 1,
        right: 0,
        frac: (xm - values[n - 1]) / denom,
        unmapped: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn bilinear_regrid_nd_impl<S: F64OutSlot>(
    field: &[f64],
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
    outer_size: usize,
    periodic: bool,
    unmapped_to_nan: bool,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [S],
) -> Result<(), String> {
    validate_na_thres(na_thres)?;
    let nsrc_lon = src_lon.len();
    let nsrc_lat = src_lat.len();
    let ntgt_lon = tgt_lon.len();
    let ntgt_lat = tgt_lat.len();
    if nsrc_lon == 0 || nsrc_lat == 0 || ntgt_lon == 0 || ntgt_lat == 0 {
        return Err("grid coordinate arrays must not be empty".to_string());
    }
    if !is_strictly_increasing(src_lon)
        || !is_strictly_increasing(src_lat)
        || !is_strictly_increasing(tgt_lon)
        || !is_strictly_increasing(tgt_lat)
    {
        return Err(
            "bilinear_regrid requires strictly increasing source and target coordinates"
                .to_string(),
        );
    }
    if let Some(m) = mask {
        if m.len() != nsrc_lon * nsrc_lat {
            return Err(format!(
                "mask length ({}) must equal source grid size ({})",
                m.len(),
                nsrc_lon * nsrc_lat
            ));
        }
    }

    // Precompute 1D brackets once across all target coordinates and all outer slices.
    let mut lon_b = Vec::with_capacity(ntgt_lon);
    for &x in tgt_lon {
        lon_b.push(if periodic {
            bracket_periodic(x, src_lon)?
        } else {
            bracket_nonperiodic(x, src_lon, unmapped_to_nan)?
        });
    }
    let mut lat_b = Vec::with_capacity(ntgt_lat);
    for &y in tgt_lat {
        lat_b.push(bracket_nonperiodic(y, src_lat, unmapped_to_nan)?);
    }

    let src_plane = nsrc_lon * nsrc_lat;
    let tgt_plane = ntgt_lon * ntgt_lat;
    let active_mask = mask.filter(|m| m.iter().any(|&v| !v));
    let any_unmapped_lat = lat_b.iter().any(|b| b.unmapped);

    let run_rows = |field_slice: &[f64],
                    out_rows: &mut [S],
                    lon_start: usize,
                    lon_count: usize,
                    has_nan_or_mask: bool| {
        if !has_nan_or_mask {
            for local_i in 0..lon_count {
                let lb = lon_b[lon_start + local_i];
                let out_row = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
                if lb.unmapped {
                    for slot in out_row.iter_mut() {
                        slot.put(f64::NAN);
                    }
                    continue;
                }
                let r0 = &field_slice[lb.left * nsrc_lat..(lb.left + 1) * nsrc_lat];
                let r1 = &field_slice[lb.right * nsrc_lat..(lb.right + 1) * nsrc_lat];
                let l_frac = lb.frac;
                if !any_unmapped_lat {
                    for (ilat, ab) in lat_b.iter().enumerate() {
                        let v00 = r0[ab.left];
                        let v10 = r1[ab.left];
                        let v01 = r0[ab.right];
                        let v11 = r1[ab.right];
                        let v0 = v00 + l_frac * (v10 - v00);
                        let v1 = v01 + l_frac * (v11 - v01);
                        out_row[ilat].put(v0 + ab.frac * (v1 - v0));
                    }
                } else {
                    for (ilat, ab) in lat_b.iter().enumerate() {
                        if ab.unmapped {
                            out_row[ilat].put(f64::NAN);
                        } else {
                            let v00 = r0[ab.left];
                            let v10 = r1[ab.left];
                            let v01 = r0[ab.right];
                            let v11 = r1[ab.right];
                            let v0 = v00 + l_frac * (v10 - v00);
                            let v1 = v01 + l_frac * (v11 - v01);
                            out_row[ilat].put(v0 + ab.frac * (v1 - v0));
                        }
                    }
                }
            }
            return;
        }

        let strict_propagate = !skipna || na_thres == 0.0;
        for local_i in 0..lon_count {
            let lb = lon_b[lon_start + local_i];
            let out_row = &mut out_rows[local_i * ntgt_lat..(local_i + 1) * ntgt_lat];
            if lb.unmapped {
                for slot in out_row.iter_mut() {
                    slot.put(f64::NAN);
                }
                continue;
            }
            let r0 = &field_slice[lb.left * nsrc_lat..(lb.left + 1) * nsrc_lat];
            let r1 = &field_slice[lb.right * nsrc_lat..(lb.right + 1) * nsrc_lat];
            let m0 = active_mask.map(|m| &m[lb.left * nsrc_lat..(lb.left + 1) * nsrc_lat]);
            let m1 = active_mask.map(|m| &m[lb.right * nsrc_lat..(lb.right + 1) * nsrc_lat]);
            let fx = lb.frac;
            let omx = 1.0 - fx;

            for (ilat, ab) in lat_b.iter().enumerate() {
                if ab.unmapped {
                    out_row[ilat].put(f64::NAN);
                    continue;
                }
                let fy = ab.frac;
                let omy = 1.0 - fy;
                let corners = [
                    (omx * omy, r0[ab.left], m0.is_none_or(|m| m[ab.left])),
                    (fx * omy, r1[ab.left], m1.is_none_or(|m| m[ab.left])),
                    (omx * fy, r0[ab.right], m0.is_none_or(|m| m[ab.right])),
                    (fx * fy, r1[ab.right], m1.is_none_or(|m| m[ab.right])),
                ];

                let mut num = 0.0_f64;
                let mut valid_w = 0.0_f64;
                let mut missing_w = 0.0_f64;
                for (w, v, ok) in corners {
                    if w > 0.0 {
                        if ok && !v.is_nan() {
                            num += w * v;
                            valid_w += w;
                        } else {
                            missing_w += w;
                        }
                    }
                }

                let val = if strict_propagate {
                    if missing_w == 0.0 && valid_w > 0.0 {
                        num / valid_w
                    } else {
                        f64::NAN
                    }
                } else if valid_w > 0.0 && (na_thres >= 1.0 || missing_w <= na_thres) {
                    num / valid_w
                } else {
                    f64::NAN
                };
                out_row[ilat].put(val);
            }
        }
    };

    let run_slice = |(field_slice, out_slice): (&[f64], &mut [S])| {
        let has_nan_or_mask = active_mask.is_some() || field_slice.iter().any(|v| v.is_nan());
        run_rows(field_slice, out_slice, 0, ntgt_lon, has_nan_or_mask);
    };

    if outer_size >= 2 && outer_size * tgt_plane >= PAR_WORK_THRESHOLD {
        let src = &field[..outer_size * src_plane];
        let out_ch = DisjointChunksMut::new(&mut out[..outer_size * tgt_plane], tgt_plane);
        par_for_each_index(out_ch.len(), &|idx| {
            run_slice((
                &src[idx * src_plane..(idx + 1) * src_plane],
                out_ch.take(idx),
            ));
        });
    } else if outer_size == 1 && tgt_plane >= PAR_WORK_THRESHOLD {
        let field_slice = &field[..src_plane];
        let has_nan_or_mask = active_mask.is_some() || slice_has_nan_par(field_slice);
        let tgt_block = (ntgt_lon / 4).clamp(16, 64);
        let out_ch = DisjointChunksMut::new(&mut out[..tgt_plane], tgt_block * ntgt_lat);
        par_for_each_index(out_ch.len(), &|b_idx| {
            let out_chunk = out_ch.take(b_idx);
            let lon_start = b_idx * tgt_block;
            let lon_count = out_chunk.len() / ntgt_lat;
            run_rows(
                field_slice,
                out_chunk,
                lon_start,
                lon_count,
                has_nan_or_mask,
            );
        });
    } else {
        for pair in field[..outer_size * src_plane]
            .chunks(src_plane)
            .zip(out[..outer_size * tgt_plane].chunks_mut(tgt_plane))
        {
            run_slice(pair);
        }
    }

    Ok(())
}

/// Bilinear interpolation on rectilinear `(..., nsrc_lon, nsrc_lat)` grids with precomputed 1D brackets.
pub fn bilinear_regrid_nd(
    field: &[f64],
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
    outer_size: usize,
    out: &mut [f64],
) -> Result<(), String> {
    bilinear_regrid_nd_impl(
        field, src_lon, src_lat, tgt_lon, tgt_lat, outer_size, false, false, false, 1.0, None, out,
    )
}

/// Bilinear interpolation with periodic longitude wrapping, out-of-domain NaN masking,
/// `skipna`, `na_thres`, and optional 2D source mask.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_regrid_nd_with_options(
    field: &[f64],
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
    outer_size: usize,
    periodic: bool,
    unmapped_to_nan: bool,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [f64],
) -> Result<(), String> {
    bilinear_regrid_nd_impl(
        field,
        src_lon,
        src_lat,
        tgt_lon,
        tgt_lat,
        outer_size,
        periodic,
        unmapped_to_nan,
        skipna,
        na_thres,
        mask,
        out,
    )
}

/// Bilinear interpolation writing directly into uninitialized memory.
pub fn bilinear_regrid_nd_uninit(
    field: &[f64],
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
    outer_size: usize,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    bilinear_regrid_nd_impl(
        field, src_lon, src_lat, tgt_lon, tgt_lat, outer_size, false, false, false, 1.0, None, out,
    )
}

/// Bilinear interpolation writing into uninitialized memory with periodic, out-of-domain NaN,
/// `skipna`, `na_thres`, and optional 2D source mask options.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_regrid_nd_uninit_with_options(
    field: &[f64],
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
    outer_size: usize,
    periodic: bool,
    unmapped_to_nan: bool,
    skipna: bool,
    na_thres: f64,
    mask: Option<&[bool]>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    bilinear_regrid_nd_impl(
        field,
        src_lon,
        src_lat,
        tgt_lon,
        tgt_lat,
        outer_size,
        periodic,
        unmapped_to_nan,
        skipna,
        na_thres,
        mask,
        out,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NearestLatOrder {
    Increasing,
    Decreasing,
    General,
}

fn classify_nearest_lat_order(src_lat: &[f64]) -> NearestLatOrder {
    if src_lat.len() <= 4
        || !src_lat
            .iter()
            .all(|&v| v.is_finite() && v.abs() <= FRAC_PI_2)
    {
        return NearestLatOrder::General;
    }
    if src_lat.windows(2).all(|w| w[1] > w[0]) {
        NearestLatOrder::Increasing
    } else if src_lat.windows(2).all(|w| w[1] < w[0]) {
        NearestLatOrder::Decreasing
    } else {
        NearestLatOrder::General
    }
}

/// Spherical great-circle nearest-neighbor flat source indices for `(ntgt_lon * ntgt_lat)`.
pub fn nearest_neighbor_indices(
    src_lon: &[f64],
    src_lat: &[f64],
    tgt_lon: &[f64],
    tgt_lat: &[f64],
) -> Result<Vec<isize>, String> {
    let nsrc_lon = src_lon.len();
    let nsrc_lat = src_lat.len();
    let ntgt_lon = tgt_lon.len();
    let ntgt_lat = tgt_lat.len();
    if nsrc_lon == 0 || nsrc_lat == 0 || ntgt_lon == 0 || ntgt_lat == 0 {
        return Err("grid coordinate arrays must not be empty".to_string());
    }

    let src_sin_lat: Vec<f64> = src_lat.iter().map(|v| v.sin()).collect();
    let src_cos_lat: Vec<f64> = src_lat.iter().map(|v| v.cos()).collect();
    let src_sin_lon: Vec<f64> = src_lon.iter().map(|v| v.sin()).collect();
    let src_cos_lon: Vec<f64> = src_lon.iter().map(|v| v.cos()).collect();
    let tgt_sin_lat: Vec<f64> = tgt_lat.iter().map(|v| v.sin()).collect();
    let tgt_cos_lat: Vec<f64> = tgt_lat.iter().map(|v| v.cos()).collect();
    let tgt_sin_lon: Vec<f64> = tgt_lon.iter().map(|v| v.sin()).collect();
    let tgt_cos_lon: Vec<f64> = tgt_lon.iter().map(|v| v.cos()).collect();

    let lat_order = classify_nearest_lat_order(src_lat);
    let needs_neg_lon =
        src_cos_lat.iter().any(|&c| c < 0.0) || tgt_cos_lat.iter().any(|&c| c < 0.0);

    let mut indices = vec![0_isize; ntgt_lon * ntgt_lat];

    let solve_row = |(ilon, row): (usize, &mut [isize])| {
        let sin_tl = tgt_sin_lon[ilon];
        let cos_tl = tgt_cos_lon[ilon];
        if !sin_tl.is_finite() || !cos_tl.is_finite() {
            return;
        }

        // Precompute longitude extrema and strict-prefix bounds for O(1) tie detection.
        let mut first_finite_lon: Option<usize> = None;
        let mut max_cos_dlon = f64::NEG_INFINITY;
        let mut best_pos_lon = 0_usize;
        let mut prefix_max_cos = f64::NEG_INFINITY;
        let mut has_prefix_pos = false;

        let mut min_cos_dlon = f64::INFINITY;
        let mut best_neg_lon = 0_usize;
        let mut prefix_min_cos = f64::INFINITY;
        let mut has_prefix_neg = false;

        for isrc_lon in 0..nsrc_lon {
            let cos_dlon = cos_tl * src_cos_lon[isrc_lon] + sin_tl * src_sin_lon[isrc_lon];
            if !cos_dlon.is_finite() {
                continue;
            }
            if first_finite_lon.is_none() {
                first_finite_lon = Some(isrc_lon);
            }
            if cos_dlon > max_cos_dlon {
                if max_cos_dlon.is_finite() {
                    prefix_max_cos = max_cos_dlon;
                    has_prefix_pos = true;
                }
                max_cos_dlon = cos_dlon;
                best_pos_lon = isrc_lon;
            }
            if needs_neg_lon && cos_dlon < min_cos_dlon {
                if min_cos_dlon.is_finite() {
                    prefix_min_cos = min_cos_dlon;
                    has_prefix_neg = true;
                }
                min_cos_dlon = cos_dlon;
                best_neg_lon = isrc_lon;
            }
        }

        let Some(first_lon) = first_finite_lon else {
            return;
        };

        let resolve_idx = |j: usize, a: f64, b: f64, score: f64| -> isize {
            let lon = if b > 0.0 {
                if has_prefix_pos && (a + b * prefix_max_cos) == score {
                    let mut found = best_pos_lon;
                    for isrc_lon in 0..best_pos_lon {
                        let cos_dlon =
                            cos_tl * src_cos_lon[isrc_lon] + sin_tl * src_sin_lon[isrc_lon];
                        if a + b * cos_dlon == score {
                            found = isrc_lon;
                            break;
                        }
                    }
                    found
                } else {
                    best_pos_lon
                }
            } else if b < 0.0 {
                if has_prefix_neg && (a + b * prefix_min_cos) == score {
                    let mut found = best_neg_lon;
                    for isrc_lon in 0..best_neg_lon {
                        let cos_dlon =
                            cos_tl * src_cos_lon[isrc_lon] + sin_tl * src_sin_lon[isrc_lon];
                        if a + b * cos_dlon == score {
                            found = isrc_lon;
                            break;
                        }
                    }
                    found
                } else {
                    best_neg_lon
                }
            } else {
                first_lon
            };
            (lon * nsrc_lat + j) as isize
        };

        for (itgt_lat, dst) in row.iter_mut().enumerate() {
            let sin_tp = tgt_sin_lat[itgt_lat];
            let cos_tp = tgt_cos_lat[itgt_lat];
            if !sin_tp.is_finite() || !cos_tp.is_finite() {
                *dst = 0;
                continue;
            }

            let mut best_score = -2.0_f64;
            let mut has_best = false;
            let mut best_lat = 0_usize;
            let mut best_a = 0.0_f64;
            let mut best_b = 0.0_f64;
            let mut best_idx: Option<isize> = None;

            let mut consider = |j: usize| -> (f64, f64) {
                let a = sin_tp * src_sin_lat[j];
                let b = cos_tp * src_cos_lat[j];
                let score = if b < 0.0 {
                    a + b * min_cos_dlon
                } else {
                    a + b * max_cos_dlon
                };
                if score > best_score {
                    best_score = score;
                    has_best = true;
                    best_lat = j;
                    best_a = a;
                    best_b = b;
                    best_idx = None;
                } else if has_best && score == best_score {
                    let cur_best = match best_idx {
                        Some(idx) => idx,
                        None => {
                            let idx = resolve_idx(best_lat, best_a, best_b, best_score);
                            best_idx = Some(idx);
                            idx
                        }
                    };
                    let cand = resolve_idx(j, a, b, score);
                    if cand < cur_best {
                        best_lat = j;
                        best_a = a;
                        best_b = b;
                        best_idx = Some(cand);
                    }
                }
                (score, best_score)
            };

            let unimodal_pos = if cos_tp >= 0.0 && max_cos_dlon > 0.0 {
                match lat_order {
                    NearestLatOrder::Increasing => {
                        let phi_eff = sin_tp.atan2(cos_tp * max_cos_dlon);
                        Some(src_lat.partition_point(|&v| v < phi_eff))
                    }
                    NearestLatOrder::Decreasing => {
                        let phi_eff = sin_tp.atan2(cos_tp * max_cos_dlon);
                        Some(src_lat.partition_point(|&v| v > phi_eff))
                    }
                    NearestLatOrder::General => None,
                }
            } else {
                None
            };

            if let Some(pos) = unimodal_pos {
                let lo = pos.saturating_sub(2);
                let hi = (pos + 3).min(nsrc_lat);
                let mut left_score = f64::NEG_INFINITY;
                let mut right_score = f64::NEG_INFINITY;
                let mut window_best = -2.0_f64;
                for j in lo..hi {
                    let (score, cur_best) = consider(j);
                    window_best = cur_best;
                    if j == lo {
                        left_score = score;
                    }
                    if j + 1 == hi {
                        right_score = score;
                    }
                }
                // Extend outward if an f64 rounding plateau reaches the window boundary.
                if lo > 0 && left_score == window_best {
                    let mut j = lo;
                    while j > 0 {
                        j -= 1;
                        let (score, cur_best) = consider(j);
                        window_best = cur_best;
                        if score < cur_best {
                            break;
                        }
                    }
                }
                if hi < nsrc_lat && right_score == window_best {
                    let mut j = hi;
                    while j < nsrc_lat {
                        let (score, cur_best) = consider(j);
                        if score < cur_best {
                            break;
                        }
                        j += 1;
                    }
                }
            } else {
                for j in 0..nsrc_lat {
                    let _ = consider(j);
                }
            }

            *dst = if !has_best {
                0
            } else if let Some(idx) = best_idx {
                idx
            } else {
                resolve_idx(best_lat, best_a, best_b, best_score)
            };
        }
    };

    let lat_work_per_tgt = match lat_order {
        NearestLatOrder::Increasing | NearestLatOrder::Decreasing => {
            ((usize::BITS - nsrc_lat.leading_zeros()) as usize).saturating_add(4)
        }
        NearestLatOrder::General => nsrc_lat,
    };
    let work = ntgt_lon.saturating_mul(nsrc_lon).saturating_add(
        ntgt_lon
            .saturating_mul(ntgt_lat)
            .saturating_mul(lat_work_per_tgt),
    );

    if ntgt_lon >= 2 && work >= PAR_WORK_THRESHOLD * 4 {
        let idx_ch = DisjointChunksMut::new(&mut indices, ntgt_lat);
        par_for_each_index(idx_ch.len(), &|row| {
            solve_row((row, idx_ch.take(row)));
        });
    } else {
        for pair in indices.chunks_mut(ntgt_lat).enumerate() {
            solve_row(pair);
        }
    }

    Ok(indices)
}

/// Apply precomputed flat `indices` to an arbitrary-dtype buffer `(outer_size, source_size * itemsize)`.
pub fn nearest_regrid_apply_bytes(
    field_bytes: &[u8],
    indices: &[isize],
    outer_size: usize,
    source_size: usize,
    itemsize: usize,
    out_bytes: &mut [u8],
) -> Result<(), String> {
    let target_size = indices.len();
    for &idx in indices {
        if idx < 0 || (idx as usize) >= source_size {
            return Err("nearest_regrid_apply indices are out of bounds".to_string());
        }
    }
    if itemsize == 0 || outer_size == 0 || target_size == 0 {
        return Ok(());
    }
    let src_stride = source_size
        .checked_mul(itemsize)
        .ok_or_else(|| "nearest_regrid_apply source stride overflow".to_string())?;
    let tgt_stride = target_size
        .checked_mul(itemsize)
        .ok_or_else(|| "nearest_regrid_apply target stride overflow".to_string())?;
    let total_src = outer_size
        .checked_mul(src_stride)
        .ok_or_else(|| "nearest_regrid_apply source buffer size overflow".to_string())?;
    let total_tgt = outer_size
        .checked_mul(tgt_stride)
        .ok_or_else(|| "nearest_regrid_apply output buffer size overflow".to_string())?;
    if field_bytes.len() < total_src || out_bytes.len() < total_tgt {
        return Err("nearest_regrid_apply buffer too small".to_string());
    }

    let run_slice = |(src_s, dst_s): (&[u8], &mut [u8])| {
        for (itgt, &src_idx) in indices.iter().enumerate() {
            let s_off = (src_idx as usize) * itemsize;
            let d_off = itgt * itemsize;
            dst_s[d_off..d_off + itemsize].copy_from_slice(&src_s[s_off..s_off + itemsize]);
        }
    };

    if outer_size >= 2 && outer_size.saturating_mul(target_size) >= PAR_WORK_THRESHOLD {
        let src = &field_bytes[..total_src];
        let dst_ch = DisjointChunksMut::new(&mut out_bytes[..total_tgt], tgt_stride);
        par_for_each_range(total_src, src_stride, &|idx, s0, s1| {
            run_slice((&src[s0..s1], dst_ch.take(idx)));
        });
    } else {
        for pair in field_bytes[..total_src]
            .chunks(src_stride)
            .zip(out_bytes[..total_tgt].chunks_mut(tgt_stride))
        {
            run_slice(pair);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conservative_and_bilinear_identity() {
        let lat = [-0.5, 0.0, 0.5];
        let lon = [0.0, 1.5, 3.0, 4.5];
        let wl = conservative_latitude_weights(&lat, &lat).unwrap();
        let wx = conservative_longitude_weights(&lon, &lon).unwrap();
        let f = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let mut out_c = vec![0.0; 12];
        conservative_regrid(&f, &wx, &wl, 1, 4, 3, 4, 3, &mut out_c);
        for (&a, &b) in f.iter().zip(out_c.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        let mut out_b = vec![0.0; 12];
        bilinear_regrid_nd(&f, &lon, &lat, &lon, &lat, 1, &mut out_b).unwrap();
        for (&a, &b) in f.iter().zip(out_b.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn conservative_sparse_dense_and_nan_parity() {
        // Test both sparse (radian) and dense (degree-aliased) weights with and without NaNs.
        let nsrc_lon = 24;
        let nsrc_lat = 13;
        let ntgt_lon = 12;
        let ntgt_lat = 7;

        let slon_rad: Vec<f64> = (0..nsrc_lon)
            .map(|i| (i as f64) * (2.0 * PI / nsrc_lon as f64))
            .collect();
        let slat_rad: Vec<f64> = (0..nsrc_lat)
            .map(|i| -1.5 + (i as f64) * (3.0 / (nsrc_lat - 1) as f64))
            .collect();
        let tlon_rad: Vec<f64> = (0..ntgt_lon)
            .map(|i| (i as f64) * (2.0 * PI / ntgt_lon as f64))
            .collect();
        let tlat_rad: Vec<f64> = (0..ntgt_lat)
            .map(|i| -1.4 + (i as f64) * (2.8 / (ntgt_lat - 1) as f64))
            .collect();

        let wl_sparse = conservative_latitude_weights(&slat_rad, &tlat_rad).unwrap();
        let wx_sparse = conservative_longitude_weights(&slon_rad, &tlon_rad).unwrap();

        // Dense valid non-negative weights (e.g. wide overlapping bins / smoothing)
        let mut wl_dense = vec![0.0_f64; ntgt_lat * nsrc_lat];
        for ity in 0..ntgt_lat {
            for isy in 0..nsrc_lat {
                if (ity + isy) % 2 == 0 {
                    wl_dense[ity * nsrc_lat + isy] = 1.0 + (isy as f64) * 0.1;
                }
            }
            let s: f64 = wl_dense[ity * nsrc_lat..(ity + 1) * nsrc_lat].iter().sum();
            for v in &mut wl_dense[ity * nsrc_lat..(ity + 1) * nsrc_lat] {
                *v /= s;
            }
        }
        let mut wx_dense = vec![0.0_f64; ntgt_lon * nsrc_lon];
        for itx in 0..ntgt_lon {
            for isx in 0..nsrc_lon {
                if (itx + isx) % 2 == 0 {
                    wx_dense[itx * nsrc_lon + isx] = 1.0 + (isx as f64) * 0.05;
                }
            }
            let s: f64 = wx_dense[itx * nsrc_lon..(itx + 1) * nsrc_lon].iter().sum();
            for v in &mut wx_dense[itx * nsrc_lon..(itx + 1) * nsrc_lon] {
                *v /= s;
            }
        }

        let outer = 4;
        let mut field = vec![0.0_f64; outer * nsrc_lon * nsrc_lat];
        for (idx, v) in field.iter_mut().enumerate() {
            *v = ((idx * 17 + 3) % 97) as f64 * 0.25 - 10.0;
        }
        field[5] = f64::NAN;
        field[nsrc_lon * nsrc_lat + 10] = f64::NAN;
        field[2 * nsrc_lon * nsrc_lat + 30] = f64::NAN;

        let naive = |f: &[f64], wx: &[f64], wl: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; outer * ntgt_lon * ntgt_lat];
            for o in 0..outer {
                let fs = &f[o * nsrc_lon * nsrc_lat..];
                let os = &mut out[o * ntgt_lon * ntgt_lat..];
                for itx in 0..ntgt_lon {
                    for ity in 0..ntgt_lat {
                        let mut num = 0.0;
                        let mut den = 0.0;
                        for isx in 0..nsrc_lon {
                            let wxv = wx[itx * nsrc_lon + isx];
                            if wxv <= 0.0 {
                                continue;
                            }
                            for isy in 0..nsrc_lat {
                                let wlv = wl[ity * nsrc_lat + isy];
                                if wlv <= 0.0 {
                                    continue;
                                }
                                let v = fs[isx * nsrc_lat + isy];
                                if !v.is_nan() {
                                    let w = wxv * wlv;
                                    num += w * v;
                                    den += w;
                                }
                            }
                        }
                        os[itx * ntgt_lat + ity] = if den > 0.0 { num / den } else { f64::NAN };
                    }
                }
            }
            out
        };

        for (name, (wx, wl)) in [
            ("sparse", (wx_sparse, wl_sparse)),
            ("dense", (wx_dense, wl_dense)),
        ] {
            let expected = naive(&field, &wx, &wl);
            let mut got = vec![0.0_f64; expected.len()];
            conservative_regrid(
                &field, &wx, &wl, outer, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, &mut got,
            );
            for (idx, (a, b)) in expected.iter().zip(got.iter()).enumerate() {
                if a.is_nan() {
                    assert!(b.is_nan(), "{name} idx={idx} expected NaN got {b}");
                } else {
                    assert!((a - b).abs() < 1e-13, "{name} idx={idx} diff: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn conservative_negative_weights_degree_parity() {
        let slon: Vec<f64> = (0..360).map(|i| i as f64).collect();
        let slat: Vec<f64> = (0..181).map(|i| -90.0 + i as f64).collect();
        let tlon: Vec<f64> = (0..180).map(|i| 1.0 + 2.0 * i as f64).collect();
        let tlat: Vec<f64> = (0..91).map(|i| -88.0 + 2.0 * i as f64).collect();

        let wlon = conservative_longitude_weights(&slon, &tlon).unwrap();
        let wlat = conservative_latitude_weights(&slat, &tlat).unwrap();
        assert!(wlat.iter().any(|&w| w < 0.0));

        let outer = 3usize;
        let nsrc_lon = 360usize;
        let nsrc_lat = 181usize;
        let ntgt_lon = 180usize;
        let ntgt_lat = 91usize;
        let mut field = vec![0.0_f64; outer * nsrc_lon * nsrc_lat];
        for (i, v) in field.iter_mut().enumerate() {
            *v = ((i * 31 + 7) % 113) as f64 * 0.3 - 15.0;
        }
        // Frame 2 has NaNs to verify NaN + negative weight parity too.
        field[2 * nsrc_lon * nsrc_lat + 41] = f64::NAN;
        field[2 * nsrc_lon * nsrc_lat + 180 * nsrc_lat + 83] = f64::NAN;

        let legacy_ref = |f: &[f64]| -> Vec<f64> {
            let bounds = |w: &[f64], ncol: usize| -> Vec<(usize, usize)> {
                w.chunks_exact(ncol)
                    .map(|row| {
                        let mut s = ncol;
                        let mut e = 0usize;
                        for (j, &v) in row.iter().enumerate() {
                            if v > 0.0 {
                                if s == ncol {
                                    s = j;
                                }
                                e = j + 1;
                            }
                        }
                        if s == ncol {
                            (0, ncol)
                        } else {
                            (s, e)
                        }
                    })
                    .collect()
            };
            let lon_b = bounds(&wlon, nsrc_lon);
            let lat_b = bounds(&wlat, nsrc_lat);
            let mut out = vec![0.0_f64; outer * ntgt_lon * ntgt_lat];
            for o in 0..outer {
                let fs = &f[o * nsrc_lon * nsrc_lat..];
                let os = &mut out[o * ntgt_lon * ntgt_lat..];
                let mut tmp_t = vec![0.0_f64; nsrc_lon * ntgt_lat];
                let mut tmp_c = vec![0.0_f64; nsrc_lon * ntgt_lat];
                for isx in 0..nsrc_lon {
                    let fr = &fs[isx * nsrc_lat..];
                    for ity in 0..ntgt_lat {
                        let (s, e) = lat_b[ity];
                        let lw = &wlat[ity * nsrc_lat..];
                        let mut tot = 0.0;
                        let mut cnt = 0.0;
                        for isy in s..e {
                            let val = fr[isy];
                            if !val.is_nan() {
                                tot += lw[isy] * val;
                                cnt += lw[isy];
                            }
                        }
                        tmp_t[isx * ntgt_lat + ity] = tot;
                        tmp_c[isx * ntgt_lat + ity] = cnt;
                    }
                }
                for itx in 0..ntgt_lon {
                    let (s, e) = lon_b[itx];
                    let lw = &wlon[itx * nsrc_lon..];
                    for ity in 0..ntgt_lat {
                        let mut tot = 0.0;
                        let mut cnt = 0.0;
                        for isx in s..e {
                            tot += lw[isx] * tmp_t[isx * ntgt_lat + ity];
                            cnt += lw[isx] * tmp_c[isx * ntgt_lat + ity];
                        }
                        os[itx * ntgt_lat + ity] = if cnt > 0.0 { tot / cnt } else { f64::NAN };
                    }
                }
            }
            out
        };

        let expected = legacy_ref(&field);
        let mut got = vec![0.0_f64; expected.len()];
        conservative_regrid(
            &field, &wlon, &wlat, outer, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, &mut got,
        );
        for (idx, (a, b)) in expected.iter().zip(got.iter()).enumerate() {
            if a.is_nan() {
                assert!(b.is_nan(), "idx={idx} expected NaN got {b}");
            } else {
                assert!((a - b).abs() < 1e-13, "idx={idx} diff: {a} vs {b}");
            }
        }
    }

    #[test]
    fn nearest_regrid_apply_bytes_handles_zero_itemsize_and_outer_size() {
        let mut out = [];
        // Valid indices with zero itemsize must succeed without panicking in chunks(0).
        nearest_regrid_apply_bytes(&[], &[0, 3, 1], 2, 4, 0, &mut out).unwrap();
        // Valid indices with zero outer_size must succeed without panicking.
        nearest_regrid_apply_bytes(&[], &[0, 2], 0, 4, 8, &mut out).unwrap();
        // Out-of-bounds indices must still be rejected even when itemsize == 0 or outer_size == 0.
        assert!(nearest_regrid_apply_bytes(&[], &[0, 4], 2, 4, 0, &mut out).is_err());
        assert!(nearest_regrid_apply_bytes(&[], &[-1], 0, 4, 8, &mut out).is_err());
        assert!(nearest_regrid_apply_bytes(&[], &[0], 1, 0, 0, &mut out).is_err());
    }

    fn naive_nearest_neighbor_indices(
        src_lon: &[f64],
        src_lat: &[f64],
        tgt_lon: &[f64],
        tgt_lat: &[f64],
    ) -> Vec<isize> {
        let nsrc_lon = src_lon.len();
        let nsrc_lat = src_lat.len();
        let ntgt_lon = tgt_lon.len();
        let ntgt_lat = tgt_lat.len();
        let src_sin_lat: Vec<f64> = src_lat.iter().map(|v| v.sin()).collect();
        let src_cos_lat: Vec<f64> = src_lat.iter().map(|v| v.cos()).collect();
        let src_sin_lon: Vec<f64> = src_lon.iter().map(|v| v.sin()).collect();
        let src_cos_lon: Vec<f64> = src_lon.iter().map(|v| v.cos()).collect();
        let tgt_sin_lat: Vec<f64> = tgt_lat.iter().map(|v| v.sin()).collect();
        let tgt_cos_lat: Vec<f64> = tgt_lat.iter().map(|v| v.cos()).collect();
        let tgt_sin_lon: Vec<f64> = tgt_lon.iter().map(|v| v.sin()).collect();
        let tgt_cos_lon: Vec<f64> = tgt_lon.iter().map(|v| v.cos()).collect();

        let mut out = vec![0_isize; ntgt_lon * ntgt_lat];
        for ilon in 0..ntgt_lon {
            let sin_tl = tgt_sin_lon[ilon];
            let cos_tl = tgt_cos_lon[ilon];
            for itgt_lat in 0..ntgt_lat {
                let sin_tp = tgt_sin_lat[itgt_lat];
                let cos_tp = tgt_cos_lat[itgt_lat];
                let mut best_score = -2.0_f64;
                let mut best_index = 0_isize;
                for isrc_lon in 0..nsrc_lon {
                    let cos_dlon = cos_tl * src_cos_lon[isrc_lon] + sin_tl * src_sin_lon[isrc_lon];
                    let base_idx = isrc_lon * nsrc_lat;
                    for isrc_lat in 0..nsrc_lat {
                        let score = sin_tp * src_sin_lat[isrc_lat]
                            + cos_tp * src_cos_lat[isrc_lat] * cos_dlon;
                        let cur_idx = (base_idx + isrc_lat) as isize;
                        if score > best_score
                            || ((score - best_score).abs() <= 1e-15 && cur_idx < best_index)
                        {
                            best_score = score;
                            best_index = cur_idx;
                        }
                    }
                }
                out[ilon * ntgt_lat + itgt_lat] = best_index;
            }
        }
        out
    }

    #[test]
    fn nearest_neighbor_indices_exact_parity_across_grid_types() {
        let linspace = |start: f64, end: f64, n: usize| -> Vec<f64> {
            if n == 1 {
                return vec![start];
            }
            (0..n)
                .map(|i| start + (end - start) * (i as f64) / ((n - 1) as f64))
                .collect()
        };

        // 1. Regular monotonic radian grid (including poles)
        let slon_reg = linspace(0.0, 2.0 * PI * (35.0 / 36.0), 36);
        let slat_reg = linspace(-FRAC_PI_2, FRAC_PI_2, 19);
        let tlon_reg = linspace(0.05, 2.0 * PI - 0.05, 25);
        let tlat_reg = linspace(-FRAC_PI_2, FRAC_PI_2, 15);
        assert_eq!(
            nearest_neighbor_indices(&slon_reg, &slat_reg, &tlon_reg, &tlat_reg).unwrap(),
            naive_nearest_neighbor_indices(&slon_reg, &slat_reg, &tlon_reg, &tlat_reg),
            "regular radian grid mismatch"
        );

        // 2. Descending latitude grid
        let slat_desc: Vec<f64> = slat_reg.iter().copied().rev().collect();
        let tlat_desc: Vec<f64> = tlat_reg.iter().copied().rev().collect();
        assert_eq!(
            nearest_neighbor_indices(&slon_reg, &slat_desc, &tlon_reg, &tlat_desc).unwrap(),
            naive_nearest_neighbor_indices(&slon_reg, &slat_desc, &tlon_reg, &tlat_desc),
            "descending radian grid mismatch"
        );

        // 3. Irregular and non-monotonic grids
        let slon_irr = vec![0.0, 0.3, 0.31, 1.9, 2.5, 4.1, 5.8, 1.1];
        let slat_irr = vec![-1.4, -0.2, 0.5, -0.8, 1.2, 0.0, 1.55];
        let tlon_irr = vec![0.15, 0.305, 2.2, 3.9, 6.2];
        let tlat_irr = vec![-1.5, -0.5, 0.0, 0.85, 1.56];
        assert_eq!(
            nearest_neighbor_indices(&slon_irr, &slat_irr, &tlon_irr, &tlat_irr).unwrap(),
            naive_nearest_neighbor_indices(&slon_irr, &slat_irr, &tlon_irr, &tlat_irr),
            "irregular/non-monotonic grid mismatch"
        );

        // 4. Poles, exact midpoint ties, and dense polar plateau
        let slon_mid = vec![0.0, FRAC_PI_2, PI, 1.5 * PI];
        let slat_mid = vec![
            -FRAC_PI_2,
            -0.5,
            0.0,
            0.5,
            FRAC_PI_2 - 1e-9,
            FRAC_PI_2 - 5e-10,
            FRAC_PI_2 - 2e-10,
            FRAC_PI_2 - 1e-10,
            FRAC_PI_2,
        ];
        let tlon_mid = vec![
            0.0,
            PI / 4.0,
            FRAC_PI_2,
            0.75 * PI,
            PI,
            1.25 * PI,
            1.75 * PI,
        ];
        let tlat_mid = vec![-FRAC_PI_2, -0.25, 0.0, 0.25, FRAC_PI_2];
        assert_eq!(
            nearest_neighbor_indices(&slon_mid, &slat_mid, &tlon_mid, &tlat_mid).unwrap(),
            naive_nearest_neighbor_indices(&slon_mid, &slat_mid, &tlon_mid, &tlat_mid),
            "pole and midpoint tie grid mismatch"
        );

        // 5. Regional grid with max_cos_dlon <= 0.0 (target > 90 deg away in longitude)
        let slon_region = linspace(0.0, 0.5, 10);
        let slat_region = linspace(-1.0, 1.0, 15);
        let tlon_far = linspace(PI - 0.3, PI + 0.3, 9);
        let tlat_far = linspace(-1.2, 1.2, 11);
        assert_eq!(
            nearest_neighbor_indices(&slon_region, &slat_region, &tlon_far, &tlat_far).unwrap(),
            naive_nearest_neighbor_indices(&slon_region, &slat_region, &tlon_far, &tlat_far),
            "regional max_cos_dlon <= 0 grid mismatch"
        );

        // 6. Degree-valued coordinates (produce negative cosines of latitude)
        let slon_deg = linspace(0.0, 355.0, 72);
        let slat_deg = linspace(-88.0, 88.0, 36);
        let tlon_deg = linspace(2.5, 352.5, 40);
        let tlat_deg = linspace(-85.0, 85.0, 21);
        assert_eq!(
            nearest_neighbor_indices(&slon_deg, &slat_deg, &tlon_deg, &tlat_deg).unwrap(),
            naive_nearest_neighbor_indices(&slon_deg, &slat_deg, &tlon_deg, &tlat_deg),
            "degree-valued grid mismatch"
        );

        // 7. NaN coordinates in src_lon, src_lat, tgt_lon, tgt_lat (including index 0 and all-NaN)
        let slon_nan = vec![f64::NAN, 0.0, 1.0, f64::NAN, 2.5];
        let slat_nan = vec![-1.0, f64::NAN, 0.0, 0.7, FRAC_PI_2];
        let tlon_nan = vec![f64::NAN, 0.5, 2.0];
        let tlat_nan = vec![-0.5, f64::NAN, FRAC_PI_2];
        assert_eq!(
            nearest_neighbor_indices(&slon_nan, &slat_nan, &tlon_nan, &tlat_nan).unwrap(),
            naive_nearest_neighbor_indices(&slon_nan, &slat_nan, &tlon_nan, &tlat_nan),
            "partial NaN grid mismatch"
        );

        let all_nan = vec![f64::NAN; 3];
        assert_eq!(
            nearest_neighbor_indices(&all_nan, &slat_nan, &tlon_nan, &tlat_nan).unwrap(),
            naive_nearest_neighbor_indices(&all_nan, &slat_nan, &tlon_nan, &tlat_nan),
            "all-NaN src_lon mismatch"
        );
        assert_eq!(
            nearest_neighbor_indices(&slon_nan, &all_nan, &tlon_nan, &tlat_nan).unwrap(),
            naive_nearest_neighbor_indices(&slon_nan, &all_nan, &tlon_nan, &tlat_nan),
            "all-NaN src_lat mismatch"
        );
    }

    #[test]
    fn nearest_neighbor_indices_large_grid_scaling_regression() {
        let nsrc_lon = 720usize;
        let nsrc_lat = 361usize;
        let ntgt_lon = 360usize;
        let ntgt_lat = 181usize;

        let slon: Vec<f64> = (0..nsrc_lon)
            .map(|i| (i as f64) * (2.0 * PI / nsrc_lon as f64))
            .collect();
        let slat: Vec<f64> = (0..nsrc_lat)
            .map(|i| -FRAC_PI_2 + (i as f64) * (PI / (nsrc_lat - 1) as f64))
            .collect();
        let tlon: Vec<f64> = (0..ntgt_lon)
            .map(|i| (i as f64) * (2.0 * PI / ntgt_lon as f64))
            .collect();
        let tlat: Vec<f64> = (0..ntgt_lat)
            .map(|i| -FRAC_PI_2 + (i as f64) * (PI / (ntgt_lat - 1) as f64))
            .collect();

        let start = std::time::Instant::now();
        let indices = nearest_neighbor_indices(&slon, &slat, &tlon, &tlat).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(indices.len(), ntgt_lon * ntgt_lat);
        let src_total = (nsrc_lon * nsrc_lat) as isize;
        assert!(indices.iter().all(|&idx| idx >= 0 && idx < src_total));

        // Verify exact match on sampled target points against direct brute-force calculation.
        for &(itx, ity) in &[
            (0, 0),
            (0, ntgt_lat - 1),
            (ntgt_lon / 2, ntgt_lat / 2),
            (ntgt_lon - 1, ntgt_lat - 1),
        ] {
            let expected =
                naive_nearest_neighbor_indices(&slon, &slat, &[tlon[itx]], &[tlat[ity]])[0];
            assert_eq!(indices[itx * ntgt_lat + ity], expected);
        }

        // In release mode, separable search must complete well under 1 second
        // (the legacy 4D brute-force scan took ~24 seconds on 4 cores).
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "720x361 -> 360x181 nearest_neighbor_indices regressed to {:.3}s",
            elapsed.as_secs_f64()
        );
        let _ = elapsed;
    }

    #[test]
    fn conservative_regional_bounds_and_unmapped_to_nan() {
        // Regional CONUS-like grid in radians: lon [240..280] deg, lat [30..50] deg.
        let src_lon: Vec<f64> = [245.0_f64, 255.0, 265.0, 275.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        let src_lat: Vec<f64> = [35.0_f64, 45.0].iter().map(|d| d.to_radians()).collect();
        // Target extends outside source in both lon and lat.
        let tgt_lon: Vec<f64> = [220.0_f64, 250.0, 270.0, 310.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        let tgt_lat: Vec<f64> = [10.0_f64, 40.0, 70.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();

        let wl =
            conservative_latitude_weights_with_options(&src_lat, &tgt_lat, None, None, true, true)
                .unwrap();
        let wx = conservative_longitude_weights_with_options(
            &src_lon, &tgt_lon, None, None, false, true,
        )
        .unwrap();

        // Out-of-domain rows (tgt_lat[0]=10, tgt_lat[2]=70; tgt_lon[0]=220, tgt_lon[3]=310)
        // must be identically 0.0 (no pole stretching, no global wrap, no 1/N fill).
        assert!(wl[0..2].iter().all(|&v| v == 0.0));
        assert!((wl[2..4].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(wl[4..6].iter().all(|&v| v == 0.0));

        assert!(wx[0..4].iter().all(|&v| v == 0.0));
        assert!((wx[4..8].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((wx[8..12].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(wx[12..16].iter().all(|&v| v == 0.0));

        let field = vec![10.0_f64; src_lon.len() * src_lat.len()];
        let mut out = vec![0.0_f64; tgt_lon.len() * tgt_lat.len()];
        conservative_regrid_with_options(
            &field,
            &wx,
            &wl,
            1,
            src_lon.len(),
            src_lat.len(),
            tgt_lon.len(),
            tgt_lat.len(),
            true,
            1.0,
            None,
            &mut out,
        )
        .unwrap();

        for ix in 0..tgt_lon.len() {
            for iy in 0..tgt_lat.len() {
                let v = out[ix * tgt_lat.len() + iy];
                if (ix == 1 || ix == 2) && iy == 1 {
                    assert!((v - 10.0).abs() < 1e-12);
                } else {
                    assert!(v.is_nan(), "expected NaN at ({ix}, {iy}), got {v}");
                }
            }
        }

        // Explicit non-monotonic bounds must be rejected.
        let bad_bounds = [0.0, 0.5, 0.4, 1.0, 1.5];
        assert!(conservative_longitude_weights_with_options(
            &src_lon,
            &tgt_lon,
            Some(&bad_bounds),
            None,
            false,
            true,
        )
        .is_err());
    }

    #[test]
    fn conservative_skipna_na_thres_and_mask() {
        // 2x2 uniform source cells merged into 1x1 target cell with equal area weights in lon
        // and symmetric lat around 0 -> each of the 4 source cells has weight exactly 0.25.
        let src_lon = [0.25_f64, 0.75];
        let src_lon_b = [0.0_f64, 0.5, 1.0];
        let tgt_lon = [0.5_f64];
        let tgt_lon_b = [0.0_f64, 1.0];

        let src_lat = [-0.25_f64, 0.25];
        let src_lat_b = [-0.5_f64, 0.0, 0.5];
        let tgt_lat = [0.0_f64];
        let tgt_lat_b = [-0.5_f64, 0.5];

        let wx = conservative_longitude_weights_with_options(
            &src_lon,
            &tgt_lon,
            Some(&src_lon_b),
            Some(&tgt_lon_b),
            false,
            true,
        )
        .unwrap();
        let wl = conservative_latitude_weights_with_options(
            &src_lat,
            &tgt_lat,
            Some(&src_lat_b),
            Some(&tgt_lat_b),
            true,
            true,
        )
        .unwrap();

        // 1 of 4 cells is NaN -> missing fraction = 0.25; mean of remaining 3 cells = (2 + 4 + 6)/3 = 4.0.
        let field = [f64::NAN, 2.0, 4.0, 6.0];
        let mut out = [0.0_f64; 1];

        // skipna=false -> NaN
        conservative_regrid_with_options(
            &field, &wx, &wl, 1, 2, 2, 1, 1, false, 1.0, None, &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());

        // skipna=true, na_thres=0.2 (< 0.25) -> NaN
        conservative_regrid_with_options(
            &field, &wx, &wl, 1, 2, 2, 1, 1, true, 0.2, None, &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());

        // skipna=true, na_thres=0.25 -> valid (4.0)
        conservative_regrid_with_options(
            &field, &wx, &wl, 1, 2, 2, 1, 1, true, 0.25, None, &mut out,
        )
        .unwrap();
        assert!((out[0] - 4.0).abs() < 1e-12);

        // 2D source mask masking 2 of 4 cells (missing fraction = 0.5) on a NaN-free field.
        let clean = [100.0, 2.0, 200.0, 6.0];
        let mask = [false, true, false, true];
        conservative_regrid_with_options(
            &clean,
            &wx,
            &wl,
            1,
            2,
            2,
            1,
            1,
            true,
            0.49,
            Some(&mask),
            &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());

        conservative_regrid_with_options(
            &clean,
            &wx,
            &wl,
            1,
            2,
            2,
            1,
            1,
            true,
            0.5,
            Some(&mask),
            &mut out,
        )
        .unwrap();
        assert!((out[0] - 4.0).abs() < 1e-12);

        // Invalid na_thres rejected.
        assert!(conservative_regrid_with_options(
            &clean, &wx, &wl, 1, 2, 2, 1, 1, true, 1.5, None, &mut out
        )
        .is_err());
        assert!(conservative_regrid_with_options(
            &clean, &wx, &wl, 1, 2, 2, 1, 1, true, -0.1, None, &mut out
        )
        .is_err());
    }

    #[test]
    fn bilinear_periodic_meridian_wrap_and_unmapped_to_nan() {
        // Source grid: [0, 90, 180, 270] deg in radians; lat [-45, 0, 45] deg.
        let src_lon: Vec<f64> = [0.0_f64, 90.0, 180.0, 270.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        let src_lat: Vec<f64> = [-45.0_f64, 0.0, 45.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();

        // Linear-in-cos-lon test: f(lon, lat) = cos(lon) + 2*lat
        let mut field = vec![0.0_f64; src_lon.len() * src_lat.len()];
        for (ix, &x) in src_lon.iter().enumerate() {
            for (iy, &y) in src_lat.iter().enumerate() {
                field[ix * src_lat.len() + iy] = x.cos() + 2.0 * y;
            }
        }

        // Target crosses the 0/360 seam at -45 deg (= 315 deg) and +315 deg.
        let tgt_lon: Vec<f64> = [-45.0_f64, 315.0].iter().map(|d| d.to_radians()).collect();
        let tgt_lat: Vec<f64> = [0.0_f64].iter().map(|d| d.to_radians()).collect();
        let mut out = vec![0.0_f64; 2];

        bilinear_regrid_nd_with_options(
            &field, &src_lon, &src_lat, &tgt_lon, &tgt_lat, 1, true, true, false, 1.0, None,
            &mut out,
        )
        .unwrap();

        // At 315 deg (midpoint between 270 deg where cos=0 and 0 deg where cos=1),
        // linear interpolation across the meridian gives 0.5!
        assert!((out[0] - 0.5).abs() < 1e-12, "got {}", out[0]);
        assert!((out[1] - 0.5).abs() < 1e-12, "got {}", out[1]);

        // Non-periodic with unmapped_to_nan=true marks both -45 deg and 315 deg as NaN.
        bilinear_regrid_nd_with_options(
            &field, &src_lon, &src_lat, &tgt_lon, &tgt_lat, 1, false, true, false, 1.0, None,
            &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());
        assert!(out[1].is_nan());
    }

    #[test]
    fn bilinear_skipna_na_thres_and_mask() {
        let src_lon = [0.0_f64, 1.0];
        let src_lat = [0.0_f64, 1.0];
        let tgt_lon = [0.5_f64];
        let tgt_lat = [0.5_f64];
        let field = [f64::NAN, 2.0, 4.0, 6.0];
        let mut out = [0.0_f64; 1];

        // skipna=false -> NaN
        bilinear_regrid_nd_with_options(
            &field, &src_lon, &src_lat, &tgt_lon, &tgt_lat, 1, false, true, false, 1.0, None,
            &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());

        // skipna=true, na_thres=0.2 (< 0.25) -> NaN
        bilinear_regrid_nd_with_options(
            &field, &src_lon, &src_lat, &tgt_lon, &tgt_lat, 1, false, true, true, 0.2, None,
            &mut out,
        )
        .unwrap();
        assert!(out[0].is_nan());

        // skipna=true, na_thres=0.25 -> 4.0
        bilinear_regrid_nd_with_options(
            &field, &src_lon, &src_lat, &tgt_lon, &tgt_lat, 1, false, true, true, 0.25, None,
            &mut out,
        )
        .unwrap();
        assert!((out[0] - 4.0).abs() < 1e-12);

        // Exact hit on valid corner (1.0, 1.0) with skipna=false must NOT be poisoned by NaN at (0, 0).
        bilinear_regrid_nd_with_options(
            &field,
            &src_lon,
            &src_lat,
            &[1.0],
            &[1.0],
            1,
            false,
            true,
            false,
            1.0,
            None,
            &mut out,
        )
        .unwrap();
        assert!((out[0] - 6.0).abs() < 1e-12);

        // 2D source mask with skipna=true and na_thres=0.5
        let clean = [100.0, 2.0, 200.0, 6.0];
        let mask = [false, true, false, true];
        bilinear_regrid_nd_with_options(
            &clean,
            &src_lon,
            &src_lat,
            &tgt_lon,
            &tgt_lat,
            1,
            false,
            true,
            true,
            0.5,
            Some(&mask),
            &mut out,
        )
        .unwrap();
        assert!((out[0] - 4.0).abs() < 1e-12);
    }

    fn assert_f64_slices_close(expected: &[f64], got: &[f64], tol: f64, label: &str) {
        assert_eq!(expected.len(), got.len(), "{label}: length mismatch");
        for (idx, (&a, &b)) in expected.iter().zip(got.iter()).enumerate() {
            if a.is_nan() {
                assert!(b.is_nan(), "{label} idx={idx}: expected NaN, got {b}");
            } else {
                assert!(
                    (a - b).abs() <= tol,
                    "{label} idx={idx}: expected {a}, got {b} (diff={})",
                    (a - b).abs()
                );
            }
        }
    }

    fn conservative_serial_ref(
        field: &[f64],
        lon_weights: &[f64],
        lat_weights: &[f64],
        nsrc_lon: usize,
        nsrc_lat: usize,
        ntgt_lon: usize,
        ntgt_lat: usize,
        skipna: bool,
        na_thres: f64,
        mask: Option<&[bool]>,
    ) -> Vec<f64> {
        let lon_plan = WeightPlan::build(lon_weights, ntgt_lon, nsrc_lon);
        let lat_plan = WeightPlan::build(lat_weights, ntgt_lat, nsrc_lat);
        let lat_sums = match &lat_plan {
            WeightPlan::Sparse { row_sums, .. } | WeightPlan::Dense { row_sums, .. } => {
                row_sums.as_slice()
            }
        };
        let mut out = vec![0.0_f64; ntgt_lon * ntgt_lat];
        let mut f_val = Vec::new();
        let mut f_mask = Vec::new();
        let mut tmp_total = Vec::new();
        let mut tmp_count = Vec::new();
        let mut acc_buf = Vec::new();
        let mut cnt_buf = Vec::new();
        run_frame_with_nans(
            field,
            lon_weights,
            lat_weights,
            &lon_plan,
            &lat_plan,
            lat_sums,
            nsrc_lon,
            nsrc_lat,
            ntgt_lon,
            ntgt_lat,
            skipna,
            na_thres,
            mask,
            &mut out,
            &mut f_val,
            &mut f_mask,
            &mut tmp_total,
            &mut tmp_count,
            &mut acc_buf,
            &mut cnt_buf,
        );
        out
    }

    #[test]
    fn conservative_2d_parallel_masked_parity_and_edge_cases() {
        // Choose dimensions with tgt_plane = 180 * 96 = 17_280 >= PAR_WORK_THRESHOLD (16_384).
        let nsrc_lon = 200usize;
        let nsrc_lat = 104usize;
        let ntgt_lon = 180usize;
        let ntgt_lat = 96usize;
        assert!(ntgt_lon * ntgt_lat >= PAR_WORK_THRESHOLD);

        let slon: Vec<f64> = (0..nsrc_lon)
            .map(|i| (i as f64) * (2.0 * PI / nsrc_lon as f64))
            .collect();
        let slat: Vec<f64> = (0..nsrc_lat)
            .map(|i| -1.5 + (i as f64) * (3.0 / (nsrc_lat - 1) as f64))
            .collect();
        let tlon: Vec<f64> = (0..ntgt_lon)
            .map(|i| (i as f64) * (2.0 * PI / ntgt_lon as f64))
            .collect();
        let tlat: Vec<f64> = (0..ntgt_lat)
            .map(|i| -1.45 + (i as f64) * (2.9 / (ntgt_lat - 1) as f64))
            .collect();

        // 1. Sparse weights (including unmapped zero rows via regional bounds)
        let wx_sparse = conservative_longitude_weights(&slon, &tlon).unwrap();
        let wl_sparse = conservative_latitude_weights(&slat, &tlat).unwrap();

        let mut wx_sparse_unmapped = wx_sparse.clone();
        // Zero out two target longitude rows to exercise `s == e` in Sparse Pass 2.
        wx_sparse_unmapped[0..nsrc_lon].fill(0.0);
        wx_sparse_unmapped[75 * nsrc_lon..76 * nsrc_lon].fill(0.0);

        // 2. Dense non-negative weights (> 30% non-zero)
        let mut wx_dense = vec![0.0_f64; ntgt_lon * nsrc_lon];
        for itx in 0..ntgt_lon {
            for isx in 0..nsrc_lon {
                if (itx + isx) % 2 == 0 {
                    wx_dense[itx * nsrc_lon + isx] = 1.0 + (isx % 7) as f64 * 0.1;
                }
            }
            let s: f64 = wx_dense[itx * nsrc_lon..(itx + 1) * nsrc_lon].iter().sum();
            for v in &mut wx_dense[itx * nsrc_lon..(itx + 1) * nsrc_lon] {
                *v /= s;
            }
        }
        let mut wl_dense = vec![0.0_f64; ntgt_lat * nsrc_lat];
        for ity in 0..ntgt_lat {
            for isy in 0..nsrc_lat {
                if (ity + isy) % 2 == 0 {
                    wl_dense[ity * nsrc_lat + isy] = 1.0 + (isy % 5) as f64 * 0.2;
                }
            }
            let s: f64 = wl_dense[ity * nsrc_lat..(ity + 1) * nsrc_lat].iter().sum();
            for v in &mut wl_dense[ity * nsrc_lat..(ity + 1) * nsrc_lat] {
                *v /= s;
            }
        }

        // 3. Dense weights with negative entries (degree-valued coordinates)
        let slon_deg: Vec<f64> = (0..nsrc_lon).map(|i| i as f64 * 1.8).collect();
        let slat_deg: Vec<f64> = (0..nsrc_lat).map(|i| -88.0 + i as f64 * 1.7).collect();
        let tlon_deg: Vec<f64> = (0..ntgt_lon).map(|i| 0.5 + i as f64 * 2.0).collect();
        let tlat_deg: Vec<f64> = (0..ntgt_lat).map(|i| -85.0 + i as f64 * 1.75).collect();
        let wx_neg = conservative_longitude_weights(&slon_deg, &tlon_deg).unwrap();
        let wl_neg = conservative_latitude_weights(&slat_deg, &tlat_deg).unwrap();
        assert!(wl_neg.iter().any(|&w| w < 0.0));

        // Build base 0%-NaN, 1-NaN, 30%-NaN, and all-NaN fields
        let base: Vec<f64> = (0..nsrc_lon * nsrc_lat)
            .map(|idx| ((idx * 29 + 11) % 131) as f64 * 0.15 - 8.0)
            .collect();
        let mut single_nan = base.clone();
        single_nan[13 * nsrc_lat + 42] = f64::NAN;
        let mut thirty_pct_nan = base.clone();
        for (idx, v) in thirty_pct_nan.iter_mut().enumerate() {
            if idx % 10 < 3 {
                *v = f64::NAN;
            }
        }
        let all_nan = vec![f64::NAN; nsrc_lon * nsrc_lat];

        let partial_mask: Vec<bool> = (0..nsrc_lon * nsrc_lat).map(|i| i % 7 != 0).collect();

        for (w_name, wx, wl) in [
            ("sparse_unmapped", &wx_sparse_unmapped, &wl_sparse),
            ("dense", &wx_dense, &wl_dense),
            ("dense_neg", &wx_neg, &wl_neg),
        ] {
            for (f_name, field) in [
                ("0pct_nan", &base),
                ("1_nan", &single_nan),
                ("30pct_nan", &thirty_pct_nan),
                ("all_nan", &all_nan),
            ] {
                let expected = conservative_serial_ref(
                    field, wx, wl, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, true, 1.0, None,
                );
                let mut got = vec![0.0_f64; ntgt_lon * ntgt_lat];
                conservative_regrid(
                    field, wx, wl, 1, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, &mut got,
                );
                assert_f64_slices_close(&expected, &got, 1e-12, &format!("{w_name}/{f_name}"));
            }
        }

        // Verify skipna=false, na_thres=0.25, and 2D mask via uninit API
        for &(skipna, na_thres, use_mask) in &[
            (false, 1.0, false),
            (true, 0.0, false),
            (true, 0.25, false),
            (true, 0.5, true),
            (false, 1.0, true),
        ] {
            let mask_opt = if use_mask {
                Some(partial_mask.as_slice())
            } else {
                None
            };
            let field_in = if use_mask { &base } else { &thirty_pct_nan };
            let expected = conservative_serial_ref(
                field_in, &wx_sparse, &wl_sparse, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, skipna,
                na_thres, mask_opt,
            );
            let mut out_uninit: Vec<MaybeUninit<f64>> =
                vec![MaybeUninit::uninit(); ntgt_lon * ntgt_lat];
            conservative_regrid_uninit_with_options(
                field_in,
                &wx_sparse,
                &wl_sparse,
                1,
                nsrc_lon,
                nsrc_lat,
                ntgt_lon,
                ntgt_lat,
                skipna,
                na_thres,
                mask_opt,
                &mut out_uninit,
            )
            .unwrap();
            let got: Vec<f64> = out_uninit
                .into_iter()
                .map(|slot| {
                    // SAFETY: conservative_regrid_uninit_with_options initializes every output slot.
                    unsafe { slot.assume_init() }
                })
                .collect();
            assert_f64_slices_close(
                &expected,
                &got,
                1e-12,
                &format!("opts skipna={skipna} na_thres={na_thres} mask={use_mask}"),
            );
        }
    }

    #[test]
    fn conservative_and_bilinear_2d_parallel_degenerate_grids() {
        // Case 1: ntgt_lon == 1 with ntgt_lat >= PAR_WORK_THRESHOLD
        let nsrc_lon = 4usize;
        let nsrc_lat = 100usize;
        let ntgt_lon = 1usize;
        let ntgt_lat = 16_500usize;
        let slon: Vec<f64> = (0..nsrc_lon).map(|i| i as f64 * 0.5).collect();
        let slat: Vec<f64> = (0..nsrc_lat)
            .map(|i| -1.4 + (i as f64) * (2.8 / (nsrc_lat - 1) as f64))
            .collect();
        let tlon = vec![0.75_f64];
        let tlat: Vec<f64> = (0..ntgt_lat)
            .map(|i| -1.35 + (i as f64) * (2.7 / (ntgt_lat - 1) as f64))
            .collect();

        let wx = conservative_longitude_weights(&slon, &tlon).unwrap();
        let wl = conservative_latitude_weights(&slat, &tlat).unwrap();
        let mut field: Vec<f64> = (0..nsrc_lon * nsrc_lat)
            .map(|i| (i % 53) as f64 * 0.2 - 3.0)
            .collect();
        field[7] = f64::NAN;

        let expected_c = conservative_serial_ref(
            &field, &wx, &wl, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, true, 1.0, None,
        );
        let mut got_c = vec![0.0_f64; ntgt_lon * ntgt_lat];
        conservative_regrid(
            &field, &wx, &wl, 1, nsrc_lon, nsrc_lat, ntgt_lon, ntgt_lat, &mut got_c,
        );
        assert_f64_slices_close(&expected_c, &got_c, 1e-12, "degenerate ntgt_lon=1 cons");

        let mut got_b = vec![0.0_f64; ntgt_lon * ntgt_lat];
        bilinear_regrid_nd_with_options(
            &field, &slon, &slat, &tlon, &tlat, 1, false, true, true, 1.0, None, &mut got_b,
        )
        .unwrap();
        assert_eq!(got_b.len(), ntgt_lat);
        assert!(got_b.iter().any(|v| v.is_finite()));

        // Case 2: nsrc_lon == 1 with ntgt_lon * ntgt_lat >= PAR_WORK_THRESHOLD
        let nsrc_lon2 = 1usize;
        let nsrc_lat2 = 100usize;
        let ntgt_lon2 = 100usize;
        let ntgt_lat2 = 170usize;
        let slon2 = vec![1.0_f64];
        let tlon2: Vec<f64> = (0..ntgt_lon2)
            .map(|i| (i as f64) * (2.0 * PI / ntgt_lon2 as f64))
            .collect();
        let tlat2: Vec<f64> = (0..ntgt_lat2)
            .map(|i| -1.35 + (i as f64) * (2.7 / (ntgt_lat2 - 1) as f64))
            .collect();
        let wx2 = conservative_longitude_weights(&slon2, &tlon2).unwrap();
        let wl2 = conservative_latitude_weights(&slat, &tlat2).unwrap();
        let mut field2: Vec<f64> = (0..nsrc_lon2 * nsrc_lat2)
            .map(|i| (i as f64) * 0.5 + 1.0)
            .collect();
        field2[50] = f64::NAN;

        let expected_c2 = conservative_serial_ref(
            &field2, &wx2, &wl2, nsrc_lon2, nsrc_lat2, ntgt_lon2, ntgt_lat2, true, 1.0, None,
        );
        let mut got_c2 = vec![0.0_f64; ntgt_lon2 * ntgt_lat2];
        conservative_regrid(
            &field2,
            &wx2,
            &wl2,
            1,
            nsrc_lon2,
            nsrc_lat2,
            ntgt_lon2,
            ntgt_lat2,
            &mut got_c2,
        );
        assert_f64_slices_close(&expected_c2, &got_c2, 1e-12, "degenerate nsrc_lon=1 cons");
    }

    #[test]
    fn bilinear_2d_parallel_exact_parity() {
        let nsrc_lon = 128usize;
        let nsrc_lat = 65usize;
        let ntgt_lon = 192usize;
        let ntgt_lat = 96usize;
        assert!(ntgt_lon * ntgt_lat >= PAR_WORK_THRESHOLD);

        let slon: Vec<f64> = (0..nsrc_lon)
            .map(|i| (i as f64) * (2.0 * PI / nsrc_lon as f64))
            .collect();
        let slat: Vec<f64> = (0..nsrc_lat)
            .map(|i| -1.4 + (i as f64) * (2.8 / (nsrc_lat - 1) as f64))
            .collect();
        let tlon: Vec<f64> = (0..ntgt_lon)
            .map(|i| -0.1 + (i as f64) * (2.0 * PI / ntgt_lon as f64))
            .collect();
        let tlat: Vec<f64> = (0..ntgt_lat)
            .map(|i| -1.5 + (i as f64) * (3.0 / (ntgt_lat - 1) as f64))
            .collect();

        let base: Vec<f64> = (0..nsrc_lon * nsrc_lat)
            .map(|i| ((i * 19 + 5) % 97) as f64 * 0.25 - 12.0)
            .collect();
        let mut with_nans = base.clone();
        for (i, v) in with_nans.iter_mut().enumerate() {
            if i % 10 < 3 {
                *v = f64::NAN;
            }
        }
        let mask: Vec<bool> = (0..nsrc_lon * nsrc_lat).map(|i| i % 9 != 0).collect();

        // Compare 2D outer_size=1 (parallel row chunks) against outer_size=2 (frame-parallel)
        // which executes the exact same `run_rows` logic on each duplicated frame.
        for &(periodic, unmapped_to_nan, skipna, na_thres, use_nans, use_mask) in &[
            (false, false, false, 1.0, false, false),
            (true, true, false, 1.0, false, false),
            (false, true, false, 1.0, true, false),
            (false, true, true, 1.0, true, false),
            (true, true, true, 0.3, true, true),
        ] {
            let f1 = if use_nans { &with_nans } else { &base };
            let mut f2 = Vec::with_capacity(2 * f1.len());
            f2.extend_from_slice(f1);
            f2.extend_from_slice(f1);
            let mask_opt = if use_mask {
                Some(mask.as_slice())
            } else {
                None
            };

            let mut expected2 = vec![0.0_f64; 2 * ntgt_lon * ntgt_lat];
            bilinear_regrid_nd_with_options(
                &f2,
                &slon,
                &slat,
                &tlon,
                &tlat,
                2,
                periodic,
                unmapped_to_nan,
                skipna,
                na_thres,
                mask_opt,
                &mut expected2,
            )
            .unwrap();

            let mut out_uninit: Vec<MaybeUninit<f64>> =
                vec![MaybeUninit::uninit(); ntgt_lon * ntgt_lat];
            bilinear_regrid_nd_uninit_with_options(
                f1,
                &slon,
                &slat,
                &tlon,
                &tlat,
                1,
                periodic,
                unmapped_to_nan,
                skipna,
                na_thres,
                mask_opt,
                &mut out_uninit,
            )
            .unwrap();
            let got1: Vec<f64> = out_uninit
                .into_iter()
                .map(|slot| {
                    // SAFETY: bilinear_regrid_nd_uninit_with_options initializes every output slot.
                    unsafe { slot.assume_init() }
                })
                .collect();

            assert_f64_slices_close(
                &expected2[..ntgt_lon * ntgt_lat],
                &got1,
                0.0,
                &format!(
                    "bilinear periodic={periodic} unmapped={unmapped_to_nan} skipna={skipna} na_thres={na_thres} nans={use_nans} mask={use_mask}"
                ),
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_2d_regrid_parallel_speedup() {
        use skyborn_core::run_with_workers;
        use std::time::Instant;

        let nsrc_lon = 3600usize;
        let nsrc_lat = 1800usize;
        let slon: Vec<f64> = (0..nsrc_lon)
            .map(|i| (i as f64) * (2.0 * PI / nsrc_lon as f64))
            .collect();
        let slat: Vec<f64> = (0..nsrc_lat)
            .map(|i| -FRAC_PI_2 + (i as f64 + 0.5) * (PI / nsrc_lat as f64))
            .collect();

        // Conservative: 3600x1800 -> 1800x900
        let c_tlon_n = 1800usize;
        let c_tlat_n = 900usize;
        let c_tlon: Vec<f64> = (0..c_tlon_n)
            .map(|i| (i as f64) * (2.0 * PI / c_tlon_n as f64))
            .collect();
        let c_tlat: Vec<f64> = (0..c_tlat_n)
            .map(|i| -FRAC_PI_2 + (i as f64 + 0.5) * (PI / c_tlat_n as f64))
            .collect();
        let wx = conservative_longitude_weights(&slon, &c_tlon).unwrap();
        let wl = conservative_latitude_weights(&slat, &c_tlat).unwrap();

        let base: Vec<f64> = (0..nsrc_lon * nsrc_lat)
            .map(|i| ((i * 17 + 3) % 101) as f64 * 0.25 - 10.0)
            .collect();
        let mut one_nan = base.clone();
        one_nan[nsrc_lat * 100 + 50] = f64::NAN;
        let mut pct30_nan = base.clone();
        for (i, v) in pct30_nan.iter_mut().enumerate() {
            if i % 10 < 3 {
                *v = f64::NAN;
            }
        }

        let mut c_out = vec![0.0_f64; c_tlon_n * c_tlat_n];
        for (label, field) in [
            ("cons_0pct_nan", &base),
            ("cons_1_nan", &one_nan),
            ("cons_30pct_nan", &pct30_nan),
        ] {
            // Warmup
            conservative_regrid(
                field, &wx, &wl, 1, nsrc_lon, nsrc_lat, c_tlon_n, c_tlat_n, &mut c_out,
            );
            let t1 = run_with_workers(Some(1), || {
                let s = Instant::now();
                for _ in 0..3 {
                    conservative_regrid(
                        field, &wx, &wl, 1, nsrc_lon, nsrc_lat, c_tlon_n, c_tlat_n, &mut c_out,
                    );
                }
                s.elapsed().as_secs_f64() * 1000.0 / 3.0
            })
            .unwrap();
            let t4 = run_with_workers(Some(4), || {
                let s = Instant::now();
                for _ in 0..3 {
                    conservative_regrid(
                        field, &wx, &wl, 1, nsrc_lon, nsrc_lat, c_tlon_n, c_tlat_n, &mut c_out,
                    );
                }
                s.elapsed().as_secs_f64() * 1000.0 / 3.0
            })
            .unwrap();
            eprintln!(
                "{label}: 1t={t1:.2} ms, 4t={t4:.2} ms, speedup={:.2}x",
                t1 / t4
            );
        }

        // Bilinear: 3600x1800 -> 7200x3600
        let b_tlon_n = 7200usize;
        let b_tlat_n = 3600usize;
        let b_tlon: Vec<f64> = (0..b_tlon_n)
            .map(|i| (i as f64) * (2.0 * PI / b_tlon_n as f64))
            .collect();
        let b_tlat: Vec<f64> = (0..b_tlat_n)
            .map(|i| -FRAC_PI_2 + (i as f64 + 0.5) * (PI / b_tlat_n as f64))
            .collect();
        let mut b_out = vec![0.0_f64; b_tlon_n * b_tlat_n];

        for (label, field) in [("bilin_0pct_nan", &base), ("bilin_30pct_nan", &pct30_nan)] {
            bilinear_regrid_nd(field, &slon, &slat, &b_tlon, &b_tlat, 1, &mut b_out).unwrap();
            let t1 = run_with_workers(Some(1), || {
                let s = Instant::now();
                for _ in 0..3 {
                    bilinear_regrid_nd(field, &slon, &slat, &b_tlon, &b_tlat, 1, &mut b_out)
                        .unwrap();
                }
                s.elapsed().as_secs_f64() * 1000.0 / 3.0
            })
            .unwrap();
            let t4 = run_with_workers(Some(4), || {
                let s = Instant::now();
                for _ in 0..3 {
                    bilinear_regrid_nd(field, &slon, &slat, &b_tlon, &b_tlat, 1, &mut b_out)
                        .unwrap();
                }
                s.elapsed().as_secs_f64() * 1000.0 / 3.0
            })
            .unwrap();
            eprintln!(
                "{label}: 1t={t1:.2} ms, 4t={t4:.2} ms, speedup={:.2}x",
                t1 / t4
            );
        }
    }
}
