//! Pure-Rust rectilinear grid regridding kernels (conservative, bilinear, nearest-neighbor).

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;
use std::f64::consts::PI;

fn is_strictly_increasing(values: &[f64]) -> bool {
    values.windows(2).all(|w| w[1] > w[0])
}

fn normalize_weight_rows(weights: &mut [f64], nrows: usize, ncols: usize) -> Result<(), String> {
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
        } else {
            let uniform = 1.0 / (ncols as f64);
            row.fill(uniform);
        }
    }
    Ok(())
}

/// Area-conservative latitude weights `(ntgt, nsrc)` for strictly increasing latitudes (radians).
pub fn conservative_latitude_weights(src_lat: &[f64], tgt_lat: &[f64]) -> Result<Vec<f64>, String> {
    let nsrc = src_lat.len();
    let ntgt = tgt_lat.len();
    if nsrc == 0 || ntgt == 0 {
        return Err("latitude coordinate arrays must not be empty".to_string());
    }
    if !is_strictly_increasing(src_lat) || !is_strictly_increasing(tgt_lat) {
        return Err("conservative_latitude_weights requires strictly increasing coordinates".to_string());
    }

    let mut src_bounds = Vec::with_capacity(nsrc + 1);
    src_bounds.push(-PI / 2.0);
    for i in 1..nsrc {
        src_bounds.push(0.5 * (src_lat[i - 1] + src_lat[i]));
    }
    src_bounds.push(PI / 2.0);

    let mut tgt_bounds = Vec::with_capacity(ntgt + 1);
    tgt_bounds.push(-PI / 2.0);
    for i in 1..ntgt {
        tgt_bounds.push(0.5 * (tgt_lat[i - 1] + tgt_lat[i]));
    }
    tgt_bounds.push(PI / 2.0);

    let mut weights = vec![0.0_f64; ntgt * nsrc];
    for itgt in 0..ntgt {
        let tb0 = tgt_bounds[itgt];
        let tb1 = tgt_bounds[itgt + 1];
        for isrc in 0..nsrc {
            let upper = tb1.min(src_bounds[isrc + 1]);
            let lower = tb0.max(src_bounds[isrc]);
            weights[itgt * nsrc + isrc] = if upper > lower {
                upper.sin() - lower.sin()
            } else {
                0.0
            };
        }
    }
    normalize_weight_rows(&mut weights, ntgt, nsrc)?;
    Ok(weights)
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

/// Area-conservative periodic longitude weights `(ntgt, nsrc)` for strictly increasing longitudes (radians).
pub fn conservative_longitude_weights(
    src_lon: &[f64],
    tgt_lon: &[f64],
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

    let period = 2.0 * PI;
    let mod_coords = |vals: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let n = vals.len();
        let mods: Vec<f64> = vals
            .iter()
            .map(|&v| {
                let m = v % period;
                if m < 0.0 {
                    m + period
                } else {
                    m
                }
            })
            .collect();
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        for i in 0..n {
            let xp = align_phase_with(mods[(i + 1) % n], mods[i], period);
            let xm = align_phase_with(mods[(i + n - 1) % n], mods[i], period);
            upper.push(0.5 * (mods[i] + xp));
            lower.push(0.5 * (xm + mods[i]));
        }
        (lower, upper)
    };

    let (src_lower, src_upper) = mod_coords(src_lon);
    let (tgt_lower, tgt_upper) = mod_coords(tgt_lon);

    let mut weights = vec![0.0_f64; ntgt * nsrc];
    for itgt in 0..ntgt {
        let tl = tgt_lower[itgt];
        let tu = tgt_upper[itgt];
        for isrc in 0..nsrc {
            let y0 = align_phase_with(src_lower[isrc], tl, period);
            let y1 = align_phase_with(src_upper[isrc], tl, period);
            let upper = tu.min(y1);
            let lower = tl.max(y0);
            let overlap = upper - lower;
            weights[itgt * nsrc + isrc] = if overlap > 0.0 { overlap } else { 0.0 };
        }
    }
    normalize_weight_rows(&mut weights, ntgt, nsrc)?;
    Ok(weights)
}

fn active_bounds(weights: &[f64], nrows: usize, ncols: usize) -> (Vec<usize>, Vec<usize>) {
    let mut starts = Vec::with_capacity(nrows);
    let mut stops = Vec::with_capacity(nrows);
    for i in 0..nrows {
        let row = &weights[i * ncols..(i + 1) * ncols];
        let mut s = ncols;
        let mut e = 0usize;
        for (j, &w) in row.iter().enumerate() {
            if w > 0.0 {
                if s == ncols {
                    s = j;
                }
                e = j + 1;
            }
        }
        if s == ncols {
            s = 0;
            e = ncols;
        }
        starts.push(s);
        stops.push(e);
    }
    (starts, stops)
}

/// NaN-aware separable 2-pass conservative regridding over `(outer, nsrc_lon, nsrc_lat)`.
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
    let src_plane = nsrc_lon * nsrc_lat;
    let tmp_plane = nsrc_lon * ntgt_lat;
    let tgt_plane = ntgt_lon * ntgt_lat;
    let (lon_start, lon_stop) = active_bounds(lon_weights, ntgt_lon, nsrc_lon);
    let (lat_start, lat_stop) = active_bounds(lat_weights, ntgt_lat, nsrc_lat);

    let run_slice = |(tmp_total, tmp_count): &mut (Vec<f64>, Vec<f64>),
                     (field_slice, out_slice): (&[f64], &mut [f64])| {
        for isrc_lon in 0..nsrc_lon {
            let field_row = &field_slice[isrc_lon * nsrc_lat..];
            for itgt_lat in 0..ntgt_lat {
                let lat_row = &lat_weights[itgt_lat * nsrc_lat..];
                let lb = lat_start[itgt_lat];
                let le = lat_stop[itgt_lat];
                let mut total = 0.0_f64;
                let mut count = 0.0_f64;
                for isrc_lat in lb..le {
                    let v = field_row[isrc_lat];
                    if !v.is_nan() {
                        let w = lat_row[isrc_lat];
                        total += w * v;
                        count += w;
                    }
                }
                let tidx = isrc_lon * ntgt_lat + itgt_lat;
                tmp_total[tidx] = total;
                tmp_count[tidx] = count;
            }
        }

        for itgt_lon in 0..ntgt_lon {
            let lon_row = &lon_weights[itgt_lon * nsrc_lon..];
            let lb = lon_start[itgt_lon];
            let le = lon_stop[itgt_lon];
            let out_row = &mut out_slice[itgt_lon * ntgt_lat..(itgt_lon + 1) * ntgt_lat];
            out_row.fill(0.0);
            let mut cnt_acc = vec![0.0_f64; ntgt_lat];
            for isrc_lon in lb..le {
                let w = lon_row[isrc_lon];
                let src_t = &tmp_total[isrc_lon * ntgt_lat..(isrc_lon + 1) * ntgt_lat];
                let src_c = &tmp_count[isrc_lon * ntgt_lat..(isrc_lon + 1) * ntgt_lat];
                for itgt_lat in 0..ntgt_lat {
                    out_row[itgt_lat] += w * src_t[itgt_lat];
                    cnt_acc[itgt_lat] += w * src_c[itgt_lat];
                }
            }
            for itgt_lat in 0..ntgt_lat {
                let c = cnt_acc[itgt_lat];
                out_row[itgt_lat] = if c > 0.0 {
                    out_row[itgt_lat] / c
                } else {
                    f64::NAN
                };
            }
        }
    };

    if outer_size >= 2 && outer_size * tgt_plane >= PAR_WORK_THRESHOLD {
        field[..outer_size * src_plane]
            .par_chunks(src_plane)
            .zip(out[..outer_size * tgt_plane].par_chunks_mut(tgt_plane))
            .for_each_init(
                || (vec![0.0_f64; tmp_plane], vec![0.0_f64; tmp_plane]),
                run_slice,
            );
    } else {
        let mut st = (vec![0.0_f64; tmp_plane], vec![0.0_f64; tmp_plane]);
        for pair in field[..outer_size * src_plane]
            .chunks(src_plane)
            .zip(out[..outer_size * tgt_plane].chunks_mut(tgt_plane))
        {
            run_slice(&mut st, pair);
        }
    }
}

#[inline]
fn bracket_clamped(x: f64, values: &[f64]) -> Result<(usize, f64), String> {
    let n = values.len();
    if n <= 1 || x <= values[0] {
        return Ok((0, 0.0));
    }
    if x >= values[n - 1] {
        return Ok((n - 2, 1.0));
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
    Ok((lo, (x - values[lo]) / denom))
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
            "bilinear_regrid requires strictly increasing source and target coordinates".to_string(),
        );
    }

    // Precompute 1D brackets once across all target coordinates and all outer slices.
    let mut lon_b = Vec::with_capacity(ntgt_lon);
    for &x in tgt_lon {
        lon_b.push(bracket_clamped(x, src_lon)?);
    }
    let mut lat_b = Vec::with_capacity(ntgt_lat);
    for &y in tgt_lat {
        lat_b.push(bracket_clamped(y, src_lat)?);
    }

    let src_plane = nsrc_lon * nsrc_lat;
    let tgt_plane = ntgt_lon * ntgt_lat;

    let run_slice = |(field_slice, out_slice): (&[f64], &mut [f64])| {
        for (ilon, &(l_left, l_frac)) in lon_b.iter().enumerate() {
            let l_right = if nsrc_lon > 1 { l_left + 1 } else { l_left };
            let r0 = &field_slice[l_left * nsrc_lat..(l_left + 1) * nsrc_lat];
            let r1 = &field_slice[l_right * nsrc_lat..(l_right + 1) * nsrc_lat];
            let out_row = &mut out_slice[ilon * ntgt_lat..(ilon + 1) * ntgt_lat];
            for (ilat, &(a_left, a_frac)) in lat_b.iter().enumerate() {
                let a_right = if nsrc_lat > 1 { a_left + 1 } else { a_left };
                let v00 = r0[a_left];
                let v10 = r1[a_left];
                let v01 = r0[a_right];
                let v11 = r1[a_right];
                let v0 = v00 + l_frac * (v10 - v00);
                let v1 = v01 + l_frac * (v11 - v01);
                out_row[ilat] = v0 + a_frac * (v1 - v0);
            }
        }
    };

    if outer_size >= 2 && outer_size * tgt_plane >= PAR_WORK_THRESHOLD {
        field[..outer_size * src_plane]
            .par_chunks(src_plane)
            .zip(out[..outer_size * tgt_plane].par_chunks_mut(tgt_plane))
            .for_each(run_slice);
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

    let mut indices = vec![0_isize; ntgt_lon * ntgt_lat];

    let solve_row = |(ilon, row): (usize, &mut [isize])| {
        let sin_tl = tgt_sin_lon[ilon];
        let cos_tl = tgt_cos_lon[ilon];
        for (itgt_lat, dst) in row.iter_mut().enumerate() {
            let sin_tp = tgt_sin_lat[itgt_lat];
            let cos_tp = tgt_cos_lat[itgt_lat];
            let mut best_score = -2.0_f64;
            let mut best_index = 0_isize;
            for isrc_lon in 0..nsrc_lon {
                let cos_dlon = cos_tl * src_cos_lon[isrc_lon] + sin_tl * src_sin_lon[isrc_lon];
                let base_idx = isrc_lon * nsrc_lat;
                for isrc_lat in 0..nsrc_lat {
                    let score =
                        sin_tp * src_sin_lat[isrc_lat] + cos_tp * src_cos_lat[isrc_lat] * cos_dlon;
                    let cur_idx = (base_idx + isrc_lat) as isize;
                    if score > best_score
                        || ((score - best_score).abs() <= 1e-15 && cur_idx < best_index)
                    {
                        best_score = score;
                        best_index = cur_idx;
                    }
                }
            }
            *dst = best_index;
        }
    };

    if ntgt_lon * ntgt_lat * nsrc_lon * nsrc_lat >= PAR_WORK_THRESHOLD * 4 {
        indices
            .par_chunks_mut(ntgt_lat)
            .enumerate()
            .for_each(solve_row);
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
    let src_i = source_size as isize;
    for &idx in indices {
        if idx < 0 || idx >= src_i {
            return Err("nearest_regrid_apply indices are out of bounds".to_string());
        }
    }
    let src_stride = source_size * itemsize;
    let tgt_stride = target_size * itemsize;

    let run_slice = |(src_s, dst_s): (&[u8], &mut [u8])| {
        for (itgt, &src_idx) in indices.iter().enumerate() {
            let s_off = (src_idx as usize) * itemsize;
            let d_off = itgt * itemsize;
            dst_s[d_off..d_off + itemsize].copy_from_slice(&src_s[s_off..s_off + itemsize]);
        }
    };

    if outer_size >= 2 && outer_size * target_size >= PAR_WORK_THRESHOLD {
        field_bytes[..outer_size * src_stride]
            .par_chunks(src_stride)
            .zip(out_bytes[..outer_size * tgt_stride].par_chunks_mut(tgt_stride))
            .for_each(run_slice);
    } else {
        for pair in field_bytes[..outer_size * src_stride]
            .chunks(src_stride)
            .zip(out_bytes[..outer_size * tgt_stride].chunks_mut(tgt_stride))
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
}
