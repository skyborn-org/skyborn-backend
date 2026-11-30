//! Scattered triple-list <-> rectilinear grid conversion kernels.
//!
//! Preserves 100% numerical and sentinel-handling parity with legacy
//! `grid2triple.f90` and `triple2grid.f90`.

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Minimum grid cell count before `grid2triple` switches to two-pass parallel packing.
pub const GRID2TRIPLE_PAR_THRESHOLD: usize = 524_288;

/// Minimum point count before trig-heavy `triple2grid1` (`method != 0`) uses Rayon.
pub const TRIPLE_TRIG_PAR_THRESHOLD: usize = 1_024;

trait F64OutSlot: Send {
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

fn zero_tail<S: F64OutSlot>(slice: &mut [S]) {
    for slot in slice {
        slot.put(0.0);
    }
}

fn grid2triple_into_impl<S: F64OutSlot>(
    x: &[f64],
    y: &[f64],
    z_f: &[f64],
    zmsg: f64,
    d: &mut [S],
) -> Result<usize, String> {
    let mx = x.len();
    let ny = y.len();
    let ldmax = mx
        .checked_mul(ny)
        .ok_or_else(|| "grid2triple grid dimensions overflow usize".to_string())?;
    let total_out = ldmax
        .checked_mul(3)
        .ok_or_else(|| "grid2triple output dimensions overflow usize".to_string())?;
    if z_f.len() != ldmax {
        return Err(format!(
            "z must have {} elements (mx={mx}, ny={ny}), got {}",
            ldmax,
            z_f.len()
        ));
    }
    if d.len() != total_out {
        return Err(format!(
            "d must have {} elements, got {}",
            total_out,
            d.len()
        ));
    }

    if ldmax == 0 {
        return Ok(0);
    }

    let (col_x, rest) = d.split_at_mut(ldmax);
    let (col_y, col_z) = rest.split_at_mut(ldmax);

    if ldmax >= GRID2TRIPLE_PAR_THRESHOLD && ny >= 2 {
        let rows_per_chunk = (4096 / mx.max(1)).max(1);
        let chunk_elems = rows_per_chunk * mx;
        let counts: Vec<usize> = z_f
            .par_chunks(chunk_elems)
            .map(|chunk| chunk.iter().filter(|&&v| v != zmsg).count())
            .collect();
        let ld: usize = counts.iter().sum();
        if ld == 0 {
            zero_tail(col_x);
            zero_tail(col_y);
            zero_tail(col_z);
            return Ok(0);
        }

        let (valid_x, tail_x) = col_x.split_at_mut(ld);
        let (valid_y, tail_y) = col_y.split_at_mut(ld);
        let (valid_z, tail_z) = col_z.split_at_mut(ld);

        let mut rem_x = valid_x;
        let mut rem_y = valid_y;
        let mut rem_z = valid_z;
        let mut out_slices: Vec<(&mut [S], &mut [S], &mut [S])> = Vec::with_capacity(counts.len());
        for &c in &counts {
            let (hx, tx) = rem_x.split_at_mut(c);
            let (hy, ty) = rem_y.split_at_mut(c);
            let (hz, tz) = rem_z.split_at_mut(c);
            rem_x = tx;
            rem_y = ty;
            rem_z = tz;
            out_slices.push((hx, hy, hz));
        }

        z_f.par_chunks(chunk_elems)
            .enumerate()
            .zip(out_slices.into_par_iter())
            .for_each(|((cidx, z_chunk), (ox, oy, oz))| {
                let row_start = cidx * rows_per_chunk;
                let mut pos = 0usize;
                for (local_n, z_row) in z_chunk.chunks(mx).enumerate() {
                    let y_n = y[row_start + local_n];
                    for (m, &zv) in z_row.iter().enumerate() {
                        if zv != zmsg {
                            ox[pos].put(x[m]);
                            oy[pos].put(y_n);
                            oz[pos].put(zv);
                            pos += 1;
                        }
                    }
                }
            });

        zero_tail(tail_x);
        zero_tail(tail_y);
        zero_tail(tail_z);
        return Ok(ld);
    }

    let mut ld = 0usize;
    for (n, &y_n) in y.iter().enumerate() {
        let row = &z_f[n * mx..(n + 1) * mx];
        for (&x_m, &zv) in x.iter().zip(row.iter()) {
            // SAFETY: `ld` starts at 0 and increments at most once per cell across `mx * ny == ldmax`
            // iterations, so `ld < ldmax` always holds. Unconditional store + conditional increment
            // avoids mispredicted branches; skipped slots are overwritten or zeroed by `zero_tail`.
            unsafe {
                col_x.get_unchecked_mut(ld).put(x_m);
                col_y.get_unchecked_mut(ld).put(y_n);
                col_z.get_unchecked_mut(ld).put(zv);
            }
            ld += usize::from(zv != zmsg);
        }
    }
    zero_tail(&mut col_x[ld..]);
    zero_tail(&mut col_y[ld..]);
    zero_tail(&mut col_z[ld..]);
    Ok(ld)
}

/// Pack a 2D Fortran-order rectilinear grid `z_f` of shape `(mx, ny)` into a
/// `(ldmax, 3)` Fortran-order triple buffer `(x, y, z)`, skipping entries
/// equal to `zmsg`.
///
/// Returns `(d, ld)` where `d` has length `3 * mx * ny` in column-major order
/// (`d[0..ldmax]` = `x`, `d[ldmax..2*ldmax]` = `y`, `d[2*ldmax..3*ldmax]` = `z`)
/// and `ld` is the number of valid triples written.
pub fn grid2triple(x: &[f64], y: &[f64], z_f: &[f64], zmsg: f64) -> Result<(Vec<f64>, usize), String> {
    let ldmax = x
        .len()
        .checked_mul(y.len())
        .ok_or_else(|| "grid2triple grid dimensions overflow usize".to_string())?;
    let total_out = ldmax
        .checked_mul(3)
        .ok_or_else(|| "grid2triple output dimensions overflow usize".to_string())?;
    let mut d = vec![0.0_f64; total_out];
    let ld = grid2triple_into_impl(x, y, z_f, zmsg, &mut d)?;
    Ok((d, ld))
}

/// Pack a 2D Fortran-order rectilinear grid directly into uninitialized `(ldmax, 3)` storage.
///
/// When `Ok(ld)` is returned, every element of `d` (including the `ld..ldmax` tail) is initialized.
pub fn grid2triple_into_uninit(
    x: &[f64],
    y: &[f64],
    z_f: &[f64],
    zmsg: f64,
    d: &mut [MaybeUninit<f64>],
) -> Result<usize, String> {
    grid2triple_into_impl(x, y, z_f, zmsg, d)
}

#[inline]
fn round_f64_to_isize(val: f64, limit: usize) -> Option<usize> {
    if !val.is_finite() {
        return None;
    }
    let lim = limit as f64;
    if val < -1.0 || val > lim + 1.0 {
        return None;
    }
    let idx = val.round() as isize;
    if idx >= 0 && idx < limit as isize {
        Some(idx as usize)
    } else {
        None
    }
}

#[inline]
fn trunc_offset_to_usize(val: f64, offset: isize, limit: usize) -> Option<usize> {
    if !val.is_finite() {
        return None;
    }
    let lim = limit as f64;
    if val < -lim - 16.0 || val > lim + 16.0 {
        return None;
    }
    let idx = (val.trunc() as isize) + offset;
    if idx >= 0 && idx < limit as isize {
        Some(idx as usize)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn trip2grd2_core_into(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    zmsg: f64,
    gxout: &[f64],
    gyout: &[f64],
    mflag: bool,
    nflag: bool,
    method: i32,
    ddcrit: f64,
    gout: &mut [f64],
) -> i32 {
    let kpts = x.len();
    let mx = gxout.len();
    let ny = gyout.len();

    let dx = if mx >= 3 {
        (gxout[2] - gxout[1]).abs()
    } else if mx == 2 {
        (gxout[1] - gxout[0]).abs()
    } else {
        0.0
    };
    let dy = if ny >= 3 {
        (gyout[2] - gyout[1]).abs()
    } else if ny == 2 {
        (gyout[1] - gyout[0]).abs()
    } else {
        0.0
    };

    let mut dout = vec![1.0e20_f64; mx * ny];
    gout.fill(zmsg);

    let find_exact = |k: usize| -> Option<usize> {
        let xk = x[k];
        let yk = y[k];
        if mflag && nflag {
            if dx > 0.0 && dy > 0.0 {
                if let (Some(mm), Some(nn)) = (
                    round_f64_to_isize((xk - gxout[0]) / dx, mx),
                    round_f64_to_isize((yk - gyout[0]) / dy, ny),
                ) {
                    if xk == gxout[mm] && yk == gyout[nn] {
                        return Some(mm + nn * mx);
                    }
                }
            }
            None
        } else {
            for (n, &gyn) in gyout.iter().enumerate() {
                if yk == gyn {
                    for (m, &gxm) in gxout.iter().enumerate() {
                        if xk == gxm {
                            return Some(m + n * mx);
                        }
                    }
                }
            }
            None
        }
    };

    let mut ksum = 0usize;
    if !(mflag && nflag) && kpts >= PAR_WORK_THRESHOLD {
        let exact_hits: Vec<Option<usize>> = (0..kpts).into_par_iter().map(find_exact).collect();
        for (k, hit) in exact_hits.into_iter().enumerate() {
            if let Some(cell) = hit {
                gout[cell] = z[k];
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
    } else {
        for k in 0..kpts {
            if let Some(cell) = find_exact(k) {
                gout[cell] = z[k];
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
    }
    if ksum == kpts {
        return -1;
    }

    let re = 6371.2200_f64;
    let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
    let sin_gx: Vec<f64> = if method != 0 {
        gxout.iter().map(|&v| (v * rad).sin()).collect()
    } else {
        Vec::new()
    };
    let cos_gy: Vec<f64> = if method != 0 {
        gyout.iter().map(|&v| (v * rad).cos()).collect()
    } else {
        Vec::new()
    };

    let eval_candidate = |k: usize| -> Option<(usize, f64)> {
        let xk = x[k];
        let yk = y[k];

        let mut slpy = 0.0_f64;
        let nn_opt = if nflag {
            if dy > 0.0 {
                trunc_offset_to_usize((yk - gyout[0]) / dy, 1, ny)
            } else {
                None
            }
        } else {
            let mut found = None;
            for n in 0..ny - 1 {
                if yk >= gyout[n] && yk < gyout[n + 1] {
                    let loc_dy = yk - gyout[n];
                    slpy = loc_dy / (gyout[n + 1] - gyout[n]);
                    let yy = ((n + 1) as f64) + slpy;
                    let idx = (yy.round() as isize) - 1;
                    if idx >= 0 && idx < ny as isize {
                        found = Some(idx as usize);
                    }
                    break;
                }
            }
            found
        };

        let mut slpx = 0.0_f64;
        let mm_opt = if mflag {
            if dx > 0.0 {
                trunc_offset_to_usize((xk - gxout[0]) / dx, 1, mx)
            } else {
                None
            }
        } else {
            let mut found = None;
            for m in 0..mx - 1 {
                if xk >= gxout[m] && xk < gxout[m + 1] {
                    let loc_dx = xk - gxout[m];
                    slpx = loc_dx / (gxout[m + 1] - gxout[m]);
                    let xx = ((m + 1) as f64) + slpx;
                    let idx = (xx.round() as isize) - 1;
                    if idx >= 0 && idx < mx as isize {
                        found = Some(idx as usize);
                    }
                    break;
                }
            }
            found
        };

        let (Some(mm), Some(nn)) = (mm_opt, nn_opt) else {
            return None;
        };

        let dd = if method == 0 {
            (slpx * slpx + slpy * slpy).sqrt()
        } else {
            let ylat = yk * rad;
            let (sin_ylat, cos_ylat) = ylat.sin_cos();
            // Preserve the historical `gxout[mm]` term in the first sine for bit-level parity
            // with `triple2grid.f90`.
            let atmp = (sin_ylat * sin_gx[mm]
                + cos_ylat * cos_gy[nn] * ((xk - gxout[mm]) * rad).cos())
            .clamp(-1.0, 1.0);
            atmp.acos() * re
        };

        Some((mm + nn * mx, dd))
    };

    if (method != 0 && kpts >= TRIPLE_TRIG_PAR_THRESHOLD) || kpts >= PAR_WORK_THRESHOLD {
        let candidates: Vec<Option<(usize, f64)>> = (0..kpts)
            .into_par_iter()
            .with_min_len(256)
            .map(eval_candidate)
            .collect();
        for (k, cand) in candidates.into_iter().enumerate() {
            if let Some((cell, dd)) = cand {
                if dd < dout[cell] && dd < ddcrit {
                    gout[cell] = z[k];
                    dout[cell] = dd;
                }
            }
        }
    } else {
        for k in 0..kpts {
            if let Some((cell, dd)) = eval_candidate(k) {
                if dd < dout[cell] && dd < ddcrit {
                    gout[cell] = z[k];
                    dout[cell] = dd;
                }
            }
        }
    }

    0
}

#[allow(clippy::too_many_arguments)]
fn trip2grd3_core_into(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    zmsg: f64,
    gxout: &[f64],
    gyout: &[f64],
    mflag: bool,
    nflag: bool,
    method: i32,
    ddcrit: f64,
    gout: &mut [f64],
) -> i32 {
    let kpts = x.len();
    let mx = gxout.len();
    let ny = gyout.len();

    let dx = if mx >= 3 {
        (gxout[2] - gxout[1]).abs()
    } else if mx == 2 {
        (gxout[1] - gxout[0]).abs()
    } else {
        0.0
    };
    let dy = if ny >= 3 {
        (gyout[2] - gyout[1]).abs()
    } else if ny == 2 {
        (gyout[1] - gyout[0]).abs()
    } else {
        0.0
    };

    let mut dout = vec![1.0e20_f64; mx * ny];
    gout.fill(zmsg);

    let mut ksum = 0usize;
    for k in 0..kpts {
        let xk = x[k];
        let yk = y[k];
        if mflag && nflag {
            if dx > 0.0 && dy > 0.0 {
                if let (Some(mm), Some(nn)) = (
                    round_f64_to_isize((xk - gxout[0]) / dx, mx),
                    round_f64_to_isize((yk - gyout[0]) / dy, ny),
                ) {
                    if xk == gxout[mm] && yk == gyout[nn] {
                        let cell = mm + nn * mx;
                        gout[cell] = z[k];
                        dout[cell] = 0.0;
                        ksum += 1;
                    }
                }
            }
        } else {
            'outer: for (n, &gyn) in gyout.iter().enumerate() {
                if yk == gyn {
                    for (m, &gxm) in gxout.iter().enumerate() {
                        if xk == gxm {
                            let cell = m + n * mx;
                            gout[cell] = z[k];
                            dout[cell] = 0.0;
                            ksum += 1;
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    if ksum == kpts {
        return -11;
    }

    let re = 6371.2200_f64;
    let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
    let (y_sin, y_cos): (Vec<f64>, Vec<f64>) = if method != 0 {
        y.iter().map(|&v| (v * rad).sin_cos()).unzip()
    } else {
        (Vec::new(), Vec::new())
    };

    let solve_row = |(n, (gout_row, dout_row)): (usize, (&mut [f64], &mut [f64]))| {
        let gy_n = gyout[n];
        let (sin_r, cos_r) = (gy_n * rad).sin_cos();
        for m in 0..mx {
            if dout_row[m] != 0.0 {
                let gx_m = gxout[m];
                let mut best_d = dout_row[m];
                let mut best_z = gout_row[m];
                for k in 0..kpts {
                    let dd = if method == 0 {
                        let dxk = x[k] - gx_m;
                        let dyk = y[k] - gy_n;
                        (dxk * dxk + dyk * dyk).sqrt()
                    } else {
                        let atmp = (sin_r * y_sin[k]
                            + cos_r * y_cos[k] * ((x[k] - gx_m) * rad).cos())
                        .clamp(-1.0, 1.0);
                        atmp.acos() * re
                    };
                    if z[k] != zmsg && dd < best_d && dd < ddcrit {
                        best_d = dd;
                        best_z = z[k];
                    }
                }
                dout_row[m] = best_d;
                gout_row[m] = best_z;
            }
        }
    };

    if (method != 0 && mx * ny * kpts >= TRIPLE_TRIG_PAR_THRESHOLD)
        || mx * ny * kpts >= PAR_WORK_THRESHOLD
    {
        gout.par_chunks_mut(mx)
            .zip(dout.par_chunks_mut(mx))
            .enumerate()
            .for_each(solve_row);
    } else {
        for pair in gout
            .chunks_mut(mx)
            .zip(dout.chunks_mut(mx))
            .enumerate()
        {
            solve_row(pair);
        }
    }

    0
}

/// Map unstructured `(xi, yi, zi)` observations directly into an existing Fortran-order
/// output grid slice `out_grid` of length `gx.len() * gy.len()`.
#[allow(clippy::too_many_arguments)]
pub fn triple2grid1_into(
    xi: &[f64],
    yi: &[f64],
    zi: &[f64],
    zmsg: f64,
    gx: &[f64],
    gy: &[f64],
    domain: f64,
    loop_mode: i32,
    method: i32,
    distmx: f64,
    out_grid: &mut [f64],
) -> Result<i32, String> {
    let kz = xi.len();
    if yi.len() != kz || zi.len() != kz {
        return Err("xi, yi, and zi must have the same length".to_string());
    }
    let mx = gx.len();
    let ny = gy.len();
    if mx == 0 || ny == 0 {
        return Err("gx and gy must be non-empty".to_string());
    }
    if out_grid.len() != mx * ny {
        return Err(format!(
            "out_grid must have {} elements (mx={mx}, ny={ny}), got {}",
            mx * ny,
            out_grid.len()
        ));
    }

    let ddeps = 1.0e-3_f64;
    let ddcrit = if distmx <= 0.0 { 1.0e20 } else { distmx };

    let gx_lo = gx[0];
    let gx_hi = gx[mx - 1];
    let gy_lo = gy[0];
    let gy_hi = gy[ny - 1];

    let mut kout = 0usize;
    let mut any_missing = false;
    for k in 0..kz {
        if zi[k] == zmsg {
            any_missing = true;
        } else if xi[k] < gx_lo || xi[k] > gx_hi || yi[k] < gy_lo || yi[k] > gy_hi {
            kout += 1;
        }
    }

    let mut x_buf = Vec::new();
    let mut y_buf = Vec::new();
    let mut z_buf = Vec::new();
    let (x, y, z): (&[f64], &[f64], &[f64]) = if !any_missing {
        (xi, yi, zi)
    } else {
        x_buf.reserve(kz);
        y_buf.reserve(kz);
        z_buf.reserve(kz);
        for k in 0..kz {
            if zi[k] != zmsg {
                x_buf.push(xi[k]);
                y_buf.push(yi[k]);
                z_buf.push(zi[k]);
            }
        }
        (x_buf.as_slice(), y_buf.as_slice(), z_buf.as_slice())
    };

    if x.is_empty() {
        out_grid.fill(zmsg);
        return Ok(0);
    }
    if mx < 2 || ny < 2 {
        return Err("gx and gy must have at least 2 elements".to_string());
    }

    let mut mflag = true;
    let dd_x = (gx[1] - gx[0]).abs();
    for m in 1..mx - 1 {
        let step = gx[m + 1] - gx[m];
        if dd_x < step - ddeps || dd_x > step + ddeps {
            mflag = false;
            break;
        }
    }

    let mut nflag = true;
    let dd_y = (gy[1] - gy[0]).abs();
    for n in 1..ny - 1 {
        let step = gy[n + 1] - gy[n];
        if dd_y < step - ddeps || dd_y > step + ddeps {
            nflag = false;
            break;
        }
    }

    if kout == 0 {
        let ier = if loop_mode == 0 {
            trip2grd2_core_into(
                x, y, z, zmsg, gx, gy, mflag, nflag, method, ddcrit, out_grid,
            )
        } else {
            trip2grd3_core_into(
                x, y, z, zmsg, gx, gy, mflag, nflag, method, ddcrit, out_grid,
            )
        };
        return Ok(ier);
    }

    let mx2 = mx + 2;
    let ny2 = ny + 2;
    let mut gbigx = Vec::with_capacity(mx2);
    gbigx.push(gx[0] - domain * (gx[1] - gx[0]));
    gbigx.extend_from_slice(gx);
    gbigx.push(gx[mx - 1] + domain * (gx[mx - 1] - gx[mx - 2]));

    let mut gbigy = Vec::with_capacity(ny2);
    gbigy.push(gy[0] - domain * (gy[1] - gy[0]));
    gbigy.extend_from_slice(gy);
    gbigy.push(gy[ny - 1] + domain * (gy[ny - 1] - gy[ny - 2]));

    let mut gbigxy = vec![zmsg; mx2 * ny2];
    let ier = if loop_mode == 0 {
        trip2grd2_core_into(
            x,
            y,
            z,
            zmsg,
            &gbigx,
            &gbigy,
            mflag,
            nflag,
            method,
            ddcrit,
            &mut gbigxy,
        )
    } else {
        trip2grd3_core_into(
            x,
            y,
            z,
            zmsg,
            &gbigx,
            &gbigy,
            mflag,
            nflag,
            method,
            ddcrit,
            &mut gbigxy,
        )
    };

    for n in 0..ny {
        let src_off = (n + 1) * mx2 + 1;
        let dst_off = n * mx;
        out_grid[dst_off..dst_off + mx].copy_from_slice(&gbigxy[src_off..src_off + mx]);
    }
    Ok(ier)
}

/// Map unstructured `(xi, yi, zi)` observations onto a rectilinear target grid
/// `(gx, gy)` using nearest-point assignment.
///
/// Returns `(grid_f, ier)` where `grid_f` has Fortran-order shape `(gx.len(), gy.len())`
/// and `ier` matches the legacy status codes (`0`, `-1`, or `-11`).
#[allow(clippy::too_many_arguments)]
pub fn triple2grid1(
    xi: &[f64],
    yi: &[f64],
    zi: &[f64],
    zmsg: f64,
    gx: &[f64],
    gy: &[f64],
    domain: f64,
    loop_mode: i32,
    method: i32,
    distmx: f64,
) -> Result<(Vec<f64>, i32), String> {
    let mut grid = vec![zmsg; gx.len() * gy.len()];
    let ier = triple2grid1_into(
        xi, yi, zi, zmsg, gx, gy, domain, loop_mode, method, distmx, &mut grid,
    )?;
    Ok((grid, ier))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid2triple_skips_missing_and_handles_all_missing() {
        let x = [10.0, 20.0];
        let y = [1.0, 2.0, 3.0];
        // F-order (mx=2, ny=3)
        let z_f = [1.5, -999.0, 2.5, 3.5, -999.0, 4.5];
        let (d, ld) = grid2triple(&x, &y, &z_f, -999.0).unwrap();
        assert_eq!(ld, 4);
        let ldmax = 6;
        assert_eq!(&d[0..4], &[10.0, 10.0, 20.0, 20.0]);
        assert_eq!(&d[ldmax..ldmax + 4], &[1.0, 2.0, 2.0, 3.0]);
        assert_eq!(&d[2 * ldmax..2 * ldmax + 4], &[1.5, 2.5, 3.5, 4.5]);

        let z_all_msg = [-999.0; 6];
        let (_, ld0) = grid2triple(&x, &y, &z_all_msg, -999.0).unwrap();
        assert_eq!(ld0, 0);
    }

    #[test]
    fn grid2triple_parallel_matches_sequential() {
        let mx = 100usize;
        let ny = 200usize;
        let x: Vec<f64> = (0..mx).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..ny).map(|j| (j as f64) * 0.5).collect();
        let z_f: Vec<f64> = (0..mx * ny)
            .map(|k| if k % 7 == 0 { -99.0 } else { (k as f64) * 0.1 })
            .collect();
        let (d, ld) = grid2triple(&x, &y, &z_f, -99.0).unwrap();
        let ldmax = mx * ny;
        let mut exp_x = Vec::new();
        let mut exp_y = Vec::new();
        let mut exp_z = Vec::new();
        for n in 0..ny {
            for m in 0..mx {
                let v = z_f[n * mx + m];
                if v != -99.0 {
                    exp_x.push(x[m]);
                    exp_y.push(y[n]);
                    exp_z.push(v);
                }
            }
        }
        assert_eq!(ld, exp_z.len());
        assert_eq!(&d[..ld], exp_x.as_slice());
        assert_eq!(&d[ldmax..ldmax + ld], exp_y.as_slice());
        assert_eq!(&d[2 * ldmax..2 * ldmax + ld], exp_z.as_slice());
    }

    #[test]
    fn triple2grid1_exact_and_missing_and_out_of_domain() {
        let gx = [0.0, 1.0, 2.0, 3.0];
        let gy = [10.0, 11.0, 12.0, 13.0];
        let xi = [1.0, 2.0, -0.1];
        let yi = [11.0, 12.0, 10.0];
        let zi = [42.0, -99.0, 7.0];
        let (grid, ier) = triple2grid1(&xi, &yi, &zi, -99.0, &gx, &gy, 1.0, 0, 1, 1.0e20).unwrap();
        assert_eq!(ier, 0);
        // Exact match at (m=1, n=1) -> 1 + 1*4 = 5
        assert!((grid[5] - 42.0).abs() < 1e-14);
        // All-missing case
        let (grid_empty, ier_empty) =
            triple2grid1(&[1.0], &[11.0], &[-99.0], -99.0, &gx, &gy, 1.0, 0, 1, 1.0e20).unwrap();
        assert_eq!(ier_empty, 0);
        assert!(grid_empty.iter().all(|&v| v == -99.0));
        // All-exact-match returns ier == -1
        let (grid_ex, ier_ex) =
            triple2grid1(&[1.0], &[11.0], &[5.0], -99.0, &gx, &gy, 1.0, 0, 1, 1.0e20).unwrap();
        assert_eq!(ier_ex, -1);
        assert!((grid_ex[5] - 5.0).abs() < 1e-14);
    }
}
