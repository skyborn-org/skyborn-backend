//! Scattered triple-list <-> rectilinear grid conversion kernels.
//!
//! Preserves 100% numerical and sentinel-handling parity with legacy
//! `grid2triple.f90` and `triple2grid.f90`.

use std::mem::MaybeUninit;

use skyborn_core::parallel::{
    par_for_each_any, par_for_each_index, par_for_each_init, par_map_indexed, DisjointChunksMut,
};
use skyborn_core::PAR_WORK_THRESHOLD;

/// Minimum grid cell count before `grid2triple` switches to parallel packing.
pub const GRID2TRIPLE_PAR_THRESHOLD: usize = 262_144;

/// Minimum point count before trig-heavy `triple2grid1` (`method != 0`) uses Rayon.
pub const TRIPLE_TRIG_PAR_THRESHOLD: usize = 1_024;

trait F64OutSlot: Send + Sync {
    fn put(&mut self, val: f64);
    fn copy_slice(dst: &mut [Self], src: &[f64])
    where
        Self: Sized;
    fn fill_val(dst: &mut [Self], val: f64)
    where
        Self: Sized;
}

impl F64OutSlot for f64 {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        *self = val;
    }

    #[inline(always)]
    fn copy_slice(dst: &mut [Self], src: &[f64]) {
        dst.copy_from_slice(src);
    }

    #[inline(always)]
    fn fill_val(dst: &mut [Self], val: f64) {
        dst.fill(val);
    }
}

impl F64OutSlot for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, val: f64) {
        self.write(val);
    }

    #[inline(always)]
    fn copy_slice(dst: &mut [Self], src: &[f64]) {
        debug_assert_eq!(dst.len(), src.len());
        // SAFETY: `MaybeUninit<f64>` has the exact same layout as `f64`, and `src`/`dst` are non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut f64, src.len());
        }
    }

    #[inline(always)]
    fn fill_val(dst: &mut [Self], val: f64) {
        dst.fill(MaybeUninit::new(val));
    }
}

#[inline(always)]
fn zero_tail<S: F64OutSlot>(slice: &mut [S]) {
    S::fill_val(slice, 0.0);
}

#[inline(always)]
fn write_slice_copy<S: F64OutSlot>(dst: &mut [S], src: &[f64]) {
    S::copy_slice(dst, src);
}

#[inline(always)]
fn fill_slice_val<S: F64OutSlot>(dst: &mut [S], val: f64) {
    S::fill_val(dst, val);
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

    // Fast path when no entries equal `zmsg`: 100% dense contiguous row copies + direct `z_f` copy.
    let has_missing = if ldmax >= GRID2TRIPLE_PAR_THRESHOLD {
        let nchunks = ldmax.div_ceil(4096);
        par_for_each_any(nchunks, &|ci| {
            let start = ci * 4096;
            let end = (start + 4096).min(ldmax);
            z_f[start..end].contains(&zmsg)
        })
    } else {
        z_f.contains(&zmsg)
    };

    if !has_missing {
        if ldmax >= GRID2TRIPLE_PAR_THRESHOLD && ny >= 2 {
            let rows_per_chunk = (4096 / mx.max(1)).max(1);
            let chunk_elems = rows_per_chunk * mx;
            let ox_ch = DisjointChunksMut::new(col_x, chunk_elems);
            let oy_ch = DisjointChunksMut::new(col_y, chunk_elems);
            let oz_ch = DisjointChunksMut::new(col_z, chunk_elems);
            par_for_each_index(ox_ch.len(), &|cidx| {
                let ox = ox_ch.take(cidx);
                let oy = oy_ch.take(cidx);
                let oz = oz_ch.take(cidx);
                let z_chunk = &z_f[cidx * chunk_elems..cidx * chunk_elems + oz.len()];
                let row_start = cidx * rows_per_chunk;
                write_slice_copy(oz, z_chunk);
                for (local_n, (rx, ry)) in ox
                    .chunks_exact_mut(mx)
                    .zip(oy.chunks_exact_mut(mx))
                    .enumerate()
                {
                    write_slice_copy(rx, x);
                    fill_slice_val(ry, y[row_start + local_n]);
                }
            });
        } else {
            write_slice_copy(col_z, z_f);
            for (n, &y_n) in y.iter().enumerate() {
                let off = n * mx;
                write_slice_copy(&mut col_x[off..off + mx], x);
                fill_slice_val(&mut col_y[off..off + mx], y_n);
            }
        }
        return Ok(ldmax);
    }

    if ldmax >= GRID2TRIPLE_PAR_THRESHOLD && ny >= 2 {
        let rows_per_chunk = (4096 / mx.max(1)).max(1);
        let chunk_elems = rows_per_chunk * mx;
        let nchunks = z_f.len().div_ceil(chunk_elems);
        let counts: Vec<usize> = par_map_indexed(nchunks, |ci| {
            let start = ci * chunk_elems;
            let end = (start + chunk_elems).min(z_f.len());
            z_f[start..end].iter().filter(|&&v| v != zmsg).count()
        });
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
        let mut xs_vec: Vec<&mut [S]> = Vec::with_capacity(counts.len());
        let mut ys_vec: Vec<&mut [S]> = Vec::with_capacity(counts.len());
        let mut zs_vec: Vec<&mut [S]> = Vec::with_capacity(counts.len());
        for &c in &counts {
            let (hx, tx) = rem_x.split_at_mut(c);
            let (hy, ty) = rem_y.split_at_mut(c);
            let (hz, tz) = rem_z.split_at_mut(c);
            rem_x = tx;
            rem_y = ty;
            rem_z = tz;
            xs_vec.push(hx);
            ys_vec.push(hy);
            zs_vec.push(hz);
        }
        let ox_ch = DisjointChunksMut::from_slices(xs_vec);
        let oy_ch = DisjointChunksMut::from_slices(ys_vec);
        let oz_ch = DisjointChunksMut::from_slices(zs_vec);

        let chunk_mismatch = par_for_each_any(nchunks, &|cidx| {
            let start = cidx * chunk_elems;
            let end = (start + chunk_elems).min(z_f.len());
            let z_chunk = &z_f[start..end];
            let ox = ox_ch.take(cidx);
            let oy = oy_ch.take(cidx);
            let oz = oz_ch.take(cidx);
            let row_start = cidx * rows_per_chunk;
            let mut pos = 0usize;
            for (local_n, z_row) in z_chunk.chunks(mx).enumerate() {
                let y_n = y[row_start + local_n];
                if !z_row.contains(&zmsg) {
                    write_slice_copy(&mut ox[pos..pos + mx], x);
                    fill_slice_val(&mut oy[pos..pos + mx], y_n);
                    write_slice_copy(&mut oz[pos..pos + mx], z_row);
                    pos += mx;
                } else {
                    for (m, &zv) in z_row.iter().enumerate() {
                        if zv != zmsg {
                            ox[pos].put(x[m]);
                            oy[pos].put(y_n);
                            oz[pos].put(zv);
                            pos += 1;
                        }
                    }
                }
            }
            if pos != ox.len() {
                zero_tail(&mut ox[pos..]);
                zero_tail(&mut oy[pos..]);
                zero_tail(&mut oz[pos..]);
                true
            } else {
                false
            }
        });

        zero_tail(tail_x);
        zero_tail(tail_y);
        zero_tail(tail_z);
        if chunk_mismatch {
            return Err("grid2triple parallel chunk write length mismatch".to_string());
        }
        return Ok(ld);
    }

    let mut ld = 0usize;
    for (n, &y_n) in y.iter().enumerate() {
        let row = &z_f[n * mx..(n + 1) * mx];
        if !row.contains(&zmsg) {
            write_slice_copy(&mut col_x[ld..ld + mx], x);
            fill_slice_val(&mut col_y[ld..ld + mx], y_n);
            write_slice_copy(&mut col_z[ld..ld + mx], row);
            ld += mx;
        } else {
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
pub fn grid2triple(
    x: &[f64],
    y: &[f64],
    z_f: &[f64],
    zmsg: f64,
) -> Result<(Vec<f64>, usize), String> {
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
/// Pack a 2D C-order rectilinear grid `z_c` of shape `(mx, ny)` (`z_c[m * ny + n]`)
/// directly into uninitialized Fortran-order triple memory `(ldmax, 3)` without an intermediate transpose.
pub fn grid2triple_c_in_into_uninit(
    x: &[f64],
    y: &[f64],
    z_c: &[f64],
    zmsg: f64,
    d: &mut [MaybeUninit<f64>],
) -> Result<usize, String> {
    let mx = x.len();
    let ny = y.len();
    let ldmax = mx
        .checked_mul(ny)
        .ok_or_else(|| "grid2triple grid dimensions overflow usize".to_string())?;
    let total_out = ldmax
        .checked_mul(3)
        .ok_or_else(|| "grid2triple output dimensions overflow usize".to_string())?;
    if z_c.len() != ldmax {
        return Err("grid2triple input z length does not match mx * ny".to_string());
    }
    if d.len() != total_out {
        return Err("grid2triple output buffer length does not match 3 * mx * ny".to_string());
    }
    if ldmax == 0 {
        return Ok(0);
    }

    let has_missing = if ldmax >= GRID2TRIPLE_PAR_THRESHOLD {
        let nchunks = ldmax.div_ceil(4096);
        par_for_each_any(nchunks, &|ci| {
            let start = ci * 4096;
            let end = (start + 4096).min(ldmax);
            z_c[start..end].contains(&zmsg)
        })
    } else {
        z_c.contains(&zmsg)
    };

    if !has_missing {
        let (col_x, rest) = d.split_at_mut(ldmax);
        let (col_y, col_z) = rest.split_at_mut(ldmax);
        if ldmax >= GRID2TRIPLE_PAR_THRESHOLD && ny >= 2 {
            let rows_per_chunk = (4096 / mx.max(1)).clamp(1, 16);
            let chunk_elems = rows_per_chunk * mx;
            let ox_ch = DisjointChunksMut::new(col_x, chunk_elems);
            let oy_ch = DisjointChunksMut::new(col_y, chunk_elems);
            let oz_ch = DisjointChunksMut::new(col_z, chunk_elems);
            par_for_each_index(ox_ch.len(), &|cidx| {
                let ox = ox_ch.take(cidx);
                let oy = oy_ch.take(cidx);
                let oz = oz_ch.take(cidx);
                let n_start = cidx * rows_per_chunk;
                for (local_n, ((rx, ry), rz)) in ox
                    .chunks_exact_mut(mx)
                    .zip(oy.chunks_exact_mut(mx))
                    .zip(oz.chunks_exact_mut(mx))
                    .enumerate()
                {
                    let n = n_start + local_n;
                    write_slice_copy(rx, x);
                    fill_slice_val(ry, y[n]);
                    for (m, dst) in rz.iter_mut().enumerate() {
                        dst.write(z_c[m * ny + n]);
                    }
                }
            });
        } else {
            for (n, &y_n) in y.iter().enumerate() {
                let off = n * mx;
                write_slice_copy(&mut col_x[off..off + mx], x);
                fill_slice_val(&mut col_y[off..off + mx], y_n);
            }
            const TILE: usize = 16;
            let mut tile_buf = [0.0_f64; TILE * TILE];
            for m0 in (0..mx).step_by(TILE) {
                let m1 = (m0 + TILE).min(mx);
                let dm = m1 - m0;
                for n0 in (0..ny).step_by(TILE) {
                    let n1 = (n0 + TILE).min(ny);
                    let dn = n1 - n0;
                    if dm == TILE && dn == TILE {
                        for m in 0..TILE {
                            let src_row = &z_c[(m0 + m) * ny + n0..(m0 + m) * ny + n0 + TILE];
                            for n in 0..TILE {
                                tile_buf[n * TILE + m] = src_row[n];
                            }
                        }
                        for n in 0..TILE {
                            let off = (n0 + n) * mx + m0;
                            write_slice_copy(
                                &mut col_z[off..off + TILE],
                                &tile_buf[n * TILE..n * TILE + TILE],
                            );
                        }
                    } else {
                        for m in m0..m1 {
                            for n in n0..n1 {
                                col_z[n * mx + m].write(z_c[m * ny + n]);
                            }
                        }
                    }
                }
            }
        }
        return Ok(ldmax);
    }

    let mut z_f = vec![0.0_f64; ldmax];
    const TILE: usize = 16;
    for m0 in (0..mx).step_by(TILE) {
        let m1 = (m0 + TILE).min(mx);
        for n0 in (0..ny).step_by(TILE) {
            let n1 = (n0 + TILE).min(ny);
            for m in m0..m1 {
                for n in n0..n1 {
                    z_f[n * mx + m] = z_c[m * ny + n];
                }
            }
        }
    }
    grid2triple_into_impl(x, y, &z_f, zmsg, d)
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxisOrder {
    Ascending,
    Descending,
    NonMonotonic,
}

fn classify_axis(axis: &[f64]) -> AxisOrder {
    let Some((&first, rest)) = axis.split_first() else {
        return AxisOrder::Ascending;
    };
    if first.is_nan() {
        return AxisOrder::NonMonotonic;
    }
    let mut non_decreasing = true;
    let mut non_increasing = true;
    let mut prev = first;
    for &cur in rest {
        if cur.is_nan() {
            return AxisOrder::NonMonotonic;
        }
        if cur < prev {
            non_decreasing = false;
        }
        if cur > prev {
            non_increasing = false;
        }
        if !non_decreasing && !non_increasing {
            return AxisOrder::NonMonotonic;
        }
        prev = cur;
    }
    if non_decreasing {
        AxisOrder::Ascending
    } else if non_increasing {
        AxisOrder::Descending
    } else {
        AxisOrder::NonMonotonic
    }
}

#[inline]
fn find_exact_axis(axis: &[f64], order: AxisOrder, val: f64) -> Option<usize> {
    match order {
        AxisOrder::Ascending => {
            let idx = axis.partition_point(|&v| v < val);
            (idx < axis.len() && axis[idx] == val).then_some(idx)
        }
        AxisOrder::Descending => {
            let idx = axis.partition_point(|&v| v > val);
            (idx < axis.len() && axis[idx] == val).then_some(idx)
        }
        AxisOrder::NonMonotonic => axis.iter().position(|&v| v == val),
    }
}

#[inline]
fn find_interval_axis(axis: &[f64], order: AxisOrder, val: f64) -> Option<usize> {
    let len = axis.len();
    if len < 2 {
        return None;
    }
    match order {
        AxisOrder::Ascending => {
            if !(val >= axis[0] && val < axis[len - 1]) {
                return None;
            }
            let hi = axis.partition_point(|&v| v <= val);
            debug_assert!(hi >= 1 && hi < len);
            Some(hi - 1)
        }
        AxisOrder::Descending => None,
        AxisOrder::NonMonotonic => (0..len - 1).find(|&i| val >= axis[i] && val < axis[i + 1]),
    }
}

#[inline]
fn nearest_interval_axis(axis: &[f64], order: AxisOrder, val: f64) -> Option<(usize, f64)> {
    let i = find_interval_axis(axis, order, val)?;
    let loc_d = val - axis[i];
    let slp = loc_d / (axis[i + 1] - axis[i]);
    let pos = ((i + 1) as f64) + slp;
    let idx = (pos.round() as isize) - 1;
    if idx >= 0 && idx < axis.len() as isize {
        Some((idx as usize, slp))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn trip2grd2_core_into<S: F64OutSlot>(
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
    gout: &mut [S],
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

    let (x_order, y_order) = if mflag && nflag {
        (AxisOrder::NonMonotonic, AxisOrder::NonMonotonic)
    } else {
        (classify_axis(gxout), classify_axis(gyout))
    };

    let mut dout = vec![1.0e20_f64; mx * ny];
    fill_slice_val(gout, zmsg);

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
            let n = find_exact_axis(gyout, y_order, yk)?;
            let m = find_exact_axis(gxout, x_order, xk)?;
            Some(m + n * mx)
        }
    };

    let mut ksum = 0usize;
    if !(mflag && nflag) && kpts >= PAR_WORK_THRESHOLD {
        let exact_hits: Vec<Option<usize>> = par_map_indexed(kpts, find_exact);
        for (k, hit) in exact_hits.into_iter().enumerate() {
            if let Some(cell) = hit {
                gout[cell].put(z[k]);
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
    } else {
        for (k, &zk) in z.iter().enumerate().take(kpts) {
            if let Some(cell) = find_exact(k) {
                gout[cell].put(zk);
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
    const STACK_GRID_TRIG_CAP: usize = 512;
    let mut sin_gx_stack = [0.0_f64; STACK_GRID_TRIG_CAP];
    let mut cos_gy_stack = [0.0_f64; STACK_GRID_TRIG_CAP];
    let sin_gx_heap;
    let cos_gy_heap;
    let (sin_gx, cos_gy): (&[f64], &[f64]) = if method != 0 {
        let sx = if mx <= STACK_GRID_TRIG_CAP {
            for (d, &v) in sin_gx_stack[..mx].iter_mut().zip(gxout.iter()) {
                *d = (v * rad).sin();
            }
            &sin_gx_stack[..mx]
        } else {
            sin_gx_heap = gxout.iter().map(|&v| (v * rad).sin()).collect::<Vec<_>>();
            &sin_gx_heap
        };
        let cy = if ny <= STACK_GRID_TRIG_CAP {
            for (d, &v) in cos_gy_stack[..ny].iter_mut().zip(gyout.iter()) {
                *d = (v * rad).cos();
            }
            &cos_gy_stack[..ny]
        } else {
            cos_gy_heap = gyout.iter().map(|&v| (v * rad).cos()).collect::<Vec<_>>();
            &cos_gy_heap
        };
        (sx, cy)
    } else {
        (&[], &[])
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
        } else if let Some((idx, slp)) = nearest_interval_axis(gyout, y_order, yk) {
            slpy = slp;
            Some(idx)
        } else {
            None
        };

        let mut slpx = 0.0_f64;
        let mm_opt = if mflag {
            if dx > 0.0 {
                trunc_offset_to_usize((xk - gxout[0]) / dx, 1, mx)
            } else {
                None
            }
        } else if let Some((idx, slp)) = nearest_interval_axis(gxout, x_order, xk) {
            slpx = slp;
            Some(idx)
        } else {
            None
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
        const CHUNK: usize = 256;
        const STACK_CAND_CAP: usize = 4096;
        let mut stack_cells = [const { MaybeUninit::<usize>::uninit() }; STACK_CAND_CAP];
        let mut stack_dists = [const { MaybeUninit::<f64>::uninit() }; STACK_CAND_CAP];
        let mut heap_cells: Vec<MaybeUninit<usize>> = Vec::new();
        let mut heap_dists: Vec<MaybeUninit<f64>> = Vec::new();
        let (cand_cells, cand_dists): (&mut [MaybeUninit<usize>], &mut [MaybeUninit<f64>]) =
            if kpts <= STACK_CAND_CAP {
                (&mut stack_cells[..kpts], &mut stack_dists[..kpts])
            } else {
                heap_cells.reserve(kpts);
                heap_dists.reserve(kpts);
                // SAFETY: We write every index `0..kpts` inside the parallel loop below.
                unsafe {
                    heap_cells.set_len(kpts);
                    heap_dists.set_len(kpts);
                }
                (&mut heap_cells, &mut heap_dists)
            };
        let cc_ch = DisjointChunksMut::new(cand_cells, CHUNK);
        let cd_ch = DisjointChunksMut::new(cand_dists, CHUNK);
        par_for_each_index(cc_ch.len(), &|cidx| {
            let cells_c = cc_ch.take(cidx);
            let dists_c = cd_ch.take(cidx);
            let k_start = cidx * CHUNK;
            for (local_i, (c_slot, d_slot)) in
                cells_c.iter_mut().zip(dists_c.iter_mut()).enumerate()
            {
                if let Some((cell, dd)) = eval_candidate(k_start + local_i) {
                    c_slot.write(cell);
                    d_slot.write(dd);
                } else {
                    c_slot.write(usize::MAX);
                    d_slot.write(0.0);
                }
            }
        });
        // SAFETY: Every element `0..kpts` was initialized above.
        let (cells_init, dists_init) = unsafe {
            (
                std::slice::from_raw_parts(cand_cells.as_ptr() as *const usize, kpts),
                std::slice::from_raw_parts(cand_dists.as_ptr() as *const f64, kpts),
            )
        };
        for ((&cell, &dd), &zk) in cells_init.iter().zip(dists_init.iter()).zip(z.iter()) {
            if cell != usize::MAX && dd < dout[cell] && dd < ddcrit {
                gout[cell].put(zk);
                dout[cell] = dd;
            }
        }
    } else {
        for (k, &zk) in z.iter().enumerate().take(kpts) {
            if let Some((cell, dd)) = eval_candidate(k) {
                if dd < dout[cell] && dd < ddcrit {
                    gout[cell].put(zk);
                    dout[cell] = dd;
                }
            }
        }
    }

    0
}

#[derive(Clone, Copy)]
struct ObsEuclid {
    x: f64,
    y: f64,
    z: f64,
    orig_idx: usize,
}

#[derive(Clone, Copy)]
struct ObsGeo {
    x: f64,
    y: f64,
    z: f64,
    y_sin: f64,
    y_cos: f64,
    ux: f64,
    uy: f64,
    uz: f64,
    orig_idx: usize,
}

#[inline(always)]
fn scan_y_band<T>(
    obs: &[T],
    mid: usize,
    gy_n: f64,
    get_y: impl Fn(&T) -> f64,
    mut current_max_dy: f64,
    mut visit: impl FnMut(&T, &mut f64),
) {
    let mut l = mid;
    let mut r = mid;
    loop {
        let p = match (l > 0, r < obs.len()) {
            (true, true) => {
                let dy_l = gy_n - get_y(&obs[l - 1]);
                let dy_r = get_y(&obs[r]) - gy_n;
                if dy_r <= dy_l {
                    if dy_r > current_max_dy {
                        break;
                    }
                    let cand = &obs[r];
                    r += 1;
                    cand
                } else {
                    if dy_l > current_max_dy {
                        break;
                    }
                    l -= 1;
                    &obs[l]
                }
            }
            (false, true) => {
                if get_y(&obs[r]) - gy_n > current_max_dy {
                    break;
                }
                let cand = &obs[r];
                r += 1;
                cand
            }
            (true, false) => {
                if gy_n - get_y(&obs[l - 1]) > current_max_dy {
                    break;
                }
                l -= 1;
                &obs[l]
            }
            (false, false) => break,
        };
        visit(p, &mut current_max_dy);
    }
}

#[allow(clippy::too_many_arguments)]
fn trip2grd3_core_into<S: F64OutSlot>(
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
    gout: &mut [S],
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

    let (x_order, y_order) = if mflag && nflag {
        (AxisOrder::NonMonotonic, AxisOrder::NonMonotonic)
    } else {
        (classify_axis(gxout), classify_axis(gyout))
    };

    let mut dout = vec![1.0e20_f64; mx * ny];
    let mut gvals = vec![zmsg; mx * ny];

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
                        gvals[cell] = z[k];
                        dout[cell] = 0.0;
                        ksum += 1;
                    }
                }
            }
        } else if let Some(n) = find_exact_axis(gyout, y_order, yk) {
            if let Some(m) = find_exact_axis(gxout, x_order, xk) {
                let cell = m + n * mx;
                gvals[cell] = z[k];
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
    }
    if ksum == kpts {
        write_slice_copy(gout, &gvals);
        return -11;
    }
    if !(ddcrit > 0.0) {
        write_slice_copy(gout, &gvals);
        return 0;
    }

    let use_par = (method != 0 && mx * ny * kpts >= TRIPLE_TRIG_PAR_THRESHOLD)
        || mx * ny * kpts >= PAR_WORK_THRESHOLD;

    if method == 0 {
        let mut obs = Vec::with_capacity(kpts);
        let mut all_y_finite = gyout.iter().all(|v| v.is_finite());
        for k in 0..kpts {
            if z[k] != zmsg {
                let yk = y[k];
                if !yk.is_finite() {
                    all_y_finite = false;
                }
                obs.push(ObsEuclid {
                    x: x[k],
                    y: yk,
                    z: z[k],
                    orig_idx: k,
                });
            }
        }
        if obs.is_empty() {
            write_slice_copy(gout, &gvals);
            return 0;
        }
        if all_y_finite {
            obs.sort_by(|a, b| a.y.total_cmp(&b.y));
        }
        let obs_slice = obs.as_slice();

        let solve_row = |(n, (gout_row, dout_row)): (usize, (&mut [f64], &mut [f64]))| {
            let gy_n = gyout[n];
            if all_y_finite {
                let mid = obs_slice.partition_point(|p| p.y < gy_n);
                for m in 0..mx {
                    if dout_row[m] == 0.0 {
                        continue;
                    }
                    let gx_m = gxout[m];
                    let mut best_d = dout_row[m];
                    let mut best_z = gout_row[m];
                    let mut best_k = usize::MAX;
                    let best_limit = best_d.min(ddcrit);
                    let mut prune_d2 = best_limit * best_limit * (1.0 + 1e-12);

                    scan_y_band(
                        obs_slice,
                        mid,
                        gy_n,
                        |p| p.y,
                        best_limit,
                        |p, current_max_dy| {
                            let dxk = p.x - gx_m;
                            let dyk = p.y - gy_n;
                            let d2 = dxk * dxk + dyk * dyk;
                            if d2 > prune_d2 {
                                return;
                            }
                            let dd = d2.sqrt();
                            if dd < ddcrit {
                                if dd < best_d {
                                    best_d = dd;
                                    best_z = p.z;
                                    best_k = p.orig_idx;
                                    let lim = best_d.min(ddcrit);
                                    *current_max_dy = lim;
                                    prune_d2 = lim * lim * (1.0 + 1e-12);
                                } else if best_k != usize::MAX
                                    && dd == best_d
                                    && p.orig_idx < best_k
                                {
                                    best_z = p.z;
                                    best_k = p.orig_idx;
                                }
                            }
                        },
                    );
                    dout_row[m] = best_d;
                    gout_row[m] = best_z;
                }
            } else {
                for m in 0..mx {
                    if dout_row[m] != 0.0 {
                        let gx_m = gxout[m];
                        let mut best_d = dout_row[m];
                        let mut best_z = gout_row[m];
                        for p in obs_slice {
                            let dxk = p.x - gx_m;
                            let dyk = p.y - gy_n;
                            let dd = (dxk * dxk + dyk * dyk).sqrt();
                            if dd < best_d && dd < ddcrit {
                                best_d = dd;
                                best_z = p.z;
                            }
                        }
                        dout_row[m] = best_d;
                        gout_row[m] = best_z;
                    }
                }
            }
        };

        if use_par {
            let gv_ch = DisjointChunksMut::new(&mut gvals, mx);
            let dd_ch = DisjointChunksMut::new(&mut dout, mx);
            par_for_each_index(gv_ch.len(), &|row| {
                solve_row((row, (gv_ch.take(row), dd_ch.take(row))));
            });
        } else {
            for pair in gvals.chunks_mut(mx).zip(dout.chunks_mut(mx)).enumerate() {
                solve_row(pair);
            }
        }
    } else {
        let re = 6371.2200_f64;
        let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
        let max_arc_d = std::f64::consts::PI * re;
        let re_rad = re * rad;

        let mut obs = Vec::with_capacity(kpts);
        let mut use_y_bands = gyout.iter().all(|v| (-90.0..=90.0).contains(v));
        for k in 0..kpts {
            if z[k] != zmsg {
                let xk = x[k];
                let yk = y[k];
                if !(-90.0..=90.0).contains(&yk) {
                    use_y_bands = false;
                }
                let (y_sin, y_cos) = (yk * rad).sin_cos();
                let (x_sin, x_cos) = (xk * rad).sin_cos();
                obs.push(ObsGeo {
                    x: xk,
                    y: yk,
                    z: z[k],
                    y_sin,
                    y_cos,
                    ux: y_cos * x_cos,
                    uy: y_cos * x_sin,
                    uz: y_sin,
                    orig_idx: k,
                });
            }
        }
        if obs.is_empty() {
            write_slice_copy(gout, &gvals);
            return 0;
        }
        if use_y_bands {
            obs.sort_by(|a, b| a.y.total_cmp(&b.y));
        }
        let obs_slice = obs.as_slice();
        let (gx_sin, gx_cos): (Vec<f64>, Vec<f64>) = if use_y_bands {
            gxout.iter().map(|&v| (v * rad).sin_cos()).unzip()
        } else {
            (Vec::new(), Vec::new())
        };

        let solve_row = |(n, (gout_row, dout_row)): (usize, (&mut [f64], &mut [f64]))| {
            let gy_n = gyout[n];
            let (sin_r, cos_r) = (gy_n * rad).sin_cos();
            if use_y_bands {
                let gz_u = sin_r;
                let mid = obs_slice.partition_point(|p| p.y < gy_n);
                for m in 0..mx {
                    if dout_row[m] == 0.0 {
                        continue;
                    }
                    let gx_m = gxout[m];
                    let gx_u = cos_r * gx_cos[m];
                    let gy_u = cos_r * gx_sin[m];
                    let mut best_d = dout_row[m];
                    let mut best_z = gout_row[m];
                    let mut best_k = usize::MAX;
                    let best_limit = best_d.min(ddcrit);
                    let init_max_dy = best_limit / re_rad + 1e-9;
                    let mut prune_cos = if best_limit < max_arc_d {
                        (best_limit / re).cos() - 1e-12
                    } else {
                        -2.0
                    };

                    scan_y_band(
                        obs_slice,
                        mid,
                        gy_n,
                        |p| p.y,
                        init_max_dy,
                        |p, current_max_dy| {
                            let dot = gz_u * p.uz + gx_u * p.ux + gy_u * p.uy;
                            if dot < prune_cos {
                                return;
                            }
                            let atmp = (sin_r * p.y_sin
                                + cos_r * p.y_cos * ((p.x - gx_m) * rad).cos())
                            .clamp(-1.0, 1.0);
                            let dd = atmp.acos() * re;
                            if dd < ddcrit {
                                if dd < best_d {
                                    best_d = dd;
                                    best_z = p.z;
                                    best_k = p.orig_idx;
                                    let lim = best_d.min(ddcrit);
                                    *current_max_dy = lim / re_rad + 1e-9;
                                    prune_cos = if lim < max_arc_d {
                                        (lim / re).cos() - 1e-12
                                    } else {
                                        -2.0
                                    };
                                } else if best_k != usize::MAX
                                    && dd == best_d
                                    && p.orig_idx < best_k
                                {
                                    best_z = p.z;
                                    best_k = p.orig_idx;
                                }
                            }
                        },
                    );
                    dout_row[m] = best_d;
                    gout_row[m] = best_z;
                }
            } else {
                for m in 0..mx {
                    if dout_row[m] != 0.0 {
                        let gx_m = gxout[m];
                        let mut best_d = dout_row[m];
                        let mut best_z = gout_row[m];
                        for p in obs_slice {
                            let atmp = (sin_r * p.y_sin
                                + cos_r * p.y_cos * ((p.x - gx_m) * rad).cos())
                            .clamp(-1.0, 1.0);
                            let dd = atmp.acos() * re;
                            if dd < best_d && dd < ddcrit {
                                best_d = dd;
                                best_z = p.z;
                            }
                        }
                        dout_row[m] = best_d;
                        gout_row[m] = best_z;
                    }
                }
            }
        };

        if use_par {
            let gv_ch = DisjointChunksMut::new(&mut gvals, mx);
            let dd_ch = DisjointChunksMut::new(&mut dout, mx);
            par_for_each_index(gv_ch.len(), &|row| {
                solve_row((row, (gv_ch.take(row), dd_ch.take(row))));
            });
        } else {
            for pair in gvals.chunks_mut(mx).zip(dout.chunks_mut(mx)).enumerate() {
                solve_row(pair);
            }
        }
    }

    write_slice_copy(gout, &gvals);
    0
}

#[allow(clippy::too_many_arguments)]
fn triple2grid1_into_impl<S: F64OutSlot>(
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
    out_grid: &mut [S],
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
        fill_slice_val(out_grid, zmsg);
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
        write_slice_copy(
            &mut out_grid[dst_off..dst_off + mx],
            &gbigxy[src_off..src_off + mx],
        );
    }
    Ok(ier)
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
    triple2grid1_into_impl(
        xi, yi, zi, zmsg, gx, gy, domain, loop_mode, method, distmx, out_grid,
    )
}

/// Map unstructured `(xi, yi, zi)` observations directly into uninitialized Fortran-order memory.
#[allow(clippy::too_many_arguments)]
pub fn triple2grid1_into_uninit(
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
    out_grid: &mut [MaybeUninit<f64>],
) -> Result<i32, String> {
    triple2grid1_into_impl(
        xi, yi, zi, zmsg, gx, gy, domain, loop_mode, method, distmx, out_grid,
    )
}

#[inline(always)]
fn is_zmsg(v: f64, zmsg: f64, zmsg_is_nan: bool) -> bool {
    if zmsg_is_nan {
        v.is_nan()
    } else {
        v == zmsg
    }
}

struct TripleGridPlan {
    mx: usize,
    ny: usize,
    exact_cells: Vec<usize>,
    cand_cells: Vec<usize>,
    cand_dists: Vec<f64>,
}

impl TripleGridPlan {
    #[allow(clippy::too_many_arguments)]
    fn build(
        xi: &[f64],
        yi: &[f64],
        gxout: &[f64],
        gyout: &[f64],
        mflag: bool,
        nflag: bool,
        method: i32,
        c_order_cells: bool,
    ) -> Self {
        let kpts = xi.len();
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

        let (x_order, y_order) = if mflag && nflag {
            (AxisOrder::NonMonotonic, AxisOrder::NonMonotonic)
        } else {
            (classify_axis(gxout), classify_axis(gyout))
        };

        let cell_idx = |m: usize, n: usize| -> usize {
            if c_order_cells {
                m * ny + n
            } else {
                m + n * mx
            }
        };

        let find_exact = |k: usize| -> usize {
            let xk = xi[k];
            let yk = yi[k];
            if mflag && nflag {
                if dx > 0.0 && dy > 0.0 {
                    if let (Some(mm), Some(nn)) = (
                        round_f64_to_isize((xk - gxout[0]) / dx, mx),
                        round_f64_to_isize((yk - gyout[0]) / dy, ny),
                    ) {
                        if xk == gxout[mm] && yk == gyout[nn] {
                            return cell_idx(mm, nn);
                        }
                    }
                }
                usize::MAX
            } else if let Some(n) = find_exact_axis(gyout, y_order, yk) {
                if let Some(m) = find_exact_axis(gxout, x_order, xk) {
                    cell_idx(m, n)
                } else {
                    usize::MAX
                }
            } else {
                usize::MAX
            }
        };

        let re = 6371.2200_f64;
        let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
        let (sin_gx, cos_gy): (Vec<f64>, Vec<f64>) = if method != 0 {
            (
                gxout.iter().map(|&v| (v * rad).sin()).collect(),
                gyout.iter().map(|&v| (v * rad).cos()).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let eval_candidate = |k: usize| -> (usize, f64) {
            let xk = xi[k];
            let yk = yi[k];

            let mut slpy = 0.0_f64;
            let nn_opt = if nflag {
                if dy > 0.0 {
                    trunc_offset_to_usize((yk - gyout[0]) / dy, 1, ny)
                } else {
                    None
                }
            } else if let Some((idx, slp)) = nearest_interval_axis(gyout, y_order, yk) {
                slpy = slp;
                Some(idx)
            } else {
                None
            };

            let mut slpx = 0.0_f64;
            let mm_opt = if mflag {
                if dx > 0.0 {
                    trunc_offset_to_usize((xk - gxout[0]) / dx, 1, mx)
                } else {
                    None
                }
            } else if let Some((idx, slp)) = nearest_interval_axis(gxout, x_order, xk) {
                slpx = slp;
                Some(idx)
            } else {
                None
            };

            let (Some(mm), Some(nn)) = (mm_opt, nn_opt) else {
                return (usize::MAX, 0.0);
            };

            let dd = if method == 0 {
                (slpx * slpx + slpy * slpy).sqrt()
            } else {
                let ylat = yk * rad;
                let (sin_ylat, cos_ylat) = ylat.sin_cos();
                let atmp = (sin_ylat * sin_gx[mm]
                    + cos_ylat * cos_gy[nn] * ((xk - gxout[mm]) * rad).cos())
                .clamp(-1.0, 1.0);
                atmp.acos() * re
            };

            (cell_idx(mm, nn), dd)
        };

        let mut exact_cells = vec![usize::MAX; kpts];
        let mut cand_cells = vec![usize::MAX; kpts];
        let mut cand_dists = vec![0.0_f64; kpts];

        if (method != 0 && kpts >= TRIPLE_TRIG_PAR_THRESHOLD) || kpts >= PAR_WORK_THRESHOLD {
            const CHUNK: usize = 256;
            let ex_ch = DisjointChunksMut::new(&mut exact_cells, CHUNK);
            let cc_ch = DisjointChunksMut::new(&mut cand_cells, CHUNK);
            let cd_ch = DisjointChunksMut::new(&mut cand_dists, CHUNK);
            par_for_each_index(ex_ch.len(), &|cidx| {
                let ex_c = ex_ch.take(cidx);
                let cc_c = cc_ch.take(cidx);
                let cd_c = cd_ch.take(cidx);
                let k0 = cidx * CHUNK;
                for i in 0..ex_c.len() {
                    let k = k0 + i;
                    ex_c[i] = find_exact(k);
                    let (cell, dd) = eval_candidate(k);
                    cc_c[i] = cell;
                    cd_c[i] = dd;
                }
            });
        } else {
            for k in 0..kpts {
                exact_cells[k] = find_exact(k);
                let (cell, dd) = eval_candidate(k);
                cand_cells[k] = cell;
                cand_dists[k] = dd;
            }
        }

        Self {
            mx,
            ny,
            exact_cells,
            cand_cells,
            cand_dists,
        }
    }

    fn apply_slice<S: F64OutSlot>(
        &self,
        zi: &[f64],
        zmsg: f64,
        zmsg_is_nan: bool,
        ddcrit: f64,
        dout: &mut [f64],
        gout: &mut [S],
    ) {
        let total = self.mx * self.ny;
        dout[..total].fill(1.0e20_f64);
        fill_slice_val(&mut gout[..total], zmsg);

        let mut n_valid = 0usize;
        let mut ksum = 0usize;
        for (k, &zk) in zi.iter().enumerate() {
            if is_zmsg(zk, zmsg, zmsg_is_nan) {
                continue;
            }
            n_valid += 1;
            let cell = self.exact_cells[k];
            if cell != usize::MAX {
                gout[cell].put(zk);
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
        if n_valid == 0 || ksum == n_valid {
            return;
        }
        for (k, &zk) in zi.iter().enumerate() {
            if is_zmsg(zk, zmsg, zmsg_is_nan) {
                continue;
            }
            let cell = self.cand_cells[k];
            if cell != usize::MAX {
                let dd = self.cand_dists[k];
                if dd < dout[cell] && dd < ddcrit {
                    gout[cell].put(zk);
                    dout[cell] = dd;
                }
            }
        }
    }
}

/// Batched `triple2grid1`: maps `(nbatch, kz)` slices sharing `(xi, yi, gx, gy)` onto a
/// C-order `(nbatch, mx, ny)` output buffer, precomputing grid geometry once per call.
#[allow(clippy::too_many_arguments)]
pub fn triple2grid1_batch_into_uninit(
    xi: &[f64],
    yi: &[f64],
    zi_batch: &[f64],
    nbatch: usize,
    zmsg: f64,
    gx: &[f64],
    gy: &[f64],
    domain: f64,
    loop_mode: i32,
    method: i32,
    distmx: f64,
    out_grids: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let kz = xi.len();
    if yi.len() != kz {
        return Err("xi, yi, and zi must have the same length".to_string());
    }
    let expected_zi = nbatch
        .checked_mul(kz)
        .ok_or_else(|| "zi_batch dimensions overflow usize".to_string())?;
    if zi_batch.len() != expected_zi {
        return Err(format!(
            "zi_batch must have {} elements (nbatch={nbatch}, kz={kz}), got {}",
            expected_zi,
            zi_batch.len()
        ));
    }
    let mx = gx.len();
    let ny = gy.len();
    if mx == 0 || ny == 0 {
        return Err("gx and gy must be non-empty".to_string());
    }
    let plane = mx
        .checked_mul(ny)
        .ok_or_else(|| "grid dimensions overflow usize".to_string())?;
    let expected_out = nbatch
        .checked_mul(plane)
        .ok_or_else(|| "output grid dimensions overflow usize".to_string())?;
    if out_grids.len() != expected_out {
        return Err(format!(
            "out_grids must have {expected_out} elements, got {}",
            out_grids.len()
        ));
    }
    if nbatch == 0 {
        return Ok(());
    }

    let zmsg_is_nan = zmsg.is_nan();
    if kz == 0 {
        fill_slice_val(out_grids, zmsg);
        return Ok(());
    }
    if mx < 2 || ny < 2 {
        let any_valid = zi_batch.iter().any(|&v| !is_zmsg(v, zmsg, zmsg_is_nan));
        if any_valid {
            return Err("gx and gy must have at least 2 elements".to_string());
        }
        fill_slice_val(out_grids, zmsg);
        return Ok(());
    }

    let ddeps = 1.0e-3_f64;
    let ddcrit = if distmx <= 0.0 { 1.0e20 } else { distmx };
    let gx_lo = gx[0];
    let gx_hi = gx[mx - 1];
    let gy_lo = gy[0];
    let gy_hi = gy[ny - 1];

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

    let is_out: Vec<bool> = (0..kz)
        .map(|k| xi[k] < gx_lo || xi[k] > gx_hi || yi[k] < gy_lo || yi[k] > gy_hi)
        .collect();

    let mut need_in = false;
    let mut need_out = false;
    let mut slice_has_out = Vec::with_capacity(nbatch);
    for b in 0..nbatch {
        let zi_b = &zi_batch[b * kz..(b + 1) * kz];
        let mut kout_b = false;
        for k in 0..kz {
            if is_out[k] && !is_zmsg(zi_b[k], zmsg, zmsg_is_nan) {
                kout_b = true;
                break;
            }
        }
        if kout_b {
            need_out = true;
        } else {
            need_in = true;
        }
        slice_has_out.push(kout_b);
    }

    if loop_mode == 0 {
        let plan_in = if need_in {
            Some(TripleGridPlan::build(
                xi, yi, gx, gy, mflag, nflag, method, true,
            ))
        } else {
            None
        };
        let plan_out = if need_out {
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
            Some(TripleGridPlan::build(
                xi, yi, &gbigx, &gbigy, mflag, nflag, method, false,
            ))
        } else {
            None
        };

        let scratch_len = if need_out { (mx + 2) * (ny + 2) } else { plane };
        let run_slice = |(b, out_b): (usize, &mut [MaybeUninit<f64>]),
                         (dout, gbigxy): &mut (Vec<f64>, Vec<f64>)| {
            let zi_b = &zi_batch[b * kz..(b + 1) * kz];
            if slice_has_out[b] {
                if let Some(p) = plan_out.as_ref() {
                    p.apply_slice(zi_b, zmsg, zmsg_is_nan, ddcrit, dout, gbigxy);
                    let mx2 = p.mx;
                    for m in 0..mx {
                        let dst_off = m * ny;
                        for n in 0..ny {
                            out_b[dst_off + n].put(gbigxy[(n + 1) * mx2 + (m + 1)]);
                        }
                    }
                }
            } else if let Some(p) = plan_in.as_ref() {
                p.apply_slice(zi_b, zmsg, zmsg_is_nan, ddcrit, dout, out_b);
            }
        };

        let use_par = nbatch >= 2
            && (nbatch * kz >= PAR_WORK_THRESHOLD
                || nbatch * plane >= PAR_WORK_THRESHOLD
                || (method != 0 && nbatch * kz >= TRIPLE_TRIG_PAR_THRESHOLD));
        if use_par {
            let og_ch = DisjointChunksMut::new(out_grids, plane);
            par_for_each_init(
                og_ch.len(),
                || (vec![0.0_f64; scratch_len], vec![zmsg; scratch_len]),
                |st, idx| run_slice((idx, og_ch.take(idx)), st),
            );
        } else {
            let mut st = (vec![0.0_f64; scratch_len], vec![zmsg; scratch_len]);
            for pair in out_grids.chunks_mut(plane).enumerate() {
                run_slice(pair, &mut st);
            }
        }
        return Ok(());
    }

    // loop_mode != 0 fallback: reuse per-slice `triple2grid1_into_impl` and transpose F -> C.
    let mut f_buf = vec![zmsg; plane];
    for (b, out_b) in out_grids.chunks_mut(plane).enumerate() {
        let zi_b = &zi_batch[b * kz..(b + 1) * kz];
        let mut x_b = Vec::new();
        let mut y_b = Vec::new();
        let mut z_b = Vec::new();
        let (xs, ys, zs): (&[f64], &[f64], &[f64]) = if zmsg_is_nan {
            x_b.reserve(kz);
            y_b.reserve(kz);
            z_b.reserve(kz);
            for k in 0..kz {
                if !zi_b[k].is_nan() {
                    x_b.push(xi[k]);
                    y_b.push(yi[k]);
                    z_b.push(zi_b[k]);
                }
            }
            (&x_b, &y_b, &z_b)
        } else {
            (xi, yi, zi_b)
        };
        let zmsg_call = if zmsg_is_nan { -99.0 } else { zmsg };
        triple2grid1_into_impl(
            xs, ys, zs, zmsg_call, gx, gy, domain, loop_mode, method, distmx, &mut f_buf,
        )?;
        for m in 0..mx {
            for n in 0..ny {
                let v = f_buf[n * mx + m];
                out_b[m * ny + n].put(if zmsg_is_nan && v == zmsg_call {
                    f64::NAN
                } else {
                    v
                });
            }
        }
    }
    Ok(())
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
        let (grid_empty, ier_empty) = triple2grid1(
            &[1.0],
            &[11.0],
            &[-99.0],
            -99.0,
            &gx,
            &gy,
            1.0,
            0,
            1,
            1.0e20,
        )
        .unwrap();
        assert_eq!(ier_empty, 0);
        assert!(grid_empty.iter().all(|&v| v == -99.0));
        // All-exact-match returns ier == -1
        let (grid_ex, ier_ex) =
            triple2grid1(&[1.0], &[11.0], &[5.0], -99.0, &gx, &gy, 1.0, 0, 1, 1.0e20).unwrap();
        assert_eq!(ier_ex, -1);
        assert!((grid_ex[5] - 5.0).abs() < 1e-14);
    }

    #[test]
    fn grid2triple_c_in_matches_fortran_in_small_and_parallel() {
        for (mx, ny, zmsg) in [(4usize, 3usize, -99.0_f64), (160usize, 130usize, -99.0_f64)] {
            let x: Vec<f64> = (0..mx).map(|i| i as f64).collect();
            let y: Vec<f64> = (0..ny).map(|i| 10.0 + i as f64).collect();
            let mut z_c = vec![0.0_f64; mx * ny];
            let mut z_f = vec![0.0_f64; mx * ny];
            for m in 0..mx {
                for n in 0..ny {
                    let v = (m * ny + n) as f64;
                    z_c[m * ny + n] = v;
                    z_f[n * mx + m] = v;
                }
            }
            for has_hole in [false, true] {
                if has_hole {
                    z_c[ny + 1] = zmsg;
                    z_f[mx + 1] = zmsg;
                }
                let mut out_f = vec![MaybeUninit::new(281.0_f64); 3 * mx * ny];
                let mut out_c = vec![MaybeUninit::new(281.0_f64); 3 * mx * ny];
                let ld_f = grid2triple_into_uninit(&x, &y, &z_f, zmsg, &mut out_f).unwrap();
                let ld_c = grid2triple_c_in_into_uninit(&x, &y, &z_c, zmsg, &mut out_c).unwrap();
                assert_eq!(ld_f, ld_c);
                let ldmax = mx * ny;
                for col in 0..3 {
                    for row in ld_f..ldmax {
                        // SAFETY: `grid2triple*_into_uninit` initializes all `3 * ldmax` slots.
                        let (vf, vc) = unsafe {
                            (
                                out_f[col * ldmax + row].assume_init(),
                                out_c[col * ldmax + row].assume_init(),
                            )
                        };
                        assert_eq!(vf, 0.0, "non-zero tail f at ({row},{col})");
                        assert_eq!(vc, 0.0, "non-zero tail c at ({row},{col})");
                    }
                }
                for i in 0..3 * mx * ny {
                    // SAFETY: `grid2triple*_into_uninit` initializes all `3 * mx * ny` slots.
                    let (vf, vc) = unsafe { (out_f[i].assume_init(), out_c[i].assume_init()) };
                    assert_eq!(vf, vc, "mismatch at {i} for {mx}x{ny} hole={has_hole}");
                }
            }
        }
    }

    #[test]
    fn triple2grid1_batch_matches_single_slice_for_all_paths() {
        let gx = [0.0, 1.0, 2.0, 3.0];
        let gy = [10.0, 11.0, 12.0, 13.0, 14.0];
        let xi = [0.2, 1.0, 2.4, -0.2, 3.1];
        let yi = [10.4, 11.0, 12.8, 10.5, 13.7];
        let zmsg = -99.0;
        let slices = [
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![zmsg, 10.0, 20.0, zmsg, zmsg], // kout == 0 slice
            vec![zmsg, zmsg, zmsg, zmsg, zmsg], // all missing
            vec![9.0, 8.0, zmsg, 7.0, 6.0],     // kout > 0 slice
        ];
        let nbatch = slices.len();
        let kz = xi.len();
        let mut zi_batch = Vec::with_capacity(nbatch * kz);
        for s in &slices {
            zi_batch.extend_from_slice(s);
        }
        let mx = gx.len();
        let ny = gy.len();
        for method in [0, 1] {
            let mut out = vec![MaybeUninit::uninit(); nbatch * mx * ny];
            triple2grid1_batch_into_uninit(
                &xi, &yi, &zi_batch, nbatch, zmsg, &gx, &gy, 1.0, 0, method, 1.0e20, &mut out,
            )
            .unwrap();
            for (b, s) in slices.iter().enumerate() {
                let (ref_f, _) =
                    triple2grid1(&xi, &yi, s, zmsg, &gx, &gy, 1.0, 0, method, 1.0e20).unwrap();
                for m in 0..mx {
                    for n in 0..ny {
                        // SAFETY: `triple2grid1_batch_into_uninit` initializes all `nbatch * mx * ny` slots.
                        let got = unsafe { out[b * mx * ny + m * ny + n].assume_init() };
                        let want = ref_f[n * mx + m];
                        assert_eq!(got, want, "method={method} b={b} m={m} n={n}");
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trip2grd3_brute_force_oracle(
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
    ) -> (Vec<f64>, i32) {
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
        let mut gvals = vec![zmsg; mx * ny];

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
                            gvals[cell] = z[k];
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
                                gvals[cell] = z[k];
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
            return (gvals, -11);
        }

        let re = 6371.2200_f64;
        let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
        let (y_sin, y_cos): (Vec<f64>, Vec<f64>) = if method != 0 {
            y.iter().map(|&v| (v * rad).sin_cos()).unzip()
        } else {
            (Vec::new(), Vec::new())
        };

        for n in 0..ny {
            let gy_n = gyout[n];
            let (sin_r, cos_r) = (gy_n * rad).sin_cos();
            for m in 0..mx {
                let cell = n * mx + m;
                if dout[cell] != 0.0 {
                    let gx_m = gxout[m];
                    let mut best_d = dout[cell];
                    let mut best_z = gvals[cell];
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
                    dout[cell] = best_d;
                    gvals[cell] = best_z;
                }
            }
        }
        (gvals, 0)
    }

    fn assert_f64_slice_bit_eq(got: &[f64], want: &[f64], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g.is_nan() && w.is_nan() {
                continue;
            }
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{ctx}: mismatch at index {i}: got={g} want={w}"
            );
        }
    }

    #[test]
    fn trip2grd3_matches_oracle_for_random_and_parallel_grids() {
        // Deterministic LCG for reproducible scattered observations
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let gx: Vec<f64> = (0..36).map(|i| -180.0 + (i as f64) * 10.0).collect();
        let gy: Vec<f64> = (0..19).map(|j| -90.0 + (j as f64) * 10.0).collect();
        let kpts = 250;
        let mut x = Vec::with_capacity(kpts);
        let mut y = Vec::with_capacity(kpts);
        let mut z = Vec::with_capacity(kpts);
        let zmsg = -999.0;
        for k in 0..kpts {
            x.push(-180.0 + next_f64() * 360.0);
            y.push(-90.0 + next_f64() * 180.0);
            z.push(if k % 11 == 0 {
                zmsg
            } else {
                (k as f64) * 1.25 - 50.0
            });
        }

        for method in [0, 1] {
            for &ddcrit in &[0.0, -5.0, 5.0, 500.0, 2500.0, 1.0e20] {
                let mut got = vec![0.0_f64; gx.len() * gy.len()];
                let ier_got = trip2grd3_core_into(
                    &x, &y, &z, zmsg, &gx, &gy, true, true, method, ddcrit, &mut got,
                );
                let (want, ier_want) = trip2grd3_brute_force_oracle(
                    &x, &y, &z, zmsg, &gx, &gy, true, true, method, ddcrit,
                );
                assert_eq!(ier_got, ier_want, "method={method} ddcrit={ddcrit}");
                assert_f64_slice_bit_eq(
                    &got,
                    &want,
                    &format!("random method={method} ddcrit={ddcrit}"),
                );
            }
        }
    }

    #[test]
    fn trip2grd3_matches_oracle_for_ties_ddcrit_boundary_wrap_and_nan() {
        let gx = [0.0, 10.0, 20.0, 350.0, 360.0];
        let gy = [-10.0, 0.0, 10.0];

        // 1. Exact distance ties with unordered y: lowest original k index must win.
        // Around (gx=10.0, gy=0.0): (10.0, 5.0), (10.0, -5.0), (15.0, 0.0), (5.0, 0.0) are equidistant.
        let x_tie = [10.0, 10.0, 15.0, 5.0, 0.5, 359.5];
        let y_tie = [5.0, -5.0, 0.0, 0.0, 0.0, 0.0];
        let z_tie = [101.0, 202.0, 303.0, 404.0, 505.0, 606.0];
        for method in [0, 1] {
            for &distmx in &[-1.0, 0.0, 5.0, 600.0, 1.0e20] {
                let (got, ier_got) = triple2grid1(
                    &x_tie, &y_tie, &z_tie, -99.0, &gx, &gy, 1.0, 1, method, distmx,
                )
                .unwrap();
                let ddcrit = if distmx <= 0.0 { 1.0e20 } else { distmx };
                let (want, ier_want) = trip2grd3_brute_force_oracle(
                    &x_tie, &y_tie, &z_tie, -99.0, &gx, &gy, false, true, method, ddcrit,
                );
                assert_eq!(ier_got, ier_want);
                assert_f64_slice_bit_eq(
                    &got,
                    &want,
                    &format!("ties/wrap method={method} distmx={distmx}"),
                );
            }
        }

        // 2. Exact dd == ddcrit boundary (strictly < ddcrit must reject).
        let gx_b = [0.0, 1.0];
        let gy_b = [0.0, 1.0];
        let x_b = [0.0];
        let y_b = [1.0];
        let z_b = [7.0];
        let re = 6371.2200_f64;
        let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
        let geo_1deg = (rad.cos().clamp(-1.0, 1.0)).acos() * re;
        for (method, exact_d) in [(0, 1.0_f64), (1, geo_1deg)] {
            for &ddcrit in &[exact_d, exact_d.next_up(), exact_d.next_down()] {
                let mut got = vec![0.0_f64; 4];
                let ier_got = trip2grd3_core_into(
                    &x_b, &y_b, &z_b, -99.0, &gx_b, &gy_b, true, true, method, ddcrit, &mut got,
                );
                let (want, ier_want) = trip2grd3_brute_force_oracle(
                    &x_b, &y_b, &z_b, -99.0, &gx_b, &gy_b, true, true, method, ddcrit,
                );
                assert_eq!(ier_got, ier_want);
                assert_f64_slice_bit_eq(
                    &got,
                    &want,
                    &format!("boundary method={method} ddcrit={ddcrit}"),
                );
            }
        }

        // 3. zmsg == NaN and z containing NaN.
        let x_nan = [0.5, 1.5, 2.5];
        let y_nan = [0.5, 0.5, 0.5];
        let z_nan = [1.0, f64::NAN, 3.0];
        let gx_n = [0.0, 1.0, 2.0, 3.0];
        let gy_n = [0.0, 1.0];
        for method in [0, 1] {
            for &zmsg in &[-99.0, f64::NAN] {
                let mut got = vec![0.0_f64; gx_n.len() * gy_n.len()];
                let ier_got = trip2grd3_core_into(
                    &x_nan, &y_nan, &z_nan, zmsg, &gx_n, &gy_n, true, true, method, 1000.0,
                    &mut got,
                );
                let (want, ier_want) = trip2grd3_brute_force_oracle(
                    &x_nan, &y_nan, &z_nan, zmsg, &gx_n, &gy_n, true, true, method, 1000.0,
                );
                assert_eq!(ier_got, ier_want);
                assert_f64_slice_bit_eq(&got, &want, &format!("zmsg={zmsg} method={method}"));
            }
        }

        // 4. Longitude wrap-around across 0 / 360 and negative longitudes.
        let gx_w = [0.0, 1.0, 179.0, 180.0, 359.0, 360.0];
        let gy_w = [-45.0, 0.0, 45.0];
        let x_w = [359.8, 0.2, -0.3, 180.4, -179.7];
        let y_w = [0.1, -0.1, 44.9, -44.8, 0.2];
        let z_w = [10.0, 20.0, 30.0, 40.0, 50.0];
        for method in [0, 1] {
            let mut got = vec![0.0_f64; gx_w.len() * gy_w.len()];
            let ier_got = trip2grd3_core_into(
                &x_w, &y_w, &z_w, -99.0, &gx_w, &gy_w, false, true, method, 500.0, &mut got,
            );
            let (want, ier_want) = trip2grd3_brute_force_oracle(
                &x_w, &y_w, &z_w, -99.0, &gx_w, &gy_w, false, true, method, 500.0,
            );
            assert_eq!(ier_got, ier_want);
            assert_f64_slice_bit_eq(&got, &want, &format!("wrap method={method}"));
        }

        // 5. Non-finite coordinates and out-of-range great-circle latitudes (|y| > 90).
        let gx_edge = [0.0, 10.0, 20.0];
        let gy_edge = [-95.0, 0.0, 95.0];
        let x_edge = [5.0, f64::NAN, 15.0, f64::INFINITY, 10.0];
        let y_edge = [92.0, 0.0, -93.0, 0.0, f64::NAN];
        let z_edge = [1.0, 2.0, 3.0, 4.0, 5.0];
        for method in [0, 1] {
            let mut got = vec![0.0_f64; gx_edge.len() * gy_edge.len()];
            let ier_got = trip2grd3_core_into(
                &x_edge, &y_edge, &z_edge, -99.0, &gx_edge, &gy_edge, true, true, method, 1.0e20,
                &mut got,
            );
            let (want, ier_want) = trip2grd3_brute_force_oracle(
                &x_edge, &y_edge, &z_edge, -99.0, &gx_edge, &gy_edge, true, true, method, 1.0e20,
            );
            assert_eq!(ier_got, ier_want);
            assert_f64_slice_bit_eq(&got, &want, &format!("nonfinite/oor method={method}"));
        }

        // 6. All-exact-match returns -11 and all-missing returns 0 with zmsg.
        let mut got_exact = vec![0.0_f64; 4];
        let ier_exact = trip2grd3_core_into(
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[11.0, 22.0],
            -99.0,
            &gx_b,
            &gy_b,
            true,
            true,
            1,
            100.0,
            &mut got_exact,
        );
        assert_eq!(ier_exact, -11);
        assert_eq!(got_exact, vec![11.0, -99.0, -99.0, 22.0]);

        let mut got_all_msg = vec![0.0_f64; 4];
        let ier_msg = trip2grd3_core_into(
            &[0.2, 0.8],
            &[0.2, 0.8],
            &[-99.0, -99.0],
            -99.0,
            &gx_b,
            &gy_b,
            true,
            true,
            1,
            100.0,
            &mut got_all_msg,
        );
        assert_eq!(ier_msg, 0);
        assert_eq!(got_all_msg, vec![-99.0; 4]);
    }

    #[test]
    fn triple2grid1_loop_mode_1_benchmark() {
        let mut seed = 0xfeed_face_cafe_beef_u64;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let gx: Vec<f64> = (0..360).map(|i| -179.5 + i as f64).collect();
        let gy: Vec<f64> = (0..180).map(|j| -89.5 + j as f64).collect();
        let npts = 5_000;
        let mut xi = Vec::with_capacity(npts);
        let mut yi = Vec::with_capacity(npts);
        let mut zi = Vec::with_capacity(npts);
        for k in 0..npts {
            xi.push(-179.5 + next_f64() * 359.0);
            yi.push(-89.5 + next_f64() * 179.0);
            zi.push((k as f64) * 0.1);
        }

        let t0 = std::time::Instant::now();
        let (grid_geo, ier_geo) =
            triple2grid1(&xi, &yi, &zi, -999.0, &gx, &gy, 1.0, 1, 1, 200.0).unwrap();
        let dt_geo = t0.elapsed();
        assert_eq!(ier_geo, 0);
        assert_eq!(grid_geo.len(), 360 * 180);

        let t1 = std::time::Instant::now();
        let (grid_euc, ier_euc) =
            triple2grid1(&xi, &yi, &zi, -999.0, &gx, &gy, 1.0, 1, 0, 2.0).unwrap();
        let dt_euc = t1.elapsed();
        assert_eq!(ier_euc, 0);
        assert_eq!(grid_euc.len(), 360 * 180);

        eprintln!(
            "triple2grid1(loop_mode=1, 360x180, 5000 pts): method=1 (distmx=200)={:.2} ms, method=0 (distmx=2)={:.2} ms",
            dt_geo.as_secs_f64() * 1e3,
            dt_euc.as_secs_f64() * 1e3
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn trip2grd2_linear_oracle(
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
    ) -> (Vec<f64>, i32) {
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
        let mut gout = vec![zmsg; mx * ny];
        let mut ksum = 0usize;
        for k in 0..kpts {
            let (xk, yk) = (x[k], y[k]);
            let hit = if mflag && nflag {
                if dx > 0.0 && dy > 0.0 {
                    round_f64_to_isize((xk - gxout[0]) / dx, mx)
                        .zip(round_f64_to_isize((yk - gyout[0]) / dy, ny))
                        .and_then(|(mm, nn)| {
                            (xk == gxout[mm] && yk == gyout[nn]).then_some(mm + nn * mx)
                        })
                } else {
                    None
                }
            } else {
                gyout
                    .iter()
                    .position(|&v| yk == v)
                    .and_then(|n| gxout.iter().position(|&v| xk == v).map(|m| m + n * mx))
            };
            if let Some(cell) = hit {
                gout[cell] = z[k];
                dout[cell] = 0.0;
                ksum += 1;
            }
        }
        if ksum == kpts {
            return (gout, -1);
        }
        let re = 6371.2200_f64;
        let rad = 4.0_f64 * 1.0_f64.atan() / 180.0_f64;
        for k in 0..kpts {
            let (xk, yk) = (x[k], y[k]);
            let mut slpy = 0.0_f64;
            let nn_opt = if nflag {
                (dy > 0.0)
                    .then(|| trunc_offset_to_usize((yk - gyout[0]) / dy, 1, ny))
                    .flatten()
            } else {
                (0..ny - 1)
                    .find(|&n| yk >= gyout[n] && yk < gyout[n + 1])
                    .and_then(|n| {
                        slpy = (yk - gyout[n]) / (gyout[n + 1] - gyout[n]);
                        let idx = ((((n + 1) as f64) + slpy).round() as isize) - 1;
                        (idx >= 0 && idx < ny as isize).then_some(idx as usize)
                    })
            };
            let mut slpx = 0.0_f64;
            let mm_opt = if mflag {
                (dx > 0.0)
                    .then(|| trunc_offset_to_usize((xk - gxout[0]) / dx, 1, mx))
                    .flatten()
            } else {
                (0..mx - 1)
                    .find(|&m| xk >= gxout[m] && xk < gxout[m + 1])
                    .and_then(|m| {
                        slpx = (xk - gxout[m]) / (gxout[m + 1] - gxout[m]);
                        let idx = ((((m + 1) as f64) + slpx).round() as isize) - 1;
                        (idx >= 0 && idx < mx as isize).then_some(idx as usize)
                    })
            };
            let (Some(mm), Some(nn)) = (mm_opt, nn_opt) else {
                continue;
            };
            let dd = if method == 0 {
                (slpx * slpx + slpy * slpy).sqrt()
            } else {
                let (sin_ylat, cos_ylat) = (yk * rad).sin_cos();
                let atmp = (sin_ylat * (gxout[mm] * rad).sin()
                    + cos_ylat * (gyout[nn] * rad).cos() * ((xk - gxout[mm]) * rad).cos())
                .clamp(-1.0, 1.0);
                atmp.acos() * re
            };
            let cell = mm + nn * mx;
            if dd < dout[cell] && dd < ddcrit {
                gout[cell] = z[k];
                dout[cell] = dd;
            }
        }
        (gout, 0)
    }

    #[test]
    fn axis_order_and_binary_search_helpers_match_linear_scan() {
        let cases: &[(&str, &[f64], AxisOrder)] = &[
            ("empty", &[], AxisOrder::Ascending),
            ("single", &[4.0], AxisOrder::Ascending),
            ("single_nan", &[f64::NAN], AxisOrder::NonMonotonic),
            ("all_equal", &[2.0, 2.0, 2.0], AxisOrder::Ascending),
            ("asc", &[-5.0, -1.0, 0.0, 2.5, 10.0], AxisOrder::Ascending),
            (
                "asc_dups",
                &[-2.0, 1.0, 1.0, 1.0, 4.0, 4.0],
                AxisOrder::Ascending,
            ),
            ("desc", &[10.0, 5.0, 2.0, -1.0], AxisOrder::Descending),
            (
                "desc_dups",
                &[10.0, 5.0, 5.0, 5.0, 1.0],
                AxisOrder::Descending,
            ),
            ("non_mono", &[0.0, 3.0, 1.0, 4.0], AxisOrder::NonMonotonic),
            (
                "nan_mid",
                &[0.0, 1.0, f64::NAN, 3.0],
                AxisOrder::NonMonotonic,
            ),
            (
                "infs",
                &[f64::NEG_INFINITY, -0.0, 0.0, f64::INFINITY],
                AxisOrder::Ascending,
            ),
        ];
        let queries = [
            f64::NEG_INFINITY,
            -10.0,
            -5.0,
            -2.0,
            -1.0,
            -0.5,
            -0.0,
            0.0,
            1.0,
            2.0,
            2.5,
            3.0,
            4.0,
            5.0,
            9.9,
            10.0,
            15.0,
            f64::INFINITY,
            f64::NAN,
        ];
        for &(name, axis, expected_order) in cases {
            let order = classify_axis(axis);
            assert_eq!(order, expected_order, "classify_axis failed for {name}");
            for &q in &queries {
                let want_exact = axis.iter().position(|&v| v == q);
                let got_exact = find_exact_axis(axis, order, q);
                assert_eq!(
                    got_exact, want_exact,
                    "find_exact_axis mismatch on {name} for q={q}"
                );
                let want_interval = if axis.len() >= 2 {
                    (0..axis.len() - 1).find(|&i| q >= axis[i] && q < axis[i + 1])
                } else {
                    None
                };
                let got_interval = find_interval_axis(axis, order, q);
                assert_eq!(
                    got_interval, want_interval,
                    "find_interval_axis mismatch on {name} for q={q}"
                );
            }
        }
    }

    #[test]
    fn non_uniform_and_edge_grids_match_linear_oracle_for_single_batch_and_loop_mode_1() {
        let zmsg = -999.0;
        let gx_uniform: Vec<f64> = (0..18).map(|i| (i as f64) * 20.0).collect();
        let gy_gauss: Vec<f64> = (0..12)
            .map(|j| {
                let t = ((j as f64) + 0.5) / 12.0;
                -90.0 * (std::f64::consts::PI * t).cos()
            })
            .collect();
        let gx_stretched: Vec<f64> = (0..16)
            .map(|i| {
                let u = (i as f64) / 15.0;
                360.0 * (0.65 * u + 0.35 * u * u)
            })
            .collect();
        let gy_stretched: Vec<f64> = (0..11)
            .map(|j| {
                let v = (j as f64) / 10.0;
                -85.0 + 170.0 * (0.55 * v + 0.45 * v * v)
            })
            .collect();
        let gx_desc: Vec<f64> = (0..8).rev().map(|i| (i as f64) * 10.0).collect();
        let gy_desc: Vec<f64> = (0..6).rev().map(|j| -50.0 + (j as f64) * 20.0).collect();
        let gx_dups = vec![0.0, 5.0, 5.0, 5.0, 12.0, 20.0, 20.0];
        let gy_dups = vec![-10.0, -10.0, 0.0, 3.0, 3.0, 15.0];
        let gx_nan = vec![0.0, 5.0, f64::NAN, 15.0, 25.0];
        let gy_nan = vec![-20.0, 0.0, 10.0, 20.0];
        let gx_nonmono = vec![0.0, 10.0, 4.0, 12.0, 20.0];
        let gy_nonmono = vec![-10.0, 5.0, -2.0, 8.0, 15.0];

        let grid_cases: Vec<(&str, &[f64], &[f64], bool, bool)> = vec![
            ("gaussian_lat", &gx_uniform, &gy_gauss, true, false),
            ("stretched_2d", &gx_stretched, &gy_stretched, false, false),
            ("descending", &gx_desc, &gy_desc, false, false),
            ("duplicates", &gx_dups, &gy_dups, false, false),
            ("nan_axis", &gx_nan, &gy_nan, false, false),
            ("non_monotonic", &gx_nonmono, &gy_nonmono, false, false),
        ];

        for (name, gx, gy, mflag, nflag) in grid_cases {
            let mx = gx.len();
            let ny = gy.len();
            // Build observations covering exact grid nodes, interval interiors, boundaries, and out-of-range.
            let mut xi = Vec::new();
            let mut yi = Vec::new();
            let mut zi = Vec::new();
            for n in 0..ny {
                for m in 0..mx {
                    if (m + n) % 3 == 0 {
                        xi.push(gx[m]);
                        yi.push(gy[n]);
                        zi.push((m * 100 + n) as f64 + 1.0);
                    }
                    if m + 1 < mx && n + 1 < ny {
                        let xm = 0.5 * (gx[m] + gx[m + 1]);
                        let yn = 0.25 * gy[n] + 0.75 * gy[n + 1];
                        xi.push(xm);
                        yi.push(yn);
                        zi.push((m * 10 + n) as f64 + 0.5);
                    }
                }
            }
            // Add an out-of-bounds observation and a missing-value observation.
            xi.push(-500.0);
            yi.push(500.0);
            zi.push(777.0);
            xi.push(gx[0]);
            yi.push(gy[0]);
            zi.push(zmsg);

            // 1. Direct trip2grd2_core_into and trip2grd3_core_into parity against linear oracles.
            let valid_x: Vec<f64> = xi
                .iter()
                .zip(zi.iter())
                .filter(|(_, &zv)| zv != zmsg)
                .map(|(&xv, _)| xv)
                .collect();
            let valid_y: Vec<f64> = yi
                .iter()
                .zip(zi.iter())
                .filter(|(_, &zv)| zv != zmsg)
                .map(|(&yv, _)| yv)
                .collect();
            let valid_z: Vec<f64> = zi.iter().copied().filter(|&zv| zv != zmsg).collect();

            for method in [0, 1] {
                let mut got2 = vec![0.0_f64; mx * ny];
                let ier2 = trip2grd2_core_into(
                    &valid_x, &valid_y, &valid_z, zmsg, gx, gy, mflag, nflag, method, 1.0e20,
                    &mut got2,
                );
                let (want2, want_ier2) = trip2grd2_linear_oracle(
                    &valid_x, &valid_y, &valid_z, zmsg, gx, gy, mflag, nflag, method, 1.0e20,
                );
                assert_eq!(ier2, want_ier2, "{name} trip2grd2 ier method={method}");
                assert_f64_slice_bit_eq(
                    &got2,
                    &want2,
                    &format!("{name} trip2grd2 method={method}"),
                );

                let mut got3 = vec![0.0_f64; mx * ny];
                let ier3 = trip2grd3_core_into(
                    &valid_x, &valid_y, &valid_z, zmsg, gx, gy, mflag, nflag, method, 500.0,
                    &mut got3,
                );
                let (want3, want_ier3) = trip2grd3_brute_force_oracle(
                    &valid_x, &valid_y, &valid_z, zmsg, gx, gy, mflag, nflag, method, 500.0,
                );
                assert_eq!(ier3, want_ier3, "{name} trip2grd3 ier method={method}");
                assert_f64_slice_bit_eq(
                    &got3,
                    &want3,
                    &format!("{name} trip2grd3 method={method}"),
                );

                // 2. End-to-end triple2grid1_into vs triple2grid1_batch_into_uninit
                //    across domain > 0, domain == 0, and domain < 0 (triggers gbigx/gbigy).
                for domain in [1.0_f64, 0.0_f64, -0.5_f64] {
                    let mut single_out = vec![0.0_f64; mx * ny];
                    triple2grid1_into(
                        &xi,
                        &yi,
                        &zi,
                        zmsg,
                        gx,
                        gy,
                        domain,
                        0,
                        method,
                        1.0e20,
                        &mut single_out,
                    )
                    .unwrap();

                    // Second batch slice has the out-of-bounds point masked out (kout == 0).
                    let mut zi_in = zi.clone();
                    let oob_idx = zi.len() - 2;
                    zi_in[oob_idx] = zmsg;
                    let mut single_in = vec![0.0_f64; mx * ny];
                    triple2grid1_into(
                        &xi,
                        &yi,
                        &zi_in,
                        zmsg,
                        gx,
                        gy,
                        domain,
                        0,
                        method,
                        1.0e20,
                        &mut single_in,
                    )
                    .unwrap();

                    let mut zi_batch = Vec::with_capacity(2 * zi.len());
                    zi_batch.extend_from_slice(&zi);
                    zi_batch.extend_from_slice(&zi_in);
                    let mut batch_out = vec![MaybeUninit::uninit(); 2 * mx * ny];
                    triple2grid1_batch_into_uninit(
                        &xi,
                        &yi,
                        &zi_batch,
                        2,
                        zmsg,
                        gx,
                        gy,
                        domain,
                        0,
                        method,
                        1.0e20,
                        &mut batch_out,
                    )
                    .unwrap();

                    for (b, expected_f) in [single_out.as_slice(), single_in.as_slice()]
                        .into_iter()
                        .enumerate()
                    {
                        for m in 0..mx {
                            for n in 0..ny {
                                // SAFETY: `triple2grid1_batch_into_uninit` initializes all output elements.
                                let got =
                                    unsafe { batch_out[b * mx * ny + m * ny + n].assume_init() };
                                let want = expected_f[n * mx + m];
                                assert_eq!(
                                    got.to_bits(),
                                    want.to_bits(),
                                    "{name} batch mismatch domain={domain} method={method} b={b} m={m} n={n}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
