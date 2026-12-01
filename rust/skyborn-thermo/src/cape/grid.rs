use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

use super::profile::{
    cape_from_clean_sorted, clean_and_sort_slices, lcl_bolton, most_unstable_search,
    parcel_profile_slices, parcel_temp_profile, CapeWorkspace, HeapCapeBuffers, StackCapeBuffers,
};
use super::{CapeResult, GridInput3D, STACK_LEVELS};

#[inline]
#[allow(clippy::too_many_arguments)]
fn clean_and_sort_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_out: &mut [f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> usize {
    if let (GridInput3D::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
        (pressure, temperature, dewpoint)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        return clean_and_sort_slices(
            &ps[start..end],
            &ts[start..end],
            &tds[start..end],
            p_out,
            t_out,
            td_out,
        );
    }

    let ncols = nlat * nlon;
    let i = col_f / nlat;
    let j = col_f - i * nlat;
    let col_c = j * nlon + i;
    let f_base = col_f * nlev;

    let mut m = 0usize;
    for k in 0..nlev {
        let pv = match pressure {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tv = match temperature {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tdv = match dewpoint {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        if pv.is_finite() && tv.is_finite() && tdv.is_finite() {
            p_out[m] = pv;
            t_out[m] = tv;
            td_out[m] = tdv;
            m += 1;
        }
    }
    if m > 1 && p_out[0] < p_out[m - 1] {
        p_out[..m].reverse();
        t_out[..m].reverse();
        td_out[..m].reverse();
    }
    m
}

#[allow(clippy::too_many_arguments)]
fn parcel_profile_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_buf: &mut [f64],
    t_buf: &mut [f64],
    td_buf: &mut [f64],
    t_par_k: &mut [f64],
    out: &mut [MaybeUninit<f64>],
) {
    if let (GridInput3D::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
        (pressure, temperature, dewpoint)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        parcel_profile_slices(
            &ps[start..end],
            &ts[start..end],
            &tds[start..end],
            p_buf,
            t_buf,
            td_buf,
            t_par_k,
            out,
        );
        return;
    }

    for slot in out.iter_mut() {
        slot.write(f64::NAN);
    }
    let m = clean_and_sort_grid_col(
        nlev,
        nlat,
        nlon,
        col_f,
        pressure,
        temperature,
        dewpoint,
        p_buf,
        t_buf,
        td_buf,
    );
    if m < 2 {
        return;
    }
    let (plcl_hpa, tlcl_k) = lcl_bolton(p_buf[0], t_buf[0], td_buf[0]);
    parcel_temp_profile(&p_buf[..m], &t_buf[..m], plcl_hpa, tlcl_k, &mut t_par_k[..m]);

    let ncols = nlat * nlon;
    let i = col_f / nlat;
    let j = col_f - i * nlat;
    let col_c = j * nlon + i;
    let f_base = col_f * nlev;

    for k in 0..nlev {
        let pv = match pressure {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tv = match temperature {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let tdv = match dewpoint {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        for j_idx in 0..m {
            if (pv - p_buf[j_idx]).abs() < 1.0e-9
                && (tv - t_buf[j_idx]).abs() < 1.0e-9
                && (tdv - td_buf[j_idx]).abs() < 1.0e-9
            {
                out[k].write(t_par_k[j_idx] - 273.15);
                break;
            }
        }
    }
}

#[inline]
fn adaptive_chunk_cols(ncols: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (ncols / (threads * 4)).clamp(64, 512)
}

fn validate_3d_grid(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: GridInput3D<'_>,
    t: GridInput3D<'_>,
    td: GridInput3D<'_>,
) -> Result<usize, String> {
    let expected = p
        .expected_len(nlev, nlat, nlon)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if p.slice_len() != expected || t.slice_len() != expected || td.slice_len() != expected {
        return Err("pressure, temperature, and dewpoint must share a shape".to_string());
    }
    Ok(nlat * nlon)
}

/// Compute surface-based CAPE, CIN, LFC pressure, and EL pressure for a 3D `(nlev, nlat, nlon)`
/// grid directly into pre-allocated Fortran-order `(nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn cape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    if cape_out.len() != ncols
        || cin_out.len() != ncols
        || lfc_out.len() != ncols
        || el_out.len() != ncols
    {
        return Err("output buffers must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in cape_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cin_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in lfc_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in el_out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            ws.p,
            ws.t,
            ws.td,
        );
        if m < 2 {
            CapeResult::default()
        } else {
            cape_from_clean_sorted(
                &ws.p[..m],
                &ws.t[..m],
                &ws.td[..m],
                ws.t_par_k,
                ws.y,
                ws.p_ext,
                ws.y_ext,
            )
        }
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        if nlev <= STACK_LEVELS {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                    let mut bufs = StackCapeBuffers::new();
                    let mut ws = bufs.as_workspace(nlev);
                    let base_col = chunk_idx * chunk_cols;
                    for offset in 0..c_ch.len() {
                        let res = run_col(base_col + offset, &mut ws);
                        c_ch[offset].write(res.cape);
                        ci_ch[offset].write(res.cin);
                        l_ch[offset].write(res.lfc_p);
                        e_ch[offset].write(res.el_p);
                    }
                });
        } else {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || HeapCapeBuffers::new(nlev),
                    |bufs, (chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                        let mut ws = bufs.as_workspace();
                        let base_col = chunk_idx * chunk_cols;
                        for offset in 0..c_ch.len() {
                            let res = run_col(base_col + offset, &mut ws);
                            c_ch[offset].write(res.cape);
                            ci_ch[offset].write(res.cin);
                            l_ch[offset].write(res.lfc_p);
                            e_ch[offset].write(res.el_p);
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    }

    Ok(())
}

/// Compute surface-based parcel temperature profiles for a 3D `(nlev, nlat, nlon)` grid
/// directly into a Fortran-order `(nlev, nlat, nlon)` uninitialized output buffer.
#[allow(clippy::too_many_arguments)]
pub fn parcel_profile_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    let total = nlev * ncols;
    if out.len() != total {
        return Err("output buffer length must match grid size".to_string());
    }
    if total == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let chunk_elems = chunk_cols * nlev;
        if nlev <= STACK_LEVELS {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, out_ch)| {
                    let mut p_buf = [0.0; STACK_LEVELS];
                    let mut t_buf = [0.0; STACK_LEVELS];
                    let mut td_buf = [0.0; STACK_LEVELS];
                    let mut t_par_k = [0.0; STACK_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for (offset, col_out) in out_ch.chunks_exact_mut(nlev).enumerate() {
                        parcel_profile_grid_col(
                            nlev,
                            nlat,
                            nlon,
                            base_col + offset,
                            pressure,
                            temperature,
                            dewpoint,
                            &mut p_buf[..nlev],
                            &mut t_buf[..nlev],
                            &mut td_buf[..nlev],
                            &mut t_par_k[..nlev],
                            col_out,
                        );
                    }
                });
        } else {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                            vec![0.0; nlev],
                        )
                    },
                    |(p_buf, t_buf, td_buf, t_par_k), (chunk_idx, out_ch)| {
                        let base_col = chunk_idx * chunk_cols;
                        for (offset, col_out) in out_ch.chunks_exact_mut(nlev).enumerate() {
                            parcel_profile_grid_col(
                                nlev,
                                nlat,
                                nlon,
                                base_col + offset,
                                pressure,
                                temperature,
                                dewpoint,
                                p_buf,
                                t_buf,
                                td_buf,
                                t_par_k,
                                col_out,
                            );
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut t_par_k = [0.0; STACK_LEVELS];
        for (col_f, col_out) in out.chunks_exact_mut(nlev).enumerate() {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                pressure,
                temperature,
                dewpoint,
                &mut p_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                &mut t_par_k[..nlev],
                col_out,
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut t_par_k = vec![0.0; nlev];
        for (col_f, col_out) in out.chunks_exact_mut(nlev).enumerate() {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                pressure,
                temperature,
                dewpoint,
                &mut p_buf,
                &mut t_buf,
                &mut td_buf,
                &mut t_par_k,
                col_out,
            );
        }
    }

    Ok(())
}

/// Compute the most unstable parcel for every column of a 3D `(nlev, nlat, nlon)` grid
/// directly into pre-allocated Fortran-order `(nlev, nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn most_unstable_parcel_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    out_p: &mut [MaybeUninit<f64>],
    out_t: &mut [MaybeUninit<f64>],
    out_td: &mut [MaybeUninit<f64>],
    out_idx: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    let total = nlev * ncols;
    if out_p.len() != total
        || out_t.len() != total
        || out_td.len() != total
        || out_idx.len() != total
    {
        return Err("output buffers must match grid size".to_string());
    }
    if total == 0 {
        return Ok(());
    }

    let write_col = |col_f: usize,
                     p_buf: &mut [f64],
                     t_buf: &mut [f64],
                     td_buf: &mut [f64],
                     cp: &mut [MaybeUninit<f64>],
                     ct: &mut [MaybeUninit<f64>],
                     ctd: &mut [MaybeUninit<f64>],
                     cidx: &mut [MaybeUninit<i32>]| {
        for slot in cp.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in ct.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in ctd.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cidx.iter_mut() {
            slot.write(-1);
        }
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            p_buf,
            t_buf,
            td_buf,
        );
        if m >= 1 {
            if let Some(k0) = most_unstable_search(&p_buf[..m], &t_buf[..m], &td_buf[..m], depth_hpa)
            {
                cp[k0].write(p_buf[k0]);
                ct[k0].write(t_buf[k0]);
                ctd[k0].write(td_buf[k0]);
                cidx[k0].write(k0 as i32);
            }
        }
    };

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let chunk_elems = chunk_cols * nlev;
        if nlev <= STACK_LEVELS {
            (
                out_p.par_chunks_mut(chunk_elems),
                out_t.par_chunks_mut(chunk_elems),
                out_td.par_chunks_mut(chunk_elems),
                out_idx.par_chunks_mut(chunk_elems),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (p_ch, t_ch, td_ch, idx_ch))| {
                    let mut p_buf = [0.0; STACK_LEVELS];
                    let mut t_buf = [0.0; STACK_LEVELS];
                    let mut td_buf = [0.0; STACK_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for (offset, (((cp, ct), ctd), cidx)) in p_ch
                        .chunks_exact_mut(nlev)
                        .zip(t_ch.chunks_exact_mut(nlev))
                        .zip(td_ch.chunks_exact_mut(nlev))
                        .zip(idx_ch.chunks_exact_mut(nlev))
                        .enumerate()
                    {
                        write_col(
                            base_col + offset,
                            &mut p_buf[..nlev],
                            &mut t_buf[..nlev],
                            &mut td_buf[..nlev],
                            cp,
                            ct,
                            ctd,
                            cidx,
                        );
                    }
                });
        } else {
            (
                out_p.par_chunks_mut(chunk_elems),
                out_t.par_chunks_mut(chunk_elems),
                out_td.par_chunks_mut(chunk_elems),
                out_idx.par_chunks_mut(chunk_elems),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || (vec![0.0; nlev], vec![0.0; nlev], vec![0.0; nlev]),
                    |(p_buf, t_buf, td_buf), (chunk_idx, (p_ch, t_ch, td_ch, idx_ch))| {
                        let base_col = chunk_idx * chunk_cols;
                        for (offset, (((cp, ct), ctd), cidx)) in p_ch
                            .chunks_exact_mut(nlev)
                            .zip(t_ch.chunks_exact_mut(nlev))
                            .zip(td_ch.chunks_exact_mut(nlev))
                            .zip(idx_ch.chunks_exact_mut(nlev))
                            .enumerate()
                        {
                            write_col(
                                base_col + offset,
                                p_buf,
                                t_buf,
                                td_buf,
                                cp,
                                ct,
                                ctd,
                                cidx,
                            );
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        for (col_f, (((cp, ct), ctd), cidx)) in out_p
            .chunks_exact_mut(nlev)
            .zip(out_t.chunks_exact_mut(nlev))
            .zip(out_td.chunks_exact_mut(nlev))
            .zip(out_idx.chunks_exact_mut(nlev))
            .enumerate()
        {
            write_col(
                col_f,
                &mut p_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                cp,
                ct,
                ctd,
                cidx,
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        for (col_f, (((cp, ct), ctd), cidx)) in out_p
            .chunks_exact_mut(nlev)
            .zip(out_t.chunks_exact_mut(nlev))
            .zip(out_td.chunks_exact_mut(nlev))
            .zip(out_idx.chunks_exact_mut(nlev))
            .enumerate()
        {
            write_col(col_f, &mut p_buf, &mut t_buf, &mut td_buf, cp, ct, ctd, cidx);
        }
    }

    Ok(())
}

/// Compute most unstable CAPE, CIN, LFC pressure, and EL pressure for a 3D `(nlev, nlat, nlon)`
/// grid directly into pre-allocated Fortran-order `(nlat, nlon)` uninitialized buffers.
#[allow(clippy::too_many_arguments)]
pub fn mucape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_grid(nlev, nlat, nlon, pressure, temperature, dewpoint)?;
    if cape_out.len() != ncols
        || cin_out.len() != ncols
        || lfc_out.len() != ncols
        || el_out.len() != ncols
    {
        return Err("output buffers must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in cape_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in cin_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in lfc_out.iter_mut() {
            slot.write(f64::NAN);
        }
        for slot in el_out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col(
            nlev,
            nlat,
            nlon,
            col_f,
            pressure,
            temperature,
            dewpoint,
            ws.p,
            ws.t,
            ws.td,
        );
        if m < 2 {
            return CapeResult::default();
        }
        let Some(k0) = most_unstable_search(&ws.p[..m], &ws.t[..m], &ws.td[..m], depth_hpa) else {
            return CapeResult::default();
        };
        if m - k0 < 2 {
            return CapeResult::default();
        }
        if ws.p[k0] < ws.p[m - 1] {
            ws.p[k0..m].reverse();
            ws.t[k0..m].reverse();
            ws.td[k0..m].reverse();
        }
        cape_from_clean_sorted(
            &ws.p[k0..m],
            &ws.t[k0..m],
            &ws.td[k0..m],
            ws.t_par_k,
            ws.y,
            ws.p_ext,
            ws.y_ext,
        )
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        if nlev <= STACK_LEVELS {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                    let mut bufs = StackCapeBuffers::new();
                    let mut ws = bufs.as_workspace(nlev);
                    let base_col = chunk_idx * chunk_cols;
                    for offset in 0..c_ch.len() {
                        let res = run_col(base_col + offset, &mut ws);
                        c_ch[offset].write(res.cape);
                        ci_ch[offset].write(res.cin);
                        l_ch[offset].write(res.lfc_p);
                        e_ch[offset].write(res.el_p);
                    }
                });
        } else {
            (
                cape_out.par_chunks_mut(chunk_cols),
                cin_out.par_chunks_mut(chunk_cols),
                lfc_out.par_chunks_mut(chunk_cols),
                el_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || HeapCapeBuffers::new(nlev),
                    |bufs, (chunk_idx, (c_ch, ci_ch, l_ch, e_ch))| {
                        let mut ws = bufs.as_workspace();
                        let base_col = chunk_idx * chunk_cols;
                        for offset in 0..c_ch.len() {
                            let res = run_col(base_col + offset, &mut ws);
                            c_ch[offset].write(res.cape);
                            ci_ch[offset].write(res.cin);
                            l_ch[offset].write(res.lfc_p);
                            e_ch[offset].write(res.el_p);
                        }
                    },
                );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            let res = run_col(col_f, &mut ws);
            cape_out[col_f].write(res.cape);
            cin_out[col_f].write(res.cin);
            lfc_out[col_f].write(res.lfc_p);
            el_out[col_f].write(res.el_p);
        }
    }

    Ok(())
}
