use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::fast_math::{fast_exp_f64_hp_x8, fast_ln_f64_hp_x4};
use skyborn_core::PAR_WORK_THRESHOLD;

use crate::common::{
    adaptive_chunk_cols, c_to_f_col, clean_and_sort_grid_col, detect_shared_pressure,
    grid_col_indices, lcl_bolton, mixing_ratio_from_e_pa, rk4_integrate_moist_t,
    rk4_integrate_moist_t_x8_steps, sat_vapor_pressure_hpa, thetae_bolton_like_metpy,
    validate_3d_shapes, virtual_temp_k, OutputOrder, PressureGrid, SharedPressurePlan, SyncPtr,
    SyncPtrI32, INV_KAPPA, TK_OFFSET,
};

use super::profile::{
    cape_from_buoyancy, cape_from_clean_sorted, compute_ln_p, most_unstable_search,
    parcel_profile_slices, parcel_temp_profile, CapeWorkspace, HeapCapeBuffers, StackCapeBuffers,
};
use super::{CapeResult, GridInput3D, STACK_LEVELS};

#[inline]
#[allow(clippy::too_many_arguments)]
fn clean_and_sort_grid_col_g(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_out: &mut [f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> usize {
    let ncols = nlat * nlon;
    let col_c = grid_col_indices(col_f, nlat, nlon);
    clean_and_sort_grid_col(
        nlev,
        col_c,
        col_f,
        ncols,
        p,
        temperature,
        dewpoint,
        p_out,
        t_out,
        td_out,
    )
}

#[inline(always)]
fn lcl_bolton_x8(p0_hpa: f64, tc: [f64; 8], tdc: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    let mut t_k = [0.0; 8];
    let mut td_k = [0.0; 8];
    let mut ratio_td = [0.0; 8];
    for l in 0..8 {
        t_k[l] = tc[l] + TK_OFFSET;
        td_k[l] = (tdc[l] + TK_OFFSET).max(173.15);
        ratio_td[l] = t_k[l] / td_k[l];
    }
    let ln_r0 = fast_ln_f64_hp_x4([ratio_td[0], ratio_td[1], ratio_td[2], ratio_td[3]]);
    let ln_r1 = fast_ln_f64_hp_x4([ratio_td[4], ratio_td[5], ratio_td[6], ratio_td[7]]);

    let mut tlcl_k = [0.0; 8];
    let mut ratio_lcl = [0.0; 8];
    for l in 0..8 {
        let ln_r = if l < 4 { ln_r0[l] } else { ln_r1[l - 4] };
        tlcl_k[l] = 56.0 + 1.0 / (1.0 / (td_k[l] - 56.0) + ln_r / 800.0);
        ratio_lcl[l] = tlcl_k[l] / t_k[l];
    }

    let ln_l0 = fast_ln_f64_hp_x4([ratio_lcl[0], ratio_lcl[1], ratio_lcl[2], ratio_lcl[3]]);
    let ln_l1 = fast_ln_f64_hp_x4([ratio_lcl[4], ratio_lcl[5], ratio_lcl[6], ratio_lcl[7]]);
    let mut pow_arg = [0.0; 8];
    for l in 0..8 {
        let ln_l = if l < 4 { ln_l0[l] } else { ln_l1[l - 4] };
        pow_arg[l] = INV_KAPPA * ln_l;
    }
    let lcl_pow = fast_exp_f64_hp_x8(pow_arg);
    let mut plcl_hpa = [0.0; 8];
    for l in 0..8 {
        plcl_hpa[l] = p0_hpa * lcl_pow[l];
    }
    (plcl_hpa, tlcl_k)
}

#[inline(always)]
fn sat_vapor_pressure_pa_from_tc_x8(tc: [f64; 8]) -> [f64; 8] {
    let mut arg = [0.0; 8];
    for l in 0..8 {
        arg[l] = 17.67 * tc[l] / (tc[l] + 243.5);
    }
    let e = fast_exp_f64_hp_x8(arg);
    let mut out = [0.0; 8];
    for l in 0..8 {
        out[l] = 611.2 * e[l];
    }
    out
}

#[inline(always)]
fn sat_vapor_pressure_pa_from_tk_x8(tk: [f64; 8]) -> [f64; 8] {
    let mut arg = [0.0; 8];
    for l in 0..8 {
        let tc = tk[l] - TK_OFFSET;
        arg[l] = 17.67 * tc / (tc + 243.5);
    }
    let e = fast_exp_f64_hp_x8(arg);
    let mut out = [0.0; 8];
    for l in 0..8 {
        out[l] = 611.2 * e[l];
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_cape_batch8_from_level(
    plan: &SharedPressurePlan,
    k_base: usize,
    t_lanes: &[[f64; 8]],
    td_lanes: &[[f64; 8]],
    t_par_lanes: &mut [[f64; 8]],
    y_lanes: &mut [[f64; 8]],
    ws: &mut CapeWorkspace<'_>,
) -> [CapeResult; 8] {
    let m = plan.nlev - k_base;
    let p_sub = &plan.p_hpa.as_slice()[k_base..];
    let p_pa_sub = &plan.p_pa.as_slice()[k_base..];
    let lnp_sub = &plan.ln_p.as_slice()[k_base..];
    let pk_sub = &plan.p_pow_kappa.as_slice()[k_base..];
    let inv_p0_pk = 1.0 / pk_sub[0];
    let p0_hpa = p_sub[0];
    let p0_pa = p_pa_sub[0];

    let t0 = t_lanes[k_base];
    let td0 = td_lanes[k_base];
    let (plcl_actual, tlcl_k) = lcl_bolton_x8(p0_hpa, t0, td0);

    let mut k_moist = [m; 8];
    let mut k_min = m;
    for l in 0..8 {
        let pl = plcl_actual[l];
        let mut k = 0usize;
        while k < m && p_sub[k] >= pl {
            k += 1;
        }
        k_moist[l] = k;
        if k < k_min {
            k_min = k;
        }
    }

    let mut theta_scale = [0.0; 8];
    for l in 0..8 {
        let t0_k = t0[l] + TK_OFFSET;
        t_par_lanes[0][l] = t0_k;
        theta_scale[l] = t0_k * inv_p0_pk;
    }
    for k in 1..k_min {
        let pk = pk_sub[k];
        for l in 0..8 {
            t_par_lanes[k][l] = theta_scale[l] * pk;
        }
    }
    for l in 0..8 {
        let km = k_moist[l];
        for k in k_min.max(1)..km {
            t_par_lanes[k][l] = theta_scale[l] * pk_sub[k];
        }
    }

    if k_min < m {
        let nsteps_sub = &plan.nsteps.as_slice()[k_base..];
        let h_sub = &plan.rk4_h.as_slice()[k_base..];
        let mut t_cur = [280.0_f64; 8];
        for l in 0..8 {
            let km = k_moist[l];
            if km < m {
                let first_t =
                    rk4_integrate_moist_t(plcl_actual[l] * 100.0, tlcl_k[l], p_pa_sub[km]);
                t_par_lanes[km][l] = first_t;
                if km == k_min {
                    t_cur[l] = first_t;
                }
            }
        }
        for k in (k_min + 1)..m {
            t_cur = rk4_integrate_moist_t_x8_steps(p_pa_sub[k - 1], t_cur, nsteps_sub[k], h_sub[k]);
            for l in 0..8 {
                if k > k_moist[l] {
                    t_par_lanes[k][l] = t_cur[l];
                } else if k == k_moist[l] {
                    t_cur[l] = t_par_lanes[k][l];
                }
            }
        }
    }

    let mut r_par_below = [0.0; 8];
    let mut tv1_c = [0.0; 8];
    for k in 0..m {
        let p_pa = p_pa_sub[k];
        let td_k = td_lanes[k_base + k];
        let t_k = t_lanes[k_base + k];
        let tp_k = t_par_lanes[k];
        let es_env_pa = sat_vapor_pressure_pa_from_tc_x8(td_k);
        if k == 0 {
            for l in 0..8 {
                r_par_below[l] = mixing_ratio_from_e_pa(p0_pa, es_env_pa[l]);
            }
        }
        let es_par_pa = if k >= k_min {
            sat_vapor_pressure_pa_from_tk_x8(tp_k)
        } else {
            [0.0; 8]
        };
        for l in 0..8 {
            let r_par = if k < k_moist[l] {
                r_par_below[l]
            } else {
                mixing_ratio_from_e_pa(p_pa, es_par_pa[l])
            };
            let r_env = mixing_ratio_from_e_pa(p_pa, es_env_pa[l]);
            let tv_par = virtual_temp_k(tp_k[l], r_par);
            let tv_env = virtual_temp_k(t_k[l] + TK_OFFSET, r_env);
            if k == 0 {
                tv1_c[l] = tv_par - TK_OFFSET;
            }
            y_lanes[k][l] = tv_par - tv_env;
        }
    }

    let (plcl_lfc, _) = lcl_bolton_x8(p0_hpa, tv1_c, td0);
    let mut out = [CapeResult::default(); 8];
    for l in 0..8 {
        for k in 0..m {
            ws.y[k] = y_lanes[k][l];
        }
        out[l] = cape_from_buoyancy(
            p_sub,
            lnp_sub,
            &ws.y[..m],
            plcl_lfc[l],
            ws.p_ext,
            ws.lnp_ext,
            ws.y_ext,
        );
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn load_batch8_shared(
    nlev: usize,
    ncols: usize,
    is_reversed: bool,
    is_c_order: bool,
    base_col: usize,
    t_slice: &[f64],
    td_slice: &[f64],
    t_lanes: &mut [[f64; 8]],
    td_lanes: &mut [[f64; 8]],
) -> bool {
    let mut all_finite = true;
    if is_c_order {
        for k in 0..nlev {
            let k_src = if is_reversed { nlev - 1 - k } else { k };
            let off = k_src * ncols + base_col;
            let ts = &t_slice[off..off + 8];
            let tds = &td_slice[off..off + 8];
            for l in 0..8 {
                let tv = ts[l];
                let tdv = tds[l];
                t_lanes[k][l] = tv;
                td_lanes[k][l] = tdv;
                all_finite &= tv.is_finite() & tdv.is_finite();
            }
        }
    } else {
        for l in 0..8 {
            let off = (base_col + l) * nlev;
            let ts = &t_slice[off..off + nlev];
            let tds = &td_slice[off..off + nlev];
            if is_reversed {
                for k in 0..nlev {
                    let tv = ts[nlev - 1 - k];
                    let tdv = tds[nlev - 1 - k];
                    t_lanes[k][l] = tv;
                    td_lanes[k][l] = tdv;
                    all_finite &= tv.is_finite() & tdv.is_finite();
                }
            } else {
                for k in 0..nlev {
                    let tv = ts[k];
                    let tdv = tds[k];
                    t_lanes[k][l] = tv;
                    td_lanes[k][l] = tdv;
                    all_finite &= tv.is_finite() & tdv.is_finite();
                }
            }
        }
    }
    all_finite
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn load_col_shared(
    nlev: usize,
    ncols: usize,
    is_reversed: bool,
    is_c_order: bool,
    col: usize,
    t_slice: &[f64],
    td_slice: &[f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> bool {
    let mut all_finite = true;
    if is_c_order {
        for k in 0..nlev {
            let k_src = if is_reversed { nlev - 1 - k } else { k };
            let off = k_src * ncols + col;
            let tv = t_slice[off];
            let tdv = td_slice[off];
            t_out[k] = tv;
            td_out[k] = tdv;
            all_finite &= tv.is_finite() & tdv.is_finite();
        }
    } else {
        let off = col * nlev;
        let ts = &t_slice[off..off + nlev];
        let tds = &td_slice[off..off + nlev];
        if is_reversed {
            for k in 0..nlev {
                let tv = ts[nlev - 1 - k];
                let tdv = tds[nlev - 1 - k];
                t_out[k] = tv;
                td_out[k] = tdv;
                all_finite &= tv.is_finite() & tdv.is_finite();
            }
        } else {
            for k in 0..nlev {
                let tv = ts[k];
                let tdv = tds[k];
                t_out[k] = tv;
                td_out[k] = tdv;
                all_finite &= tv.is_finite() & tdv.is_finite();
            }
        }
    }
    all_finite
}

#[inline]
fn cape_shared_scalar_col(
    plan: &SharedPressurePlan,
    k_base: usize,
    ws: &mut CapeWorkspace<'_>,
) -> CapeResult {
    let m = plan.nlev - k_base;
    if m < 2 {
        return CapeResult::default();
    }
    let p_sub = &plan.p_hpa.as_slice()[k_base..];
    let lnp_sub = &plan.ln_p.as_slice()[k_base..];
    let t_sub = &ws.t[k_base..plan.nlev];
    let td_sub = &ws.td[k_base..plan.nlev];

    let t0_c = t_sub[0];
    let td0_c = td_sub[0];
    let p0_hpa = p_sub[0];
    let (plcl_actual, tlcl_k) = lcl_bolton(p0_hpa, t0_c, td0_c);

    // Dry adiabat + sequential RK4 moist adiabat using precomputed steps
    let pk_sub = &plan.p_pow_kappa.as_slice()[k_base..];
    let p_pa_sub = &plan.p_pa.as_slice()[k_base..];
    let t0_k = t0_c + TK_OFFSET;
    let theta_scale = t0_k / pk_sub[0];

    let mut k = 0usize;
    while k < m && p_sub[k] >= plcl_actual {
        ws.t_par_k[k] = if k == 0 {
            t0_k
        } else {
            theta_scale * pk_sub[k]
        };
        k += 1;
    }
    if k < m {
        let nsteps_sub = &plan.nsteps.as_slice()[k_base..];
        let h_sub = &plan.rk4_h.as_slice()[k_base..];
        ws.t_par_k[k] = rk4_integrate_moist_t(plcl_actual * 100.0, tlcl_k, p_pa_sub[k]);
        for k2 in (k + 1)..m {
            ws.t_par_k[k2] = crate::common::rk4_integrate_moist_t_steps(
                p_pa_sub[k2 - 1],
                ws.t_par_k[k2 - 1],
                nsteps_sub[k2],
                h_sub[k2],
            );
        }
    }

    let es0_pa = sat_vapor_pressure_hpa(td0_c) * 100.0;
    let r_par_below = mixing_ratio_from_e_pa(p0_hpa * 100.0, es0_pa);
    let mut tv1_c = 0.0;
    for level in 0..m {
        let p_pa = p_pa_sub[level];
        let r_par = if p_sub[level] >= plcl_actual {
            r_par_below
        } else {
            let es_par_pa = crate::common::sat_vapor_pressure_pa_from_tk(ws.t_par_k[level]);
            mixing_ratio_from_e_pa(p_pa, es_par_pa)
        };
        let es_env_pa = sat_vapor_pressure_hpa(td_sub[level]) * 100.0;
        let r_env = mixing_ratio_from_e_pa(p_pa, es_env_pa);
        let tv_par = virtual_temp_k(ws.t_par_k[level], r_par);
        let tv_env = virtual_temp_k(t_sub[level] + TK_OFFSET, r_env);
        if level == 0 {
            tv1_c = tv_par - TK_OFFSET;
        }
        ws.y[level] = tv_par - tv_env;
    }

    let (plcl_lfc, _) = lcl_bolton(p0_hpa, tv1_c, td0_c);
    cape_from_buoyancy(
        p_sub,
        lnp_sub,
        &ws.y[..m],
        plcl_lfc,
        ws.p_ext,
        ws.lnp_ext,
        ws.y_ext,
    )
}

#[inline(always)]
unsafe fn write_cape_at(
    idx: usize,
    res: CapeResult,
    cape_ptr: SyncPtr,
    cin_ptr: SyncPtr,
    lfc_ptr: SyncPtr,
    el_ptr: SyncPtr,
) {
    // SAFETY: Caller guarantees `idx` is in bounds and disjoint across concurrent writes.
    unsafe {
        cape_ptr.write_at(idx, res.cape);
        cin_ptr.write_at(idx, res.cin);
        lfc_ptr.write_at(idx, res.lfc_p);
        el_ptr.write_at(idx, res.el_p);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cape_shared_range(
    plan: &SharedPressurePlan,
    nlat: usize,
    nlon: usize,
    is_c_input: bool,
    out_order: OutputOrder,
    p: PressureGrid<'_>,
    t_g: GridInput3D<'_>,
    td_g: GridInput3D<'_>,
    t_slice: &[f64],
    td_slice: &[f64],
    start_col: usize,
    end_col: usize,
    cape_ptr: SyncPtr,
    cin_ptr: SyncPtr,
    lfc_ptr: SyncPtr,
    el_ptr: SyncPtr,
) {
    let nlev = plan.nlev;
    let ncols = nlat * nlon;
    let same_order = is_c_input == (out_order == OutputOrder::COrder);

    let mut bufs = if nlev <= STACK_LEVELS {
        None
    } else {
        Some(HeapCapeBuffers::new(nlev))
    };
    let mut stack_bufs = StackCapeBuffers::new();
    let mut ws = if let Some(ref mut hb) = bufs {
        hb.as_workspace()
    } else {
        stack_bufs.as_workspace(nlev)
    };

    let mut t_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut td_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut t_par_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut y_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut lanes_heap = if nlev <= STACK_LEVELS {
        None
    } else {
        Some((
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
        ))
    };
    let (t_lanes, td_lanes, t_par_lanes, y_lanes) = if let Some(ref mut lh) = lanes_heap {
        (
            lh.0.as_mut_slice(),
            lh.1.as_mut_slice(),
            lh.2.as_mut_slice(),
            lh.3.as_mut_slice(),
        )
    } else {
        (
            &mut t_lanes_stack[..nlev],
            &mut td_lanes_stack[..nlev],
            &mut t_par_lanes_stack[..nlev],
            &mut y_lanes_stack[..nlev],
        )
    };

    let mut col = start_col;
    while col + 8 <= end_col {
        if load_batch8_shared(
            nlev,
            ncols,
            plan.is_reversed,
            is_c_input,
            col,
            t_slice,
            td_slice,
            t_lanes,
            td_lanes,
        ) {
            let res8 = run_cape_batch8_from_level(
                plan,
                0,
                t_lanes,
                td_lanes,
                t_par_lanes,
                y_lanes,
                &mut ws,
            );
            for (l, res) in res8.iter().enumerate() {
                let c = col + l;
                let out_idx = if same_order {
                    c
                } else if is_c_input {
                    c_to_f_col(c, nlat, nlon)
                } else {
                    grid_col_indices(c, nlat, nlon)
                };
                // SAFETY: `out_idx` is unique to column `c` and `< ncols`.
                unsafe {
                    write_cape_at(out_idx, *res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
                }
            }
        } else {
            for l in 0..8 {
                let c = col + l;
                let (col_f, out_idx) = if is_c_input {
                    let cf = c_to_f_col(c, nlat, nlon);
                    (cf, if same_order { c } else { cf })
                } else {
                    (
                        c,
                        if same_order {
                            c
                        } else {
                            grid_col_indices(c, nlat, nlon)
                        },
                    )
                };
                let m = clean_and_sort_grid_col_g(
                    nlev, nlat, nlon, col_f, p, t_g, td_g, ws.p, ws.t, ws.td,
                );
                let res = if m < 2 {
                    CapeResult::default()
                } else {
                    cape_from_clean_sorted(
                        &ws.p[..m],
                        ws.ln_p,
                        &ws.t[..m],
                        &ws.td[..m],
                        ws.t_par_k,
                        ws.y,
                        ws.p_ext,
                        ws.lnp_ext,
                        ws.y_ext,
                    )
                };
                // SAFETY: `out_idx` is unique to column `c` and `< ncols`.
                unsafe {
                    write_cape_at(out_idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
                }
            }
        }
        col += 8;
    }

    while col < end_col {
        let out_idx = if same_order {
            col
        } else if is_c_input {
            c_to_f_col(col, nlat, nlon)
        } else {
            grid_col_indices(col, nlat, nlon)
        };
        let res = if load_col_shared(
            nlev,
            ncols,
            plan.is_reversed,
            is_c_input,
            col,
            t_slice,
            td_slice,
            ws.t,
            ws.td,
        ) {
            cape_shared_scalar_col(plan, 0, &mut ws)
        } else {
            let col_f = if is_c_input {
                c_to_f_col(col, nlat, nlon)
            } else {
                col
            };
            let m =
                clean_and_sort_grid_col_g(nlev, nlat, nlon, col_f, p, t_g, td_g, ws.p, ws.t, ws.td);
            if m < 2 {
                CapeResult::default()
            } else {
                cape_from_clean_sorted(
                    &ws.p[..m],
                    ws.ln_p,
                    &ws.t[..m],
                    &ws.td[..m],
                    ws.t_par_k,
                    ws.y,
                    ws.p_ext,
                    ws.lnp_ext,
                    ws.y_ext,
                )
            }
        };
        // SAFETY: `out_idx` is unique to `col` and `< ncols`.
        unsafe {
            write_cape_at(out_idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
        }
        col += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn cape_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out_order: OutputOrder,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, p, temperature, dewpoint)?;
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
    let cape_ptr = SyncPtr(cape_out.as_mut_ptr() as *mut f64);
    let cin_ptr = SyncPtr(cin_out.as_mut_ptr() as *mut f64);
    let lfc_ptr = SyncPtr(lfc_out.as_mut_ptr() as *mut f64);
    let el_ptr = SyncPtr(el_out.as_mut_ptr() as *mut f64);

    if let Some(plan) = detect_shared_pressure(nlev, ncols, p) {
        let matching_slices = match (temperature, dewpoint) {
            (GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) => Some((false, ts, tds)),
            (GridInput3D::COrder(ts), GridInput3D::COrder(tds)) => Some((true, ts, tds)),
            _ => None,
        };
        if let Some((is_c_input, ts, tds)) = matching_slices {
            if work_elems >= PAR_WORK_THRESHOLD {
                let chunk_cols = adaptive_chunk_cols(ncols);
                let nchunks = ncols.div_ceil(chunk_cols);
                (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    run_cape_shared_range(
                        &plan,
                        nlat,
                        nlon,
                        is_c_input,
                        out_order,
                        p,
                        temperature,
                        dewpoint,
                        ts,
                        tds,
                        start,
                        end,
                        cape_ptr,
                        cin_ptr,
                        lfc_ptr,
                        el_ptr,
                    );
                });
            } else {
                run_cape_shared_range(
                    &plan,
                    nlat,
                    nlon,
                    is_c_input,
                    out_order,
                    p,
                    temperature,
                    dewpoint,
                    ts,
                    tds,
                    0,
                    ncols,
                    cape_ptr,
                    cin_ptr,
                    lfc_ptr,
                    el_ptr,
                );
            }
            return Ok(());
        }
    }

    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col_g(
            nlev,
            nlat,
            nlon,
            col_f,
            p,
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
                ws.ln_p,
                &ws.t[..m],
                &ws.td[..m],
                ws.t_par_k,
                ws.y,
                ws.p_ext,
                ws.lnp_ext,
                ws.y_ext,
            )
        }
    };

    let write_col_f = |col_f: usize, res: CapeResult| {
        let idx = if out_order == OutputOrder::Fortran {
            col_f
        } else {
            grid_col_indices(col_f, nlat, nlon)
        };
        // SAFETY: `idx` is unique to `col_f` and `< ncols`.
        unsafe {
            write_cape_at(idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
        }
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut bufs = StackCapeBuffers::new();
                let mut ws = bufs.as_workspace(nlev);
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    write_col_f(col_f, run_col(col_f, &mut ws));
                }
            });
        } else {
            (0..nchunks).into_par_iter().for_each_init(
                || HeapCapeBuffers::new(nlev),
                |bufs, chunk_idx| {
                    let mut ws = bufs.as_workspace();
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        write_col_f(col_f, run_col(col_f, &mut ws));
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            write_col_f(col_f, run_col(col_f, &mut ws));
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            write_col_f(col_f, run_col(col_f, &mut ws));
        }
    }

    Ok(())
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
    cape_grid_impl(
        nlev,
        nlat,
        nlon,
        pressure.into(),
        temperature,
        dewpoint,
        OutputOrder::Fortran,
        cape_out,
        cin_out,
        lfc_out,
        el_out,
    )
}

/// Compute surface-based CAPE grid with optional 1D shared pressure and C/Fortran output order.
#[allow(clippy::too_many_arguments)]
pub fn cape_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure_1d: Option<&[f64]>,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    c_order_out: bool,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let p = match pressure_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => pressure.into(),
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    cape_grid_impl(
        nlev,
        nlat,
        nlon,
        p,
        temperature,
        dewpoint,
        out_order,
        cape_out,
        cin_out,
        lfc_out,
        el_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn parcel_profile_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    p_buf: &mut [f64],
    ln_p: &mut [f64],
    t_buf: &mut [f64],
    td_buf: &mut [f64],
    t_par_k: &mut [f64],
    idx_buf: &mut [usize],
    out_col: &mut [MaybeUninit<f64>],
) {
    if let (PressureGrid::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
        (p, temperature, dewpoint)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        parcel_profile_slices(
            &ps[start..end],
            &ts[start..end],
            &tds[start..end],
            p_buf,
            ln_p,
            t_buf,
            td_buf,
            t_par_k,
            idx_buf,
            out_col,
        );
        return;
    }

    for slot in out_col.iter_mut() {
        slot.write(f64::NAN);
    }
    let ncols = nlat * nlon;
    let col_c = grid_col_indices(col_f, nlat, nlon);
    let f_base = col_f * nlev;
    let mut m = 0usize;
    for k in 0..nlev {
        let pv = match p {
            PressureGrid::Shared1D(s) => s[k],
            PressureGrid::Fortran(s) => s[f_base + k],
            PressureGrid::COrder(s) => s[k * ncols + col_c],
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
            p_buf[m] = pv;
            t_buf[m] = tv;
            td_buf[m] = tdv;
            idx_buf[m] = k;
            m += 1;
        }
    }
    if m < 2 {
        return;
    }
    if p_buf[0] < p_buf[m - 1] {
        p_buf[..m].reverse();
        t_buf[..m].reverse();
        td_buf[..m].reverse();
        idx_buf[..m].reverse();
    }
    compute_ln_p(&p_buf[..m], &mut ln_p[..m]);
    let (plcl_hpa, tlcl_k) = lcl_bolton(p_buf[0], t_buf[0], td_buf[0]);
    parcel_temp_profile(
        &p_buf[..m],
        &ln_p[..m],
        &t_buf[..m],
        plcl_hpa,
        tlcl_k,
        &mut t_par_k[..m],
    );
    for j in 0..m {
        out_col[idx_buf[j]].write(t_par_k[j] - TK_OFFSET);
    }
}

#[allow(clippy::too_many_arguments)]
fn parcel_profile_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out_order: OutputOrder,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, p, temperature, dewpoint)?;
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

    let out_ptr = SyncPtr(out.as_mut_ptr() as *mut f64);

    let write_col_out = |col_f: usize, col_buf: &[MaybeUninit<f64>]| {
        // SAFETY: Each `col_f` writes to disjoint column slots within `out_ptr`.
        unsafe {
            if out_order == OutputOrder::Fortran {
                let base = col_f * nlev;
                for (k, v) in col_buf.iter().enumerate() {
                    out_ptr.write_at(base + k, v.assume_init());
                }
            } else {
                let col_c = grid_col_indices(col_f, nlat, nlon);
                for (k, v) in col_buf.iter().enumerate() {
                    out_ptr.write_at(k * ncols + col_c, v.assume_init());
                }
            }
        }
    };

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut p_buf = [0.0; STACK_LEVELS];
                let mut ln_p = [0.0; STACK_LEVELS];
                let mut t_buf = [0.0; STACK_LEVELS];
                let mut td_buf = [0.0; STACK_LEVELS];
                let mut t_par_k = [0.0; STACK_LEVELS];
                let mut idx_buf = [0usize; STACK_LEVELS];
                let mut col_out = [MaybeUninit::<f64>::uninit(); STACK_LEVELS];
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    parcel_profile_grid_col(
                        nlev,
                        nlat,
                        nlon,
                        col_f,
                        p,
                        temperature,
                        dewpoint,
                        &mut p_buf[..nlev],
                        &mut ln_p[..nlev],
                        &mut t_buf[..nlev],
                        &mut td_buf[..nlev],
                        &mut t_par_k[..nlev],
                        &mut idx_buf[..nlev],
                        &mut col_out[..nlev],
                    );
                    write_col_out(col_f, &col_out[..nlev]);
                }
            });
        } else {
            (0..nchunks).into_par_iter().for_each_init(
                || {
                    (
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0usize; nlev],
                        vec![MaybeUninit::<f64>::uninit(); nlev],
                    )
                },
                |(p_buf, ln_p, t_buf, td_buf, t_par_k, idx_buf, col_out), chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        parcel_profile_grid_col(
                            nlev,
                            nlat,
                            nlon,
                            col_f,
                            p,
                            temperature,
                            dewpoint,
                            p_buf,
                            ln_p,
                            t_buf,
                            td_buf,
                            t_par_k,
                            idx_buf,
                            col_out,
                        );
                        write_col_out(col_f, col_out);
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut ln_p = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut t_par_k = [0.0; STACK_LEVELS];
        let mut idx_buf = [0usize; STACK_LEVELS];
        let mut col_out = [MaybeUninit::<f64>::uninit(); STACK_LEVELS];
        for col_f in 0..ncols {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                p,
                temperature,
                dewpoint,
                &mut p_buf[..nlev],
                &mut ln_p[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                &mut t_par_k[..nlev],
                &mut idx_buf[..nlev],
                &mut col_out[..nlev],
            );
            write_col_out(col_f, &col_out[..nlev]);
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut ln_p = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut t_par_k = vec![0.0; nlev];
        let mut idx_buf = vec![0usize; nlev];
        let mut col_out = vec![MaybeUninit::<f64>::uninit(); nlev];
        for col_f in 0..ncols {
            parcel_profile_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                p,
                temperature,
                dewpoint,
                &mut p_buf,
                &mut ln_p,
                &mut t_buf,
                &mut td_buf,
                &mut t_par_k,
                &mut idx_buf,
                &mut col_out,
            );
            write_col_out(col_f, &col_out);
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
    parcel_profile_grid_impl(
        nlev,
        nlat,
        nlon,
        pressure.into(),
        temperature,
        dewpoint,
        OutputOrder::Fortran,
        out,
    )
}

/// Compute surface-based parcel temperature profiles with optional 1D pressure and output order.
#[allow(clippy::too_many_arguments)]
pub fn parcel_profile_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure_1d: Option<&[f64]>,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    c_order_out: bool,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let p = match pressure_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => pressure.into(),
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    parcel_profile_grid_impl(nlev, nlat, nlon, p, temperature, dewpoint, out_order, out)
}

#[allow(clippy::too_many_arguments)]
fn most_unstable_parcel_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    out_order: OutputOrder,
    out_p: &mut [MaybeUninit<f64>],
    out_t: &mut [MaybeUninit<f64>],
    out_td: &mut [MaybeUninit<f64>],
    out_idx: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, p, temperature, dewpoint)?;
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

    let op_ptr = SyncPtr(out_p.as_mut_ptr() as *mut f64);
    let ot_ptr = SyncPtr(out_t.as_mut_ptr() as *mut f64);
    let otd_ptr = SyncPtr(out_td.as_mut_ptr() as *mut f64);
    let oidx_ptr = SyncPtrI32(out_idx.as_mut_ptr() as *mut i32);

    let write_col = |col_f: usize, p_buf: &mut [f64], t_buf: &mut [f64], td_buf: &mut [f64]| {
        let m = clean_and_sort_grid_col_g(
            nlev,
            nlat,
            nlon,
            col_f,
            p,
            temperature,
            dewpoint,
            p_buf,
            t_buf,
            td_buf,
        );
        let k0_opt = if m >= 1 {
            most_unstable_search(&p_buf[..m], &t_buf[..m], &td_buf[..m], depth_hpa)
        } else {
            None
        };
        // SAFETY: Each `col_f` writes to disjoint output slots `< total`.
        unsafe {
            if out_order == OutputOrder::Fortran {
                let base = col_f * nlev;
                for k in 0..nlev {
                    op_ptr.write_at(base + k, f64::NAN);
                    ot_ptr.write_at(base + k, f64::NAN);
                    otd_ptr.write_at(base + k, f64::NAN);
                    oidx_ptr.write_at(base + k, -1);
                }
                if let Some(k0) = k0_opt {
                    op_ptr.write_at(base + k0, p_buf[k0]);
                    ot_ptr.write_at(base + k0, t_buf[k0]);
                    otd_ptr.write_at(base + k0, td_buf[k0]);
                    oidx_ptr.write_at(base + k0, k0 as i32);
                }
            } else {
                let col_c = grid_col_indices(col_f, nlat, nlon);
                for k in 0..nlev {
                    let idx = k * ncols + col_c;
                    op_ptr.write_at(idx, f64::NAN);
                    ot_ptr.write_at(idx, f64::NAN);
                    otd_ptr.write_at(idx, f64::NAN);
                    oidx_ptr.write_at(idx, -1);
                }
                if let Some(k0) = k0_opt {
                    let idx = k0 * ncols + col_c;
                    op_ptr.write_at(idx, p_buf[k0]);
                    ot_ptr.write_at(idx, t_buf[k0]);
                    otd_ptr.write_at(idx, td_buf[k0]);
                    oidx_ptr.write_at(idx, k0 as i32);
                }
            }
        }
    };

    if total >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut p_buf = [0.0; STACK_LEVELS];
                let mut t_buf = [0.0; STACK_LEVELS];
                let mut td_buf = [0.0; STACK_LEVELS];
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    write_col(
                        col_f,
                        &mut p_buf[..nlev],
                        &mut t_buf[..nlev],
                        &mut td_buf[..nlev],
                    );
                }
            });
        } else {
            (0..nchunks).into_par_iter().for_each_init(
                || (vec![0.0; nlev], vec![0.0; nlev], vec![0.0; nlev]),
                |(p_buf, t_buf, td_buf), chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        write_col(col_f, p_buf, t_buf, td_buf);
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        for col_f in 0..ncols {
            write_col(
                col_f,
                &mut p_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        for col_f in 0..ncols {
            write_col(col_f, &mut p_buf, &mut t_buf, &mut td_buf);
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
    most_unstable_parcel_grid_impl(
        nlev,
        nlat,
        nlon,
        pressure.into(),
        temperature,
        dewpoint,
        depth_hpa,
        OutputOrder::Fortran,
        out_p,
        out_t,
        out_td,
        out_idx,
    )
}

/// Compute most unstable parcel grid with optional 1D pressure and C/Fortran output order.
#[allow(clippy::too_many_arguments)]
pub fn most_unstable_parcel_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure_1d: Option<&[f64]>,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    c_order_out: bool,
    out_p: &mut [MaybeUninit<f64>],
    out_t: &mut [MaybeUninit<f64>],
    out_td: &mut [MaybeUninit<f64>],
    out_idx: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    let p = match pressure_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => pressure.into(),
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    most_unstable_parcel_grid_impl(
        nlev,
        nlat,
        nlon,
        p,
        temperature,
        dewpoint,
        depth_hpa,
        out_order,
        out_p,
        out_t,
        out_td,
        out_idx,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mucape_shared_range(
    plan: &SharedPressurePlan,
    nlat: usize,
    nlon: usize,
    is_c_input: bool,
    out_order: OutputOrder,
    p: PressureGrid<'_>,
    t_g: GridInput3D<'_>,
    td_g: GridInput3D<'_>,
    t_slice: &[f64],
    td_slice: &[f64],
    depth_hpa: f64,
    start_col: usize,
    end_col: usize,
    cape_ptr: SyncPtr,
    cin_ptr: SyncPtr,
    lfc_ptr: SyncPtr,
    el_ptr: SyncPtr,
) {
    let nlev = plan.nlev;
    let ncols = nlat * nlon;
    let same_order = is_c_input == (out_order == OutputOrder::COrder);
    let p_hpa = plan.p_hpa.as_slice();
    let bottom_p = p_hpa[0];
    let top_p = bottom_p - depth_hpa;
    let mut k_search_end = 0usize;
    while k_search_end < nlev && p_hpa[k_search_end] >= top_p - 1.0e-9 {
        k_search_end += 1;
    }

    let mut bufs = if nlev <= STACK_LEVELS {
        None
    } else {
        Some(HeapCapeBuffers::new(nlev))
    };
    let mut stack_bufs = StackCapeBuffers::new();
    let mut ws = if let Some(ref mut hb) = bufs {
        hb.as_workspace()
    } else {
        stack_bufs.as_workspace(nlev)
    };

    let mut t_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut td_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut t_par_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut y_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut lanes_heap = if nlev <= STACK_LEVELS {
        None
    } else {
        Some((
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
        ))
    };
    let (t_lanes, td_lanes, t_par_lanes, y_lanes) = if let Some(ref mut lh) = lanes_heap {
        (
            lh.0.as_mut_slice(),
            lh.1.as_mut_slice(),
            lh.2.as_mut_slice(),
            lh.3.as_mut_slice(),
        )
    } else {
        (
            &mut t_lanes_stack[..nlev],
            &mut td_lanes_stack[..nlev],
            &mut t_par_lanes_stack[..nlev],
            &mut y_lanes_stack[..nlev],
        )
    };

    let count = end_col - start_col;
    debug_assert!(count <= 512);
    let mut col_k0 = [-1_i16; 512];

    for (offset, k0_slot) in col_k0[..count].iter_mut().enumerate() {
        let col = start_col + offset;
        if load_col_shared(
            nlev,
            ncols,
            plan.is_reversed,
            is_c_input,
            col,
            t_slice,
            td_slice,
            ws.t,
            ws.td,
        ) {
            let mut te_max = -f64::MAX;
            let mut best: i16 = -1;
            for k in 0..k_search_end {
                let te = thetae_bolton_like_metpy(p_hpa[k], ws.t[k], ws.td[k]);
                if te > te_max {
                    te_max = te;
                    best = k as i16;
                }
            }
            if best >= 0 && (nlev - (best as usize)) >= 2 {
                *k0_slot = best;
            } else {
                let out_idx = if same_order {
                    col
                } else if is_c_input {
                    c_to_f_col(col, nlat, nlon)
                } else {
                    grid_col_indices(col, nlat, nlon)
                };
                // SAFETY: `out_idx` is unique to `col` and `< ncols`.
                unsafe {
                    write_cape_at(
                        out_idx,
                        CapeResult::default(),
                        cape_ptr,
                        cin_ptr,
                        lfc_ptr,
                        el_ptr,
                    );
                }
            }
        } else {
            let (col_f, out_idx) = if is_c_input {
                let cf = c_to_f_col(col, nlat, nlon);
                (cf, if same_order { col } else { cf })
            } else {
                (
                    col,
                    if same_order {
                        col
                    } else {
                        grid_col_indices(col, nlat, nlon)
                    },
                )
            };
            let m =
                clean_and_sort_grid_col_g(nlev, nlat, nlon, col_f, p, t_g, td_g, ws.p, ws.t, ws.td);
            let res = if m < 2 {
                CapeResult::default()
            } else if let Some(k0) =
                most_unstable_search(&ws.p[..m], &ws.t[..m], &ws.td[..m], depth_hpa)
            {
                if m - k0 < 2 {
                    CapeResult::default()
                } else {
                    if ws.p[k0] < ws.p[m - 1] {
                        ws.p[k0..m].reverse();
                        ws.t[k0..m].reverse();
                        ws.td[k0..m].reverse();
                    }
                    cape_from_clean_sorted(
                        &ws.p[k0..m],
                        ws.ln_p,
                        &ws.t[k0..m],
                        &ws.td[k0..m],
                        ws.t_par_k,
                        ws.y,
                        ws.p_ext,
                        ws.lnp_ext,
                        ws.y_ext,
                    )
                }
            } else {
                CapeResult::default()
            };
            // SAFETY: `out_idx` is unique to `col` and `< ncols`.
            unsafe {
                write_cape_at(out_idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
            }
        }
    }

    // Batch columns sharing the same k0 into 8-wide lockstep SIMD CAPE evaluations.
    let mut batch_cols = [0usize; 8];
    for k0 in 0..k_search_end {
        if nlev - k0 < 2 {
            break;
        }
        let target = k0 as i16;
        let mut n_batch = 0usize;
        for (offset, &bk) in col_k0[..count].iter().enumerate() {
            if bk != target {
                continue;
            }
            batch_cols[n_batch] = start_col + offset;
            n_batch += 1;
            if n_batch == 8 {
                for (l, &c) in batch_cols.iter().enumerate() {
                    if is_c_input {
                        for k in k0..nlev {
                            let k_src = if plan.is_reversed { nlev - 1 - k } else { k };
                            let off = k_src * ncols + c;
                            t_lanes[k][l] = t_slice[off];
                            td_lanes[k][l] = td_slice[off];
                        }
                    } else {
                        let off = c * nlev;
                        for k in k0..nlev {
                            let k_src = if plan.is_reversed { nlev - 1 - k } else { k };
                            t_lanes[k][l] = t_slice[off + k_src];
                            td_lanes[k][l] = td_slice[off + k_src];
                        }
                    }
                }
                let res8 = run_cape_batch8_from_level(
                    plan,
                    k0,
                    t_lanes,
                    td_lanes,
                    t_par_lanes,
                    y_lanes,
                    &mut ws,
                );
                for (l, &c) in batch_cols.iter().enumerate() {
                    let out_idx = if same_order {
                        c
                    } else if is_c_input {
                        c_to_f_col(c, nlat, nlon)
                    } else {
                        grid_col_indices(c, nlat, nlon)
                    };
                    // SAFETY: `out_idx` is unique to `c` and `< ncols`.
                    unsafe {
                        write_cape_at(out_idx, res8[l], cape_ptr, cin_ptr, lfc_ptr, el_ptr);
                    }
                }
                n_batch = 0;
            }
        }
        for &c in &batch_cols[..n_batch] {
            load_col_shared(
                nlev,
                ncols,
                plan.is_reversed,
                is_c_input,
                c,
                t_slice,
                td_slice,
                ws.t,
                ws.td,
            );
            let res = cape_shared_scalar_col(plan, k0, &mut ws);
            let out_idx = if same_order {
                c
            } else if is_c_input {
                c_to_f_col(c, nlat, nlon)
            } else {
                grid_col_indices(c, nlat, nlon)
            };
            // SAFETY: `out_idx` is unique to `c` and `< ncols`.
            unsafe {
                write_cape_at(out_idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mucape_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    out_order: OutputOrder,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, p, temperature, dewpoint)?;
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
    let cape_ptr = SyncPtr(cape_out.as_mut_ptr() as *mut f64);
    let cin_ptr = SyncPtr(cin_out.as_mut_ptr() as *mut f64);
    let lfc_ptr = SyncPtr(lfc_out.as_mut_ptr() as *mut f64);
    let el_ptr = SyncPtr(el_out.as_mut_ptr() as *mut f64);

    if let Some(plan) = detect_shared_pressure(nlev, ncols, p) {
        let matching_slices = match (temperature, dewpoint) {
            (GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) => Some((false, ts, tds)),
            (GridInput3D::COrder(ts), GridInput3D::COrder(tds)) => Some((true, ts, tds)),
            _ => None,
        };
        if let Some((is_c_input, ts, tds)) = matching_slices {
            if work_elems >= PAR_WORK_THRESHOLD {
                let chunk_cols = adaptive_chunk_cols(ncols);
                let nchunks = ncols.div_ceil(chunk_cols);
                (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    run_mucape_shared_range(
                        &plan,
                        nlat,
                        nlon,
                        is_c_input,
                        out_order,
                        p,
                        temperature,
                        dewpoint,
                        ts,
                        tds,
                        depth_hpa,
                        start,
                        end,
                        cape_ptr,
                        cin_ptr,
                        lfc_ptr,
                        el_ptr,
                    );
                });
            } else {
                for chunk_start in (0..ncols).step_by(512) {
                    let chunk_end = (chunk_start + 512).min(ncols);
                    run_mucape_shared_range(
                        &plan,
                        nlat,
                        nlon,
                        is_c_input,
                        out_order,
                        p,
                        temperature,
                        dewpoint,
                        ts,
                        tds,
                        depth_hpa,
                        chunk_start,
                        chunk_end,
                        cape_ptr,
                        cin_ptr,
                        lfc_ptr,
                        el_ptr,
                    );
                }
            }
            return Ok(());
        }
    }

    let run_col = |col_f: usize, ws: &mut CapeWorkspace<'_>| -> CapeResult {
        let m = clean_and_sort_grid_col_g(
            nlev,
            nlat,
            nlon,
            col_f,
            p,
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
            ws.ln_p,
            &ws.t[k0..m],
            &ws.td[k0..m],
            ws.t_par_k,
            ws.y,
            ws.p_ext,
            ws.lnp_ext,
            ws.y_ext,
        )
    };

    let write_col_f = |col_f: usize, res: CapeResult| {
        let idx = if out_order == OutputOrder::Fortran {
            col_f
        } else {
            grid_col_indices(col_f, nlat, nlon)
        };
        // SAFETY: `idx` is unique to `col_f` and `< ncols`.
        unsafe {
            write_cape_at(idx, res, cape_ptr, cin_ptr, lfc_ptr, el_ptr);
        }
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut bufs = StackCapeBuffers::new();
                let mut ws = bufs.as_workspace(nlev);
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    write_col_f(col_f, run_col(col_f, &mut ws));
                }
            });
        } else {
            (0..nchunks).into_par_iter().for_each_init(
                || HeapCapeBuffers::new(nlev),
                |bufs, chunk_idx| {
                    let mut ws = bufs.as_workspace();
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        write_col_f(col_f, run_col(col_f, &mut ws));
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut bufs = StackCapeBuffers::new();
        let mut ws = bufs.as_workspace(nlev);
        for col_f in 0..ncols {
            write_col_f(col_f, run_col(col_f, &mut ws));
        }
    } else {
        let mut bufs = HeapCapeBuffers::new(nlev);
        let mut ws = bufs.as_workspace();
        for col_f in 0..ncols {
            write_col_f(col_f, run_col(col_f, &mut ws));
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
    mucape_grid_impl(
        nlev,
        nlat,
        nlon,
        pressure.into(),
        temperature,
        dewpoint,
        depth_hpa,
        OutputOrder::Fortran,
        cape_out,
        cin_out,
        lfc_out,
        el_out,
    )
}

/// Compute most unstable CAPE grid with optional 1D pressure and C/Fortran output order.
#[allow(clippy::too_many_arguments)]
pub fn mucape_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure_1d: Option<&[f64]>,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    depth_hpa: f64,
    c_order_out: bool,
    cape_out: &mut [MaybeUninit<f64>],
    cin_out: &mut [MaybeUninit<f64>],
    lfc_out: &mut [MaybeUninit<f64>],
    el_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let p = match pressure_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => pressure.into(),
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    mucape_grid_impl(
        nlev,
        nlat,
        nlon,
        p,
        temperature,
        dewpoint,
        depth_hpa,
        out_order,
        cape_out,
        cin_out,
        lfc_out,
        el_out,
    )
}
