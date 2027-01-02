//! PyO3 bindings for `skyborn-interp::int2p` (legacy `dinterp_pressure_1d` parity + universal `interp_pressure_nd`).

use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayViewD, IxDyn};
use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_core::parallel::par_for_each_init;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use skyborn_interp::int2p::{
    dinterp_pressure_1d_uninit as rs_dinterp_pressure_1d_uninit, interp_pressure_corder,
    interp_pressure_corder_1d_pin, interp_profile_from_iter, Int2pScratch, MissingSpec,
};

use super::common::{decode_other_coords, extract_1d_targets, scatter_to_strided_out};
use crate::array_utils::{
    checked_shape_product, copy_iter_to_vec, extract_f64_1d, normalize_axis, try_vec_filled_py,
    FloatOut, FloatReadonly,
};
use crate::maybe_detach;

fn run_strided_nd_pin<P: BackendFloat, X: BackendFloat, O: BackendFloat>(
    pin_view: &ArrayViewD<'_, P>,
    xin_view: &ArrayViewD<'_, X>,
    pout: &[f64],
    axis: usize,
    linlog: i32,
    missing: MissingSpec,
    out_buf: &mut [O],
) {
    let shape = xin_view.shape();
    let nlev = shape[axis];
    let npout = pout.len();
    let nouter: usize = shape[..axis].iter().product();
    let ninner: usize = shape[axis + 1..].iter().product();
    let total_cols = nouter * ninner;
    if total_cols == 0 || npout == 0 {
        return;
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out_buf.fill(out_fill);
        return;
    }

    let out_plane = npout * ninner;
    let par = total_cols >= 2 && total_cols * (nlev + npout) >= PAR_WORK_THRESHOLD;
    let ndim = shape.len();

    if par {
        let out_ptr = out_buf.as_mut_ptr() as usize;
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || (Int2pScratch::with_capacity(nlev), vec![0usize; ndim]),
            |(scratch, idx), tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                let ptr = out_ptr as *mut O;
                for col_idx in col_start..col_end {
                    decode_other_coords(col_idx, shape, axis, idx);
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let out_base = outer * out_plane + inner;
                    interp_profile_from_iter(
                        (0..nlev).map(|k| {
                            idx[axis] = k;
                            (pin_view[idx.as_slice()], xin_view[idx.as_slice()])
                        }),
                        pout,
                        linlog,
                        missing,
                        scratch,
                        |k, v| {
                            // SAFETY: Each `col_idx` maps injectively to `(outer, inner)`, and
                            // `out_base + k * ninner < out_buf.len()`.
                            unsafe {
                                *ptr.add(out_base + k * ninner) = v;
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = Int2pScratch::with_capacity(nlev);
        let mut idx = vec![0usize; ndim];
        for col_idx in 0..total_cols {
            decode_other_coords(col_idx, shape, axis, &mut idx);
            let outer = col_idx / ninner;
            let inner = col_idx % ninner;
            let out_base = outer * out_plane + inner;
            interp_profile_from_iter(
                (0..nlev).map(|k| {
                    idx[axis] = k;
                    (pin_view[idx.as_slice()], xin_view[idx.as_slice()])
                }),
                pout,
                linlog,
                missing,
                &mut scratch,
                |k, v| out_buf[out_base + k * ninner] = v,
            );
        }
    }
}

fn run_strided_1d_pin<P: BackendFloat, X: BackendFloat, O: BackendFloat>(
    pin_1d: &[P],
    xin_view: &ArrayViewD<'_, X>,
    pout: &[f64],
    axis: usize,
    linlog: i32,
    missing: MissingSpec,
    out_buf: &mut [O],
) {
    let shape = xin_view.shape();
    let nlev = shape[axis];
    let npout = pout.len();
    let nouter: usize = shape[..axis].iter().product();
    let ninner: usize = shape[axis + 1..].iter().product();
    let total_cols = nouter * ninner;
    if total_cols == 0 || npout == 0 {
        return;
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out_buf.fill(out_fill);
        return;
    }

    let out_plane = npout * ninner;
    let par = total_cols >= 2 && total_cols * (nlev + npout) >= PAR_WORK_THRESHOLD;
    let ndim = shape.len();

    if par {
        let out_ptr = out_buf.as_mut_ptr() as usize;
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        par_for_each_init(
            ntiles,
            || (Int2pScratch::with_capacity(nlev), vec![0usize; ndim]),
            |(scratch, idx), tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                let ptr = out_ptr as *mut O;
                for col_idx in col_start..col_end {
                    decode_other_coords(col_idx, shape, axis, idx);
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let out_base = outer * out_plane + inner;
                    interp_profile_from_iter(
                        (0..nlev).map(|k| {
                            idx[axis] = k;
                            (pin_1d[k], xin_view[idx.as_slice()])
                        }),
                        pout,
                        linlog,
                        missing,
                        scratch,
                        |k, v| {
                            // SAFETY: Each `col_idx` maps injectively to `(outer, inner)`, and
                            // `out_base + k * ninner < out_buf.len()`.
                            unsafe {
                                *ptr.add(out_base + k * ninner) = v;
                            }
                        },
                    );
                }
            },
        );
    } else {
        let mut scratch = Int2pScratch::with_capacity(nlev);
        let mut idx = vec![0usize; ndim];
        for col_idx in 0..total_cols {
            decode_other_coords(col_idx, shape, axis, &mut idx);
            let outer = col_idx / ninner;
            let inner = col_idx % ninner;
            let out_base = outer * out_plane + inner;
            interp_profile_from_iter(
                (0..nlev).map(|k| {
                    idx[axis] = k;
                    (pin_1d[k], xin_view[idx.as_slice()])
                }),
                pout,
                linlog,
                missing,
                &mut scratch,
                |k, v| out_buf[out_base + k * ninner] = v,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_compute<'py, P: BackendFloat, X: BackendFloat, O: BackendFloat>(
    py: Python<'py>,
    pin_view: &ArrayViewD<'_, P>,
    pin_is_1d: bool,
    xin_view: &ArrayViewD<'_, X>,
    xin_shape: &[usize],
    pout: &[f64],
    axis: usize,
    linlog: i32,
    missing: MissingSpec,
    out_buf: &mut [O],
) -> PyResult<()> {
    let nlev = xin_shape[axis];
    let nouter = checked_shape_product(&xin_shape[..axis], "interp_pressure_nd")?;
    let ninner = checked_shape_product(&xin_shape[axis + 1..], "interp_pressure_nd")?;
    let work = nouter
        .saturating_mul(ninner)
        .saturating_mul(nlev.saturating_add(pout.len()));

    if pin_is_1d {
        if let (Some(pin_sl), Some(xin_sl)) = (pin_view.as_slice(), xin_view.as_slice()) {
            maybe_detach(py, work, || {
                interp_pressure_corder_1d_pin(
                    pin_sl, xin_sl, pout, nouter, nlev, ninner, linlog, missing, out_buf,
                )
            })
            .map_err(PyValueError::new_err)?;
        } else {
            let pin_owned: Vec<P> = copy_iter_to_vec(
                pin_view.iter().copied(),
                pin_view.len(),
                "interp_pressure_nd pin",
            )?;
            maybe_detach(py, work, || {
                run_strided_1d_pin(&pin_owned, xin_view, pout, axis, linlog, missing, out_buf);
            });
        }
    } else if pin_view.shape() == xin_shape {
        if let (Some(pin_sl), Some(xin_sl)) = (pin_view.as_slice(), xin_view.as_slice()) {
            maybe_detach(py, work, || {
                interp_pressure_corder(
                    pin_sl, xin_sl, pout, nouter, nlev, ninner, linlog, missing, out_buf,
                )
            })
            .map_err(PyValueError::new_err)?;
        } else {
            maybe_detach(py, work, || {
                run_strided_nd_pin(pin_view, xin_view, pout, axis, linlog, missing, out_buf);
            });
        }
    } else {
        let pin_bcast = pin_view.broadcast(IxDyn(xin_shape)).ok_or_else(|| {
            PyValueError::new_err(format!(
                "pin shape {:?} cannot be matched (1D length {nlev}) or broadcast to xin shape {:?}",
                pin_view.shape(),
                xin_shape
            ))
        })?;
        maybe_detach(py, work, || {
            run_strided_nd_pin(&pin_bcast, xin_view, pout, axis, linlog, missing, out_buf);
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with_output<'py, P: BackendFloat, X: BackendFloat + numpy::Element>(
    py: Python<'py>,
    pin_view: &ArrayViewD<'_, P>,
    pin_is_1d: bool,
    xin_view: &ArrayViewD<'_, X>,
    xin_shape: &[usize],
    out_shape: &[usize],
    pout: &[f64],
    axis: usize,
    linlog: i32,
    missing: MissingSpec,
    out_arg: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let total_out = checked_shape_product(out_shape, "interp_pressure_nd")?;

    match out_arg {
        None => {
            let mut out_vec = try_vec_filled_py(X::ZERO, total_out, "interp_pressure_nd")?;
            dispatch_compute(
                py,
                pin_view,
                pin_is_1d,
                xin_view,
                xin_shape,
                pout,
                axis,
                linlog,
                missing,
                &mut out_vec,
            )?;
            let py_out = PyArray1::from_vec(py, out_vec).reshape(IxDyn(out_shape))?;
            Ok(py_out.into_any().unbind())
        }
        Some(out_obj) => {
            match FloatOut::extract(out_obj, out_shape)? {
                FloatOut::F64(mut out64) => {
                    if out64.is_c_contiguous() {
                        let out_sl = out64.as_slice_mut()?;
                        dispatch_compute(
                            py, pin_view, pin_is_1d, xin_view, xin_shape, pout, axis, linlog,
                            missing, out_sl,
                        )?;
                    } else {
                        let mut tmp = try_vec_filled_py(0.0_f64, total_out, "interp_pressure_nd")?;
                        dispatch_compute(
                            py, pin_view, pin_is_1d, xin_view, xin_shape, pout, axis, linlog,
                            missing, &mut tmp,
                        )?;
                        scatter_to_strided_out(out_shape, &tmp, out64.as_array_mut())?;
                    }
                }
                FloatOut::F32(mut out32) => {
                    if out32.is_c_contiguous() {
                        let out_sl = out32.as_slice_mut()?;
                        dispatch_compute(
                            py, pin_view, pin_is_1d, xin_view, xin_shape, pout, axis, linlog,
                            missing, out_sl,
                        )?;
                    } else {
                        let mut tmp = try_vec_filled_py(0.0_f32, total_out, "interp_pressure_nd")?;
                        dispatch_compute(
                            py, pin_view, pin_is_1d, xin_view, xin_shape, pout, axis, linlog,
                            missing, &mut tmp,
                        )?;
                        scatter_to_strided_out(out_shape, &tmp, out32.as_array_mut())?;
                    }
                }
            }
            Ok(out_obj.clone().unbind())
        }
    }
}

/// Legacy 1D pressure-coordinate interpolation kernel returning `(xxout, ier)`.
#[pyfunction]
#[pyo3(signature = (ppin, xxin, ppout, linlog, xmsg))]
fn dinterp_pressure_1d<'py>(
    py: Python<'py>,
    ppin: &Bound<'py, PyAny>,
    xxin: &Bound<'py, PyAny>,
    ppout: &Bound<'py, PyAny>,
    linlog: i32,
    xmsg: f64,
) -> PyResult<(Py<PyArray1<f64>>, i32)> {
    let ndim_err = "dinterp_pressure_1d expects three 1D arrays";
    let p_in_v = extract_f64_1d(py, ppin, ndim_err)?;
    let x_in_v = extract_f64_1d(py, xxin, ndim_err)?;
    let p_out_v = extract_f64_1d(py, ppout, ndim_err)?;
    let p_in = p_in_v.as_slice();
    let x_in = x_in_v.as_slice();
    let p_out = p_out_v.as_slice();

    if p_in.len() != x_in.len() {
        return Err(PyValueError::new_err(
            "ppin and xxin must have the same length",
        ));
    }

    let npout = p_out.len();
    // SAFETY: `rs_dinterp_pressure_1d_uninit` initializes every element in `0..npout`.
    let out_arr = unsafe { PyArray1::<f64>::new(py, [npout], false) };
    let ier = if npout > 0 {
        // SAFETY: `out_arr` is uniquely owned with `npout` elements initialized by `rs_dinterp_pressure_1d_uninit`.
        let out_raw = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, npout)
        };
        maybe_detach(py, p_in.len() + npout, || {
            rs_dinterp_pressure_1d_uninit(p_in, x_in, p_out, out_raw, linlog, xmsg)
        })
        .map_err(PyValueError::new_err)?
    } else {
        let mut empty: [MaybeUninit<f64>; 0] = [];
        rs_dinterp_pressure_1d_uninit(p_in, x_in, p_out, &mut empty, linlog, xmsg)
            .map_err(PyValueError::new_err)?
    };

    Ok((out_arr.unbind(), ier))
}

/// Universal `f32`/`f64`, arbitrary `lev_axis`, `rayon`-parallel N-D pressure interpolation.
///
/// `pin` may be a 1D pressure vector `(nlev,)` along `lev_axis`, an array matching `xin.shape`,
/// or an array broadcastable to `xin.shape`. Calculations are performed in `f64` and returned in
/// `xin`'s dtype (or written into `out` if provided).
#[pyfunction]
#[pyo3(signature = (pin, xin, pout, lev_axis=0, linlog=1, spvl=None, out=None))]
#[allow(clippy::too_many_arguments)]
fn interp_pressure_nd<'py>(
    py: Python<'py>,
    pin: &Bound<'py, PyAny>,
    xin: &Bound<'py, PyAny>,
    pout: &Bound<'py, PyAny>,
    lev_axis: isize,
    linlog: i32,
    spvl: Option<f64>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let missing = MissingSpec { spvl };
    let xin_arr = FloatReadonly::extract(xin, "xin")?;
    let pin_arr = FloatReadonly::extract(pin, "pin")?;
    let xin_shape = xin_arr.shape();
    let axis = normalize_axis(
        lev_axis,
        xin_arr.ndim(),
        "lev_axis",
        Some("interp_pressure_nd requires arrays with ndim >= 1"),
    )?;
    let nlev = xin_shape[axis];

    let pin_shape = pin_arr.shape();
    let pin_is_1d = pin_arr.ndim() == 1 && pin_shape[0] == nlev;
    if pin_arr.ndim() == 1 && !pin_is_1d && xin_arr.ndim() > 1 {
        return Err(PyValueError::new_err(format!(
            "1D pin length {} does not match xin.shape[{axis}] = {nlev}",
            pin_shape[0]
        )));
    }
    if pin_arr.ndim() == 1 && xin_arr.ndim() == 1 && pin_shape[0] != nlev {
        return Err(PyValueError::new_err(format!(
            "pin length {} must match xin length {nlev}",
            pin_shape[0]
        )));
    }

    let pout_vec = extract_1d_targets(py, pout, missing, "pout")?;
    let mut out_shape = xin_shape.clone();
    out_shape[axis] = pout_vec.len();

    match (&pin_arr, &xin_arr) {
        (FloatReadonly::F64(p64), FloatReadonly::F64(x64)) => dispatch_with_output(
            py,
            &p64.as_array(),
            pin_is_1d,
            &x64.as_array(),
            &xin_shape,
            &out_shape,
            &pout_vec,
            axis,
            linlog,
            missing,
            out,
        ),
        (FloatReadonly::F32(p32), FloatReadonly::F64(x64)) => dispatch_with_output(
            py,
            &p32.as_array(),
            pin_is_1d,
            &x64.as_array(),
            &xin_shape,
            &out_shape,
            &pout_vec,
            axis,
            linlog,
            missing,
            out,
        ),
        (FloatReadonly::F64(p64), FloatReadonly::F32(x32)) => dispatch_with_output(
            py,
            &p64.as_array(),
            pin_is_1d,
            &x32.as_array(),
            &xin_shape,
            &out_shape,
            &pout_vec,
            axis,
            linlog,
            missing,
            out,
        ),
        (FloatReadonly::F32(p32), FloatReadonly::F32(x32)) => dispatch_with_output(
            py,
            &p32.as_array(),
            pin_is_1d,
            &x32.as_array(),
            &xin_shape,
            &out_shape,
            &pout_vec,
            axis,
            linlog,
            missing,
            out,
        ),
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "int2p")?;
    m.add_function(wrap_pyfunction!(dinterp_pressure_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_pressure_nd, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
