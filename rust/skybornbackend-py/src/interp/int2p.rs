//! PyO3 bindings for `skyborn-interp::int2p` (legacy `dinterp_pressure_1d` parity + universal `interp_pressure_nd`).

use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayViewD, ArrayViewMutD, IxDyn};
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use skyborn_interp::int2p::{
    dinterp_pressure_1d_uninit as rs_dinterp_pressure_1d_uninit, interp_pressure_corder,
    interp_pressure_corder_1d_pin, interp_profile_from_iter, Int2pScratch, MissingSpec,
};

use crate::maybe_detach;

enum F64Seq<'py> {
    Borrowed(&'py [f64]),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline(always)]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(sl) => sl,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr64) = obj.cast::<PyArray1<f64>>() {
        // SAFETY: `dinterp_pressure_1d` holds the GIL on the un-detached fast path and
        // `as_slice()` validates C-contiguity.
        if let Ok(sl) = unsafe { arr64.as_slice() } {
            let sl_static: &'py [f64] = unsafe { std::mem::transmute::<&[f64], &'py [f64]>(sl) };
            return Ok(F64Seq::Borrowed(sl_static));
        }
        return Ok(F64Seq::Owned(
            unsafe { arr64.as_array() }.iter().copied().collect(),
        ));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if let Ok(sl) = arr64.as_slice() {
            let sl_static: &'py [f64] = unsafe { std::mem::transmute::<&[f64], &'py [f64]>(sl) };
            return Ok(F64Seq::Borrowed(sl_static));
        }
        return Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
    Ok(F64Seq::Owned(arr64.as_array().iter().copied().collect()))
}

fn extract_1d_targets<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    missing: MissingSpec,
    name: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr64.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be 1D")));
        }
        return Ok(arr64
            .as_array()
            .iter()
            .map(|&v| if missing.is_missing(v) { f64::NAN } else { v })
            .collect());
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be 1D")));
        }
        return Ok(arr32
            .as_array()
            .iter()
            .map(|&v| {
                if missing.is_missing(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            })
            .collect());
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    if arr64.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be 1D")));
    }
    Ok(arr64
        .as_array()
        .iter()
        .map(|&v| if missing.is_missing(v) { f64::NAN } else { v })
        .collect())
}

fn normalize_axis(axis: isize, ndim: usize) -> PyResult<usize> {
    if ndim == 0 {
        return Err(PyValueError::new_err(
            "interp_pressure_nd requires arrays with ndim >= 1",
        ));
    }
    let norm = if axis < 0 {
        ndim as isize + axis
    } else {
        axis
    };
    if norm < 0 || norm >= ndim as isize {
        return Err(PyValueError::new_err(format!(
            "lev_axis {axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(norm as usize)
}

enum FloatReadonly<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatReadonly<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            return Ok(Self::F64(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            return Ok(Self::F32(a));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a float32 or float64 NumPy array"
        )))
    }

    fn shape(&self) -> Vec<usize> {
        match self {
            Self::F64(a) => a.shape().to_vec(),
            Self::F32(a) => a.shape().to_vec(),
        }
    }

    fn ndim(&self) -> usize {
        match self {
            Self::F64(a) => a.ndim(),
            Self::F32(a) => a.ndim(),
        }
    }
}

enum FloatOut<'py> {
    F64(PyReadwriteArrayDyn<'py, f64>),
    F32(PyReadwriteArrayDyn<'py, f32>),
}

impl<'py> FloatOut<'py> {
    fn extract(obj: &Bound<'py, PyAny>, expected_shape: &[usize]) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadwriteArrayDyn<'py, f64>>() {
            if a.shape() != expected_shape {
                return Err(PyValueError::new_err(format!(
                    "out shape {:?} does not match expected shape {:?}",
                    a.shape(),
                    expected_shape
                )));
            }
            return Ok(Self::F64(a));
        }
        if let Ok(a) = obj.extract::<PyReadwriteArrayDyn<'py, f32>>() {
            if a.shape() != expected_shape {
                return Err(PyValueError::new_err(format!(
                    "out shape {:?} does not match expected shape {:?}",
                    a.shape(),
                    expected_shape
                )));
            }
            return Ok(Self::F32(a));
        }
        Err(PyValueError::new_err(
            "out must be a writable float32 or float64 NumPy array matching the expected shape",
        ))
    }
}

#[inline]
fn decode_other_coords(mut col_idx: usize, shape: &[usize], axis: usize, idx: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        if d == axis {
            continue;
        }
        let dim = shape[d];
        idx[d] = col_idx % dim;
        col_idx /= dim;
    }
}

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
        (0..ntiles).into_par_iter().for_each_init(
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
        (0..ntiles).into_par_iter().for_each_init(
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
    let nouter: usize = xin_shape[..axis].iter().product();
    let ninner: usize = xin_shape[axis + 1..].iter().product();
    let work = nouter * ninner * (nlev + pout.len());

    if pin_is_1d {
        if let (Some(pin_sl), Some(xin_sl)) = (pin_view.as_slice(), xin_view.as_slice()) {
            maybe_detach(py, work, || {
                interp_pressure_corder_1d_pin(
                    pin_sl, xin_sl, pout, nouter, nlev, ninner, linlog, missing, out_buf,
                )
            })
            .map_err(PyValueError::new_err)?;
        } else {
            let pin_owned: Vec<P> = pin_view.iter().copied().collect();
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

fn scatter_to_strided_out<O: BackendFloat>(
    out_shape: &[usize],
    buf: &[O],
    mut dst: ArrayViewMutD<'_, O>,
) -> PyResult<()> {
    let src = ArrayViewD::from_shape(IxDyn(out_shape), buf)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    dst.assign(&src);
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
    let total_out: usize = out_shape.iter().product();

    match out_arg {
        None => {
            let mut out_vec = vec![X::ZERO; total_out];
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
                            py,
                            pin_view,
                            pin_is_1d,
                            xin_view,
                            xin_shape,
                            pout,
                            axis,
                            linlog,
                            missing,
                            out_sl,
                        )?;
                    } else {
                        let mut tmp = vec![0.0_f64; total_out];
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
                            &mut tmp,
                        )?;
                        scatter_to_strided_out(out_shape, &tmp, out64.as_array_mut())?;
                    }
                }
                FloatOut::F32(mut out32) => {
                    if out32.is_c_contiguous() {
                        let out_sl = out32.as_slice_mut()?;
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
                            out_sl,
                        )?;
                    } else {
                        let mut tmp = vec![0.0_f32; total_out];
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
                            &mut tmp,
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
    let p_in_v = extract_1d_f64(py, ppin, ndim_err)?;
    let x_in_v = extract_1d_f64(py, xxin, ndim_err)?;
    let p_out_v = extract_1d_f64(py, ppout, ndim_err)?;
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
        let out_raw =
            unsafe { std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, npout) };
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
    let axis = normalize_axis(lev_axis, xin_arr.ndim())?;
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
