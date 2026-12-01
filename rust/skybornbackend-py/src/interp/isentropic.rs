//! PyO3 bindings for `skyborn-interp::isentropic` (legacy `dinterp_to_isentropic_corder_into` parity + universal `interp_to_isentropic_nd`).

use std::borrow::Cow;

use numpy::ndarray::{ArrayViewD, ArrayViewMutD, IxDyn};
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};
use skyborn_interp::int2p::MissingSpec;
use skyborn_interp::isentropic::{
    dinterp_to_isentropic_corder_into as rs_dinterp_to_isentropic_corder_into,
    interp_isentropic_corder, interp_isentropic_corder_1d_pressure,
    interp_isentropic_profile_from_iter, IsentropicScratch,
};

use crate::maybe_detach;

fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr64.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        if let Ok(sl) = arr64.as_slice() {
            return Ok(sl.to_vec());
        }
        return Ok(arr64.as_array().iter().copied().collect());
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        return Ok(arr32.as_array().iter().map(|&v| v as f64).collect());
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    if arr64.ndim() != 1 {
        return Err(PyValueError::new_err(ndim_err.to_string()));
    }
    Ok(arr64.as_array().iter().copied().collect())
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

fn extract_bool_or_int(ob: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Ok(b) = ob.extract::<bool>() {
        return Ok(b);
    }
    if let Ok(i) = ob.extract::<i64>() {
        return Ok(i != 0);
    }
    Err(PyValueError::new_err(
        "extrapolate must be a boolean or integer flag",
    ))
}

fn normalize_axis(axis: isize, ndim: usize) -> PyResult<usize> {
    if ndim == 0 {
        return Err(PyValueError::new_err(
            "interp_to_isentropic_nd requires arrays with ndim >= 1",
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

    fn is_f64(&self) -> bool {
        matches!(self, Self::F64(_))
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

#[allow(clippy::too_many_arguments)]
fn run_strided_nd<D, T, P, O>(
    data_view: &ArrayViewD<'_, D>,
    temp_view: &ArrayViewD<'_, T>,
    pres_view: &ArrayViewD<'_, P>,
    theta_levels: &[f64],
    axis: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out_buf: &mut [O],
) where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    let shape = data_view.shape();
    let nlev = shape[axis];
    let ntheta = theta_levels.len();
    let nouter: usize = shape[..axis].iter().product();
    let ninner: usize = shape[axis + 1..].iter().product();
    let total_cols = nouter * ninner;
    if total_cols == 0 || ntheta == 0 {
        return;
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out_buf.fill(out_fill);
        return;
    }

    let out_plane = ntheta * ninner;
    let par = total_cols >= 2 && total_cols * (nlev + ntheta) >= PAR_WORK_THRESHOLD;
    let ndim = shape.len();

    if par {
        let out_ptr = out_buf.as_mut_ptr() as usize;
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        (0..ntiles).into_par_iter().for_each_init(
            || (IsentropicScratch::with_capacity(nlev), vec![0usize; ndim]),
            |(scratch, idx), tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                let ptr = out_ptr as *mut O;
                for col_idx in col_start..col_end {
                    decode_other_coords(col_idx, shape, axis, idx);
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let out_base = outer * out_plane + inner;
                    interp_isentropic_profile_from_iter(
                        (0..nlev).map(|k| {
                            idx[axis] = k;
                            (
                                data_view[idx.as_slice()],
                                temp_view[idx.as_slice()],
                                pres_view[idx.as_slice()],
                            )
                        }),
                        theta_levels,
                        p0,
                        kappa,
                        extrapolate,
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
        let mut scratch = IsentropicScratch::with_capacity(nlev);
        let mut idx = vec![0usize; ndim];
        for col_idx in 0..total_cols {
            decode_other_coords(col_idx, shape, axis, &mut idx);
            let outer = col_idx / ninner;
            let inner = col_idx % ninner;
            let out_base = outer * out_plane + inner;
            interp_isentropic_profile_from_iter(
                (0..nlev).map(|k| {
                    idx[axis] = k;
                    (
                        data_view[idx.as_slice()],
                        temp_view[idx.as_slice()],
                        pres_view[idx.as_slice()],
                    )
                }),
                theta_levels,
                p0,
                kappa,
                extrapolate,
                missing,
                &mut scratch,
                |k, v| out_buf[out_base + k * ninner] = v,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_strided_1d_pres<D, T, P, O>(
    data_view: &ArrayViewD<'_, D>,
    temp_view: &ArrayViewD<'_, T>,
    pres_1d: &[P],
    theta_levels: &[f64],
    axis: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out_buf: &mut [O],
) where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    let shape = data_view.shape();
    let nlev = shape[axis];
    let ntheta = theta_levels.len();
    let nouter: usize = shape[..axis].iter().product();
    let ninner: usize = shape[axis + 1..].iter().product();
    let total_cols = nouter * ninner;
    if total_cols == 0 || ntheta == 0 {
        return;
    }
    let out_fill = missing.out_fill::<O>();
    if nlev < 2 {
        out_buf.fill(out_fill);
        return;
    }

    let out_plane = ntheta * ninner;
    let par = total_cols >= 2 && total_cols * (nlev + ntheta) >= PAR_WORK_THRESHOLD;
    let ndim = shape.len();

    if par {
        let out_ptr = out_buf.as_mut_ptr() as usize;
        const TILE: usize = 64;
        let ntiles = total_cols.div_ceil(TILE);
        (0..ntiles).into_par_iter().for_each_init(
            || (IsentropicScratch::with_capacity(nlev), vec![0usize; ndim]),
            |(scratch, idx), tile_idx| {
                let col_start = tile_idx * TILE;
                let col_end = (col_start + TILE).min(total_cols);
                let ptr = out_ptr as *mut O;
                for col_idx in col_start..col_end {
                    decode_other_coords(col_idx, shape, axis, idx);
                    let outer = col_idx / ninner;
                    let inner = col_idx % ninner;
                    let out_base = outer * out_plane + inner;
                    interp_isentropic_profile_from_iter(
                        (0..nlev).map(|k| {
                            idx[axis] = k;
                            (
                                data_view[idx.as_slice()],
                                temp_view[idx.as_slice()],
                                pres_1d[k],
                            )
                        }),
                        theta_levels,
                        p0,
                        kappa,
                        extrapolate,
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
        let mut scratch = IsentropicScratch::with_capacity(nlev);
        let mut idx = vec![0usize; ndim];
        for col_idx in 0..total_cols {
            decode_other_coords(col_idx, shape, axis, &mut idx);
            let outer = col_idx / ninner;
            let inner = col_idx % ninner;
            let out_base = outer * out_plane + inner;
            interp_isentropic_profile_from_iter(
                (0..nlev).map(|k| {
                    idx[axis] = k;
                    (
                        data_view[idx.as_slice()],
                        temp_view[idx.as_slice()],
                        pres_1d[k],
                    )
                }),
                theta_levels,
                p0,
                kappa,
                extrapolate,
                missing,
                &mut scratch,
                |k, v| out_buf[out_base + k * ninner] = v,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_compute<'py, D, T, P, O>(
    py: Python<'py>,
    data_view: &ArrayViewD<'_, D>,
    temp_view: &ArrayViewD<'_, T>,
    pres_view: &ArrayViewD<'_, P>,
    pres_is_1d: bool,
    data_shape: &[usize],
    theta_levels: &[f64],
    axis: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out_buf: &mut [O],
) -> PyResult<()>
where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
    O: BackendFloat,
{
    let nlev = data_shape[axis];
    let nouter: usize = data_shape[..axis].iter().product();
    let ninner: usize = data_shape[axis + 1..].iter().product();
    let work = nouter * ninner * (nlev + theta_levels.len());

    let temp_bcast;
    let temp_aligned: &ArrayViewD<'_, T> = if temp_view.shape() == data_shape {
        temp_view
    } else {
        temp_bcast = temp_view.broadcast(IxDyn(data_shape)).ok_or_else(|| {
            PyValueError::new_err(format!(
                "temperature shape {:?} cannot match or broadcast to data shape {:?}",
                temp_view.shape(),
                data_shape
            ))
        })?;
        &temp_bcast
    };

    if pres_is_1d {
        if let (Some(d_sl), Some(t_sl), Some(p_sl)) = (
            data_view.as_slice(),
            temp_aligned.as_slice(),
            pres_view.as_slice(),
        ) {
            maybe_detach(py, work, || {
                interp_isentropic_corder_1d_pressure(
                    d_sl,
                    t_sl,
                    p_sl,
                    theta_levels,
                    nouter,
                    nlev,
                    ninner,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out_buf,
                )
            })
            .map_err(PyValueError::new_err)?;
        } else {
            let p_owned: Vec<P> = pres_view.iter().copied().collect();
            maybe_detach(py, work, || {
                run_strided_1d_pres(
                    data_view,
                    temp_aligned,
                    &p_owned,
                    theta_levels,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out_buf,
                );
            });
        }
    } else if pres_view.shape() == data_shape {
        if let (Some(d_sl), Some(t_sl), Some(p_sl)) = (
            data_view.as_slice(),
            temp_aligned.as_slice(),
            pres_view.as_slice(),
        ) {
            maybe_detach(py, work, || {
                interp_isentropic_corder(
                    d_sl,
                    t_sl,
                    p_sl,
                    theta_levels,
                    nouter,
                    nlev,
                    ninner,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out_buf,
                )
            })
            .map_err(PyValueError::new_err)?;
        } else {
            maybe_detach(py, work, || {
                run_strided_nd(
                    data_view,
                    temp_aligned,
                    pres_view,
                    theta_levels,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out_buf,
                );
            });
        }
    } else {
        let pres_bcast = pres_view.broadcast(IxDyn(data_shape)).ok_or_else(|| {
            PyValueError::new_err(format!(
                "pressure shape {:?} cannot be matched (1D length {nlev}) or broadcast to data shape {:?}",
                pres_view.shape(),
                data_shape
            ))
        })?;
        maybe_detach(py, work, || {
            run_strided_nd(
                data_view,
                temp_aligned,
                &pres_bcast,
                theta_levels,
                axis,
                p0,
                kappa,
                extrapolate,
                missing,
                out_buf,
            );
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
fn dispatch_typed_arrays<'py, D, T, P>(
    py: Python<'py>,
    data_view: &ArrayViewD<'_, D>,
    temp_view: &ArrayViewD<'_, T>,
    pres_view: &ArrayViewD<'_, P>,
    pres_is_1d: bool,
    data_shape: &[usize],
    out_shape: &[usize],
    theta_levels: &[f64],
    axis: usize,
    p0: f64,
    kappa: f64,
    extrapolate: bool,
    missing: MissingSpec,
    out_arg: Option<&Bound<'py, PyAny>>,
    default_f64: bool,
) -> PyResult<Py<PyAny>>
where
    D: BackendFloat,
    T: BackendFloat,
    P: BackendFloat,
{
    let total_out: usize = out_shape.iter().product();

    match out_arg {
        None => {
            if default_f64 {
                let mut out_vec = vec![0.0_f64; total_out];
                dispatch_compute(
                    py,
                    data_view,
                    temp_view,
                    pres_view,
                    pres_is_1d,
                    data_shape,
                    theta_levels,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    &mut out_vec,
                )?;
                let py_out = PyArray1::from_vec(py, out_vec).reshape(IxDyn(out_shape))?;
                Ok(py_out.into_any().unbind())
            } else {
                let mut out_vec = vec![0.0_f32; total_out];
                dispatch_compute(
                    py,
                    data_view,
                    temp_view,
                    pres_view,
                    pres_is_1d,
                    data_shape,
                    theta_levels,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    &mut out_vec,
                )?;
                let py_out = PyArray1::from_vec(py, out_vec).reshape(IxDyn(out_shape))?;
                Ok(py_out.into_any().unbind())
            }
        }
        Some(out_obj) => {
            match FloatOut::extract(out_obj, out_shape)? {
                FloatOut::F64(mut out64) => {
                    if out64.is_c_contiguous() {
                        let out_sl = out64.as_slice_mut()?;
                        dispatch_compute(
                            py,
                            data_view,
                            temp_view,
                            pres_view,
                            pres_is_1d,
                            data_shape,
                            theta_levels,
                            axis,
                            p0,
                            kappa,
                            extrapolate,
                            missing,
                            out_sl,
                        )?;
                    } else {
                        let mut tmp = vec![0.0_f64; total_out];
                        dispatch_compute(
                            py,
                            data_view,
                            temp_view,
                            pres_view,
                            pres_is_1d,
                            data_shape,
                            theta_levels,
                            axis,
                            p0,
                            kappa,
                            extrapolate,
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
                            data_view,
                            temp_view,
                            pres_view,
                            pres_is_1d,
                            data_shape,
                            theta_levels,
                            axis,
                            p0,
                            kappa,
                            extrapolate,
                            missing,
                            out_sl,
                        )?;
                    } else {
                        let mut tmp = vec![0.0_f32; total_out];
                        dispatch_compute(
                            py,
                            data_view,
                            temp_view,
                            pres_view,
                            pres_is_1d,
                            data_shape,
                            theta_levels,
                            axis,
                            p0,
                            kappa,
                            extrapolate,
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

/// Legacy C-order in-place isentropic interpolation kernel (`isentropic_kernels_module.c` parity).
#[pyfunction]
#[pyo3(signature = (data_flat, temp_flat, pressure_flat, theta_levels, output_flat, p0, kappa, spvl, kxtrp, nouter, nlev, ninner))]
#[allow(clippy::too_many_arguments)]
fn dinterp_to_isentropic_corder_into<'py>(
    py: Python<'py>,
    data_flat: &Bound<'py, PyAny>,
    temp_flat: &Bound<'py, PyAny>,
    pressure_flat: &Bound<'py, PyAny>,
    theta_levels: &Bound<'py, PyAny>,
    output_flat: &Bound<'py, PyAny>,
    p0: f64,
    kappa: f64,
    spvl: f64,
    kxtrp: i32,
    nouter: isize,
    nlev: isize,
    ninner: isize,
) -> PyResult<()> {
    if nouter < 0 || nlev < 0 || ninner < 0 {
        return Err(PyValueError::new_err(
            "nouter, nlev, and ninner must be non-negative",
        ));
    }
    let nouter_u = nouter as usize;
    let nlev_u = nlev as usize;
    let ninner_u = ninner as usize;

    let ndim_err = "isentropic kernel expects flat 1D buffers";
    let d_arr = data_flat.extract::<PyReadonlyArrayDyn<'py, f64>>().ok();
    let d_cow: Cow<'_, [f64]> = if let Some(ref a) = d_arr {
        if a.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err));
        }
        if let Ok(sl) = a.as_slice() {
            Cow::Borrowed(sl)
        } else {
            Cow::Owned(a.as_array().iter().copied().collect())
        }
    } else {
        Cow::Owned(extract_1d_f64(py, data_flat, ndim_err)?)
    };

    let t_arr = temp_flat.extract::<PyReadonlyArrayDyn<'py, f64>>().ok();
    let t_cow: Cow<'_, [f64]> = if let Some(ref a) = t_arr {
        if a.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err));
        }
        if let Ok(sl) = a.as_slice() {
            Cow::Borrowed(sl)
        } else {
            Cow::Owned(a.as_array().iter().copied().collect())
        }
    } else {
        Cow::Owned(extract_1d_f64(py, temp_flat, ndim_err)?)
    };

    let p_arr = pressure_flat.extract::<PyReadonlyArrayDyn<'py, f64>>().ok();
    let p_cow: Cow<'_, [f64]> = if let Some(ref a) = p_arr {
        if a.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err));
        }
        if let Ok(sl) = a.as_slice() {
            Cow::Borrowed(sl)
        } else {
            Cow::Owned(a.as_array().iter().copied().collect())
        }
    } else {
        Cow::Owned(extract_1d_f64(py, pressure_flat, ndim_err)?)
    };

    let theta_vec = extract_1d_f64(py, theta_levels, ndim_err)?;

    let mut out_rw = output_flat
        .extract::<PyReadwriteArrayDyn<'py, f64>>()
        .map_err(|_| {
            PyValueError::new_err("output_flat must be a writable C-contiguous float64 1D buffer")
        })?;
    if out_rw.ndim() != 1 {
        return Err(PyValueError::new_err(ndim_err));
    }
    let out_sl = out_rw.as_slice_mut()?;

    let in_expected = nouter_u * nlev_u * ninner_u;
    let out_expected = nouter_u * theta_vec.len() * ninner_u;
    if d_cow.len() != in_expected || t_cow.len() != in_expected || p_cow.len() != in_expected {
        return Err(PyValueError::new_err(
            "input flat buffers must have length nouter*nlev*ninner",
        ));
    }
    if out_sl.len() != out_expected {
        return Err(PyValueError::new_err(
            "output_flat must have length nouter*ntheta*ninner",
        ));
    }

    let d_sl: &[f64] = &d_cow;
    let t_sl: &[f64] = &t_cow;
    let p_sl: &[f64] = &p_cow;
    let work = nouter_u * ninner_u * (nlev_u + theta_vec.len());
    maybe_detach(py, work, || {
        rs_dinterp_to_isentropic_corder_into(
            d_sl,
            t_sl,
            p_sl,
            &theta_vec,
            out_sl,
            p0,
            kappa,
            spvl,
            kxtrp,
            nouter_u,
            nlev_u,
            ninner_u,
        )
    })
    .map_err(PyValueError::new_err)?;

    Ok(())
}

/// Universal `f32`/`f64`, arbitrary `lev_axis`, `rayon`-parallel N-D isentropic interpolation.
///
/// `pressure` may be a 1D pressure vector `(nlev,)` along `lev_axis`, an array matching
/// `data.shape`, or an array broadcastable to `data.shape`. Calculations are performed in `f64`
/// and returned in `data`'s dtype (or written into `out` if provided).
#[pyfunction]
#[pyo3(signature = (data, temperature, pressure, theta_levels, lev_axis=0, p0=100000.0, kappa=0.2854, extrapolate=false, spvl=None, out=None))]
#[allow(clippy::too_many_arguments)]
fn interp_to_isentropic_nd<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    theta_levels: &Bound<'py, PyAny>,
    lev_axis: isize,
    p0: f64,
    kappa: f64,
    #[pyo3(from_py_with = extract_bool_or_int)] extrapolate: bool,
    spvl: Option<f64>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let missing = MissingSpec { spvl };
    let data_arr = FloatReadonly::extract(data, "data")?;
    let temp_arr = FloatReadonly::extract(temperature, "temperature")?;
    let pres_arr = FloatReadonly::extract(pressure, "pressure")?;

    let data_shape = data_arr.shape();
    let axis = normalize_axis(lev_axis, data_arr.ndim())?;
    let nlev = data_shape[axis];

    let pres_shape = pres_arr.shape();
    let pres_is_1d = pres_arr.ndim() == 1 && pres_shape[0] == nlev;
    if pres_arr.ndim() == 1 && !pres_is_1d && data_arr.ndim() > 1 {
        return Err(PyValueError::new_err(format!(
            "1D pressure length {} does not match data.shape[{axis}] = {nlev}",
            pres_shape[0]
        )));
    }
    if pres_arr.ndim() == 1 && data_arr.ndim() == 1 && pres_shape[0] != nlev {
        return Err(PyValueError::new_err(format!(
            "pressure length {} must match data length {nlev}",
            pres_shape[0]
        )));
    }

    let theta_vec = extract_1d_targets(py, theta_levels, missing, "theta_levels")?;
    let mut out_shape = data_shape.clone();
    out_shape[axis] = theta_vec.len();
    let default_f64 = data_arr.is_f64();

    macro_rules! dispatch_p {
        ($d:expr, $t:expr) => {
            match &pres_arr {
                FloatReadonly::F64(p64) => dispatch_typed_arrays(
                    py,
                    $d,
                    $t,
                    &p64.as_array(),
                    pres_is_1d,
                    &data_shape,
                    &out_shape,
                    &theta_vec,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out,
                    default_f64,
                ),
                FloatReadonly::F32(p32) => dispatch_typed_arrays(
                    py,
                    $d,
                    $t,
                    &p32.as_array(),
                    pres_is_1d,
                    &data_shape,
                    &out_shape,
                    &theta_vec,
                    axis,
                    p0,
                    kappa,
                    extrapolate,
                    missing,
                    out,
                    default_f64,
                ),
            }
        };
    }

    match (&data_arr, &temp_arr) {
        (FloatReadonly::F64(d64), FloatReadonly::F64(t64)) => {
            dispatch_p!(&d64.as_array(), &t64.as_array())
        }
        (FloatReadonly::F64(d64), FloatReadonly::F32(t32)) => {
            dispatch_p!(&d64.as_array(), &t32.as_array())
        }
        (FloatReadonly::F32(d32), FloatReadonly::F64(t64)) => {
            dispatch_p!(&d32.as_array(), &t64.as_array())
        }
        (FloatReadonly::F32(d32), FloatReadonly::F32(t32)) => {
            dispatch_p!(&d32.as_array(), &t32.as_array())
        }
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "isentropic")?;
    m.add_function(wrap_pyfunction!(dinterp_to_isentropic_corder_into, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_to_isentropic_nd, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
