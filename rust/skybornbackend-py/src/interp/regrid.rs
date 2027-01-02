//! PyO3 bindings for `skyborn-interp::regrid` (100% parity with `regrid_module.c`).

use std::borrow::Cow;
use std::mem::MaybeUninit;

use numpy::ndarray::IxDyn;
use numpy::{
    PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use skyborn_interp::regrid::{
    bilinear_regrid_nd_uninit_with_options as rs_bilinear_regrid_nd_uninit,
    conservative_latitude_weights_with_options as rs_cons_lat_weights,
    conservative_longitude_weights_with_options as rs_cons_lon_weights,
    conservative_regrid_uninit_with_options as rs_cons_regrid_uninit,
    nearest_neighbor_indices as rs_nearest_indices, nearest_regrid_apply_bytes,
};

use crate::array_utils::{
    borrow_c_contiguous, checked_mul_dims, checked_mul_dims3, checked_shape_product,
    copy_iter_to_vec,
};
use crate::{borrow_1d_slice, maybe_detach};

fn validate_na_thres_py(na_thres: f64) -> PyResult<()> {
    if !na_thres.is_finite() || !(0.0..=1.0).contains(&na_thres) {
        return Err(PyValueError::new_err(format!(
            "na_thres must be finite and between 0.0 and 1.0, got {na_thres}"
        )));
    }
    Ok(())
}

fn extract_mask_slice<'a>(
    mask: &'a Option<PyReadonlyArray2<'_, bool>>,
    nsrc_lon: usize,
    nsrc_lat: usize,
) -> PyResult<Option<Cow<'a, [bool]>>> {
    let Some(m) = mask else {
        return Ok(None);
    };
    if m.shape() != [nsrc_lon, nsrc_lat] {
        return Err(PyValueError::new_err(
            "mask shape must match source longitude/latitude dimensions",
        ));
    }
    if m.is_c_contiguous() {
        if let Ok(slice) = m.as_slice() {
            return Ok(Some(Cow::Borrowed(slice)));
        }
    }
    let view = m.as_array();
    let len = checked_mul_dims(nsrc_lon, nsrc_lat, "regrid mask")?;
    let copied: Vec<bool> = copy_iter_to_vec(view.iter().copied(), len, "regrid mask")?;
    Ok(Some(Cow::Owned(copied)))
}

#[pyfunction]
#[pyo3(signature = (src_lat, tgt_lat, src_bounds=None, tgt_bounds=None, unmapped_to_nan=false, infer_local_bounds=false))]
fn conservative_latitude_weights<'py>(
    py: Python<'py>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
    src_bounds: Option<PyReadonlyArray1<'py, f64>>,
    tgt_bounds: Option<PyReadonlyArray1<'py, f64>>,
    unmapped_to_nan: bool,
    infer_local_bounds: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let s = borrow_1d_slice(&src_lat)?;
    let t = borrow_1d_slice(&tgt_lat)?;
    let sb = match &src_bounds {
        Some(b) => Some(borrow_1d_slice(b)?),
        None => None,
    };
    let tb = match &tgt_bounds {
        Some(b) => Some(borrow_1d_slice(b)?),
        None => None,
    };
    let w = rs_cons_lat_weights(
        &s,
        &t,
        sb.as_deref(),
        tb.as_deref(),
        unmapped_to_nan,
        infer_local_bounds,
    )
    .map_err(PyValueError::new_err)?;
    let arr = PyArray1::from_vec(py, w).reshape([t.len(), s.len()])?;
    Ok(arr.unbind())
}

#[pyfunction]
#[pyo3(signature = (src_lon, tgt_lon, src_bounds=None, tgt_bounds=None, periodic=true, unmapped_to_nan=false))]
fn conservative_longitude_weights<'py>(
    py: Python<'py>,
    src_lon: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    src_bounds: Option<PyReadonlyArray1<'py, f64>>,
    tgt_bounds: Option<PyReadonlyArray1<'py, f64>>,
    periodic: bool,
    unmapped_to_nan: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let s = borrow_1d_slice(&src_lon)?;
    let t = borrow_1d_slice(&tgt_lon)?;
    let sb = match &src_bounds {
        Some(b) => Some(borrow_1d_slice(b)?),
        None => None,
    };
    let tb = match &tgt_bounds {
        Some(b) => Some(borrow_1d_slice(b)?),
        None => None,
    };
    let w = rs_cons_lon_weights(
        &s,
        &t,
        sb.as_deref(),
        tb.as_deref(),
        periodic,
        unmapped_to_nan,
    )
    .map_err(PyValueError::new_err)?;
    let arr = PyArray1::from_vec(py, w).reshape([t.len(), s.len()])?;
    Ok(arr.unbind())
}

#[pyfunction]
#[pyo3(signature = (field, lon_weights, lat_weights, skipna=true, na_thres=1.0, mask=None))]
#[allow(clippy::too_many_arguments)]
fn conservative_regrid<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    lon_weights: PyReadonlyArray2<'py, f64>,
    lat_weights: PyReadonlyArray2<'py, f64>,
    skipna: bool,
    na_thres: f64,
    mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let f_arr = field.as_array();
    let ndim = f_arr.ndim();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "conservative_regrid expects field ndim >= 2 and 2D weight matrices",
        ));
    }
    let f_shape = f_arr.shape();
    let lw_shape = lon_weights.shape();
    let aw_shape = lat_weights.shape();
    let nsrc_lon = f_shape[ndim - 2];
    let nsrc_lat = f_shape[ndim - 1];
    let ntgt_lon = lw_shape[0];
    let ntgt_lat = aw_shape[0];
    if nsrc_lon != lw_shape[1] || nsrc_lat != aw_shape[1] {
        return Err(PyValueError::new_err(
            "conservative_regrid field shape must match source dimensions implied by weights",
        ));
    }
    validate_na_thres_py(na_thres)?;
    let mask_cow = extract_mask_slice(&mask, nsrc_lon, nsrc_lat)?;
    let mask_slice = mask_cow.as_deref();

    let outer_size = checked_shape_product(&f_shape[..ndim - 2], "conservative_regrid")?;
    let mut out_shape = f_shape[..ndim - 2].to_vec();
    out_shape.push(ntgt_lon);
    out_shape.push(ntgt_lat);

    let f_contig = borrow_c_contiguous(&f_arr, "conservative_regrid field")?;
    let lw_view = lon_weights.as_array();
    let aw_view = lat_weights.as_array();
    let lw_contig = borrow_c_contiguous(&lw_view, "conservative_regrid lon_weights")?;
    let aw_contig = borrow_c_contiguous(&aw_view, "conservative_regrid lat_weights")?;
    let f_slice: &[f64] = &f_contig;
    let lw_slice: &[f64] = &lw_contig;
    let aw_slice: &[f64] = &aw_contig;

    let out_len = checked_mul_dims3(outer_size, ntgt_lon, ntgt_lat, "conservative_regrid")?;
    // SAFETY: `rs_cons_regrid_uninit` initializes all `out_len` elements when `Ok(())`.
    unsafe {
        let py_out = PyArray::<f64, IxDyn>::new(py, IxDyn(&out_shape), false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_cons_regrid_uninit(
                    f_slice, lw_slice, aw_slice, outer_size, nsrc_lon, nsrc_lat, ntgt_lon,
                    ntgt_lat, skipna, na_thres, mask_slice, out_uninit,
                )
            })
            .map_err(PyValueError::new_err)?;
        }
        Ok(py_out.unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (field, src_lon, src_lat, tgt_lon, tgt_lat, periodic=false, unmapped_to_nan=false, skipna=false, na_thres=1.0, mask=None))]
#[allow(clippy::too_many_arguments)]
fn bilinear_regrid<'py>(
    py: Python<'py>,
    field: PyReadonlyArray2<'py, f64>,
    src_lon: PyReadonlyArray1<'py, f64>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
    periodic: bool,
    unmapped_to_nan: bool,
    skipna: bool,
    na_thres: f64,
    mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Py<PyArray2<f64>>> {
    let f_arr = field.as_array();
    let slon = borrow_1d_slice(&src_lon)?;
    let slat = borrow_1d_slice(&src_lat)?;
    let tlon = borrow_1d_slice(&tgt_lon)?;
    let tlat = borrow_1d_slice(&tgt_lat)?;
    if f_arr.shape()[0] != slon.len() || f_arr.shape()[1] != slat.len() {
        return Err(PyValueError::new_err(
            "field shape must match source longitude/latitude lengths",
        ));
    }
    validate_na_thres_py(na_thres)?;
    let mask_cow = extract_mask_slice(&mask, slon.len(), slat.len())?;
    let mask_slice = mask_cow.as_deref();
    let f_contig = borrow_c_contiguous(&f_arr, "bilinear_regrid field")?;
    let f_slice: &[f64] = &f_contig;
    let out_len = checked_mul_dims(tlon.len(), tlat.len(), "bilinear_regrid")?;
    // SAFETY: `rs_bilinear_regrid_nd_uninit` initializes all `out_len` elements when `Ok(())`.
    unsafe {
        let py_out = PyArray2::<f64>::new(py, [tlon.len(), tlat.len()], false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_bilinear_regrid_nd_uninit(
                    f_slice,
                    &slon,
                    &slat,
                    &tlon,
                    &tlat,
                    1,
                    periodic,
                    unmapped_to_nan,
                    skipna,
                    na_thres,
                    mask_slice,
                    out_uninit,
                )
            })
            .map_err(PyValueError::new_err)?;
        }
        Ok(py_out.unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (field, src_lon, src_lat, tgt_lon, tgt_lat, periodic=false, unmapped_to_nan=false, skipna=false, na_thres=1.0, mask=None))]
#[allow(clippy::too_many_arguments)]
fn bilinear_regrid_nd<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    src_lon: PyReadonlyArray1<'py, f64>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
    periodic: bool,
    unmapped_to_nan: bool,
    skipna: bool,
    na_thres: f64,
    mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let f_arr = field.as_array();
    let ndim = f_arr.ndim();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "bilinear_regrid_nd expects field ndim >= 2 and four 1D coordinate arrays",
        ));
    }
    let slon = borrow_1d_slice(&src_lon)?;
    let slat = borrow_1d_slice(&src_lat)?;
    let tlon = borrow_1d_slice(&tgt_lon)?;
    let tlat = borrow_1d_slice(&tgt_lat)?;
    let f_shape = f_arr.shape();
    if f_shape[ndim - 2] != slon.len() || f_shape[ndim - 1] != slat.len() {
        return Err(PyValueError::new_err(
            "field shape must match source longitude/latitude lengths",
        ));
    }
    validate_na_thres_py(na_thres)?;
    let mask_cow = extract_mask_slice(&mask, slon.len(), slat.len())?;
    let mask_slice = mask_cow.as_deref();
    let outer_size = checked_shape_product(&f_shape[..ndim - 2], "bilinear_regrid_nd")?;
    let mut out_shape = f_shape[..ndim - 2].to_vec();
    out_shape.push(tlon.len());
    out_shape.push(tlat.len());

    let f_contig = borrow_c_contiguous(&f_arr, "bilinear_regrid_nd field")?;
    let f_slice: &[f64] = &f_contig;
    let out_len = checked_mul_dims3(outer_size, tlon.len(), tlat.len(), "bilinear_regrid_nd")?;
    // SAFETY: `rs_bilinear_regrid_nd_uninit` initializes all `out_len` elements when `Ok(())`.
    unsafe {
        let py_out = PyArray::<f64, IxDyn>::new(py, IxDyn(&out_shape), false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_bilinear_regrid_nd_uninit(
                    f_slice,
                    &slon,
                    &slat,
                    &tlon,
                    &tlat,
                    outer_size,
                    periodic,
                    unmapped_to_nan,
                    skipna,
                    na_thres,
                    mask_slice,
                    out_uninit,
                )
            })
            .map_err(PyValueError::new_err)?;
        }
        Ok(py_out.unbind())
    }
}

#[pyfunction]
fn nearest_neighbor_indices<'py>(
    py: Python<'py>,
    src_lon: PyReadonlyArray1<'py, f64>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<isize>>> {
    let slon = borrow_1d_slice(&src_lon)?;
    let slat = borrow_1d_slice(&src_lat)?;
    let tlon = borrow_1d_slice(&tgt_lon)?;
    let tlat = borrow_1d_slice(&tgt_lat)?;
    let lat_work_per_tgt = ((usize::BITS - slat.len().leading_zeros()) as usize).saturating_add(4);
    let work = tlon.len().saturating_mul(slon.len()).saturating_add(
        tlon.len()
            .saturating_mul(tlat.len())
            .saturating_mul(lat_work_per_tgt),
    );
    let indices = maybe_detach(py, work, || rs_nearest_indices(&slon, &slat, &tlon, &tlat))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, indices).unbind())
}

#[pyfunction]
fn nearest_regrid_apply<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    indices: PyReadonlyArray1<'py, isize>,
    ntgt_lon: isize,
    ntgt_lat: isize,
) -> PyResult<Py<PyAny>> {
    if ntgt_lon <= 0 || ntgt_lat <= 0 {
        return Err(PyValueError::new_err(
            "target longitude/latitude sizes must be positive",
        ));
    }
    let ntgt_lon_u = ntgt_lon as usize;
    let ntgt_lat_u = ntgt_lat as usize;
    let target_size = ntgt_lon_u
        .checked_mul(ntgt_lat_u)
        .ok_or_else(|| PyValueError::new_err("target longitude/latitude grid size overflow"))?;

    let np_mod = py.import("numpy")?;
    let field_c = np_mod.call_method1("ascontiguousarray", (field,))?;
    let field_arr = field_c.cast::<PyUntypedArray>()?;
    let dtype = field_arr.dtype();
    if dtype.has_object() {
        return Err(PyTypeError::new_err(
            "nearest_regrid_apply does not support object dtypes",
        ));
    }
    let shape = field_arr.shape();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "nearest_regrid_apply expects field ndim >= 2 and a 1D indices array",
        ));
    }
    let idx_slice = borrow_1d_slice(&indices)?;
    if idx_slice.len() != target_size {
        return Err(PyValueError::new_err(
            "nearest_regrid_apply indices length must match target longitude/latitude sizes",
        ));
    }

    let source_size = shape[ndim - 2]
        .checked_mul(shape[ndim - 1])
        .ok_or_else(|| PyValueError::new_err("source grid size overflow"))?;
    let outer_size: usize = shape[..ndim - 2]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("outer dimensions size overflow"))?;
    let mut out_dims = shape[..ndim - 2].to_vec();
    out_dims.push(ntgt_lon_u);
    out_dims.push(ntgt_lat_u);

    let itemsize = dtype.itemsize();
    let out_elems = outer_size
        .checked_mul(target_size)
        .ok_or_else(|| PyValueError::new_err("output array size overflow"))?;
    let src_bytes_len = outer_size
        .checked_mul(source_size)
        .and_then(|n| n.checked_mul(itemsize))
        .ok_or_else(|| PyValueError::new_err("source buffer byte size overflow"))?;
    let out_bytes_len = out_elems
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err("output buffer byte size overflow"))?;

    if itemsize == 0 || outer_size == 0 || source_size == 0 {
        for &idx in idx_slice.iter() {
            if idx < 0 || (idx as usize) >= source_size {
                return Err(PyValueError::new_err(
                    "nearest_regrid_apply indices are out of bounds",
                ));
            }
        }
        let out_shape_tuple = PyTuple::new(py, &out_dims)?;
        let out_obj = np_mod.call_method1("empty", (out_shape_tuple, dtype))?;
        return Ok(out_obj.unbind());
    }

    let out_shape_tuple = PyTuple::new(py, &out_dims)?;
    let out_obj = np_mod.call_method1("empty", (out_shape_tuple, dtype))?;
    let out_arr = out_obj.cast::<PyUntypedArray>()?;

    // SAFETY: `field_c` is C-contiguous (`ascontiguousarray`), `dtype` has no Python object
    // references (`!dtype.has_object()`), `out_obj` was freshly created with identical dtype via
    // `numpy.empty`, and `src_bytes_len > 0 && out_bytes_len > 0`, so both byte ranges are valid
    // and non-null for the duration of this call.
    let (src_bytes, out_bytes) = unsafe {
        let src_ptr = (*field_arr.as_array_ptr()).fields.data as *const u8;
        let out_ptr = (*out_arr.as_array_ptr()).fields.data as *mut u8;
        (
            std::slice::from_raw_parts(src_ptr, src_bytes_len),
            std::slice::from_raw_parts_mut(out_ptr, out_bytes_len),
        )
    };

    maybe_detach(py, out_elems, || {
        nearest_regrid_apply_bytes(
            src_bytes,
            &idx_slice,
            outer_size,
            source_size,
            itemsize,
            out_bytes,
        )
    })
    .map_err(PyValueError::new_err)?;

    Ok(out_obj.unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "regrid")?;
    m.add_function(wrap_pyfunction!(conservative_latitude_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(conservative_longitude_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(conservative_regrid, &m)?)?;
    m.add_function(wrap_pyfunction!(bilinear_regrid, &m)?)?;
    m.add_function(wrap_pyfunction!(bilinear_regrid_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(nearest_neighbor_indices, &m)?)?;
    m.add_function(wrap_pyfunction!(nearest_regrid_apply, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
