//! PyO3 bindings for `skyborn-interp::regrid` (100% parity with `regrid_module.c`).

use std::mem::MaybeUninit;

use numpy::ndarray::IxDyn;
use numpy::{
    PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use skyborn_interp::regrid::{
    bilinear_regrid_nd_uninit as rs_bilinear_regrid_nd_uninit,
    conservative_latitude_weights as rs_cons_lat_weights,
    conservative_longitude_weights as rs_cons_lon_weights,
    conservative_regrid_uninit as rs_cons_regrid_uninit,
    nearest_neighbor_indices as rs_nearest_indices, nearest_regrid_apply_bytes,
};

use crate::maybe_detach;

#[pyfunction]
fn conservative_latitude_weights<'py>(
    py: Python<'py>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let s = src_lat.as_slice()?;
    let t = tgt_lat.as_slice()?;
    let w = rs_cons_lat_weights(s, t).map_err(PyValueError::new_err)?;
    let arr = PyArray1::from_vec(py, w).reshape([t.len(), s.len()])?;
    Ok(arr.unbind())
}

#[pyfunction]
fn conservative_longitude_weights<'py>(
    py: Python<'py>,
    src_lon: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let s = src_lon.as_slice()?;
    let t = tgt_lon.as_slice()?;
    let w = rs_cons_lon_weights(s, t).map_err(PyValueError::new_err)?;
    let arr = PyArray1::from_vec(py, w).reshape([t.len(), s.len()])?;
    Ok(arr.unbind())
}

#[pyfunction]
fn conservative_regrid<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    lon_weights: PyReadonlyArray2<'py, f64>,
    lat_weights: PyReadonlyArray2<'py, f64>,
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

    let outer_size: usize = f_shape[..ndim - 2].iter().product();
    let mut out_shape = f_shape[..ndim - 2].to_vec();
    out_shape.push(ntgt_lon);
    out_shape.push(ntgt_lat);

    let f_contig = f_arr.as_standard_layout();
    let lw_view = lon_weights.as_array();
    let aw_view = lat_weights.as_array();
    let lw_contig = lw_view.as_standard_layout();
    let aw_contig = aw_view.as_standard_layout();
    let f_slice = f_contig
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("field must be contiguous"))?;
    let lw_slice = lw_contig
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("lon_weights must be contiguous"))?;
    let aw_slice = aw_contig
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("lat_weights must be contiguous"))?;

    let out_len = outer_size * ntgt_lon * ntgt_lat;
    // SAFETY: `rs_cons_regrid_uninit` initializes all `out_len` elements.
    unsafe {
        let py_out = PyArray::<f64, IxDyn>::new(py, IxDyn(&out_shape), false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_cons_regrid_uninit(
                    f_slice, lw_slice, aw_slice, outer_size, nsrc_lon, nsrc_lat, ntgt_lon,
                    ntgt_lat, out_uninit,
                );
            });
        }
        Ok(py_out.unbind())
    }
}

#[pyfunction]
fn bilinear_regrid<'py>(
    py: Python<'py>,
    field: PyReadonlyArray2<'py, f64>,
    src_lon: PyReadonlyArray1<'py, f64>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let f_arr = field.as_array();
    let slon = src_lon.as_slice()?;
    let slat = src_lat.as_slice()?;
    let tlon = tgt_lon.as_slice()?;
    let tlat = tgt_lat.as_slice()?;
    if f_arr.shape()[0] != slon.len() || f_arr.shape()[1] != slat.len() {
        return Err(PyValueError::new_err(
            "field shape must match source longitude/latitude lengths",
        ));
    }
    let f_contig = f_arr.as_standard_layout();
    let f_slice = f_contig
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("field must be contiguous"))?;
    let out_len = tlon.len() * tlat.len();
    // SAFETY: `rs_bilinear_regrid_nd_uninit` initializes all `out_len` elements when `Ok(())`.
    unsafe {
        let py_out = PyArray2::<f64>::new(py, [tlon.len(), tlat.len()], false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_bilinear_regrid_nd_uninit(f_slice, slon, slat, tlon, tlat, 1, out_uninit)
            })
            .map_err(PyValueError::new_err)?;
        }
        Ok(py_out.unbind())
    }
}

#[pyfunction]
fn bilinear_regrid_nd<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    src_lon: PyReadonlyArray1<'py, f64>,
    src_lat: PyReadonlyArray1<'py, f64>,
    tgt_lon: PyReadonlyArray1<'py, f64>,
    tgt_lat: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let f_arr = field.as_array();
    let ndim = f_arr.ndim();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "bilinear_regrid_nd expects field ndim >= 2 and four 1D coordinate arrays",
        ));
    }
    let slon = src_lon.as_slice()?;
    let slat = src_lat.as_slice()?;
    let tlon = tgt_lon.as_slice()?;
    let tlat = tgt_lat.as_slice()?;
    let f_shape = f_arr.shape();
    if f_shape[ndim - 2] != slon.len() || f_shape[ndim - 1] != slat.len() {
        return Err(PyValueError::new_err(
            "field shape must match source longitude/latitude lengths",
        ));
    }
    let outer_size: usize = f_shape[..ndim - 2].iter().product();
    let mut out_shape = f_shape[..ndim - 2].to_vec();
    out_shape.push(tlon.len());
    out_shape.push(tlat.len());

    let f_contig = f_arr.as_standard_layout();
    let f_slice = f_contig
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("field must be contiguous"))?;
    let out_len = outer_size * tlon.len() * tlat.len();
    // SAFETY: `rs_bilinear_regrid_nd_uninit` initializes all `out_len` elements when `Ok(())`.
    unsafe {
        let py_out = PyArray::<f64, IxDyn>::new(py, IxDyn(&out_shape), false);
        if out_len > 0 {
            let out_uninit =
                std::slice::from_raw_parts_mut(py_out.data() as *mut MaybeUninit<f64>, out_len);
            maybe_detach(py, out_len, || {
                rs_bilinear_regrid_nd_uninit(
                    f_slice, slon, slat, tlon, tlat, outer_size, out_uninit,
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
    let slon = src_lon.as_slice()?;
    let slat = src_lat.as_slice()?;
    let tlon = tgt_lon.as_slice()?;
    let tlat = tgt_lat.as_slice()?;
    let work = tlon.len() * tlat.len() * slon.len() * slat.len();
    let indices = maybe_detach(py, work, || rs_nearest_indices(slon, slat, tlon, tlat))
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
    let target_size = ntgt_lon_u * ntgt_lat_u;

    let np_mod = py.import("numpy")?;
    let field_c = np_mod.call_method1("ascontiguousarray", (field,))?;
    let field_arr = field_c.cast::<PyUntypedArray>()?;
    let shape = field_arr.shape();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "nearest_regrid_apply expects field ndim >= 2 and a 1D indices array",
        ));
    }
    let idx_slice = indices.as_slice()?;
    if idx_slice.len() != target_size {
        return Err(PyValueError::new_err(
            "nearest_regrid_apply indices length must match target longitude/latitude sizes",
        ));
    }

    let source_size = shape[ndim - 2] * shape[ndim - 1];
    let outer_size: usize = shape[..ndim - 2].iter().product();
    let mut out_dims = shape[..ndim - 2].to_vec();
    out_dims.push(ntgt_lon_u);
    out_dims.push(ntgt_lat_u);

    let out_shape_tuple = PyTuple::new(py, &out_dims)?;
    let out_obj = np_mod.call_method1("empty", (out_shape_tuple, field_arr.dtype()))?;
    let out_arr = out_obj.cast::<PyUntypedArray>()?;

    let itemsize = field_arr.dtype().itemsize();
    let src_bytes_len = outer_size * source_size * itemsize;
    let out_bytes_len = outer_size * target_size * itemsize;

    // SAFETY: `field_c` is C-contiguous (`ascontiguousarray`) and `out_obj` was freshly created with
    // identical dtype via `numpy.empty`, so both byte ranges are valid for the duration of this call.
    let (src_bytes, out_bytes) = unsafe {
        let src_ptr = (*field_arr.as_array_ptr()).fields.data as *const u8;
        let out_ptr = (*out_arr.as_array_ptr()).fields.data as *mut u8;
        (
            std::slice::from_raw_parts(src_ptr, src_bytes_len),
            std::slice::from_raw_parts_mut(out_ptr, out_bytes_len),
        )
    };

    maybe_detach(py, outer_size * target_size, || {
        nearest_regrid_apply_bytes(
            src_bytes,
            idx_slice,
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
