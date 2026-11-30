//! PyO3 bindings for `skyborn-interp::triple` (`grid2triple` and `triple2grid1`).

use std::borrow::Cow;

use numpy::{
    ndarray::{Array2, Ix2, ShapeBuilder},
    PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_interp::triple::{grid2triple as rs_grid2triple, triple2grid1 as rs_triple2grid1};

use crate::maybe_detach;

fn to_f64_dyn<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        return Ok(arr);
    }
    let np = py.import("numpy")?;
    let f64_dtype = np.getattr("float64")?;
    let arr_obj = np.call_method1("asarray", (obj, f64_dtype))?;
    arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()
}

fn to_contiguous_1d<'a>(arr: &'a PyReadonlyArrayDyn<'_, f64>) -> Cow<'a, [f64]> {
    if let Ok(sl) = arr.as_slice() {
        return Cow::Borrowed(sl);
    }
    Cow::Owned(arr.as_array().iter().copied().collect())
}

fn to_fortran_2d<'a>(arr: &'a PyReadonlyArrayDyn<'_, f64>) -> Cow<'a, [f64]> {
    if arr.is_fortran_contiguous() {
        if let Ok(sl) = arr.as_slice() {
            return Cow::Borrowed(sl);
        }
    }
    let v2 = arr
        .as_array()
        .into_dimensionality::<Ix2>()
        .expect("caller verified ndim == 2");
    let (mx, ny) = (v2.shape()[0], v2.shape()[1]);
    let mut out = Vec::with_capacity(mx * ny);
    for n in 0..ny {
        for m in 0..mx {
            out.push(v2[[m, n]]);
        }
    }
    Cow::Owned(out)
}

/// Pack a 2D rectilinear grid `(mx, ny)` into a Fortran-order `(mx * ny, 3)`
/// triple array and return `(d, ld)`.
#[pyfunction]
fn grid2triple<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    zmsg: f64,
) -> PyResult<(Py<PyArray2<f64>>, i32)> {
    let x_arr = to_f64_dyn(py, x)?;
    let y_arr = to_f64_dyn(py, y)?;
    let z_arr = to_f64_dyn(py, z)?;

    if x_arr.ndim() != 1 || y_arr.ndim() != 1 || z_arr.ndim() != 2 {
        return Err(PyValueError::new_err(
            "grid2triple expects x(1D), y(1D), z(2D)",
        ));
    }

    let mx = x_arr.shape()[0];
    let ny = y_arr.shape()[0];
    if z_arr.shape()[0] != mx || z_arr.shape()[1] != ny {
        return Err(PyValueError::new_err("z must have shape (mx, ny)"));
    }

    let xs = to_contiguous_1d(&x_arr);
    let ys = to_contiguous_1d(&y_arr);
    let zs = to_fortran_2d(&z_arr);
    let (x_sl, y_sl, z_sl): (&[f64], &[f64], &[f64]) = (&xs, &ys, &zs);

    let (d, ld) = maybe_detach(py, mx.saturating_mul(ny), || {
        rs_grid2triple(x_sl, y_sl, z_sl, zmsg)
    })
    .map_err(PyValueError::new_err)?;
    let ldmax = mx * ny;
    let nd_arr = Array2::from_shape_vec((ldmax, 3).f(), d)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((PyArray2::from_owned_array(py, nd_arr).unbind(), ld as i32))
}

/// Map an unstructured `(xi, yi, zi)` triple list onto a target rectilinear
/// grid `(gx, gy)` using nearest-point assignment.
#[pyfunction]
#[pyo3(signature = (xi, yi, zi, gx, gy, zmsg=None, domain=None, method=None, distmx=None))]
#[allow(clippy::too_many_arguments)]
fn triple2grid1<'py>(
    py: Python<'py>,
    xi: &Bound<'py, PyAny>,
    yi: &Bound<'py, PyAny>,
    zi: &Bound<'py, PyAny>,
    gx: &Bound<'py, PyAny>,
    gy: &Bound<'py, PyAny>,
    zmsg: Option<f64>,
    domain: Option<f64>,
    method: Option<i32>,
    distmx: Option<f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let xi_arr = to_f64_dyn(py, xi)?;
    let yi_arr = to_f64_dyn(py, yi)?;
    let zi_arr = to_f64_dyn(py, zi)?;
    let gx_arr = to_f64_dyn(py, gx)?;
    let gy_arr = to_f64_dyn(py, gy)?;

    if xi_arr.ndim() != 1
        || yi_arr.ndim() != 1
        || zi_arr.ndim() != 1
        || gx_arr.ndim() != 1
        || gy_arr.ndim() != 1
    {
        return Err(PyValueError::new_err(
            "triple2grid1 expects 1D xi, yi, zi, gx, and gy arrays",
        ));
    }

    let kz = xi_arr.shape()[0];
    if yi_arr.shape()[0] != kz || zi_arr.shape()[0] != kz {
        return Err(PyValueError::new_err(
            "xi, yi, and zi must have the same length",
        ));
    }

    let mx = gx_arr.shape()[0];
    let ny = gy_arr.shape()[0];

    let xis = to_contiguous_1d(&xi_arr);
    let yis = to_contiguous_1d(&yi_arr);
    let zis = to_contiguous_1d(&zi_arr);
    let gxs = to_contiguous_1d(&gx_arr);
    let gys = to_contiguous_1d(&gy_arr);
    let (xi_sl, yi_sl, zi_sl, gx_sl, gy_sl): (&[f64], &[f64], &[f64], &[f64], &[f64]) =
        (&xis, &yis, &zis, &gxs, &gys);

    let zmsg_val = zmsg.unwrap_or(-99.0);
    let domain_val = domain.unwrap_or(1.0);
    let method_val = method.unwrap_or(1);
    let distmx_val = distmx.unwrap_or(1.0e20);

    let (grid, ier) = maybe_detach(py, kz.saturating_add(mx.saturating_mul(ny)), || {
        rs_triple2grid1(
            xi_sl,
            yi_sl,
            zi_sl,
            zmsg_val,
            gx_sl,
            gy_sl,
            domain_val,
            0,
            method_val,
            distmx_val,
        )
    })
    .map_err(PyValueError::new_err)?;

    if ier != 0 && ier != -1 && ier != -11 {
        return Err(PyRuntimeError::new_err(format!(
            "triple2grid1 backend returned ier={ier}"
        )));
    }

    let nd_arr = Array2::from_shape_vec((mx, ny).f(), grid)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, nd_arr).unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "triple")?;
    m.add_function(wrap_pyfunction!(grid2triple, &m)?)?;
    m.add_function(wrap_pyfunction!(triple2grid1, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
