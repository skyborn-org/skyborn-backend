//! PyO3 bindings for `skyborn-interp::triple` (`grid2triple` and `triple2grid1`).

use std::mem::MaybeUninit;

use numpy::{
    ndarray::Ix2, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;
use skyborn_interp::triple::{
    grid2triple_c_in_into_uninit as rs_grid2triple_c_in_into_uninit,
    grid2triple_into_uninit as rs_grid2triple_into_uninit,
    triple2grid1_batch_into_uninit as rs_triple2grid1_batch_into_uninit,
    triple2grid1_into_uninit as rs_triple2grid1_into_uninit, GRID2TRIPLE_PAR_THRESHOLD,
    TRIPLE_TRIG_PAR_THRESHOLD,
};

use crate::maybe_detach;

enum F64Seq<'py> {
    Readonly1 {
        _arr: PyReadonlyArray1<'py, f64>,
        ptr: *const f64,
        len: usize,
    },
    ReadonlyDyn {
        _arr: PyReadonlyArrayDyn<'py, f64>,
        ptr: *const f64,
        len: usize,
    },
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline(always)]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Readonly1 { ptr, len, .. } | Self::ReadonlyDyn { ptr, len, .. } => {
                // SAFETY: `ptr` and `len` come from `_arr.as_slice()`, kept alive by `self`.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn into_owned_vec(self) -> Vec<f64> {
        match self {
            Self::Owned(v) => v,
            other => other.as_slice().to_vec(),
        }
    }
}

fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    err_msg: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr1) = obj.cast::<PyArray1<f64>>() {
        let ro = arr1.readonly();
        if let Ok(sl) = ro.as_slice() {
            let (ptr, len) = (sl.as_ptr(), sl.len());
            return Ok(F64Seq::Readonly1 { _arr: ro, ptr, len });
        }
        return Ok(F64Seq::Owned(ro.as_array().iter().copied().collect()));
    }
    if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if let Ok(sl) = arr1.as_slice() {
            let (ptr, len) = (sl.as_ptr(), sl.len());
            return Ok(F64Seq::Readonly1 {
                _arr: arr1,
                ptr,
                len,
            });
        }
        return Ok(F64Seq::Owned(arr1.as_array().iter().copied().collect()));
    }
    let arr = to_f64_dyn(py, obj)?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(err_msg.to_string()));
    }
    if let Ok(sl) = arr.as_slice() {
        let (ptr, len) = (sl.as_ptr(), sl.len());
        return Ok(F64Seq::ReadonlyDyn {
            _arr: arr,
            ptr,
            len,
        });
    }
    Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()))
}

fn to_f64_dyn<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        return Ok(arr);
    }
    let np = py.import("numpy")?;
    let f64_dtype = np.getattr("float64")?;
    let arr_obj = np.call_method1("asarray", (obj, f64_dtype))?;
    arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()
}

enum F64MatF<'py> {
    Borrowed2D(PyReadonlyArray2<'py, f64>, usize, usize),
    BorrowedDyn(PyReadonlyArrayDyn<'py, f64>, usize, usize),
    Owned(Vec<f64>, usize, usize),
}

impl<'py> F64MatF<'py> {
    #[inline(always)]
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Borrowed2D(_, mx, ny) | Self::BorrowedDyn(_, mx, ny) | Self::Owned(_, mx, ny) => {
                (*mx, *ny)
            }
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed2D(a, _, _) => a.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::BorrowedDyn(a, _, _) => a.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::Owned(v, _, _) => v.as_slice(),
        }
    }

    fn into_owned_vec(self) -> Vec<f64> {
        match self {
            Self::Owned(v, _, _) => v,
            other => other.as_slice().to_vec(),
        }
    }
}

fn transpose_c_to_f(src: &[f64], mx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; mx * ny];
    const TILE: usize = 16;
    for m0 in (0..mx).step_by(TILE) {
        let m1 = (m0 + TILE).min(mx);
        for n0 in (0..ny).step_by(TILE) {
            let n1 = (n0 + TILE).min(ny);
            for m in m0..m1 {
                for n in n0..n1 {
                    out[n * mx + m] = src[m * ny + n];
                }
            }
        }
    }
    out
}

fn extract_2d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    err_msg: &str,
) -> PyResult<F64MatF<'py>> {
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let (mx, ny) = (arr2.shape()[0], arr2.shape()[1]);
        if arr2.is_fortran_contiguous() && arr2.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64MatF::Borrowed2D(arr2, mx, ny));
        }
        if arr2.is_c_contiguous() {
            if let Ok(c_sl) = arr2.as_slice() {
                return Ok(F64MatF::Owned(transpose_c_to_f(c_sl, mx, ny), mx, ny));
            }
        }
        let v2 = arr2.as_array();
        let mut out = Vec::with_capacity(mx * ny);
        for n in 0..ny {
            for m in 0..mx {
                out.push(v2[[m, n]]);
            }
        }
        return Ok(F64MatF::Owned(out, mx, ny));
    }
    let arr = to_f64_dyn(py, obj)?;
    if arr.ndim() != 2 {
        return Err(PyValueError::new_err(err_msg.to_string()));
    }
    let (mx, ny) = (arr.shape()[0], arr.shape()[1]);
    if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
        return Ok(F64MatF::BorrowedDyn(arr, mx, ny));
    }
    let v2 = arr
        .as_array()
        .into_dimensionality::<Ix2>()
        .map_err(|_| PyValueError::new_err(err_msg.to_string()))?;
    let mut out = Vec::with_capacity(mx * ny);
    for n in 0..ny {
        for m in 0..mx {
            out.push(v2[[m, n]]);
        }
    }
    Ok(F64MatF::Owned(out, mx, ny))
}

enum Grid2TripleZ<'py> {
    BorrowedF(PyReadonlyArray2<'py, f64>),
    BorrowedC(PyReadonlyArray2<'py, f64>),
    MatF(F64MatF<'py>),
}

impl<'py> Grid2TripleZ<'py> {
    #[inline(always)]
    fn is_fortran(&self) -> bool {
        matches!(self, Self::BorrowedF(_) | Self::MatF(_))
    }

    #[inline(always)]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::BorrowedF(a) => a.as_array().reversed_axes().to_slice().unwrap_or(&[]),
            Self::BorrowedC(a) => a.as_slice().unwrap_or(&[]),
            Self::MatF(m) => m.as_slice(),
        }
    }

    fn into_owned_vec(self) -> Vec<f64> {
        match self {
            Self::MatF(m) => m.into_owned_vec(),
            other => other.as_slice().to_vec(),
        }
    }
}

fn grid2triple_exec<'py>(
    py: Python<'py>,
    xs: F64Seq<'py>,
    ys: F64Seq<'py>,
    zs: Grid2TripleZ<'py>,
    mx: usize,
    ny: usize,
    zmsg: f64,
) -> PyResult<(Py<PyArray2<f64>>, i32)> {
    let ldmax = mx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("grid2triple grid dimensions overflow"))?;
    let total_out = ldmax
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("grid2triple output dimensions overflow"))?;

    let out_arr = PyArray2::<f64>::zeros(py, [ldmax, 3], true);
    let ld = if total_out > 0 {
        // SAFETY: `out_arr` is uniquely owned with `total_out` zero-initialized `f64` elements,
        // and `MaybeUninit<f64>` has the same size and alignment as `f64`.
        let out_raw = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
        };
        if ldmax >= GRID2TRIPLE_PAR_THRESHOLD {
            let is_f = zs.is_fortran();
            let x_owned = xs.into_owned_vec();
            let y_owned = ys.into_owned_vec();
            let z_owned = zs.into_owned_vec();
            maybe_detach(py, ldmax, || {
                if is_f {
                    rs_grid2triple_into_uninit(&x_owned, &y_owned, &z_owned, zmsg, out_raw)
                } else {
                    rs_grid2triple_c_in_into_uninit(&x_owned, &y_owned, &z_owned, zmsg, out_raw)
                }
            })
        } else {
            let x_sl = xs.as_slice();
            let y_sl = ys.as_slice();
            let z_sl = zs.as_slice();
            if zs.is_fortran() {
                rs_grid2triple_into_uninit(x_sl, y_sl, z_sl, zmsg, out_raw)
            } else {
                rs_grid2triple_c_in_into_uninit(x_sl, y_sl, z_sl, zmsg, out_raw)
            }
        }
        .map_err(PyValueError::new_err)?
    } else {
        let mut empty: [MaybeUninit<f64>; 0] = [];
        rs_grid2triple_into_uninit(
            xs.as_slice(),
            ys.as_slice(),
            zs.as_slice(),
            zmsg,
            &mut empty,
        )
        .map_err(PyValueError::new_err)?
    };
    Ok((out_arr.unbind(), ld as i32))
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
    let err_msg = "grid2triple expects x(1D), y(1D), z(2D)";
    let xs = extract_1d_f64(py, x, err_msg)?;
    let ys = extract_1d_f64(py, y, err_msg)?;
    let x_len = xs.as_slice().len();
    let y_len = ys.as_slice().len();

    // Fast path for contiguous f64 2D input (F-order -> direct; C-order -> streamed without transpose alloc).
    if let Ok(arr2) = z.extract::<PyReadonlyArray2<'py, f64>>() {
        let shape = arr2.shape();
        let (mx, ny) = (shape[0], shape[1]);
        if x_len != mx || y_len != ny {
            return Err(PyValueError::new_err("z must have shape (mx, ny)"));
        }
        if arr2.is_fortran_contiguous() && arr2.as_array().reversed_axes().to_slice().is_some() {
            return grid2triple_exec(py, xs, ys, Grid2TripleZ::BorrowedF(arr2), mx, ny, zmsg);
        }
        if arr2.is_c_contiguous() && arr2.as_slice().is_ok() {
            return grid2triple_exec(py, xs, ys, Grid2TripleZ::BorrowedC(arr2), mx, ny, zmsg);
        }
    }

    let zs = extract_2d_f(py, z, err_msg)?;
    let (mx, ny) = zs.shape();
    if x_len != mx || y_len != ny {
        return Err(PyValueError::new_err("z must have shape (mx, ny)"));
    }
    grid2triple_exec(py, xs, ys, Grid2TripleZ::MatF(zs), mx, ny, zmsg)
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
    let err_msg = "triple2grid1 expects 1D xi, yi, zi, gx, and gy arrays";
    let xis = extract_1d_f64(py, xi, err_msg)?;
    let yis = extract_1d_f64(py, yi, err_msg)?;
    let zis = extract_1d_f64(py, zi, err_msg)?;
    let gxs = extract_1d_f64(py, gx, err_msg)?;
    let gys = extract_1d_f64(py, gy, err_msg)?;

    let xi_sl = xis.as_slice();
    let yi_sl = yis.as_slice();
    let zi_sl = zis.as_slice();
    let gx_sl = gxs.as_slice();
    let gy_sl = gys.as_slice();

    let kz = xi_sl.len();
    if yi_sl.len() != kz || zi_sl.len() != kz {
        return Err(PyValueError::new_err(
            "xi, yi, and zi must have the same length",
        ));
    }

    let mx = gx_sl.len();
    let ny = gy_sl.len();

    let zmsg_val = zmsg.unwrap_or(-99.0);
    let domain_val = domain.unwrap_or(1.0);
    let method_val = method.unwrap_or(1);
    let distmx_val = distmx.unwrap_or(1.0e20);

    let total_out = mx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("triple2grid1 grid dimensions overflow"))?;
    // SAFETY: `rs_triple2grid1_into_uninit` initializes all `mx * ny` elements when `Ok(...)`.
    let out_arr = unsafe { PyArray2::<f64>::new(py, [mx, ny], true) };
    let detach_work =
        if (method_val != 0 && kz >= TRIPLE_TRIG_PAR_THRESHOLD) || kz >= PAR_WORK_THRESHOLD {
            PAR_WORK_THRESHOLD
        } else {
            0
        };

    let ier = if total_out > 0 {
        // SAFETY: `out_arr` has `total_out` elements and `rs_triple2grid1_into_uninit` initializes all of them.
        let out_raw = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
        };
        maybe_detach(py, detach_work, || {
            rs_triple2grid1_into_uninit(
                xi_sl, yi_sl, zi_sl, zmsg_val, gx_sl, gy_sl, domain_val, 0, method_val, distmx_val,
                out_raw,
            )
        })
        .map_err(PyValueError::new_err)?
    } else {
        let mut empty: [MaybeUninit<f64>; 0] = [];
        rs_triple2grid1_into_uninit(
            xi_sl, yi_sl, zi_sl, zmsg_val, gx_sl, gy_sl, domain_val, 0, method_val, distmx_val,
            &mut empty,
        )
        .map_err(PyValueError::new_err)?
    };

    if ier != 0 && ier != -1 && ier != -11 {
        return Err(PyRuntimeError::new_err(format!(
            "triple2grid1 backend returned ier={ier}"
        )));
    }

    Ok(out_arr.unbind())
}

/// Batched `triple2grid1`: maps `(nbatch, kz)` slices sharing `(xi, yi, gx, gy)`
/// onto a C-order `(nbatch, mx, ny)` output array in one FFI call.
#[pyfunction]
#[pyo3(signature = (xi, yi, zi, gx, gy, zmsg=None, domain=None, method=None, distmx=None))]
#[allow(clippy::too_many_arguments)]
fn triple2grid1_batch<'py>(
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
) -> PyResult<Py<PyArray3<f64>>> {
    let err_msg = "triple2grid1_batch expects 1D xi, yi, gx, gy and 2D (nbatch, kz) zi";
    let xis = extract_1d_f64(py, xi, err_msg)?;
    let yis = extract_1d_f64(py, yi, err_msg)?;
    let gxs = extract_1d_f64(py, gx, err_msg)?;
    let gys = extract_1d_f64(py, gy, err_msg)?;

    let xi_sl = xis.as_slice();
    let yi_sl = yis.as_slice();
    let gx_sl = gxs.as_slice();
    let gy_sl = gys.as_slice();

    let kz = xi_sl.len();
    if yi_sl.len() != kz {
        return Err(PyValueError::new_err("xi and yi must have the same length"));
    }

    let zi_arr = to_f64_dyn(py, zi)?;
    if zi_arr.ndim() != 2 {
        return Err(PyValueError::new_err(
            "zi must be a 2D array with shape (nbatch, kz)",
        ));
    }
    let nbatch = zi_arr.shape()[0];
    if zi_arr.shape()[1] != kz {
        return Err(PyValueError::new_err(
            "zi.shape[1] must match len(xi) and len(yi)",
        ));
    }
    let zi_own: Vec<f64>;
    let zi_sl: &[f64] = if let Ok(sl) = zi_arr.as_slice() {
        sl
    } else {
        zi_own = zi_arr.as_array().iter().copied().collect();
        &zi_own
    };

    let mx = gx_sl.len();
    let ny = gy_sl.len();
    let zmsg_val = zmsg.unwrap_or(-99.0);
    let domain_val = domain.unwrap_or(1.0);
    let method_val = method.unwrap_or(1);
    let distmx_val = distmx.unwrap_or(1.0e20);

    let plane = mx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("triple2grid1_batch grid dimensions overflow"))?;
    let total_out = nbatch
        .checked_mul(plane)
        .ok_or_else(|| PyValueError::new_err("triple2grid1_batch output dimensions overflow"))?;
    // SAFETY: `rs_triple2grid1_batch_into_uninit` writes every element of `out_arr`.
    let out_arr = unsafe { PyArray3::<f64>::new(py, [nbatch, mx, ny], false) };
    if total_out > 0 {
        // SAFETY: `out_arr` has `total_out` elements and `rs_triple2grid1_batch_into_uninit` initializes all of them.
        let out_raw = unsafe {
            std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, total_out)
        };
        let detach_work = if (method_val != 0 && nbatch * kz >= TRIPLE_TRIG_PAR_THRESHOLD)
            || nbatch * kz >= PAR_WORK_THRESHOLD
            || total_out >= PAR_WORK_THRESHOLD
        {
            PAR_WORK_THRESHOLD
        } else {
            0
        };
        maybe_detach(py, detach_work, || {
            rs_triple2grid1_batch_into_uninit(
                xi_sl, yi_sl, zi_sl, nbatch, zmsg_val, gx_sl, gy_sl, domain_val, 0, method_val,
                distmx_val, out_raw,
            )
        })
        .map_err(PyValueError::new_err)?;
    }
    Ok(out_arr.unbind())
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "triple")?;
    m.add_function(wrap_pyfunction!(grid2triple, &m)?)?;
    m.add_function(wrap_pyfunction!(triple2grid1, &m)?)?;
    m.add_function(wrap_pyfunction!(triple2grid1_batch, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
