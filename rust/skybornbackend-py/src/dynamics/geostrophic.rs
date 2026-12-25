//! PyO3 bindings for `skyborn-dynamics::geostrophic` (`z2geouv`, `z2geouv_3d`, `z2geouv_4d`, `zuvnew`, `z2guv`).

use std::mem::MaybeUninit;

use numpy::ndarray::{ArrayView2, ArrayView3, ArrayView4, Ix2, Ix3, Ix4};
use numpy::{
    PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;
use skyborn_core::BackendFloat;
use skyborn_dynamics::geostrophic::{
    z2geouv_3d_uninit as rs_z2geouv_3d_uninit, z2geouv_4d_uninit as rs_z2geouv_4d_uninit,
    z2geouv_uninit as rs_z2geouv_uninit, z2guv_uninit as rs_z2guv_uninit,
    zuvnew_uninit as rs_zuvnew_uninit, GeostrophicGrid,
};

use crate::maybe_detach;

const GEOSTROPHIC_PAR_THRESHOLD: usize = 65_536;

enum F64Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().unwrap_or(&[]),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr64.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr64));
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

enum FloatInput<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatInput<'py> {
    fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>, expected_ndim: usize) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            if arr64.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "z must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F64(arr64));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            if arr32.ndim() != expected_ndim {
                return Err(PyValueError::new_err(format!(
                    "z must be a {expected_ndim}D array"
                )));
            }
            return Ok(Self::F32(arr32));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
        let arr64 = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| PyValueError::new_err(format!("z must be a {expected_ndim}D array")))?;
        if arr64.ndim() != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "z must be a {expected_ndim}D array"
            )));
        }
        Ok(Self::F64(arr64))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }
}

struct ParsedCall<'py> {
    z_obj: Bound<'py, PyAny>,
    zmsg: f64,
    glon_obj: Bound<'py, PyAny>,
    glat_obj: Bound<'py, PyAny>,
    iopt: i32,
    nlat: Option<isize>,
    mlon: Option<isize>,
    n3rd: Option<isize>,
    n4th: Option<isize>,
}

fn check_allowed_kwargs(kwargs: Option<&Bound<'_, PyDict>>, allowed: &[&str]) -> PyResult<()> {
    if let Some(kw) = kwargs {
        for (k, _) in kw.iter() {
            let key: String = k.extract()?;
            if !allowed.contains(&key.as_str()) {
                return Err(PyTypeError::new_err(format!(
                    "unexpected keyword argument '{key}'"
                )));
            }
        }
    }
    Ok(())
}

fn opt_kw_isize(kwargs: Option<&Bound<'_, PyDict>>, name: &str) -> PyResult<Option<isize>> {
    match kwargs {
        Some(kw) => match kw.get_item(name)? {
            Some(v) => Ok(Some(v.extract::<isize>()?)),
            None => Ok(None),
        },
        None => Ok(None),
    }
}

fn parse_call<'py>(
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
    ndim: usize,
) -> PyResult<ParsedCall<'py>> {
    let argc = args.len();
    let allowed: &[&str] = match ndim {
        2 => &["z", "zmsg", "glon", "glat", "iopt", "nlat", "mlon"],
        3 => &["z", "zmsg", "glon", "glat", "iopt", "nlat", "mlon", "n3rd"],
        4 => &[
            "z", "zmsg", "glon", "glat", "iopt", "nlat", "mlon", "n3rd", "n4th",
        ],
        _ => unreachable!(),
    };
    let legacy_argc = match ndim {
        2 => 7,
        3 => 8,
        4 => 9,
        _ => unreachable!(),
    };

    if argc == legacy_argc && kwargs.is_none_or(|k| k.is_empty()) {
        let z_obj = args.get_item(0)?;
        let nlat = Some(args.get_item(1)?.extract::<isize>()?);
        let mlon = Some(args.get_item(2)?.extract::<isize>()?);
        let (n3rd, n4th, idx_zmsg) = match ndim {
            2 => (None, None, 3),
            3 => (Some(args.get_item(3)?.extract::<isize>()?), None, 4),
            4 => (
                Some(args.get_item(3)?.extract::<isize>()?),
                Some(args.get_item(4)?.extract::<isize>()?),
                5,
            ),
            _ => unreachable!(),
        };
        let zmsg = args.get_item(idx_zmsg)?.extract::<f64>()?;
        let glon_obj = args.get_item(idx_zmsg + 1)?;
        let glat_obj = args.get_item(idx_zmsg + 2)?;
        let iopt = args.get_item(idx_zmsg + 3)?.extract::<i32>()?;
        return Ok(ParsedCall {
            z_obj,
            zmsg,
            glon_obj,
            glat_obj,
            iopt,
            nlat,
            mlon,
            n3rd,
            n4th,
        });
    }

    if argc > 5 {
        return Err(PyTypeError::new_err(match ndim {
            2 => "expected arguments (z, zmsg, glon, glat, iopt) or (z, nlat, mlon, zmsg, glon, glat, iopt)",
            3 => "expected arguments (z, zmsg, glon, glat, iopt) or (z, nlat, mlon, n3rd, zmsg, glon, glat, iopt)",
            _ => "expected arguments (z, zmsg, glon, glat, iopt) or (z, nlat, mlon, n3rd, n4th, zmsg, glon, glat, iopt)",
        }));
    }

    check_allowed_kwargs(kwargs, allowed)?;

    let get_arg = |pos: usize, name: &str| -> PyResult<Bound<'py, PyAny>> {
        if pos < argc {
            if let Some(kw) = kwargs {
                if kw.contains(name)? {
                    return Err(PyTypeError::new_err(format!(
                        "got multiple values for argument '{name}'"
                    )));
                }
            }
            return args.get_item(pos);
        }
        if let Some(kw) = kwargs {
            if let Some(val) = kw.get_item(name)? {
                return Ok(val);
            }
        }
        Err(PyTypeError::new_err(format!(
            "missing required keyword argument: '{name}'"
        )))
    };

    let z_obj = get_arg(0, "z")?;
    let zmsg = get_arg(1, "zmsg")?.extract::<f64>()?;
    let glon_obj = get_arg(2, "glon")?;
    let glat_obj = get_arg(3, "glat")?;
    let iopt = get_arg(4, "iopt")?.extract::<i32>()?;

    let nlat = opt_kw_isize(kwargs, "nlat")?;
    let mlon = opt_kw_isize(kwargs, "mlon")?;
    let n3rd = if ndim >= 3 {
        opt_kw_isize(kwargs, "n3rd")?
    } else {
        None
    };
    let n4th = if ndim >= 4 {
        opt_kw_isize(kwargs, "n4th")?
    } else {
        None
    };

    Ok(ParsedCall {
        z_obj,
        zmsg,
        glon_obj,
        glat_obj,
        iopt,
        nlat,
        mlon,
        n3rd,
        n4th,
    })
}

fn validate_opt_dim(opt: Option<isize>, actual: usize, name: &str, axis: usize) -> PyResult<()> {
    if let Some(v) = opt {
        if v < 0 || (v as usize) != actual {
            return Err(PyValueError::new_err(format!(
                "{name} does not match z.shape[{axis}]"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Mode2D {
    Auto,
    Flip,
    Direct,
}

type PyArray2Pair = (Py<PyArray2<f64>>, Py<PyArray2<f64>>);
type PyArray3Pair = (Py<PyArray3<f64>>, Py<PyArray3<f64>>);
type PyArray4Pair = (Py<PyArray4<f64>>, Py<PyArray4<f64>>);

#[allow(clippy::too_many_arguments)]
fn eval_2d_strided<T: BackendFloat>(
    py: Python<'_>,
    view: ArrayView2<'_, T>,
    glon: &[f64],
    glat: &[f64],
    zmsg: f64,
    iopt: i32,
    mode: Mode2D,
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
) -> PyResult<()> {
    let nlat = view.shape()[0];
    let mlon = view.shape()[1];
    let flip = match mode {
        Mode2D::Auto => {
            nlat >= 2 && glat[1].partial_cmp(&glat[0]) != Some(std::cmp::Ordering::Greater)
        }
        Mode2D::Flip => true,
        Mode2D::Direct => false,
    };
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip).map_err(PyValueError::new_err)?;
    maybe_detach(py, nlat * mlon, || {
        grid.eval_strided_uninit(|nl, ml| view[[nl, ml]].to_f64(), zmsg, ug, vg, true);
    });
    Ok(())
}

fn run_2d<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
    mode: Mode2D,
) -> PyResult<PyArray2Pair> {
    let parsed = parse_call(args, kwargs, 2)?;
    let z_in = FloatInput::extract(py, &parsed.z_obj, 2)?;
    let glon_seq = extract_1d_f64(py, &parsed.glon_obj, "glon must be a 1D array")?;
    let glat_seq = extract_1d_f64(py, &parsed.glat_obj, "glat must be a 1D array")?;

    let shape = z_in.shape();
    let (nlat, mlon) = (shape[0], shape[1]);
    validate_opt_dim(parsed.nlat, nlat, "nlat", 0)?;
    validate_opt_dim(parsed.mlon, mlon, "mlon", 1)?;

    let glon_s = glon_seq.as_slice();
    let glat_s = glat_seq.as_slice();
    if glon_s.len() != mlon {
        return Err(PyValueError::new_err(
            "glon length does not match z.shape[1]",
        ));
    }
    if glat_s.len() != nlat {
        return Err(PyValueError::new_err(
            "glat length does not match z.shape[0]",
        ));
    }

    let len = nlat
        .checked_mul(mlon)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order arrays of length `len`;
    // when `len > 0`, every element is initialized via `ug_raw`/`vg_raw` before returning.
    let (ug_arr, vg_arr) = unsafe {
        (
            PyArray2::<f64>::new(py, [nlat, mlon], true),
            PyArray2::<f64>::new(py, [nlat, mlon], true),
        )
    };
    if len == 0 {
        return Ok((ug_arr.unbind(), vg_arr.unbind()));
    }

    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order arrays of length `len`.
    let (ug_raw, vg_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ug_arr.data() as *mut MaybeUninit<f64>, len),
            std::slice::from_raw_parts_mut(vg_arr.data() as *mut MaybeUninit<f64>, len),
        )
    };

    match &z_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(z_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, len, || match mode {
                        Mode2D::Auto => rs_z2geouv_uninit(
                            z_s,
                            nlat,
                            mlon,
                            parsed.zmsg,
                            glon_s,
                            glat_s,
                            ug_raw,
                            vg_raw,
                            parsed.iopt,
                        ),
                        Mode2D::Flip => rs_zuvnew_uninit(
                            z_s,
                            nlat,
                            mlon,
                            parsed.zmsg,
                            glon_s,
                            glat_s,
                            ug_raw,
                            vg_raw,
                            parsed.iopt,
                        ),
                        Mode2D::Direct => rs_z2guv_uninit(
                            z_s,
                            nlat,
                            mlon,
                            parsed.zmsg,
                            glon_s,
                            glat_s,
                            ug_raw,
                            vg_raw,
                            parsed.iopt,
                        ),
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            if arr.is_c_contiguous() {
                if let Ok(z_c) = arr.as_slice() {
                    let flip = match mode {
                        Mode2D::Auto => {
                            nlat >= 2
                                && glat_s[1].partial_cmp(&glat_s[0])
                                    != Some(std::cmp::Ordering::Greater)
                        }
                        Mode2D::Flip => true,
                        Mode2D::Direct => false,
                    };
                    let grid = GeostrophicGrid::new(glon_s, glat_s, parsed.iopt, flip)
                        .map_err(PyValueError::new_err)?;
                    maybe_detach(py, len, || {
                        grid.eval_2d_c_order_uninit(z_c, parsed.zmsg, ug_raw, vg_raw);
                    });
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix2>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_2d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                mode,
                ug_raw,
                vg_raw,
            )?;
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix2>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_2d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                mode,
                ug_raw,
                vg_raw,
            )?;
        }
    }

    Ok((ug_arr.unbind(), vg_arr.unbind()))
}

#[allow(clippy::too_many_arguments)]
fn eval_3d_strided<T: BackendFloat>(
    py: Python<'_>,
    view: ArrayView3<'_, T>,
    glon: &[f64],
    glat: &[f64],
    zmsg: f64,
    iopt: i32,
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
) -> PyResult<()> {
    let (nlat, mlon, n3rd) = (view.shape()[0], view.shape()[1], view.shape()[2]);
    let slice_len = nlat * mlon;
    let total = slice_len * n3rd;
    let flip = nlat >= 2 && glat[1].partial_cmp(&glat[0]) != Some(std::cmp::Ordering::Greater);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip).map_err(PyValueError::new_err)?;

    maybe_detach(py, total, || {
        if n3rd == 1 {
            grid.eval_strided_uninit(|nl, ml| view[[nl, ml, 0]].to_f64(), zmsg, ug, vg, true);
        } else if total >= GEOSTROPHIC_PAR_THRESHOLD {
            let slices_per_chunk = (GEOSTROPHIC_PAR_THRESHOLD / slice_len.max(1)).max(1);
            let chunk_elems = slices_per_chunk * slice_len;
            ug.par_chunks_mut(chunk_elems)
                .zip(vg.par_chunks_mut(chunk_elems))
                .enumerate()
                .for_each(|(chunk_idx, (ug_chunk, vg_chunk))| {
                    let k_start = chunk_idx * slices_per_chunk;
                    for (local_k, (ugs, vgs)) in ug_chunk
                        .chunks_exact_mut(slice_len)
                        .zip(vg_chunk.chunks_exact_mut(slice_len))
                        .enumerate()
                    {
                        let k = k_start + local_k;
                        grid.eval_strided_uninit(
                            |nl, ml| view[[nl, ml, k]].to_f64(),
                            zmsg,
                            ugs,
                            vgs,
                            false,
                        );
                    }
                });
        } else {
            for (k, (ugs, vgs)) in ug
                .chunks_exact_mut(slice_len)
                .zip(vg.chunks_exact_mut(slice_len))
                .enumerate()
            {
                grid.eval_strided_uninit(
                    |nl, ml| view[[nl, ml, k]].to_f64(),
                    zmsg,
                    ugs,
                    vgs,
                    false,
                );
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_4d_strided<T: BackendFloat>(
    py: Python<'_>,
    view: ArrayView4<'_, T>,
    glon: &[f64],
    glat: &[f64],
    zmsg: f64,
    iopt: i32,
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
) -> PyResult<()> {
    let (nlat, mlon, n3rd, n4th) = (
        view.shape()[0],
        view.shape()[1],
        view.shape()[2],
        view.shape()[3],
    );
    let slice_len = nlat * mlon;
    let n_slices = n3rd * n4th;
    let total = slice_len * n_slices;
    let flip = nlat >= 2 && glat[1].partial_cmp(&glat[0]) != Some(std::cmp::Ordering::Greater);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip).map_err(PyValueError::new_err)?;

    maybe_detach(py, total, || {
        if n_slices == 1 {
            grid.eval_strided_uninit(|nl, ml| view[[nl, ml, 0, 0]].to_f64(), zmsg, ug, vg, true);
        } else if total >= GEOSTROPHIC_PAR_THRESHOLD {
            let slices_per_chunk = (GEOSTROPHIC_PAR_THRESHOLD / slice_len.max(1)).max(1);
            let chunk_elems = slices_per_chunk * slice_len;
            ug.par_chunks_mut(chunk_elems)
                .zip(vg.par_chunks_mut(chunk_elems))
                .enumerate()
                .for_each(|(chunk_idx, (ug_chunk, vg_chunk))| {
                    let s_start = chunk_idx * slices_per_chunk;
                    for (local_s, (ugs, vgs)) in ug_chunk
                        .chunks_exact_mut(slice_len)
                        .zip(vg_chunk.chunks_exact_mut(slice_len))
                        .enumerate()
                    {
                        let s = s_start + local_s;
                        let k = s % n3rd;
                        let t = s / n3rd;
                        grid.eval_strided_uninit(
                            |nl, ml| view[[nl, ml, k, t]].to_f64(),
                            zmsg,
                            ugs,
                            vgs,
                            false,
                        );
                    }
                });
        } else {
            for (s, (ugs, vgs)) in ug
                .chunks_exact_mut(slice_len)
                .zip(vg.chunks_exact_mut(slice_len))
                .enumerate()
            {
                let k = s % n3rd;
                let t = s / n3rd;
                grid.eval_strided_uninit(
                    |nl, ml| view[[nl, ml, k, t]].to_f64(),
                    zmsg,
                    ugs,
                    vgs,
                    false,
                );
            }
        }
    });
    Ok(())
}

/// Compute 2D geostrophic wind components `(ug, vg)` from geopotential height.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn z2geouv<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyArray2Pair> {
    run_2d(py, args, kwargs, Mode2D::Auto)
}

/// Compute 3D geostrophic wind components `(ug, vg)` from geopotential height.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn z2geouv_3d<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyArray3Pair> {
    let parsed = parse_call(args, kwargs, 3)?;
    let z_in = FloatInput::extract(py, &parsed.z_obj, 3)?;
    let glon_seq = extract_1d_f64(py, &parsed.glon_obj, "glon must be a 1D array")?;
    let glat_seq = extract_1d_f64(py, &parsed.glat_obj, "glat must be a 1D array")?;

    let shape = z_in.shape();
    let (nlat, mlon, n3rd) = (shape[0], shape[1], shape[2]);
    validate_opt_dim(parsed.nlat, nlat, "nlat", 0)?;
    validate_opt_dim(parsed.mlon, mlon, "mlon", 1)?;
    validate_opt_dim(parsed.n3rd, n3rd, "n3rd", 2)?;

    let glon_s = glon_seq.as_slice();
    let glat_s = glat_seq.as_slice();
    if glon_s.len() != mlon {
        return Err(PyValueError::new_err(
            "glon length does not match z.shape[1]",
        ));
    }
    if glat_s.len() != nlat {
        return Err(PyValueError::new_err(
            "glat length does not match z.shape[0]",
        ));
    }

    let len = nlat
        .checked_mul(mlon)
        .and_then(|v| v.checked_mul(n3rd))
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order arrays of length `len`;
    // when `len > 0`, every element is initialized via `ug_raw`/`vg_raw` before returning.
    let (ug_arr, vg_arr) = unsafe {
        (
            PyArray3::<f64>::new(py, [nlat, mlon, n3rd], true),
            PyArray3::<f64>::new(py, [nlat, mlon, n3rd], true),
        )
    };
    if len == 0 {
        return Ok((ug_arr.unbind(), vg_arr.unbind()));
    }

    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order 3D arrays of length `len`.
    let (ug_raw, vg_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ug_arr.data() as *mut MaybeUninit<f64>, len),
            std::slice::from_raw_parts_mut(vg_arr.data() as *mut MaybeUninit<f64>, len),
        )
    };

    match &z_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(z_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, len, || {
                        rs_z2geouv_3d_uninit(
                            z_s,
                            nlat,
                            mlon,
                            n3rd,
                            parsed.zmsg,
                            glon_s,
                            glat_s,
                            ug_raw,
                            vg_raw,
                            parsed.iopt,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            if arr.is_c_contiguous() {
                if let Ok(z_c) = arr.as_slice() {
                    let flip = nlat >= 2
                        && glat_s[1].partial_cmp(&glat_s[0]) != Some(std::cmp::Ordering::Greater);
                    let grid = GeostrophicGrid::new(glon_s, glat_s, parsed.iopt, flip)
                        .map_err(PyValueError::new_err)?;
                    maybe_detach(py, len, || {
                        grid.eval_3d_c_order_uninit(z_c, n3rd, parsed.zmsg, ug_raw, vg_raw);
                    });
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix3>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_3d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                ug_raw,
                vg_raw,
            )?;
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix3>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_3d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                ug_raw,
                vg_raw,
            )?;
        }
    }

    Ok((ug_arr.unbind(), vg_arr.unbind()))
}

/// Compute 4D geostrophic wind components `(ug, vg)` from geopotential height.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn z2geouv_4d<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyArray4Pair> {
    let parsed = parse_call(args, kwargs, 4)?;
    let z_in = FloatInput::extract(py, &parsed.z_obj, 4)?;
    let glon_seq = extract_1d_f64(py, &parsed.glon_obj, "glon must be a 1D array")?;
    let glat_seq = extract_1d_f64(py, &parsed.glat_obj, "glat must be a 1D array")?;

    let shape = z_in.shape();
    let (nlat, mlon, n3rd, n4th) = (shape[0], shape[1], shape[2], shape[3]);
    validate_opt_dim(parsed.nlat, nlat, "nlat", 0)?;
    validate_opt_dim(parsed.mlon, mlon, "mlon", 1)?;
    validate_opt_dim(parsed.n3rd, n3rd, "n3rd", 2)?;
    validate_opt_dim(parsed.n4th, n4th, "n4th", 3)?;

    let glon_s = glon_seq.as_slice();
    let glat_s = glat_seq.as_slice();
    if glon_s.len() != mlon {
        return Err(PyValueError::new_err(
            "glon length does not match z.shape[1]",
        ));
    }
    if glat_s.len() != nlat {
        return Err(PyValueError::new_err(
            "glat length does not match z.shape[0]",
        ));
    }

    let len = nlat
        .checked_mul(mlon)
        .and_then(|v| v.checked_mul(n3rd))
        .and_then(|v| v.checked_mul(n4th))
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order arrays of length `len`;
    // when `len > 0`, every element is initialized via `ug_raw`/`vg_raw` before returning.
    let (ug_arr, vg_arr) = unsafe {
        (
            PyArray4::<f64>::new(py, [nlat, mlon, n3rd, n4th], true),
            PyArray4::<f64>::new(py, [nlat, mlon, n3rd, n4th], true),
        )
    };
    if len == 0 {
        return Ok((ug_arr.unbind(), vg_arr.unbind()));
    }

    // SAFETY: `ug_arr` and `vg_arr` are freshly allocated F-order 4D arrays of length `len`.
    let (ug_raw, vg_raw) = unsafe {
        (
            std::slice::from_raw_parts_mut(ug_arr.data() as *mut MaybeUninit<f64>, len),
            std::slice::from_raw_parts_mut(vg_arr.data() as *mut MaybeUninit<f64>, len),
        )
    };

    match &z_in {
        FloatInput::F64(arr) => {
            if arr.is_fortran_contiguous() {
                if let Some(z_s) = arr.as_array().reversed_axes().to_slice() {
                    maybe_detach(py, len, || {
                        rs_z2geouv_4d_uninit(
                            z_s,
                            nlat,
                            mlon,
                            n3rd,
                            n4th,
                            parsed.zmsg,
                            glon_s,
                            glat_s,
                            ug_raw,
                            vg_raw,
                            parsed.iopt,
                        )
                    })
                    .map_err(PyValueError::new_err)?;
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            if arr.is_c_contiguous() {
                if let Ok(z_c) = arr.as_slice() {
                    let flip = nlat >= 2
                        && glat_s[1].partial_cmp(&glat_s[0]) != Some(std::cmp::Ordering::Greater);
                    let grid = GeostrophicGrid::new(glon_s, glat_s, parsed.iopt, flip)
                        .map_err(PyValueError::new_err)?;
                    maybe_detach(py, len, || {
                        grid.eval_4d_c_order_uninit(z_c, n3rd, n4th, parsed.zmsg, ug_raw, vg_raw);
                    });
                    return Ok((ug_arr.unbind(), vg_arr.unbind()));
                }
            }
            let view = arr
                .as_array()
                .into_dimensionality::<Ix4>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_4d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                ug_raw,
                vg_raw,
            )?;
        }
        FloatInput::F32(arr) => {
            let view = arr
                .as_array()
                .into_dimensionality::<Ix4>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            eval_4d_strided(
                py,
                view,
                glon_s,
                glat_s,
                parsed.zmsg,
                parsed.iopt,
                ug_raw,
                vg_raw,
            )?;
        }
    }

    Ok((ug_arr.unbind(), vg_arr.unbind()))
}

/// Reorder north-to-south latitude input before computing 2D geostrophic wind components.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn zuvnew<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyArray2Pair> {
    run_2d(py, args, kwargs, Mode2D::Flip)
}

/// Compute the low-level 2D geostrophic wind kernel directly without latitude reordering.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn z2guv<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyArray2Pair> {
    run_2d(py, args, kwargs, Mode2D::Direct)
}

/// Register the `geostrophic` submodule on `_backend_rs`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "geostrophic")?;
    m.add_function(wrap_pyfunction!(z2geouv, &m)?)?;
    m.add_function(wrap_pyfunction!(z2geouv_3d, &m)?)?;
    m.add_function(wrap_pyfunction!(z2geouv_4d, &m)?)?;
    m.add_function(wrap_pyfunction!(zuvnew, &m)?)?;
    m.add_function(wrap_pyfunction!(z2guv, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
