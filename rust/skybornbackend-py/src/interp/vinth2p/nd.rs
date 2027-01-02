//! Modern zero-transpose ND `vinth2p` PyO3 bindings.

use std::mem::MaybeUninit;

use numpy::ndarray::IxDyn;
use numpy::{
    PyArray, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_interp::vinth2p::{
    delta_pressure_hybrid_nd as rs_delta_pressure_hybrid_nd,
    delta_pressure_hybrid_nd_uninit as rs_delta_pressure_hybrid_nd_uninit,
    geopotential_height_hybrid_nd as rs_geopotential_height_hybrid_nd,
    geopotential_height_hybrid_nd_uninit as rs_geopotential_height_hybrid_nd_uninit,
    hybrid_hydrostatic_nd_uninit as rs_hybrid_hydrostatic_nd_uninit,
    interp_hybrid_to_pressure_nd as rs_interp_hybrid_to_pressure_nd,
    interp_hybrid_to_pressure_nd_uninit as rs_interp_hybrid_to_pressure_nd_uninit,
    interp_hybrid_to_pressure_reduce_nd_uninit as rs_interp_hybrid_to_pressure_reduce_nd_uninit,
    FloatSlice, ReductionKind,
};

use crate::array_utils::{
    checked_mul_dims, checked_mul_dims3, checked_shape_product, copy_iter_to_vec,
    extract_f64_1d_named as extract_f64_1d, normalize_axis, try_vec_filled_py,
    try_vec_with_capacity_py,
};
use crate::maybe_detach;

// ============================================================================
// Modern ND Input / Output Helpers
// ============================================================================

enum ContigNdFloat<'py> {
    BorrowedF32(PyReadonlyArrayDyn<'py, f32>, Vec<usize>),
    OwnedF32(Vec<f32>, Vec<usize>),
    BorrowedF64(PyReadonlyArrayDyn<'py, f64>, Vec<usize>),
    OwnedF64(Vec<f64>, Vec<usize>),
}

impl<'py> ContigNdFloat<'py> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::BorrowedF32(_, s)
            | Self::OwnedF32(_, s)
            | Self::BorrowedF64(_, s)
            | Self::OwnedF64(_, s) => s.as_slice(),
        }
    }

    fn is_f64(&self) -> bool {
        matches!(self, Self::BorrowedF64(_, _) | Self::OwnedF64(_, _))
    }

    fn as_float_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::BorrowedF32(a, _) => FloatSlice::F32(a.as_slice().unwrap_or(&[])),
            Self::OwnedF32(v, _) => FloatSlice::F32(v.as_slice()),
            Self::BorrowedF64(a, _) => FloatSlice::F64(a.as_slice().unwrap_or(&[])),
            Self::OwnedF64(v, _) => FloatSlice::F64(v.as_slice()),
        }
    }

    fn to_f64_vec(&self) -> PyResult<Vec<f64>> {
        match self {
            Self::BorrowedF32(a, _) => {
                let sl = a.as_slice().unwrap_or(&[]);
                copy_iter_to_vec(sl.iter().map(|&v| v as f64), sl.len(), "vinth2p to_f64_vec")
            }
            Self::OwnedF32(v, _) => {
                copy_iter_to_vec(v.iter().map(|&x| x as f64), v.len(), "vinth2p to_f64_vec")
            }
            Self::BorrowedF64(a, _) => {
                let sl = a.as_slice().unwrap_or(&[]);
                copy_iter_to_vec(sl.iter().copied(), sl.len(), "vinth2p to_f64_vec")
            }
            Self::OwnedF64(v, _) => {
                copy_iter_to_vec(v.iter().copied(), v.len(), "vinth2p to_f64_vec")
            }
        }
    }
}

fn extract_contig_nd_float<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<ContigNdFloat<'py>> {
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        let shape = arr32.shape().to_vec();
        if arr32.is_c_contiguous() && arr32.as_slice().is_ok() {
            return Ok(ContigNdFloat::BorrowedF32(arr32, shape));
        }
        let len = checked_shape_product(&shape, "extract_contig_nd_float")?;
        let view = arr32.as_array();
        let buf = copy_iter_to_vec(view.iter().copied(), len, "extract_contig_nd_float")?;
        return Ok(ContigNdFloat::OwnedF32(buf, shape));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let shape = arr64.shape().to_vec();
        if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
            return Ok(ContigNdFloat::BorrowedF64(arr64, shape));
        }
        let len = checked_shape_product(&shape, "extract_contig_nd_float")?;
        let view = arr64.as_array();
        let buf = copy_iter_to_vec(view.iter().copied(), len, "extract_contig_nd_float")?;
        return Ok(ContigNdFloat::OwnedF64(buf, shape));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("ascontiguousarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
    let shape = arr64.shape().to_vec();
    let sl = arr64.as_slice()?;
    let buf = copy_iter_to_vec(sl.iter().copied(), sl.len(), "extract_contig_nd_float")?;
    Ok(ContigNdFloat::OwnedF64(buf, shape))
}

enum AlignedFloat<'py> {
    BorrowedF32(PyReadonlyArrayDyn<'py, f32>),
    OwnedF32(Vec<f32>),
    BorrowedF64(PyReadonlyArrayDyn<'py, f64>),
    OwnedF64(Vec<f64>),
}

impl<'py> AlignedFloat<'py> {
    fn as_float_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::BorrowedF32(a) => FloatSlice::F32(a.as_slice().unwrap_or(&[])),
            Self::OwnedF32(v) => FloatSlice::F32(v.as_slice()),
            Self::BorrowedF64(a) => FloatSlice::F64(a.as_slice().unwrap_or(&[])),
            Self::OwnedF64(v) => FloatSlice::F64(v.as_slice()),
        }
    }
}

fn squeeze_match(src: &[usize], dst: &[usize]) -> bool {
    let mut i = 0usize;
    let mut j = 0usize;
    loop {
        while i < src.len() && src[i] == 1 {
            i += 1;
        }
        while j < dst.len() && dst[j] == 1 {
            j += 1;
        }
        if i == src.len() || j == dst.len() {
            return i == src.len() && j == dst.len();
        }
        if src[i] != dst[j] {
            return false;
        }
        i += 1;
        j += 1;
    }
}

fn align_to_lead_shape<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    lead_shape: &[usize],
    name: &str,
) -> PyResult<AlignedFloat<'py>> {
    let raw = extract_contig_nd_float(py, obj)?;
    let src_shape = raw.shape().to_vec();

    // Exact match or squeezed 1-dim match (e.g., (lat, lon) -> (lat, lon, 1)): zero-copy.
    if src_shape == lead_shape || squeeze_match(&src_shape, lead_shape) {
        return Ok(match raw {
            ContigNdFloat::BorrowedF32(a, _) => AlignedFloat::BorrowedF32(a),
            ContigNdFloat::OwnedF32(v, _) => AlignedFloat::OwnedF32(v),
            ContigNdFloat::BorrowedF64(a, _) => AlignedFloat::BorrowedF64(a),
            ContigNdFloat::OwnedF64(v, _) => AlignedFloat::OwnedF64(v),
        });
    }

    // Standard NumPy right-aligned broadcasting.
    let target_len = checked_shape_product(lead_shape, name)?;
    let target_ix = IxDyn(lead_shape);
    match &raw {
        ContigNdFloat::BorrowedF32(a, _) => {
            if let Some(bcast) = a.as_array().broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF32(copy_iter_to_vec(
                    bcast.iter().copied(),
                    target_len,
                    name,
                )?));
            }
        }
        ContigNdFloat::OwnedF32(v, s) => {
            let view = numpy::ndarray::ArrayViewD::from_shape(IxDyn(s), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if let Some(bcast) = view.broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF32(copy_iter_to_vec(
                    bcast.iter().copied(),
                    target_len,
                    name,
                )?));
            }
        }
        ContigNdFloat::BorrowedF64(a, _) => {
            if let Some(bcast) = a.as_array().broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF64(copy_iter_to_vec(
                    bcast.iter().copied(),
                    target_len,
                    name,
                )?));
            }
        }
        ContigNdFloat::OwnedF64(v, s) => {
            let view = numpy::ndarray::ArrayViewD::from_shape(IxDyn(s), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if let Some(bcast) = view.broadcast(target_ix) {
                return Ok(AlignedFloat::OwnedF64(copy_iter_to_vec(
                    bcast.iter().copied(),
                    target_len,
                    name,
                )?));
            }
        }
    }

    // Prefix match (e.g., 2D surface field `(lat, lon)` -> 3D `(lat, lon, time)`).
    if src_shape.len() < lead_shape.len() && src_shape.as_slice() == &lead_shape[..src_shape.len()]
    {
        let tail_prod = checked_shape_product(&lead_shape[src_shape.len()..], name)?;
        return Ok(match raw.as_float_slice() {
            FloatSlice::F32(s) => {
                let total = checked_mul_dims(s.len(), tail_prod, name)?;
                let mut out = try_vec_with_capacity_py(total, name)?;
                for &v in s {
                    out.resize(out.len() + tail_prod, v);
                }
                AlignedFloat::OwnedF32(out)
            }
            FloatSlice::F64(s) => {
                let total = checked_mul_dims(s.len(), tail_prod, name)?;
                let mut out = try_vec_with_capacity_py(total, name)?;
                for &v in s {
                    out.resize(out.len() + tail_prod, v);
                }
                AlignedFloat::OwnedF64(out)
            }
        });
    }

    Err(PyValueError::new_err(format!(
        "{name} shape {:?} is not compatible with column grid shape {:?}",
        src_shape, lead_shape
    )))
}

fn with_out_buffer<'py, F32, F64>(
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
    f32_fn: F32,
    f64_fn: F64,
) -> PyResult<()>
where
    F32: FnOnce(&mut [f32]) -> PyResult<()>,
    F64: FnOnce(&mut [f64]) -> PyResult<()>,
{
    let out_len = checked_shape_product(expected_shape, "with_out_buffer")?;
    if let Ok(mut arr32) = out_obj.extract::<PyReadwriteArrayDyn<'py, f32>>() {
        if arr32.shape() != expected_shape {
            return Err(PyValueError::new_err(format!(
                "out shape {:?} does not match expected shape {:?}",
                arr32.shape(),
                expected_shape
            )));
        }
        if arr32.is_c_contiguous() {
            if let Ok(slice) = arr32.as_slice_mut() {
                return f32_fn(slice);
            }
        }
        let mut tmp = try_vec_filled_py(0.0_f32, out_len, "with_out_buffer")?;
        f32_fn(&mut tmp)?;
        let mut view = arr32.as_array_mut();
        for (dst, &src) in view.iter_mut().zip(tmp.iter()) {
            *dst = src;
        }
        return Ok(());
    }
    if let Ok(mut arr64) = out_obj.extract::<PyReadwriteArrayDyn<'py, f64>>() {
        if arr64.shape() != expected_shape {
            return Err(PyValueError::new_err(format!(
                "out shape {:?} does not match expected shape {:?}",
                arr64.shape(),
                expected_shape
            )));
        }
        if arr64.is_c_contiguous() {
            if let Ok(slice) = arr64.as_slice_mut() {
                return f64_fn(slice);
            }
        }
        let mut tmp = try_vec_filled_py(0.0_f64, out_len, "with_out_buffer")?;
        f64_fn(&mut tmp)?;
        let mut view = arr64.as_array_mut();
        for (dst, &src) in view.iter_mut().zip(tmp.iter()) {
            *dst = src;
        }
        return Ok(());
    }
    Err(PyValueError::new_err(
        "out must be a writable float32 or float64 NumPy array",
    ))
}

/// Allocate a fresh C-order `PyArray<T, IxDyn>` without zero-fill and initialize every element via `f`.
///
/// # Safety
/// `f` must initialize all `shape.iter().product()` elements whenever it returns `Ok(())`.
unsafe fn alloc_c_nd_uninit<'py, T: numpy::Element, F>(
    py: Python<'py>,
    shape: &[usize],
    f: F,
) -> PyResult<Py<PyAny>>
where
    F: FnOnce(&mut [MaybeUninit<T>]) -> Result<(), String>,
{
    let len = checked_shape_product(shape, "alloc_c_nd_uninit")?;
    // SAFETY: Caller guarantees `f` initializes all `len` elements before returning `Ok`.
    unsafe {
        let out_arr = PyArray::<T, IxDyn>::new(py, IxDyn(shape), false);
        if len > 0 {
            let raw = std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<T>, len);
            f(raw).map_err(PyValueError::new_err)?;
        } else {
            let mut empty: [MaybeUninit<T>; 0] = [];
            f(&mut empty).map_err(PyValueError::new_err)?;
        }
        Ok(out_arr.into_any().unbind())
    }
}

// ============================================================================
// 5 Universal Zero-Transpose ND APIs
// ============================================================================

/// Zero-transpose ND hybrid layer pressure thickness supporting native `float32`/`float64`
/// I/O computed in internal `f64` precision, arbitrary `lev_axis`, and optional `out=`.
#[pyfunction]
#[pyo3(signature = (ps, hyai, hybi, p0=1.0, lev_axis=0, out=None))]
fn delta_pressure_hybrid_nd<'py>(
    py: Python<'py>,
    ps: &Bound<'py, PyAny>,
    hyai: &Bound<'py, PyAny>,
    hybi: &Bound<'py, PyAny>,
    p0: f64,
    lev_axis: isize,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let ps_arr = extract_contig_nd_float(py, ps)?;
    let hyai_v = extract_f64_1d(py, hyai, "hyai")?;
    let hybi_v = extract_f64_1d(py, hybi, "hybi")?;
    let hyai_s = hyai_v.as_slice();
    let hybi_s = hybi_v.as_slice();
    if hyai_s.len() != hybi_s.len() || hyai_s.len() < 2 {
        return Err(PyValueError::new_err(
            "hyai and hybi must be 1D arrays of matching length >= 2",
        ));
    }

    let ps_shape = ps_arr.shape().to_vec();
    let out_ndim = ps_shape.len() + 1;
    let ax = normalize_axis(lev_axis, out_ndim, "lev_axis", None)?;
    let nlevo = hyai_s.len() - 1;
    let nouter = checked_shape_product(&ps_shape[..ax], "delta_pressure_hybrid_nd")?;
    let ninner = checked_shape_product(&ps_shape[ax..], "delta_pressure_hybrid_nd")?;

    let mut out_shape = Vec::with_capacity(out_ndim);
    out_shape.extend_from_slice(&ps_shape[..ax]);
    out_shape.push(nlevo);
    out_shape.extend_from_slice(&ps_shape[ax..]);
    let out_len = checked_mul_dims3(nlevo, nouter, ninner, "delta_pressure_hybrid_nd")?;

    if let Some(out_obj) = out {
        let ps_fs = ps_arr.as_float_slice();
        with_out_buffer(
            out_obj,
            &out_shape,
            |out_slice| {
                match ps_fs {
                    FloatSlice::F32(s) => maybe_detach(py, out_len, || {
                        rs_delta_pressure_hybrid_nd(
                            s, hyai_s, hybi_s, p0, nouter, ninner, out_slice,
                        )
                    }),
                    FloatSlice::F64(s) => maybe_detach(py, out_len, || {
                        rs_delta_pressure_hybrid_nd(
                            s, hyai_s, hybi_s, p0, nouter, ninner, out_slice,
                        )
                    }),
                }
                .map_err(PyValueError::new_err)
            },
            |out_slice| {
                match ps_fs {
                    FloatSlice::F32(s) => maybe_detach(py, out_len, || {
                        rs_delta_pressure_hybrid_nd(
                            s, hyai_s, hybi_s, p0, nouter, ninner, out_slice,
                        )
                    }),
                    FloatSlice::F64(s) => maybe_detach(py, out_len, || {
                        rs_delta_pressure_hybrid_nd(
                            s, hyai_s, hybi_s, p0, nouter, ninner, out_slice,
                        )
                    }),
                }
                .map_err(PyValueError::new_err)
            },
        )?;
        return Ok(out_obj.clone().unbind());
    }

    match ps_arr.as_float_slice() {
        // SAFETY: `rs_delta_pressure_hybrid_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F32(s) => unsafe {
            alloc_c_nd_uninit::<f32, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, out_len, || {
                    rs_delta_pressure_hybrid_nd_uninit(
                        s, hyai_s, hybi_s, p0, nouter, ninner, out_uninit,
                    )
                })
            })
        },
        // SAFETY: `rs_delta_pressure_hybrid_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F64(s) => unsafe {
            alloc_c_nd_uninit::<f64, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, out_len, || {
                    rs_delta_pressure_hybrid_nd_uninit(
                        s, hyai_s, hybi_s, p0, nouter, ninner, out_uninit,
                    )
                })
            })
        },
    }
}

/// Zero-transpose ND geopotential height (or geopotential) on hybrid model levels supporting
/// native `float32`/`float64`, arbitrary `lev_axis`, and optional `out=`.
#[pyfunction]
#[pyo3(signature = (t, q, ps, phis, hyai, hybi, p0=1.0, lev_axis=0, return_geopotential=false, gravity=9.80665, out=None))]
#[allow(clippy::too_many_arguments)]
fn geopotential_height_hybrid_nd<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    hyai: &Bound<'py, PyAny>,
    hybi: &Bound<'py, PyAny>,
    p0: f64,
    lev_axis: isize,
    return_geopotential: bool,
    gravity: f64,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let t_arr = extract_contig_nd_float(py, t)?;
    let q_arr = extract_contig_nd_float(py, q)?;
    if t_arr.shape() != q_arr.shape() {
        return Err(PyValueError::new_err(format!(
            "t shape {:?} and q shape {:?} must match",
            t_arr.shape(),
            q_arr.shape()
        )));
    }
    let t_shape = t_arr.shape().to_vec();
    if t_shape.is_empty() {
        return Err(PyValueError::new_err("t and q must have ndim >= 1"));
    }
    let ax = normalize_axis(lev_axis, t_shape.len(), "lev_axis", None)?;
    let nlev = t_shape[ax];
    let nouter = checked_shape_product(&t_shape[..ax], "geopotential_height_hybrid_nd")?;
    let ninner = checked_shape_product(&t_shape[ax + 1..], "geopotential_height_hybrid_nd")?;
    let mut lead_shape = Vec::with_capacity(t_shape.len() - 1);
    lead_shape.extend_from_slice(&t_shape[..ax]);
    lead_shape.extend_from_slice(&t_shape[ax + 1..]);

    let hyai_v = extract_f64_1d(py, hyai, "hyai")?;
    let hybi_v = extract_f64_1d(py, hybi, "hybi")?;
    let hyai_s = hyai_v.as_slice();
    let hybi_s = hybi_v.as_slice();
    if hyai_s.len() != nlev + 1 || hybi_s.len() != nlev + 1 {
        return Err(PyValueError::new_err(
            "hyai and hybi must have length nlev + 1",
        ));
    }

    let ps_aligned = align_to_lead_shape(py, ps, &lead_shape, "ps")?;
    let phis_aligned = align_to_lead_shape(py, phis, &lead_shape, "phis")?;
    let ps_fs = ps_aligned.as_float_slice();
    let phis_fs = phis_aligned.as_float_slice();
    let total = checked_mul_dims3(nouter, nlev, ninner, "geopotential_height_hybrid_nd")?;

    let mixed_tq = t_arr.is_f64() != q_arr.is_f64();
    let mixed_vecs = if mixed_tq {
        Some((t_arr.to_f64_vec()?, q_arr.to_f64_vec()?))
    } else {
        None
    };

    macro_rules! dispatch_tq {
        ($out_slice:expr) => {
            if let Some((ref t64, ref q64)) = mixed_vecs {
                maybe_detach(py, total, || {
                    rs_geopotential_height_hybrid_nd(
                        t64,
                        q64,
                        ps_fs,
                        phis_fs,
                        hyai_s,
                        hybi_s,
                        p0,
                        nouter,
                        nlev,
                        ninner,
                        return_geopotential,
                        gravity,
                        $out_slice,
                    )
                })
            } else {
                match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
                    (FloatSlice::F32(ts), FloatSlice::F32(qs)) => maybe_detach(py, total, || {
                        rs_geopotential_height_hybrid_nd(
                            ts,
                            qs,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            $out_slice,
                        )
                    }),
                    (FloatSlice::F64(ts), FloatSlice::F64(qs)) => maybe_detach(py, total, || {
                        rs_geopotential_height_hybrid_nd(
                            ts,
                            qs,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            $out_slice,
                        )
                    }),
                    _ => unreachable!(),
                }
            }
        };
    }

    if let Some(out_obj) = out {
        with_out_buffer(
            out_obj,
            &t_shape,
            |out_slice| dispatch_tq!(out_slice).map_err(PyValueError::new_err),
            |out_slice| dispatch_tq!(out_slice).map_err(PyValueError::new_err),
        )?;
        return Ok(out_obj.clone().unbind());
    }

    if t_arr.is_f64() || q_arr.is_f64() {
        // SAFETY: `rs_geopotential_height_hybrid_nd_uninit` initializes all `t_shape` elements.
        unsafe {
            alloc_c_nd_uninit::<f64, _>(py, &t_shape, |out_uninit| {
                if let Some((ref t64, ref q64)) = mixed_vecs {
                    maybe_detach(py, total, || {
                        rs_geopotential_height_hybrid_nd_uninit(
                            t64,
                            q64,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            out_uninit,
                        )
                    })
                } else {
                    match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
                        (FloatSlice::F64(ts), FloatSlice::F64(qs)) => {
                            maybe_detach(py, total, || {
                                rs_geopotential_height_hybrid_nd_uninit(
                                    ts,
                                    qs,
                                    ps_fs,
                                    phis_fs,
                                    hyai_s,
                                    hybi_s,
                                    p0,
                                    nouter,
                                    nlev,
                                    ninner,
                                    return_geopotential,
                                    gravity,
                                    out_uninit,
                                )
                            })
                        }
                        _ => unreachable!(),
                    }
                }
            })
        }
    } else {
        // SAFETY: `rs_geopotential_height_hybrid_nd_uninit` initializes all `t_shape` elements.
        unsafe {
            alloc_c_nd_uninit::<f32, _>(py, &t_shape, |out_uninit| {
                match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
                    (FloatSlice::F32(ts), FloatSlice::F32(qs)) => maybe_detach(py, total, || {
                        rs_geopotential_height_hybrid_nd_uninit(
                            ts,
                            qs,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            out_uninit,
                        )
                    }),
                    _ => unreachable!(),
                }
            })
        }
    }
}

/// Fused single-pass ND hydrostatic kernel returning `(delta_p, z_or_phi)` without transposing.
#[pyfunction]
#[pyo3(signature = (t, q, ps, phis, hyai, hybi, p0=1.0, lev_axis=0, return_geopotential=false, gravity=9.80665))]
#[allow(clippy::too_many_arguments)]
fn hybrid_hydrostatic_nd<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    hyai: &Bound<'py, PyAny>,
    hybi: &Bound<'py, PyAny>,
    p0: f64,
    lev_axis: isize,
    return_geopotential: bool,
    gravity: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let t_arr = extract_contig_nd_float(py, t)?;
    let q_arr = extract_contig_nd_float(py, q)?;
    if t_arr.shape() != q_arr.shape() {
        return Err(PyValueError::new_err(format!(
            "t shape {:?} and q shape {:?} must match",
            t_arr.shape(),
            q_arr.shape()
        )));
    }
    let t_shape = t_arr.shape().to_vec();
    if t_shape.is_empty() {
        return Err(PyValueError::new_err("t and q must have ndim >= 1"));
    }
    let ax = normalize_axis(lev_axis, t_shape.len(), "lev_axis", None)?;
    let nlev = t_shape[ax];
    let nouter = checked_shape_product(&t_shape[..ax], "hybrid_hydrostatic_nd")?;
    let ninner = checked_shape_product(&t_shape[ax + 1..], "hybrid_hydrostatic_nd")?;
    let mut lead_shape = Vec::with_capacity(t_shape.len() - 1);
    lead_shape.extend_from_slice(&t_shape[..ax]);
    lead_shape.extend_from_slice(&t_shape[ax + 1..]);

    let hyai_v = extract_f64_1d(py, hyai, "hyai")?;
    let hybi_v = extract_f64_1d(py, hybi, "hybi")?;
    let hyai_s = hyai_v.as_slice();
    let hybi_s = hybi_v.as_slice();
    if hyai_s.len() != nlev + 1 || hybi_s.len() != nlev + 1 {
        return Err(PyValueError::new_err(
            "hyai and hybi must have length nlev + 1",
        ));
    }

    let ps_aligned = align_to_lead_shape(py, ps, &lead_shape, "ps")?;
    let phis_aligned = align_to_lead_shape(py, phis, &lead_shape, "phis")?;
    let ps_fs = ps_aligned.as_float_slice();
    let phis_fs = phis_aligned.as_float_slice();
    let total = checked_mul_dims3(nouter, nlev, ninner, "hybrid_hydrostatic_nd")?;

    if t_arr.is_f64() || q_arr.is_f64() {
        let mixed_vecs = if t_arr.is_f64() != q_arr.is_f64() {
            Some((t_arr.to_f64_vec()?, q_arr.to_f64_vec()?))
        } else {
            None
        };
        // SAFETY: `rs_hybrid_hydrostatic_nd_uninit` initializes every element in both buffers.
        unsafe {
            let dp_arr = PyArray::<f64, IxDyn>::new(py, IxDyn(&t_shape), false);
            let z_arr = PyArray::<f64, IxDyn>::new(py, IxDyn(&t_shape), false);
            if total > 0 {
                let dp_raw =
                    std::slice::from_raw_parts_mut(dp_arr.data() as *mut MaybeUninit<f64>, total);
                let z_raw =
                    std::slice::from_raw_parts_mut(z_arr.data() as *mut MaybeUninit<f64>, total);
                if let Some((ref t64, ref q64)) = mixed_vecs {
                    maybe_detach(py, total, || {
                        rs_hybrid_hydrostatic_nd_uninit(
                            t64,
                            q64,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            dp_raw,
                            z_raw,
                        )
                    })
                } else {
                    match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
                        (FloatSlice::F64(ts), FloatSlice::F64(qs)) => {
                            maybe_detach(py, total, || {
                                rs_hybrid_hydrostatic_nd_uninit(
                                    ts,
                                    qs,
                                    ps_fs,
                                    phis_fs,
                                    hyai_s,
                                    hybi_s,
                                    p0,
                                    nouter,
                                    nlev,
                                    ninner,
                                    return_geopotential,
                                    gravity,
                                    dp_raw,
                                    z_raw,
                                )
                            })
                        }
                        _ => unreachable!(),
                    }
                }
                .map_err(PyValueError::new_err)?;
            }
            Ok((dp_arr.into_any().unbind(), z_arr.into_any().unbind()))
        }
    } else {
        // SAFETY: `rs_hybrid_hydrostatic_nd_uninit` initializes every element in both buffers.
        unsafe {
            let dp_arr = PyArray::<f32, IxDyn>::new(py, IxDyn(&t_shape), false);
            let z_arr = PyArray::<f32, IxDyn>::new(py, IxDyn(&t_shape), false);
            if total > 0 {
                let dp_raw =
                    std::slice::from_raw_parts_mut(dp_arr.data() as *mut MaybeUninit<f32>, total);
                let z_raw =
                    std::slice::from_raw_parts_mut(z_arr.data() as *mut MaybeUninit<f32>, total);
                match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
                    (FloatSlice::F32(ts), FloatSlice::F32(qs)) => maybe_detach(py, total, || {
                        rs_hybrid_hydrostatic_nd_uninit(
                            ts,
                            qs,
                            ps_fs,
                            phis_fs,
                            hyai_s,
                            hybi_s,
                            p0,
                            nouter,
                            nlev,
                            ninner,
                            return_geopotential,
                            gravity,
                            dp_raw,
                            z_raw,
                        )
                    }),
                    _ => unreachable!(),
                }
                .map_err(PyValueError::new_err)?;
            }
            Ok((dp_arr.into_any().unbind(), z_arr.into_any().unbind()))
        }
    }
}

/// Zero-transpose ND hybrid-to-pressure interpolation supporting `float32`/`float64`,
/// arbitrary `lev_axis`, optional ECMWF extrapolation, `spvl`, and `out=`.
#[pyfunction]
#[pyo3(signature = (data, ps, hyam, hybm, new_levels, p0=1.0, lev_axis=0, intyp=1, kxtrp=false, spvl=None, ecmwf=false, tbot=None, phis=None, varflg=0, out=None))]
#[allow(clippy::too_many_arguments)]
fn interp_hybrid_to_pressure_nd<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    hyam: &Bound<'py, PyAny>,
    hybm: &Bound<'py, PyAny>,
    new_levels: &Bound<'py, PyAny>,
    p0: f64,
    lev_axis: isize,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
    ecmwf: bool,
    tbot: Option<&Bound<'py, PyAny>>,
    phis: Option<&Bound<'py, PyAny>>,
    varflg: i32,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let data_arr = extract_contig_nd_float(py, data)?;
    let d_shape = data_arr.shape().to_vec();
    if d_shape.is_empty() {
        return Err(PyValueError::new_err("data must have ndim >= 1"));
    }
    let ax = normalize_axis(lev_axis, d_shape.len(), "lev_axis", None)?;
    let nlevi = d_shape[ax];
    let nouter = checked_shape_product(&d_shape[..ax], "interp_hybrid_to_pressure_nd")?;
    let ninner = checked_shape_product(&d_shape[ax + 1..], "interp_hybrid_to_pressure_nd")?;
    let mut lead_shape = Vec::with_capacity(d_shape.len() - 1);
    lead_shape.extend_from_slice(&d_shape[..ax]);
    lead_shape.extend_from_slice(&d_shape[ax + 1..]);

    let hyam_v = extract_f64_1d(py, hyam, "hyam")?;
    let hybm_v = extract_f64_1d(py, hybm, "hybm")?;
    let levels_v = extract_f64_1d(py, new_levels, "new_levels")?;
    let hyam_s = hyam_v.as_slice();
    let hybm_s = hybm_v.as_slice();
    let levels_s = levels_v.as_slice();
    if hyam_s.len() != nlevi || hybm_s.len() != nlevi {
        return Err(PyValueError::new_err(
            "hyam and hybm must match data vertical axis length",
        ));
    }
    let nlevo = levels_s.len();

    let ps_aligned = align_to_lead_shape(py, ps, &lead_shape, "ps")?;
    let tbot_aligned = match tbot {
        Some(obj) if ecmwf && kxtrp && varflg != 0 => {
            Some(align_to_lead_shape(py, obj, &lead_shape, "tbot")?)
        }
        _ => None,
    };
    let phis_aligned = match phis {
        Some(obj) if ecmwf && kxtrp && varflg != 0 => {
            Some(align_to_lead_shape(py, obj, &lead_shape, "phis")?)
        }
        _ => None,
    };
    if ecmwf && kxtrp && varflg != 0 && (tbot_aligned.is_none() || phis_aligned.is_none()) {
        return Err(PyValueError::new_err(
            "ecmwf=True with kxtrp=True and varflg != 0 requires both tbot and phis",
        ));
    }

    let ps_fs = ps_aligned.as_float_slice();
    let tbot_fs = tbot_aligned.as_ref().map(|a| a.as_float_slice());
    let phis_fs = phis_aligned.as_ref().map(|a| a.as_float_slice());

    let mut out_shape = d_shape;
    out_shape[ax] = nlevo;
    let work = nouter
        .saturating_mul(ninner)
        .saturating_mul(nlevo.max(nlevi));

    if let Some(out_obj) = out {
        let data_fs = data_arr.as_float_slice();
        with_out_buffer(
            out_obj,
            &out_shape,
            |out_slice| {
                match data_fs {
                    FloatSlice::F32(ds) => maybe_detach(py, work, || {
                        rs_interp_hybrid_to_pressure_nd(
                            ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                            tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_slice,
                        )
                    }),
                    FloatSlice::F64(ds) => maybe_detach(py, work, || {
                        rs_interp_hybrid_to_pressure_nd(
                            ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                            tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_slice,
                        )
                    }),
                }
                .map_err(PyValueError::new_err)
            },
            |out_slice| {
                match data_fs {
                    FloatSlice::F32(ds) => maybe_detach(py, work, || {
                        rs_interp_hybrid_to_pressure_nd(
                            ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                            tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_slice,
                        )
                    }),
                    FloatSlice::F64(ds) => maybe_detach(py, work, || {
                        rs_interp_hybrid_to_pressure_nd(
                            ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                            tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_slice,
                        )
                    }),
                }
                .map_err(PyValueError::new_err)
            },
        )?;
        return Ok(out_obj.clone().unbind());
    }

    match data_arr.as_float_slice() {
        // SAFETY: `rs_interp_hybrid_to_pressure_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F32(ds) => unsafe {
            alloc_c_nd_uninit::<f32, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, work, || {
                    rs_interp_hybrid_to_pressure_nd_uninit(
                        ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                        tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_uninit,
                    )
                })
            })
        },
        // SAFETY: `rs_interp_hybrid_to_pressure_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F64(ds) => unsafe {
            alloc_c_nd_uninit::<f64, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, work, || {
                    rs_interp_hybrid_to_pressure_nd_uninit(
                        ds, ps_fs, hyam_s, hybm_s, levels_s, p0, intyp, kxtrp, spvl, ecmwf,
                        tbot_fs, phis_fs, varflg, nouter, nlevi, ninner, out_uninit,
                    )
                })
            })
        },
    }
}

/// Streaming hybrid-to-pressure interpolation fused with NaN-aware `sum` or `mean` along
/// `reduce_axis` without materializing the full pressure-level volume.
#[pyfunction]
#[pyo3(signature = (data, ps, hyam, hybm, new_levels, p0=1.0, lev_axis=-1, reduce_axis=1, reduction="sum", intyp=1, kxtrp=false, spvl=None))]
#[allow(clippy::too_many_arguments)]
fn interp_hybrid_to_pressure_reduce_nd<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    hyam: &Bound<'py, PyAny>,
    hybm: &Bound<'py, PyAny>,
    new_levels: &Bound<'py, PyAny>,
    p0: f64,
    lev_axis: isize,
    reduce_axis: isize,
    reduction: &str,
    intyp: i32,
    kxtrp: bool,
    spvl: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let red_kind = ReductionKind::parse(reduction).map_err(PyValueError::new_err)?;
    let data_arr = extract_contig_nd_float(py, data)?;
    let d_shape = data_arr.shape().to_vec();
    let ndim = d_shape.len();
    if ndim < 2 {
        return Err(PyValueError::new_err(
            "interp_hybrid_to_pressure_reduce_nd requires data ndim >= 2",
        ));
    }

    let ax_lev = normalize_axis(lev_axis, ndim, "lev_axis", None)?;
    let ax_red = normalize_axis(reduce_axis, ndim, "reduce_axis", None)?;
    if ax_lev == ax_red {
        return Err(PyValueError::new_err(
            "lev_axis and reduce_axis must refer to distinct dimensions",
        ));
    }

    let hyam_v = extract_f64_1d(py, hyam, "hyam")?;
    let hybm_v = extract_f64_1d(py, hybm, "hybm")?;
    let levels_v = extract_f64_1d(py, new_levels, "new_levels")?;
    let hyam_s = hyam_v.as_slice();
    let hybm_s = hybm_v.as_slice();
    let levels_s = levels_v.as_slice();

    let nlevi = d_shape[ax_lev];
    let nlevo = levels_s.len();
    if hyam_s.len() != nlevi || hybm_s.len() != nlevi {
        return Err(PyValueError::new_err(
            "hyam and hybm must match data vertical axis length",
        ));
    }

    let mut lead_shape = Vec::with_capacity(ndim - 1);
    for (ax, &dim) in d_shape.iter().enumerate() {
        if ax != ax_lev {
            lead_shape.push(dim);
        }
    }
    let ps_aligned = align_to_lead_shape(py, ps, &lead_shape, "ps")?;
    let ps_fs = ps_aligned.as_float_slice();

    let mut out_shape = Vec::with_capacity(ndim - 1);
    for (ax, &dim) in d_shape.iter().enumerate() {
        if ax == ax_red {
            continue;
        }
        if ax == ax_lev {
            out_shape.push(nlevo);
        } else {
            out_shape.push(dim);
        }
    }
    let _out_len = checked_shape_product(&out_shape, "interp_hybrid_to_pressure_reduce_nd")?;
    let cols = checked_shape_product(&lead_shape, "interp_hybrid_to_pressure_reduce_nd")?;
    let work = cols.saturating_mul(nlevo.max(nlevi));
    match data_arr.as_float_slice() {
        // SAFETY: `rs_interp_hybrid_to_pressure_reduce_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F32(ds) => unsafe {
            alloc_c_nd_uninit::<f32, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, work, || {
                    rs_interp_hybrid_to_pressure_reduce_nd_uninit(
                        ds, ps_fs, hyam_s, hybm_s, levels_s, p0, &d_shape, ax_lev, ax_red,
                        red_kind, intyp, kxtrp, spvl, out_uninit,
                    )
                })
            })
        },
        // SAFETY: `rs_interp_hybrid_to_pressure_reduce_nd_uninit` initializes all `out_shape` elements.
        FloatSlice::F64(ds) => unsafe {
            alloc_c_nd_uninit::<f64, _>(py, &out_shape, |out_uninit| {
                maybe_detach(py, work, || {
                    rs_interp_hybrid_to_pressure_reduce_nd_uninit(
                        ds, ps_fs, hyam_s, hybm_s, levels_s, p0, &d_shape, ax_lev, ax_red,
                        red_kind, intyp, kxtrp, spvl, out_uninit,
                    )
                })
            })
        },
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(delta_pressure_hybrid_nd, m)?)?;
    m.add_function(wrap_pyfunction!(geopotential_height_hybrid_nd, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_hydrostatic_nd, m)?)?;
    m.add_function(wrap_pyfunction!(interp_hybrid_to_pressure_nd, m)?)?;
    m.add_function(wrap_pyfunction!(interp_hybrid_to_pressure_reduce_nd, m)?)?;
    Ok(())
}
