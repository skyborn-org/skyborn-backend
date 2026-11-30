//! PyO3 bindings for `skyborn-interp::vinth2p` (14 legacy `vinth2p_kernels` + modern zero-transpose ND APIs).

use std::mem::MaybeUninit;

use numpy::ndarray::IxDyn;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skyborn_interp::vinth2p::{
    delta_pressure_hybrid_nd as rs_delta_pressure_hybrid_nd,
    delta_pressure_hybrid_pa as rs_delta_pressure_hybrid_pa,
    delta_pressure_hybrid_pa_uninit as rs_delta_pressure_hybrid_pa_uninit,
    geopotential_height_hybrid_corder_pa as rs_geopotential_height_hybrid_corder_pa,
    geopotential_height_hybrid_nd as rs_geopotential_height_hybrid_nd,
    hybrid_hydrostatic_nd as rs_hybrid_hydrostatic_nd,
    interp_hybrid_to_pressure_nd as rs_interp_hybrid_to_pressure_nd,
    interp_hybrid_to_pressure_reduce_nd as rs_interp_hybrid_to_pressure_reduce_nd,
    pressure_at_hybrid_levels_pa as rs_pressure_at_hybrid_levels_pa,
    pressure_at_hybrid_levels_pa_uninit as rs_pressure_at_hybrid_levels_pa_uninit,
    sigma2hybrid_nodes as rs_sigma2hybrid_nodes,
    sigma2hybrid_nodes_corder as rs_sigma2hybrid_nodes_corder,
    vinth2p_ecmwf_nodes_corder_pa as rs_vinth2p_ecmwf_nodes_corder_pa,
    vinth2p_ecmwf_nodes_pa as rs_vinth2p_ecmwf_nodes_pa,
    vinth2p_nodes_corder_pa as rs_vinth2p_nodes_corder_pa,
    vinth2p_nodes_pa as rs_vinth2p_nodes_pa, FloatSlice, ReductionKind,
};

use crate::maybe_detach;

// ============================================================================
// Input / Output Extraction Helpers
// ============================================================================

enum F64Seq<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> F64Seq<'py> {
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(a) => a.as_slice().expect("validated contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64Seq<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.as_slice().is_ok() {
            return Ok(F64Seq::Borrowed(arr));
        }
        return Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(F64Seq::Owned(
            arr32.as_array().iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array")))?;
    Ok(F64Seq::Owned(arr.as_array().iter().copied().collect()))
}

enum F64MatF<'py> {
    Borrowed {
        arr: PyReadonlyArray2<'py, f64>,
        shape: (usize, usize),
    },
    Owned {
        buf: Vec<f64>,
        shape: (usize, usize),
    },
}

impl<'py> F64MatF<'py> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Borrowed { shape, .. } | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed { arr, .. } => arr
                .as_array()
                .reversed_axes()
                .to_slice()
                .expect("validated F-contiguous"),
            Self::Owned { buf, .. } => buf.as_slice(),
        }
    }
}

fn pack_2d_f_order<T: Copy + Into<f64>>(arr: &numpy::ndarray::ArrayView2<'_, T>) -> Vec<f64> {
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    let mut out = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            out.push(arr[[i, j]].into());
        }
    }
    out
}

fn extract_f64_2d_f<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<F64MatF<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let shape = (arr.shape()[0], arr.shape()[1]);
        if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
            return Ok(F64MatF::Borrowed { arr, shape });
        }
        let view = arr.as_array();
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view),
            shape,
        });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let view = arr32.as_array();
        let shape = (view.shape()[0], view.shape()[1]);
        return Ok(F64MatF::Owned {
            buf: pack_2d_f_order(&view),
            shape,
        });
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(PyValueError::new_err(format!("{name} must be a 2D array")));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArray2<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array")))?;
    let view = arr.as_array();
    let shape = (view.shape()[0], view.shape()[1]);
    Ok(F64MatF::Owned {
        buf: pack_2d_f_order(&view),
        shape,
    })
}

fn with_rw_2d_f_order<'py, F>(
    mut arr: PyReadwriteArray2<'py, f64>,
    rows: usize,
    cols: usize,
    f: F,
) -> PyResult<()>
where
    F: FnOnce(&mut [f64]) -> Result<(), String>,
{
    let mut view = arr.as_array_mut();
    if let Some(slice) = view.view_mut().reversed_axes().into_slice() {
        f(slice).map_err(PyValueError::new_err)?;
    } else {
        let mut buf = vec![0.0_f64; rows * cols];
        f(&mut buf).map_err(PyValueError::new_err)?;
        for j in 0..cols {
            for i in 0..rows {
                view[[i, j]] = buf[j * rows + i];
            }
        }
    }
    Ok(())
}

fn with_rw_1d_c_order<'py, F>(
    mut arr: PyReadwriteArray1<'py, f64>,
    len: usize,
    f: F,
) -> PyResult<()>
where
    F: FnOnce(&mut [f64]) -> Result<(), String>,
{
    if let Ok(slice) = arr.as_slice_mut() {
        f(slice).map_err(PyValueError::new_err)?;
    } else {
        let mut buf = vec![0.0_f64; len];
        f(&mut buf).map_err(PyValueError::new_err)?;
        let mut view = arr.as_array_mut();
        for (dst, &src) in view.iter_mut().zip(buf.iter()) {
            *dst = src;
        }
    }
    Ok(())
}

/// Allocate a fresh F-order `PyArray2<f64>` without zero-fill and initialize every element via `f`.
///
/// # Safety
/// `f` must initialize all `rows * cols` elements whenever it returns `Ok(())`.
unsafe fn alloc_f_array2_uninit<'py, F>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    f: F,
) -> PyResult<Py<PyArray2<f64>>>
where
    F: FnOnce(&mut [MaybeUninit<f64>]) -> Result<(), String>,
{
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;
    let out_arr = PyArray2::<f64>::new(py, [rows, cols], true);
    if len > 0 {
        let raw = std::slice::from_raw_parts_mut(out_arr.data() as *mut MaybeUninit<f64>, len);
        f(raw).map_err(PyValueError::new_err)?;
    } else {
        let mut empty: [MaybeUninit<f64>; 0] = [];
        f(&mut empty).map_err(PyValueError::new_err)?;
    }
    Ok(out_arr.unbind())
}

fn alloc_f_array2_and_fill<'py, F>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    f: F,
) -> PyResult<Py<PyArray2<f64>>>
where
    F: FnOnce(&mut [f64]) -> Result<(), String>,
{
    let out_arr = PyArray2::<f64>::zeros(py, [rows, cols], true);
    {
        let mut rw = out_arr.readwrite();
        let mut view = rw.as_array_mut();
        let slice = view
            .view_mut()
            .reversed_axes()
            .into_slice()
            .expect("fresh F-order PyArray2 is contiguous");
        f(slice).map_err(PyValueError::new_err)?;
    }
    Ok(out_arr.unbind())
}

fn nonneg_dim(val: isize, name: &str) -> PyResult<usize> {
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} must be >= 0")))
}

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
            Self::BorrowedF32(a, _) => FloatSlice::F32(a.as_slice().expect("C-contiguous")),
            Self::OwnedF32(v, _) => FloatSlice::F32(v.as_slice()),
            Self::BorrowedF64(a, _) => FloatSlice::F64(a.as_slice().expect("C-contiguous")),
            Self::OwnedF64(v, _) => FloatSlice::F64(v.as_slice()),
        }
    }

    fn into_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::BorrowedF32(a, _) => a
                .as_slice()
                .expect("C-contiguous")
                .iter()
                .map(|&v| v as f64)
                .collect(),
            Self::OwnedF32(v, _) => v.iter().map(|&x| x as f64).collect(),
            Self::BorrowedF64(a, _) => a.as_slice().expect("C-contiguous").to_vec(),
            Self::OwnedF64(v, _) => v.clone(),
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
        let buf: Vec<f32> = arr32.as_array().iter().copied().collect();
        return Ok(ContigNdFloat::OwnedF32(buf, shape));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let shape = arr64.shape().to_vec();
        if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
            return Ok(ContigNdFloat::BorrowedF64(arr64, shape));
        }
        let buf: Vec<f64> = arr64.as_array().iter().copied().collect();
        return Ok(ContigNdFloat::OwnedF64(buf, shape));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("ascontiguousarray", (obj, np.getattr("float64")?))?;
    let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
    let shape = arr64.shape().to_vec();
    let buf = arr64.as_slice()?.to_vec();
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
            Self::BorrowedF32(a) => FloatSlice::F32(a.as_slice().expect("C-contiguous")),
            Self::OwnedF32(v) => FloatSlice::F32(v.as_slice()),
            Self::BorrowedF64(a) => FloatSlice::F64(a.as_slice().expect("C-contiguous")),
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
    let target_ix = IxDyn(lead_shape);
    match &raw {
        ContigNdFloat::BorrowedF32(a, _) => {
            if let Some(bcast) = a.as_array().broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF32(bcast.iter().copied().collect()));
            }
        }
        ContigNdFloat::OwnedF32(v, s) => {
            let view = numpy::ndarray::ArrayViewD::from_shape(IxDyn(s), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if let Some(bcast) = view.broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF32(bcast.iter().copied().collect()));
            }
        }
        ContigNdFloat::BorrowedF64(a, _) => {
            if let Some(bcast) = a.as_array().broadcast(target_ix.clone()) {
                return Ok(AlignedFloat::OwnedF64(bcast.iter().copied().collect()));
            }
        }
        ContigNdFloat::OwnedF64(v, s) => {
            let view = numpy::ndarray::ArrayViewD::from_shape(IxDyn(s), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if let Some(bcast) = view.broadcast(target_ix) {
                return Ok(AlignedFloat::OwnedF64(bcast.iter().copied().collect()));
            }
        }
    }

    // Prefix match (e.g., 2D surface field `(lat, lon)` -> 3D `(lat, lon, time)`).
    if src_shape.len() < lead_shape.len() && src_shape.as_slice() == &lead_shape[..src_shape.len()]
    {
        let tail_prod: usize = lead_shape[src_shape.len()..].iter().product();
        return Ok(match raw.as_float_slice() {
            FloatSlice::F32(s) => {
                let mut out = Vec::with_capacity(s.len() * tail_prod);
                for &v in s {
                    out.resize(out.len() + tail_prod, v);
                }
                AlignedFloat::OwnedF32(out)
            }
            FloatSlice::F64(s) => {
                let mut out = Vec::with_capacity(s.len() * tail_prod);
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

fn normalize_axis(axis: isize, ndim: usize, name: &str) -> PyResult<usize> {
    let ndim_i = ndim as isize;
    let norm = if axis < 0 { axis + ndim_i } else { axis };
    if norm < 0 || norm >= ndim_i {
        return Err(PyValueError::new_err(format!(
            "{name} {axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(norm as usize)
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
    let out_len: usize = expected_shape.iter().product();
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
        let mut tmp = vec![0.0_f32; out_len];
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
        let mut tmp = vec![0.0_f64; out_len];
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

fn vec_to_py_nd<'py, T: numpy::Element>(
    py: Python<'py>,
    vec: Vec<T>,
    shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let arr = PyArray1::from_vec(py, vec).reshape(shape.to_vec())?;
    Ok(arr.into_any().unbind())
}

// ============================================================================
// 14 Legacy Functions (100% parity with vinth2p_kernels_module.c)
// ============================================================================

/// Return-allocating hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_pa<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
) -> PyResult<Py<PyArray2<f64>>> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let (nlevi, ncol) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nlevo = plevo_s.len();
    if hbcofa_s.len() != nlevi || hbcofb_s.len() != nlevi || psfc_s.len() != ncol {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_pa input shapes are inconsistent",
        ));
    }

    alloc_f_array2_and_fill(py, nlevo, ncol, |out| {
        maybe_detach(py, ncol * nlevo.max(nlevi), || {
            rs_vinth2p_nodes_pa(
                dati_s, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp, nlevi,
                ncol,
            )
        })
    })
}

/// In-place hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, nlevi=0, ncol=0, nlevo=0))]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_pa_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nlevi: isize,
    ncol: isize,
    nlevo: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let (d0, d1) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 { d0 } else { nonneg_dim(nlevi, "nlevi")? };
    let ncol_u = if ncol == 0 { d1 } else { nonneg_dim(ncol, "ncol")? };
    let nlevo_u = if nlevo == 0 {
        plevo_s.len()
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || hbcofa_s.len() != nlevi_u
        || hbcofb_s.len() != nlevi_u
        || plevo_s.len() != nlevo_u
        || psfc_s.len() != ncol_u
    {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_pa_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_nodes_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nlevi_u, ncol_u,
            )
        })
    })
}

/// Return-allocating ECMWF hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_pa<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray2<f64>>> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let (nlevi, ncol) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let nlevo = plevo_s.len();
    if hbcofa_s.len() != nlevi
        || hbcofb_s.len() != nlevi
        || psfc_s.len() != ncol
        || tbot_s.len() != ncol
        || phis_s.len() != ncol
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_pa input shapes are inconsistent",
        ));
    }

    alloc_f_array2_and_fill(py, nlevo, ncol, |out| {
        maybe_detach(py, ncol * nlevo.max(nlevi), || {
            rs_vinth2p_ecmwf_nodes_pa(
                dati_s, out, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp, varflg,
                tbot_s, phis_s, nlevi, ncol,
            )
        })
    })
}

/// In-place ECMWF hybrid-to-pressure interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, hbcofa, hbcofb, p0, plevo, intyp, psfc, spvl, kxtrp, varflg, tbot, phis, nlevi=0, ncol=0, nlevo=0))]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_pa_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    nlevi: isize,
    ncol: isize,
    nlevo: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let (d0, d1) = dati_f.shape();
    let dati_s = dati_f.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 { d0 } else { nonneg_dim(nlevi, "nlevi")? };
    let ncol_u = if ncol == 0 { d1 } else { nonneg_dim(ncol, "ncol")? };
    let nlevo_u = if nlevo == 0 {
        plevo_s.len()
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || hbcofa_s.len() != nlevi_u
        || hbcofb_s.len() != nlevi_u
        || plevo_s.len() != nlevo_u
        || psfc_s.len() != ncol_u
        || tbot_s.len() != ncol_u
        || phis_s.len() != ncol_u
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_pa_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_ecmwf_nodes_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                varflg, tbot_s, phis_s, nlevi_u, ncol_u,
            )
        })
    })
}

/// Return hybrid layer thicknesses `(nlevo, ncol)` in Fortran column-major order.
#[pyfunction]
#[pyo3(signature = (psfc, hbcofa, hbcofb, p0, nlevo=0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn ddelta_pressure_hybrid_pa<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    nlevo: isize,
    ncol: isize,
    nlev: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };
    let nlevo_u = if nlevo == 0 {
        nlev_u.saturating_sub(1)
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if nlev_u == 0
        || psfc_s.len() != ncol_u
        || hbcofa_s.len() != nlev_u
        || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "delta_pressure_hybrid input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_delta_pressure_hybrid_pa_uninit` initializes every element in `nlevo_u * ncol_u`.
    unsafe {
        alloc_f_array2_uninit(py, nlevo_u, ncol_u, |dph| {
            maybe_detach(py, nlevo_u * ncol_u, || {
                rs_delta_pressure_hybrid_pa_uninit(
                    psfc_s, dph, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u, nlevo_u,
                )
            })
        })
    }
}

/// Write hybrid layer thicknesses `(nlevo, ncol)` into a provided Fortran column-major buffer.
#[pyfunction]
#[pyo3(signature = (psfc, dph, hbcofa, hbcofb, p0, nlevo=0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn ddelta_pressure_hybrid_pa_into<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    dph: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    nlevo: isize,
    ncol: isize,
    nlev: isize,
) -> PyResult<()> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let dph_shape = dph.shape().to_vec();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };
    let nlevo_u = if nlevo == 0 {
        dph_shape[0]
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if psfc_s.len() != ncol_u
        || dph_shape[0] != nlevo_u
        || dph_shape[1] != ncol_u
        || hbcofa_s.len() != nlev_u
        || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "delta_pressure_hybrid_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dph, nlevo_u, ncol_u, |dph_slice| {
        maybe_detach(py, nlevo_u * ncol_u, || {
            rs_delta_pressure_hybrid_pa(
                psfc_s, dph_slice, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u, nlevo_u,
            )
        })
    })
}

/// Return hybrid-level pressures `(nlev, ncol)` in Fortran column-major order.
#[pyfunction]
#[pyo3(signature = (psfc, hbcofa, hbcofb, p0, ncol=0, nlev=0))]
fn dpressure_at_hybrid_levels_pa<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    ncol: isize,
    nlev: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };

    if psfc_s.len() != ncol_u || hbcofa_s.len() != nlev_u || hbcofb_s.len() != nlev_u {
        return Err(PyValueError::new_err(
            "pressure_at_hybrid_levels input shapes are inconsistent",
        ));
    }

    // SAFETY: `rs_pressure_at_hybrid_levels_pa_uninit` initializes every element in `nlev_u * ncol_u`.
    unsafe {
        alloc_f_array2_uninit(py, nlev_u, ncol_u, |pressure| {
            maybe_detach(py, nlev_u * ncol_u, || {
                rs_pressure_at_hybrid_levels_pa_uninit(
                    psfc_s, pressure, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u,
                )
            })
        })
    }
}

/// Write hybrid-level pressures `(nlev, ncol)` into a provided Fortran column-major buffer.
#[pyfunction]
#[pyo3(signature = (psfc, pressure, hbcofa, hbcofb, p0, ncol=0, nlev=0))]
#[allow(clippy::too_many_arguments)]
fn dpressure_at_hybrid_levels_pa_into<'py>(
    py: Python<'py>,
    psfc: &Bound<'py, PyAny>,
    pressure: PyReadwriteArray2<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    ncol: isize,
    nlev: isize,
) -> PyResult<()> {
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;

    let psfc_s = psfc_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let p_shape = pressure.shape().to_vec();
    let ncol_u = if ncol == 0 {
        psfc_s.len()
    } else {
        nonneg_dim(ncol, "ncol")?
    };
    let nlev_u = if nlev == 0 {
        hbcofa_s.len()
    } else {
        nonneg_dim(nlev, "nlev")?
    };

    if psfc_s.len() != ncol_u
        || p_shape[0] != nlev_u
        || p_shape[1] != ncol_u
        || hbcofa_s.len() != nlev_u
        || hbcofb_s.len() != nlev_u
    {
        return Err(PyValueError::new_err(
            "pressure_at_hybrid_levels_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(pressure, nlev_u, ncol_u, |p_slice| {
        maybe_detach(py, nlev_u * ncol_u, || {
            rs_pressure_at_hybrid_levels_pa(
                psfc_s, p_slice, hbcofa_s, hbcofb_s, p0, ncol_u, nlev_u,
            )
        })
    })
}

/// In-place C-order geopotential-height kernel over flat `(nouter * nlev * ninner)` buffers.
#[pyfunction]
#[pyo3(signature = (temp_flat, q_flat, z3_flat, psfc, phis, hyai, hybi, p0, nouter=0, nlev=0, ninner=0))]
#[allow(clippy::too_many_arguments)]
fn dgeopotential_height_hybrid_corder_pa_into<'py>(
    py: Python<'py>,
    temp_flat: &Bound<'py, PyAny>,
    q_flat: &Bound<'py, PyAny>,
    z3_flat: PyReadwriteArray1<'py, f64>,
    psfc: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
    hyai: &Bound<'py, PyAny>,
    hybi: &Bound<'py, PyAny>,
    p0: f64,
    nouter: isize,
    nlev: isize,
    ninner: isize,
) -> PyResult<()> {
    let t_v = extract_f64_1d(py, temp_flat, "temp_flat")?;
    let q_v = extract_f64_1d(py, q_flat, "q_flat")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;
    let hyai_v = extract_f64_1d(py, hyai, "hyai")?;
    let hybi_v = extract_f64_1d(py, hybi, "hybi")?;

    let t_s = t_v.as_slice();
    let q_s = q_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let phis_s = phis_v.as_slice();
    let hyai_s = hyai_v.as_slice();
    let hybi_s = hybi_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let nlev_u = nonneg_dim(nlev, "nlev")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let total = nouter_u * nlev_u * ninner_u;
    let cols = nouter_u * ninner_u;

    if t_s.len() != total
        || q_s.len() != total
        || z3_flat.shape()[0] != total
        || psfc_s.len() != cols
        || phis_s.len() != cols
        || hyai_s.len() != nlev_u + 1
        || hybi_s.len() != nlev_u + 1
    {
        return Err(PyValueError::new_err(
            "geopotential_height_hybrid_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(z3_flat, total, |z3_slice| {
        maybe_detach(py, total, || {
            rs_geopotential_height_hybrid_corder_pa(
                t_s, q_s, z3_slice, psfc_s, phis_s, hyai_s, hybi_s, p0, nouter_u, nlev_u,
                ninner_u,
            )
        })
    })
}

/// Return-allocating sigma-to-hybrid interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, sigmai, sigmao, intyp, spvl, nlevo=0, nlevi=0, ncol=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    sigmai: &Bound<'py, PyAny>,
    sigmao: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nlevo: isize,
    nlevi: isize,
    ncol: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let sigmao_f = extract_f64_2d_f(py, sigmao, "sigmao")?;

    let (d0, d1) = dati_f.shape();
    let (s0, s1) = sigmao_f.shape();
    let dati_s = dati_f.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let sigmao_s = sigmao_f.as_slice();
    let nlevi_u = if nlevi == 0 { d0 } else { nonneg_dim(nlevi, "nlevi")? };
    let ncol_u = if ncol == 0 { d1 } else { nonneg_dim(ncol, "ncol")? };
    let nlevo_u = if nlevo == 0 { s0 } else { nonneg_dim(nlevo, "nlevo")? };

    if d0 != nlevi_u
        || d1 != ncol_u
        || sigmai_s.len() != nlevi_u
        || s0 != nlevo_u
        || s1 != ncol_u
    {
        return Err(PyValueError::new_err(
            "sigma2hybrid input shapes are inconsistent",
        ));
    }

    alloc_f_array2_and_fill(py, nlevo_u, ncol_u, |out| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_sigma2hybrid_nodes(
                dati_s, out, sigmai_s, sigmao_s, intyp, spvl, nlevi_u, ncol_u, nlevo_u,
            )
        })
    })
}

/// In-place sigma-to-hybrid interpolation (2D Fortran column-major).
#[pyfunction]
#[pyo3(signature = (dati, dato, sigmai, sigmao, intyp, spvl, nlevo=0, nlevi=0, ncol=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes_into<'py>(
    py: Python<'py>,
    dati: &Bound<'py, PyAny>,
    dato: PyReadwriteArray2<'py, f64>,
    sigmai: &Bound<'py, PyAny>,
    sigmao: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nlevo: isize,
    nlevi: isize,
    ncol: isize,
) -> PyResult<()> {
    let dati_f = extract_f64_2d_f(py, dati, "dati")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let sigmao_f = extract_f64_2d_f(py, sigmao, "sigmao")?;

    let (d0, d1) = dati_f.shape();
    let (s0, s1) = sigmao_f.shape();
    let dati_s = dati_f.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let sigmao_s = sigmao_f.as_slice();
    let dato_shape = dato.shape().to_vec();
    let nlevi_u = if nlevi == 0 { d0 } else { nonneg_dim(nlevi, "nlevi")? };
    let ncol_u = if ncol == 0 { d1 } else { nonneg_dim(ncol, "ncol")? };
    let nlevo_u = if nlevo == 0 {
        dato_shape[0]
    } else {
        nonneg_dim(nlevo, "nlevo")?
    };

    if d0 != nlevi_u
        || d1 != ncol_u
        || dato_shape[0] != nlevo_u
        || dato_shape[1] != ncol_u
        || sigmai_s.len() != nlevi_u
        || s0 != nlevo_u
        || s1 != ncol_u
    {
        return Err(PyValueError::new_err(
            "sigma2hybrid_into input shapes are inconsistent",
        ));
    }

    with_rw_2d_f_order(dato, nlevo_u, ncol_u, |out_slice| {
        maybe_detach(py, ncol_u * nlevo_u.max(nlevi_u), || {
            rs_sigma2hybrid_nodes(
                dati_s, out_slice, sigmai_s, sigmao_s, intyp, spvl, nlevi_u, ncol_u, nlevo_u,
            )
        })
    })
}

/// In-place C-order sigma-to-hybrid interpolation over flat `(nouter * nlevi * ninner)` buffers.
#[pyfunction]
#[pyo3(signature = (dati_flat, dato_flat, sigmai, hyam, hybm, p0, psfc, intyp, spvl, nouter, ninner, nlevo, nlevi=0))]
#[allow(clippy::too_many_arguments)]
fn dsigma2hybrid_nodes_corder_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    sigmai: &Bound<'py, PyAny>,
    hyam: &Bound<'py, PyAny>,
    hybm: &Bound<'py, PyAny>,
    p0: f64,
    psfc: &Bound<'py, PyAny>,
    intyp: i32,
    spvl: f64,
    nouter: isize,
    ninner: isize,
    nlevo: isize,
    nlevi: isize,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let sigmai_v = extract_f64_1d(py, sigmai, "sigmai")?;
    let hyam_v = extract_f64_1d(py, hyam, "hyam")?;
    let hybm_v = extract_f64_1d(py, hybm, "hybm")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let dati_s = dati_v.as_slice();
    let sigmai_s = sigmai_v.as_slice();
    let hyam_s = hyam_v.as_slice();
    let hybm_s = hybm_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevo_u = nonneg_dim(nlevo, "nlevo")?;
    let nlevi_u = if nlevi == 0 {
        sigmai_s.len()
    } else {
        nonneg_dim(nlevi, "nlevi")?
    };

    let in_len = nouter_u * nlevi_u * ninner_u;
    let out_len = nouter_u * nlevo_u * ninner_u;
    if sigmai_s.len() != nlevi_u
        || hyam_s.len() != nlevo_u
        || hybm_s.len() != nlevo_u
        || psfc_s.len() != nouter_u * ninner_u
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "sigma2hybrid_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, nouter_u * ninner_u * nlevo_u.max(nlevi_u), || {
            rs_sigma2hybrid_nodes_corder(
                dati_s, out_slice, sigmai_s, hyam_s, hybm_s, p0, psfc_s, intyp, spvl, nouter_u,
                nlevi_u, ninner_u, nlevo_u,
            )
        })
    })
}

/// In-place C-order hybrid-to-pressure interpolation over flat `(nouter * nlevi * ninner)` buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_nodes_corder_pa_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nouter: isize,
    ninner: isize,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;

    let dati_s = dati_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevi_u = hbcofa_s.len();
    let nlevo_u = plevo_s.len();
    let in_len = nouter_u * nlevi_u * ninner_u;
    let out_len = nouter_u * nlevo_u * ninner_u;

    if hbcofb_s.len() != nlevi_u
        || psfc_s.len() != nouter_u * ninner_u
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "vinth2p_nodes_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, nouter_u * ninner_u * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_nodes_corder_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nouter_u, nlevi_u, ninner_u,
            )
        })
    })
}

/// In-place C-order ECMWF hybrid-to-pressure interpolation over flat buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dvinth2p_ecmwf_nodes_corder_pa_into<'py>(
    py: Python<'py>,
    dati_flat: &Bound<'py, PyAny>,
    dato_flat: PyReadwriteArray1<'py, f64>,
    hbcofa: &Bound<'py, PyAny>,
    hbcofb: &Bound<'py, PyAny>,
    p0: f64,
    plevo: &Bound<'py, PyAny>,
    intyp: i32,
    psfc: &Bound<'py, PyAny>,
    spvl: f64,
    kxtrp: i32,
    nouter: isize,
    ninner: isize,
    varflg: i32,
    tbot: &Bound<'py, PyAny>,
    phis: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let dati_v = extract_f64_1d(py, dati_flat, "dati_flat")?;
    let hbcofa_v = extract_f64_1d(py, hbcofa, "hbcofa")?;
    let hbcofb_v = extract_f64_1d(py, hbcofb, "hbcofb")?;
    let plevo_v = extract_f64_1d(py, plevo, "plevo")?;
    let psfc_v = extract_f64_1d(py, psfc, "psfc")?;
    let tbot_v = extract_f64_1d(py, tbot, "tbot")?;
    let phis_v = extract_f64_1d(py, phis, "phis")?;

    let dati_s = dati_v.as_slice();
    let hbcofa_s = hbcofa_v.as_slice();
    let hbcofb_s = hbcofb_v.as_slice();
    let plevo_s = plevo_v.as_slice();
    let psfc_s = psfc_v.as_slice();
    let tbot_s = tbot_v.as_slice();
    let phis_s = phis_v.as_slice();
    let nouter_u = nonneg_dim(nouter, "nouter")?;
    let ninner_u = nonneg_dim(ninner, "ninner")?;
    let nlevi_u = hbcofa_s.len();
    let nlevo_u = plevo_s.len();
    let cols = nouter_u * ninner_u;
    let in_len = nouter_u * nlevi_u * ninner_u;
    let out_len = nouter_u * nlevo_u * ninner_u;

    if hbcofb_s.len() != nlevi_u
        || psfc_s.len() != cols
        || tbot_s.len() != cols
        || phis_s.len() != cols
        || dati_s.len() != in_len
        || dato_flat.shape()[0] != out_len
    {
        return Err(PyValueError::new_err(
            "vinth2p_ecmwf_nodes_corder input shapes are inconsistent",
        ));
    }

    with_rw_1d_c_order(dato_flat, out_len, |out_slice| {
        maybe_detach(py, cols * nlevo_u.max(nlevi_u), || {
            rs_vinth2p_ecmwf_nodes_corder_pa(
                dati_s, out_slice, hbcofa_s, hbcofb_s, p0, plevo_s, intyp, psfc_s, spvl, kxtrp,
                nouter_u, nlevi_u, ninner_u, varflg, tbot_s, phis_s,
            )
        })
    })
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
    let ax = normalize_axis(lev_axis, out_ndim, "lev_axis")?;
    let nlevo = hyai_s.len() - 1;
    let nouter: usize = ps_shape[..ax].iter().product();
    let ninner: usize = ps_shape[ax..].iter().product();

    let mut out_shape = Vec::with_capacity(out_ndim);
    out_shape.extend_from_slice(&ps_shape[..ax]);
    out_shape.push(nlevo);
    out_shape.extend_from_slice(&ps_shape[ax..]);
    let out_len = nlevo * nouter * ninner;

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
        FloatSlice::F32(s) => {
            let mut out_vec = vec![0.0_f32; out_len];
            maybe_detach(py, out_len, || {
                rs_delta_pressure_hybrid_nd(s, hyai_s, hybi_s, p0, nouter, ninner, &mut out_vec)
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
        FloatSlice::F64(s) => {
            let mut out_vec = vec![0.0_f64; out_len];
            maybe_detach(py, out_len, || {
                rs_delta_pressure_hybrid_nd(s, hyai_s, hybi_s, p0, nouter, ninner, &mut out_vec)
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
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
    let ax = normalize_axis(lev_axis, t_shape.len(), "lev_axis")?;
    let nlev = t_shape[ax];
    let nouter: usize = t_shape[..ax].iter().product();
    let ninner: usize = t_shape[ax + 1..].iter().product();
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
    let total = nouter * nlev * ninner;

    macro_rules! dispatch_tq {
        ($out_slice:expr) => {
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
                _ => {
                    let t64 = t_arr.into_f64_vec();
                    let q64 = q_arr.into_f64_vec();
                    maybe_detach(py, total, || {
                        rs_geopotential_height_hybrid_nd(
                            &t64,
                            &q64,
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
        let mut out_vec = vec![0.0_f64; total];
        dispatch_tq!(&mut out_vec).map_err(PyValueError::new_err)?;
        vec_to_py_nd(py, out_vec, &t_shape)
    } else {
        let mut out_vec = vec![0.0_f32; total];
        dispatch_tq!(&mut out_vec).map_err(PyValueError::new_err)?;
        vec_to_py_nd(py, out_vec, &t_shape)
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
    let ax = normalize_axis(lev_axis, t_shape.len(), "lev_axis")?;
    let nlev = t_shape[ax];
    let nouter: usize = t_shape[..ax].iter().product();
    let ninner: usize = t_shape[ax + 1..].iter().product();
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
    let total = nouter * nlev * ninner;

    if t_arr.is_f64() || q_arr.is_f64() {
        let mut dp_vec = vec![0.0_f64; total];
        let mut z_vec = vec![0.0_f64; total];
        match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
            (FloatSlice::F64(ts), FloatSlice::F64(qs)) => maybe_detach(py, total, || {
                rs_hybrid_hydrostatic_nd(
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
                    &mut dp_vec,
                    &mut z_vec,
                )
            }),
            _ => {
                let t64 = t_arr.into_f64_vec();
                let q64 = q_arr.into_f64_vec();
                maybe_detach(py, total, || {
                    rs_hybrid_hydrostatic_nd(
                        &t64,
                        &q64,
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
                        &mut dp_vec,
                        &mut z_vec,
                    )
                })
            }
        }
        .map_err(PyValueError::new_err)?;
        Ok((
            vec_to_py_nd(py, dp_vec, &t_shape)?,
            vec_to_py_nd(py, z_vec, &t_shape)?,
        ))
    } else {
        let mut dp_vec = vec![0.0_f32; total];
        let mut z_vec = vec![0.0_f32; total];
        match (t_arr.as_float_slice(), q_arr.as_float_slice()) {
            (FloatSlice::F32(ts), FloatSlice::F32(qs)) => maybe_detach(py, total, || {
                rs_hybrid_hydrostatic_nd(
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
                    &mut dp_vec,
                    &mut z_vec,
                )
            }),
            _ => unreachable!(),
        }
        .map_err(PyValueError::new_err)?;
        Ok((
            vec_to_py_nd(py, dp_vec, &t_shape)?,
            vec_to_py_nd(py, z_vec, &t_shape)?,
        ))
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
    let ax = normalize_axis(lev_axis, d_shape.len(), "lev_axis")?;
    let nlevi = d_shape[ax];
    let nouter: usize = d_shape[..ax].iter().product();
    let ninner: usize = d_shape[ax + 1..].iter().product();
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
    let out_len = nouter * nlevo * ninner;
    let work = nouter * ninner * nlevo.max(nlevi);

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
        FloatSlice::F32(ds) => {
            let mut out_vec = vec![0.0_f32; out_len];
            maybe_detach(py, work, || {
                rs_interp_hybrid_to_pressure_nd(
                    ds,
                    ps_fs,
                    hyam_s,
                    hybm_s,
                    levels_s,
                    p0,
                    intyp,
                    kxtrp,
                    spvl,
                    ecmwf,
                    tbot_fs,
                    phis_fs,
                    varflg,
                    nouter,
                    nlevi,
                    ninner,
                    &mut out_vec,
                )
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
        FloatSlice::F64(ds) => {
            let mut out_vec = vec![0.0_f64; out_len];
            maybe_detach(py, work, || {
                rs_interp_hybrid_to_pressure_nd(
                    ds,
                    ps_fs,
                    hyam_s,
                    hybm_s,
                    levels_s,
                    p0,
                    intyp,
                    kxtrp,
                    spvl,
                    ecmwf,
                    tbot_fs,
                    phis_fs,
                    varflg,
                    nouter,
                    nlevi,
                    ninner,
                    &mut out_vec,
                )
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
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

    let ax_lev = normalize_axis(lev_axis, ndim, "lev_axis")?;
    let ax_red = normalize_axis(reduce_axis, ndim, "reduce_axis")?;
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
    let out_len: usize = out_shape.iter().product();
    let cols: usize = lead_shape.iter().product();
    let work = cols * nlevo.max(nlevi);

    match data_arr.as_float_slice() {
        FloatSlice::F32(ds) => {
            let mut out_vec = vec![0.0_f32; out_len];
            maybe_detach(py, work, || {
                rs_interp_hybrid_to_pressure_reduce_nd(
                    ds,
                    ps_fs,
                    hyam_s,
                    hybm_s,
                    levels_s,
                    p0,
                    &d_shape,
                    ax_lev,
                    ax_red,
                    red_kind,
                    intyp,
                    kxtrp,
                    spvl,
                    &mut out_vec,
                )
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
        FloatSlice::F64(ds) => {
            let mut out_vec = vec![0.0_f64; out_len];
            maybe_detach(py, work, || {
                rs_interp_hybrid_to_pressure_reduce_nd(
                    ds,
                    ps_fs,
                    hyam_s,
                    hybm_s,
                    levels_s,
                    p0,
                    &d_shape,
                    ax_lev,
                    ax_red,
                    red_kind,
                    intyp,
                    kxtrp,
                    spvl,
                    &mut out_vec,
                )
            })
            .map_err(PyValueError::new_err)?;
            vec_to_py_nd(py, out_vec, &out_shape)
        }
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "vinth2p")?;
    // 14 legacy kernels
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_pa, &m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_pa, &m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(ddelta_pressure_hybrid_pa, &m)?)?;
    m.add_function(wrap_pyfunction!(ddelta_pressure_hybrid_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dpressure_at_hybrid_levels_pa, &m)?)?;
    m.add_function(wrap_pyfunction!(dpressure_at_hybrid_levels_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dgeopotential_height_hybrid_corder_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes, &m)?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dsigma2hybrid_nodes_corder_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_nodes_corder_pa_into, &m)?)?;
    m.add_function(wrap_pyfunction!(dvinth2p_ecmwf_nodes_corder_pa_into, &m)?)?;
    // 5 modern zero-transpose ND APIs
    m.add_function(wrap_pyfunction!(delta_pressure_hybrid_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(geopotential_height_hybrid_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_hydrostatic_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_hybrid_to_pressure_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_hybrid_to_pressure_reduce_nd, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
