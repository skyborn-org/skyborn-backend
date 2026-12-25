//! Autocorrelation variance adjustments (Yue-Wang, Hamed-Rao), pre-whitening
//! (PW / TFPW), and pure-Rust `O(n log n)` radix-2 real-input FFT autocovariance.

use super::score::{compute_average_ranks, compute_s_and_base_var, variance_without_ties};
use super::slope::SenScratch;
use super::{dot_product, FFT_MIN_LAG, FFT_MIN_N};

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

#[derive(Default)]
pub(super) struct RealFftPlan {
    m: usize,
    n2: usize,
    bitrev: Vec<u32>,
    twiddles_half: Vec<Complex>, // exp(-i 2pi k / n2) for k = 0..n2/2
    twiddles_full: Vec<Complex>, // exp(+i 2pi k / m) for k = 0..n2
    buf: Vec<Complex>,
    power: Vec<f64>,
}

impl RealFftPlan {
    fn prepare(&mut self, n: usize) {
        let m = (2 * n).next_power_of_two().max(4);
        if self.m == m {
            return;
        }
        let n2 = m / 2;
        self.m = m;
        self.n2 = n2;

        let bits = n2.trailing_zeros();
        self.bitrev.resize(n2, 0);
        for (i, slot) in self.bitrev.iter_mut().enumerate() {
            *slot = (i as u32).reverse_bits() >> (32 - bits);
        }

        self.twiddles_half.resize(n2 / 2, Complex::default());
        let step_half = -2.0 * std::f64::consts::PI / (n2 as f64);
        for (k, slot) in self.twiddles_half.iter_mut().enumerate() {
            let (s, c) = ((k as f64) * step_half).sin_cos();
            *slot = Complex { re: c, im: s };
        }

        self.twiddles_full.resize(n2 + 1, Complex::default());
        let step_full = 2.0 * std::f64::consts::PI / (m as f64);
        for (k, slot) in self.twiddles_full.iter_mut().enumerate() {
            let (s, c) = ((k as f64) * step_full).sin_cos();
            *slot = Complex { re: c, im: s };
        }

        self.buf.resize(n2, Complex::default());
        self.power.resize(n2 + 1, 0.0);
    }

    fn fft_n2_inplace(&mut self) {
        let n2 = self.n2;
        for i in 0..n2 {
            let j = self.bitrev[i] as usize;
            if i < j {
                self.buf.swap(i, j);
            }
        }
        let mut half = 1usize;
        while half < n2 {
            let step = half * 2;
            let tw_stride = n2 / step;
            let mut base = 0usize;
            while base < n2 {
                for k in 0..half {
                    let w = self.twiddles_half[k * tw_stride];
                    let a = self.buf[base + k];
                    let b = self.buf[base + k + half];
                    let wb = Complex {
                        re: w.re * b.re - w.im * b.im,
                        im: w.re * b.im + w.im * b.re,
                    };
                    self.buf[base + k] = Complex {
                        re: a.re + wb.re,
                        im: a.im + wb.im,
                    };
                    self.buf[base + k + half] = Complex {
                        re: a.re - wb.re,
                        im: a.im - wb.im,
                    };
                }
                base += step;
            }
            half = step;
        }
    }

    /// Compute exact linear autocovariance `acov[lag] = sum_{i=0}^{n-1-lag} x[i] * x[i + lag]`
    /// for `lag = 1..=eff_lag` (stored in `out[0..eff_lag]`, i.e. `out[lag - 1]`).
    pub(super) fn linear_autocov_lags(&mut self, x: &[f64], eff_lag: usize, out: &mut [f64]) {
        let n = x.len();
        self.prepare(n);
        let n2 = self.n2;

        // Pack `x[0..n]` zero-padded to `M = 2 * n2` into `n2` complex numbers.
        let full_pairs = n / 2;
        for j in 0..full_pairs {
            self.buf[j] = Complex {
                re: x[2 * j],
                im: x[2 * j + 1],
            };
        }
        if n % 2 == 1 {
            self.buf[full_pairs] = Complex {
                re: x[n - 1],
                im: 0.0,
            };
            for slot in &mut self.buf[full_pairs + 1..n2] {
                *slot = Complex::default();
            }
        } else {
            for slot in &mut self.buf[full_pairs..n2] {
                *slot = Complex::default();
            }
        }

        // Forward real-input FFT via half-size complex FFT.
        self.fft_n2_inplace();

        let z0 = self.buf[0];
        let x0 = z0.re + z0.im;
        let xn2 = z0.re - z0.im;
        self.power[0] = x0 * x0;
        self.power[n2] = xn2 * xn2;

        for k in 1..n2 / 2 {
            let zk = self.buf[k];
            let znk = self.buf[n2 - k];
            let a_re = 0.5 * (zk.re + znk.re);
            let a_im = 0.5 * (zk.im - znk.im);
            let b_re = 0.5 * (zk.im + znk.im);
            let b_im = -0.5 * (zk.re - znk.re);
            let tw = self.twiddles_full[k]; // exp(+i 2pi k / M)
                                            // W_M^k = conj(tw) = tw.re - i * tw.im
            let wb_re = tw.re * b_re + tw.im * b_im;
            let wb_im = tw.re * b_im - tw.im * b_re;
            let xr_k = a_re + wb_re;
            let xi_k = a_im + wb_im;
            let xr_nk = a_re - wb_re;
            let xi_nk = -a_im + wb_im;
            self.power[k] = xr_k * xr_k + xi_k * xi_k;
            self.power[n2 - k] = xr_nk * xr_nk + xi_nk * xi_nk;
        }
        if n2 >= 2 {
            let zh = self.buf[n2 / 2];
            self.power[n2 / 2] = zh.re * zh.re + zh.im * zh.im;
        }

        // Pack real-even power spectrum into conj(Z_inv) for inverse transform via forward FFT.
        self.buf[0] = Complex {
            re: 0.5 * (self.power[0] + self.power[n2]),
            im: -0.5 * (self.power[0] - self.power[n2]),
        };
        for k in 1..n2 {
            let pk = self.power[k];
            let pnk = self.power[n2 - k];
            let a_y = 0.5 * (pk + pnk);
            let diff = 0.5 * (pk - pnk);
            let tw = self.twiddles_full[k];
            let by_re = diff * tw.re;
            let by_im = diff * tw.im;
            // Z_inv[k] = (a_y - by_im) + i * by_re  => conj(Z_inv[k]) = (a_y - by_im, -by_re)
            self.buf[k] = Complex {
                re: a_y - by_im,
                im: -by_re,
            };
        }

        self.fft_n2_inplace();

        let inv_n2 = 1.0 / (n2 as f64);
        for lag in 1..=eff_lag {
            let j = lag / 2;
            let val = if lag % 2 == 0 {
                self.buf[j].re * inv_n2
            } else {
                -self.buf[j].im * inv_n2
            };
            out[lag - 1] = val;
        }
    }
}

/// 4-lag register-unrolled direct autocovariance for short series or small `eff_lag`.
pub(super) fn autocov_lags_unrolled4(x: &[f64], eff_lag: usize, out: &mut [f64]) {
    let n = x.len();
    let mut lag = 1usize;
    while lag + 3 <= eff_lag {
        let l0 = lag;
        let l1 = lag + 1;
        let l2 = lag + 2;
        let l3 = lag + 3;
        let limit = n - l3;

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;

        let x_base = &x[..limit];
        let x0 = &x[l0..l0 + limit];
        let x1 = &x[l1..l1 + limit];
        let x2 = &x[l2..l2 + limit];
        let x3 = &x[l3..l3 + limit];

        for i in 0..limit {
            let xi = x_base[i];
            s0 += xi * x0[i];
            s1 += xi * x1[i];
            s2 += xi * x2[i];
            s3 += xi * x3[i];
        }
        for i in limit..n - l2 {
            let xi = x[i];
            s0 += xi * x[i + l0];
            s1 += xi * x[i + l1];
            s2 += xi * x[i + l2];
        }
        for i in n - l2..n - l1 {
            let xi = x[i];
            s0 += xi * x[i + l0];
            s1 += xi * x[i + l1];
        }
        if n > l0 {
            for i in n - l1..n - l0 {
                s0 += x[i] * x[i + l0];
            }
        }

        out[l0 - 1] = s0;
        out[l1 - 1] = s1;
        out[l2 - 1] = s2;
        out[l3 - 1] = s3;
        lag += 4;
    }
    while lag <= eff_lag {
        out[lag - 1] = dot_product(&x[..n - lag], &x[lag..n]);
        lag += 1;
    }
}

#[inline]
fn compute_autocov_lags(x: &[f64], eff_lag: usize, out: &mut [f64], fft: &mut RealFftPlan) {
    if eff_lag == 0 {
        return;
    }
    let n = x.len();
    if n >= FFT_MIN_N && eff_lag >= FFT_MIN_LAG {
        fft.linear_autocov_lags(x, eff_lag, out);
    } else {
        autocov_lags_unrolled4(x, eff_lag, out);
    }
}

// ============================================================================
// Variance Adjustments (Yue-Wang, Hamed-Rao, Pre-Whitening, TFPW)
// ============================================================================

pub(super) struct MkWorkScratch {
    pub(super) sorted: Vec<f64>,
    pub(super) sort_tmp: Vec<f64>,
    pub(super) centered: Vec<f64>,
    pub(super) detrended: Vec<f64>,
    pub(super) acov: Vec<f64>,
    pub(super) indices: Vec<usize>,
    pub(super) ranks: Vec<f64>,
    pub(super) fft: RealFftPlan,
    pub(super) sen: SenScratch,
}

impl MkWorkScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            sorted: vec![0.0; n],
            sort_tmp: vec![0.0; n],
            centered: vec![0.0; n],
            detrended: vec![0.0; n],
            acov: vec![0.0; n],
            indices: vec![0; n],
            ranks: vec![0.0; n],
            fft: RealFftPlan::default(),
            sen: SenScratch::default(),
        }
    }

    pub(super) fn ensure_len(&mut self, n: usize) {
        if self.sorted.len() < n {
            self.sorted.resize(n, 0.0);
            self.sort_tmp.resize(n, 0.0);
            self.centered.resize(n, 0.0);
            self.detrended.resize(n, 0.0);
            self.acov.resize(n, 0.0);
            self.indices.resize(n, 0);
            self.ranks.resize(n, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn modified_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    max_lag: i32,
    centered: &mut [f64],
    detrended: &mut [f64],
    acov: &mut [f64],
    fft: &mut RealFftPlan,
) -> f64 {
    let n = y.len();
    if max_lag <= 0 {
        return base_var;
    }
    if n == 0 {
        return f64::NAN;
    }

    let mut sum_det = 0.0_f64;
    for i in 0..n {
        let d = y[i] - ((i + 1) as f64) * slope;
        detrended[i] = d;
        sum_det += d;
    }
    let nf = n as f64;
    let mean_val = sum_det / nf;
    for i in 0..n {
        centered[i] = detrended[i] - mean_val;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    compute_autocov_lags(&centered[..n], eff_lag, &mut acov[..eff_lag], fft);
    let mut n_star = 1.0_f64;
    let inv_n = 1.0 / nf;
    let inv_denom = 1.0 / denom;
    for lag in 1..=eff_lag {
        let numer = acov[lag - 1];
        n_star += 2.0 * (1.0 - (lag as f64) * inv_n) * (numer * inv_denom);
    }
    base_var * n_star
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hamed_rao_variance_with_slope_lag(
    y: &[f64],
    base_var: f64,
    slope: f64,
    interval: f64,
    max_lag: i32,
    indices: &mut [usize],
    ranks: &mut [f64],
    centered: &mut [f64],
    acov: &mut [f64],
    fft: &mut RealFftPlan,
) -> f64 {
    let n = y.len();
    if n < 3 || max_lag <= 0 {
        return base_var;
    }

    for i in 0..n {
        centered[i] = y[i] - ((i + 1) as f64) * slope;
    }
    compute_average_ranks(&centered[..n], &mut indices[..n], &mut ranks[..n]);
    let mean_rank = 0.5 * ((n + 1) as f64);
    for i in 0..n {
        centered[i] = ranks[i] - mean_rank;
    }
    let denom = dot_product(&centered[..n], &centered[..n]);
    if denom == 0.0 {
        return f64::NAN;
    }

    let eff_lag = (max_lag as usize).min(n - 1);
    compute_autocov_lags(&centered[..n], eff_lag, &mut acov[..eff_lag], fft);
    let inv_denom = 1.0 / denom;
    let mut sni = 0.0_f64;
    for lag in 1..=eff_lag {
        let acf = acov[lag - 1] * inv_denom;
        if acf < -interval || acf > interval {
            let rem = (n - lag) as f64;
            let weight = rem * (rem - 1.0) * (rem - 2.0);
            sni += weight * acf;
        }
    }
    let nf = n as f64;
    let n_ns = 1.0 + 2.0 * sni / (nf * (nf - 1.0) * (nf - 2.0));
    base_var * n_ns
}

#[inline]
fn lag1_autocorr(x: &[f64], centered: &mut [f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let nf = n as f64;
    let mut sum = 0.0_f64;
    for &v in x {
        sum += v;
    }
    let mean = sum / nf;
    for i in 0..n {
        centered[i] = x[i] - mean;
    }
    let acov0 = dot_product(&centered[..n], &centered[..n]);
    if acov0 == 0.0 {
        return f64::NAN;
    }
    let acov1 = dot_product(&centered[..n - 1], &centered[1..n]);
    acov1 / acov0
}

pub(super) fn pre_whiten_stats_series(y: &[f64], sc: &mut MkWorkScratch) -> (f64, f64) {
    let n = y.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let acf1 = lag1_autocorr(y, &mut sc.centered);
    let stat_n = n - 1;
    if !acf1.is_finite() {
        return (0.0, variance_without_ties(stat_n));
    }
    for i in 0..stat_n {
        sc.detrended[i] = y[i + 1] - y[i] * acf1;
    }
    compute_s_and_base_var(
        &sc.detrended[..stat_n],
        &mut sc.sorted[..stat_n],
        &mut sc.sort_tmp[..stat_n],
    )
}

pub(super) fn trend_free_pre_whiten_stats_series(
    y: &[f64],
    slope: f64,
    sc: &mut MkWorkScratch,
) -> (f64, f64) {
    let n = y.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    for i in 0..n {
        sc.detrended[i] = y[i] - ((i + 1) as f64) * slope;
    }
    let acf1 = lag1_autocorr(&sc.detrended[..n], &mut sc.centered);
    let stat_n = n - 1;
    if !acf1.is_finite() {
        return (0.0, variance_without_ties(stat_n));
    }
    for i in 0..stat_n {
        sc.centered[i] = sc.detrended[i + 1] - sc.detrended[i] * acf1 + ((i + 1) as f64) * slope;
    }
    compute_s_and_base_var(
        &sc.centered[..stat_n],
        &mut sc.sorted[..stat_n],
        &mut sc.sort_tmp[..stat_n],
    )
}
