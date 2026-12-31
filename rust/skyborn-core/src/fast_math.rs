//! Table-driven, division-free `exp`, `ln`, and `pow` kernels shared across pure-Rust
//! `skyborn-*` crates.
//!
//! Uses a 64-entry `exp` table (512 B) and a 129-entry `ln` table (~2 KiB) with FMA
//! Cody-Waite reduction and both degree-5 (`< 1e-13` relative error) and degree-6
//! (`*_hp`, `< 1e-15` relative error) polynomials, falling back to `std` outside normal
//! IEEE 754 bounds. Bit-exact `exp(0) == 1.0` and `ln(1) == 0.0`.

const LN2_HI: f64 = 0.6931471801362932;
const LN2_LO: f64 = 4.236521365809284e-10;
const LN2_64_HI: f64 = 0.01083042468962958;
const LN2_64_LO: f64 = 6.619564634077006e-12;
const INV_LN2_64: f64 = 92.33248261689366;

const EXP64_BITS: [u64; 64] = [
    0x3ff0000000000000,
    0x3ff02c9a3e778061,
    0x3ff059b0d3158574,
    0x3ff0874518759bc8,
    0x3ff0b5586cf9890f,
    0x3ff0e3ec32d3d1a2,
    0x3ff11301d0125b51,
    0x3ff1429aaea92de0,
    0x3ff172b83c7d517b,
    0x3ff1a35beb6fcb75,
    0x3ff1d4873168b9aa,
    0x3ff2063b88628cd6,
    0x3ff2387a6e756238,
    0x3ff26b4565e27cdd,
    0x3ff29e9df51fdee1,
    0x3ff2d285a6e4030b,
    0x3ff306fe0a31b715,
    0x3ff33c08b26416ff,
    0x3ff371a7373aa9cb,
    0x3ff3a7db34e59ff7,
    0x3ff3dea64c123422,
    0x3ff4160a21f72e2a,
    0x3ff44e086061892d,
    0x3ff486a2b5c13cd0,
    0x3ff4bfdad5362a27,
    0x3ff4f9b2769d2ca7,
    0x3ff5342b569d4f82,
    0x3ff56f4736b527da,
    0x3ff5ab07dd485429,
    0x3ff5e76f15ad2148,
    0x3ff6247eb03a5585,
    0x3ff6623882552225,
    0x3ff6a09e667f3bcd,
    0x3ff6dfb23c651a2f,
    0x3ff71f75e8ec5f74,
    0x3ff75feb564267c9,
    0x3ff7a11473eb0187,
    0x3ff7e2f336cf4e62,
    0x3ff82589994cce13,
    0x3ff868d99b4492ed,
    0x3ff8ace5422aa0db,
    0x3ff8f1ae99157736,
    0x3ff93737b0cdc5e5,
    0x3ff97d829fde4e50,
    0x3ff9c49182a3f090,
    0x3ffa0c667b5de565,
    0x3ffa5503b23e255d,
    0x3ffa9e6b5579fdbf,
    0x3ffae89f995ad3ad,
    0x3ffb33a2b84f15fb,
    0x3ffb7f76f2fb5e47,
    0x3ffbcc1e904bc1d2,
    0x3ffc199bdd85529c,
    0x3ffc67f12e57d14b,
    0x3ffcb720dcef9069,
    0x3ffd072d4a07897c,
    0x3ffd5818dcfba487,
    0x3ffda9e603db3285,
    0x3ffdfc97337b9b5f,
    0x3ffe502ee78b3ff6,
    0x3ffea4afa2a490da,
    0x3ffefa1bee615a27,
    0x3fff50765b6e4540,
    0x3fffa7c1819e90d8,
];

const LN129_INV_C: [f64; 129] = [
    1.0,
    0.9922480620155039,
    0.9846153846153847,
    0.9770992366412213,
    0.9696969696969697,
    0.9624060150375939,
    0.9552238805970149,
    0.9481481481481482,
    0.9411764705882353,
    0.9343065693430657,
    0.927536231884058,
    0.920863309352518,
    0.9142857142857143,
    0.9078014184397163,
    0.9014084507042254,
    0.8951048951048951,
    0.8888888888888888,
    0.8827586206896552,
    0.8767123287671232,
    0.8707482993197279,
    0.8648648648648649,
    0.8590604026845637,
    0.8533333333333334,
    0.847682119205298,
    0.8421052631578947,
    0.8366013071895425,
    0.8311688311688312,
    0.8258064516129032,
    0.8205128205128205,
    0.8152866242038217,
    0.810126582278481,
    0.8050314465408805,
    0.8,
    0.7950310559006211,
    0.7901234567901234,
    0.7852760736196319,
    0.7804878048780488,
    0.7757575757575758,
    0.7710843373493976,
    0.7664670658682635,
    0.7619047619047619,
    0.757396449704142,
    0.7529411764705882,
    0.7485380116959064,
    0.7441860465116279,
    0.7398843930635838,
    0.735632183908046,
    0.7314285714285714,
    0.7272727272727273,
    0.7231638418079096,
    0.7191011235955056,
    0.7150837988826816,
    0.7111111111111111,
    0.7071823204419889,
    0.7032967032967034,
    0.6994535519125683,
    0.6956521739130435,
    0.6918918918918919,
    0.6881720430107527,
    0.6844919786096256,
    0.6808510638297872,
    0.6772486772486772,
    0.6736842105263158,
    0.6701570680628273,
    0.6666666666666666,
    0.6632124352331606,
    0.6597938144329897,
    0.6564102564102564,
    0.6530612244897959,
    0.649746192893401,
    0.6464646464646465,
    0.6432160804020101,
    0.64,
    0.6368159203980099,
    0.6336633663366337,
    0.6305418719211823,
    0.6274509803921569,
    0.624390243902439,
    0.6213592233009708,
    0.6183574879227053,
    0.6153846153846154,
    0.6124401913875598,
    0.6095238095238096,
    0.6066350710900474,
    0.6037735849056604,
    0.6009389671361502,
    0.5981308411214953,
    0.5953488372093023,
    0.5925925925925926,
    0.5898617511520737,
    0.5871559633027523,
    0.5844748858447488,
    0.5818181818181818,
    0.579185520361991,
    0.5765765765765766,
    0.5739910313901345,
    0.5714285714285714,
    0.5688888888888889,
    0.5663716814159292,
    0.5638766519823789,
    0.5614035087719298,
    0.5589519650655022,
    0.5565217391304348,
    0.5541125541125541,
    0.5517241379310345,
    0.5493562231759657,
    0.5470085470085471,
    0.5446808510638298,
    0.5423728813559322,
    0.540084388185654,
    0.5378151260504201,
    0.5355648535564853,
    0.5333333333333333,
    0.5311203319502075,
    0.5289256198347108,
    0.5267489711934157,
    0.5245901639344263,
    0.5224489795918368,
    0.5203252032520326,
    0.5182186234817814,
    0.5161290322580645,
    0.5140562248995983,
    0.512,
    0.5099601593625498,
    0.5079365079365079,
    0.5059288537549407,
    0.5039370078740157,
    0.5019607843137255,
    0.5,
];

const LN129_LN_C: [f64; 129] = [
    0.0,
    0.007782140442054949,
    0.015504186535965254,
    0.02316705928153438,
    0.030771658666753687,
    0.0383188643021366,
    0.0458095360312942,
    0.053244514518812285,
    0.06062462181643484,
    0.06795066190850775,
    0.07522342123758753,
    0.08244366921107459,
    0.08961215868968714,
    0.09672962645855111,
    0.10379679368164356,
    0.11081436634029011,
    0.11778303565638346,
    0.12470347850095724,
    0.13157635778871926,
    0.13840232285911913,
    0.1451820098444979,
    0.15191604202584197,
    0.15860503017663857,
    0.16524957289530717,
    0.17185025692665923,
    0.1784076574728183,
    0.184922338494012,
    0.19139485299962947,
    0.19782574332991987,
    0.2042155414286909,
    0.21056476910734964,
    0.21687393830061436,
    0.22314355131420976,
    0.22937410106484582,
    0.2355660713127669,
    0.24171993688714516,
    0.24783616390458127,
    0.25391520998096345,
    0.25995752443692605,
    0.26596354849713794,
    0.27193371548364176,
    0.2778684510034563,
    0.2837681731306446,
    0.28963329258304266,
    0.2954642128938359,
    0.3012613305781618,
    0.3070250352949119,
    0.3127557100038969,
    0.3184537311185346,
    0.324119468654212,
    0.329753286372468,
    0.3353555419211378,
    0.3409265869705932,
    0.34646676734620857,
    0.3519764231571782,
    0.3574558889218038,
    0.3629054936893685,
    0.3683255611587076,
    0.37371640979358406,
    0.37907835293496944,
    0.38441169891033206,
    0.3897167511400252,
    0.394993808240869,
    0.4002431641270127,
    0.4054651081081644,
    0.4106599249852684,
    0.415827895143711,
    0.42096929464412963,
    0.4260843953109001,
    0.4311734648183713,
    0.43623676677491807,
    0.4412745608048752,
    0.44628710262841953,
    0.45127464413945856,
    0.4562374334815876,
    0.46117571512217015,
    0.46608972992459924,
    0.470979715218791,
    0.4758459048699639,
    0.4806885293457519,
    0.4855078157817008,
    0.4903039880451938,
    0.4950772667978515,
    0.4998278695564493,
    0.5045560107523953,
    0.5092619017898079,
    0.5139457511022343,
    0.5186077642080457,
    0.5232481437645479,
    0.5278670896208424,
    0.5324647988694718,
    0.5370414658968836,
    0.5415972824327444,
    0.5461324375981357,
    0.5506471179526623,
    0.5551415075405016,
    0.5596157879354227,
    0.564070138284803,
    0.5685047353526688,
    0.5729197535617855,
    0.5773153650348236,
    0.5816917396346225,
    0.5860490450035782,
    0.5903874466021763,
    0.5947071077466928,
    0.5990081896460834,
    0.6032908514380843,
    0.6075552502245418,
    0.6118015411059929,
    0.616029877215514,
    0.6202404097518576,
    0.6244332880118935,
    0.6286086594223741,
    0.6327666695710378,
    0.6369074622370692,
    0.6410311794209312,
    0.6451379613735847,
    0.6492279466251099,
    0.6533012720127457,
    0.65735807270836,
    0.661398482245365,
    0.6654226325450905,
    0.6694306539426292,
    0.6734226752121667,
    0.6773988235918061,
    0.6813592248079031,
    0.6853040030989194,
    0.689233281238809,
    std::f64::consts::LN_2,
];

#[inline(always)]
fn fast_exp_f64_unchecked(x: f64) -> f64 {
    let j = (x * INV_LN2_64).round();
    let j_i = j as i64;
    let r = j.mul_add(-LN2_64_LO, j.mul_add(-LN2_64_HI, x));

    const C2: f64 = 0.5;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;

    let poly = r.mul_add(
        r.mul_add(r.mul_add(r.mul_add(r.mul_add(C5, C4), C3), C2), 1.0),
        1.0,
    );
    let idx = (j_i & 63) as usize;
    let k = j_i >> 6;
    let scale = f64::from_bits(EXP64_BITS[idx].wrapping_add((k as u64) << 52));
    scale * poly
}

#[inline(always)]
fn fast_ln_f64_unchecked(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) as i64 - 1023) as f64;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let idx = ((mant + (1_u64 << 44)) >> 45) as usize;
    let m = f64::from_bits(mant | 0x3ff0_0000_0000_0000);
    let r = m.mul_add(LN129_INV_C[idx], -1.0);

    const D2: f64 = -0.5;
    const D3: f64 = 1.0 / 3.0;
    const D4: f64 = -0.25;
    const D5: f64 = 0.2;

    let poly = r * r.mul_add(r.mul_add(r.mul_add(r.mul_add(D5, D4), D3), D2), 1.0);
    e.mul_add(LN2_HI, e.mul_add(LN2_LO, LN129_LN_C[idx] + poly))
}

/// Fast table-driven `exp(x)` for `f64` (`< 1e-13` relative error).
#[inline(always)]
pub fn fast_exp_f64(x: f64) -> f64 {
    if !(x > -707.0 && x < 708.0) {
        return x.exp();
    }
    fast_exp_f64_unchecked(x)
}

/// Fast table-driven, division-free `ln(x)` for positive finite normal `f64` (`< 1e-13` relative error).
#[inline(always)]
pub fn fast_ln_f64(x: f64) -> f64 {
    if !(x >= 2.2250738585072014e-308 && x.is_finite()) {
        return x.ln();
    }
    fast_ln_f64_unchecked(x)
}

/// Fast `base.powf(exp)` via `fast_exp_f64(exp * fast_ln_f64(base))`.
#[inline(always)]
pub fn fast_pow_f64(base: f64, exp: f64) -> f64 {
    if base == 1.0 {
        1.0
    } else {
        fast_exp_f64(exp * fast_ln_f64(base))
    }
}

/// Batch 2-lane `exp` enabling instruction-level / SIMD vectorization.
#[inline(always)]
pub fn fast_exp_f64x2(xs: [f64; 2]) -> [f64; 2] {
    if xs[0] > -707.0 && xs[0] < 708.0 && xs[1] > -707.0 && xs[1] < 708.0 {
        [fast_exp_f64_unchecked(xs[0]), fast_exp_f64_unchecked(xs[1])]
    } else {
        [xs[0].exp(), xs[1].exp()]
    }
}

/// Batch 2-lane `ln` enabling instruction-level / SIMD vectorization.
#[inline(always)]
pub fn fast_ln_f64x2(xs: [f64; 2]) -> [f64; 2] {
    const MIN_NORM: f64 = 2.2250738585072014e-308;
    if xs[0] >= MIN_NORM && xs[0].is_finite() && xs[1] >= MIN_NORM && xs[1].is_finite() {
        [fast_ln_f64_unchecked(xs[0]), fast_ln_f64_unchecked(xs[1])]
    } else {
        [xs[0].ln(), xs[1].ln()]
    }
}

/// Batch 4-lane `exp` enabling instruction-level / SIMD vectorization.
#[inline(always)]
pub fn fast_exp_f64x4(xs: [f64; 4]) -> [f64; 4] {
    if xs[0] > -707.0
        && xs[0] < 708.0
        && xs[1] > -707.0
        && xs[1] < 708.0
        && xs[2] > -707.0
        && xs[2] < 708.0
        && xs[3] > -707.0
        && xs[3] < 708.0
    {
        [
            fast_exp_f64_unchecked(xs[0]),
            fast_exp_f64_unchecked(xs[1]),
            fast_exp_f64_unchecked(xs[2]),
            fast_exp_f64_unchecked(xs[3]),
        ]
    } else {
        [xs[0].exp(), xs[1].exp(), xs[2].exp(), xs[3].exp()]
    }
}

/// Batch 4-lane `ln` enabling instruction-level / SIMD vectorization.
#[inline(always)]
pub fn fast_ln_f64x4(xs: [f64; 4]) -> [f64; 4] {
    const MIN_NORM: f64 = 2.2250738585072014e-308;
    if xs[0] >= MIN_NORM
        && xs[0].is_finite()
        && xs[1] >= MIN_NORM
        && xs[1].is_finite()
        && xs[2] >= MIN_NORM
        && xs[2].is_finite()
        && xs[3] >= MIN_NORM
        && xs[3].is_finite()
    {
        [
            fast_ln_f64_unchecked(xs[0]),
            fast_ln_f64_unchecked(xs[1]),
            fast_ln_f64_unchecked(xs[2]),
            fast_ln_f64_unchecked(xs[3]),
        ]
    } else {
        [xs[0].ln(), xs[1].ln(), xs[2].ln(), xs[3].ln()]
    }
}

#[inline(always)]
fn fast_exp_f64_hp_unchecked(x: f64) -> f64 {
    let j = (x * INV_LN2_64).round();
    let j_i = j as i64;
    let r = j.mul_add(-LN2_64_LO, j.mul_add(-LN2_64_HI, x));

    const C2: f64 = 0.5;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;
    const C6: f64 = 1.0 / 720.0;

    let poly = r.mul_add(
        r.mul_add(
            r.mul_add(r.mul_add(r.mul_add(r.mul_add(C6, C5), C4), C3), C2),
            1.0,
        ),
        1.0,
    );
    let idx = (j_i & 63) as usize;
    let k = j_i >> 6;
    // SAFETY: idx is masked to 0..64.
    let bits = unsafe { *EXP64_BITS.get_unchecked(idx) };
    let scale = f64::from_bits(bits.wrapping_add((k as u64) << 52));
    scale * poly
}

#[inline(always)]
fn fast_ln_f64_hp_unchecked(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) as i64 - 1023) as f64;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let idx = ((mant + (1_u64 << 44)) >> 45) as usize;
    let m = f64::from_bits(mant | 0x3ff0_0000_0000_0000);
    // SAFETY: mant < 2^52 => (mant + 2^44) >> 45 <= 128, within the 129-entry lookup tables.
    let (inv_c, ln_c) = unsafe {
        (
            *LN129_INV_C.get_unchecked(idx),
            *LN129_LN_C.get_unchecked(idx),
        )
    };
    let r = m.mul_add(inv_c, -1.0);

    const D2: f64 = -0.5;
    const D3: f64 = 1.0 / 3.0;
    const D4: f64 = -0.25;
    const D5: f64 = 0.2;
    const D6: f64 = -1.0 / 6.0;

    let poly = r * r.mul_add(
        r.mul_add(r.mul_add(r.mul_add(r.mul_add(D6, D5), D4), D3), D2),
        1.0,
    );
    e.mul_add(LN2_HI, e.mul_add(LN2_LO, ln_c + poly))
}

/// Full-precision (`< 1e-15` relative error) table-driven `exp(x)` for `f64`.
#[inline(always)]
pub fn fast_exp_f64_hp(x: f64) -> f64 {
    if !(x > -707.0 && x < 708.0) {
        return x.exp();
    }
    fast_exp_f64_hp_unchecked(x)
}

/// Full-precision (`< 1e-15` relative error) table-driven `ln(x)` for positive finite normal `f64`.
#[inline(always)]
pub fn fast_ln_f64_hp(x: f64) -> f64 {
    if !(x >= 2.2250738585072014e-308 && x.is_finite()) {
        return x.ln();
    }
    fast_ln_f64_hp_unchecked(x)
}

/// Full-precision `base.powf(exp)` via `fast_exp_f64_hp(exp * fast_ln_f64_hp(base))`.
#[inline(always)]
pub fn fast_pow_f64_hp(base: f64, exp: f64) -> f64 {
    if base == 1.0 {
        1.0
    } else {
        fast_exp_f64_hp(exp * fast_ln_f64_hp(base))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_exp_f64_hp_x2_neon(
    x: core::arch::aarch64::float64x2_t,
) -> core::arch::aarch64::float64x2_t {
    use core::arch::aarch64::*;
    // SAFETY: `aarch64` mandates NEON; `vandq_s64(..., 63)` bounds `idx0`/`idx1` to `0..64` inside `EXP64_BITS`.
    unsafe {
        let inv_ln2_64 = vdupq_n_f64(INV_LN2_64);
        let neg_hi = vdupq_n_f64(-LN2_64_HI);
        let neg_lo = vdupq_n_f64(-LN2_64_LO);

        let j = vrndaq_f64(vmulq_f64(x, inv_ln2_64));
        let j_i = vcvtq_s64_f64(j);
        let r = vfmaq_f64(vfmaq_f64(x, j, neg_hi), j, neg_lo);

        let c6 = vdupq_n_f64(1.0 / 720.0);
        let c5 = vdupq_n_f64(1.0 / 120.0);
        let c4 = vdupq_n_f64(1.0 / 24.0);
        let c3 = vdupq_n_f64(1.0 / 6.0);
        let c2 = vdupq_n_f64(0.5);
        let one = vdupq_n_f64(1.0);

        let mut poly = vfmaq_f64(c5, r, c6);
        poly = vfmaq_f64(c4, r, poly);
        poly = vfmaq_f64(c3, r, poly);
        poly = vfmaq_f64(c2, r, poly);
        poly = vfmaq_f64(one, r, poly);
        poly = vfmaq_f64(one, r, poly);

        let idx_v = vandq_s64(j_i, vdupq_n_s64(63));
        let k_v = vshrq_n_s64::<6>(j_i);
        let idx0 = vgetq_lane_s64::<0>(idx_v) as usize;
        let idx1 = vgetq_lane_s64::<1>(idx_v) as usize;
        let tbl = vsetq_lane_u64::<1>(
            *EXP64_BITS.get_unchecked(idx1),
            vdupq_n_u64(*EXP64_BITS.get_unchecked(idx0)),
        );
        let exp_add = vshlq_n_u64::<52>(vreinterpretq_u64_s64(k_v));
        let scale = vreinterpretq_f64_u64(vaddq_u64(tbl, exp_add));
        vmulq_f64(scale, poly)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_ln_f64_hp_x2_neon(
    x: core::arch::aarch64::float64x2_t,
) -> core::arch::aarch64::float64x2_t {
    use core::arch::aarch64::*;
    // SAFETY: `aarch64` mandates NEON; 52-bit mantissa + `2^44` >> 45 bounds `idx0`/`idx1` to `0..=128` inside `LN129_*`.
    unsafe {
        let bits = vreinterpretq_u64_f64(x);
        let mant_mask = vdupq_n_u64(0x000f_ffff_ffff_ffff);
        let one_bits = vdupq_n_u64(0x3ff0_0000_0000_0000);
        let round_half = vdupq_n_u64(1_u64 << 44);

        let mant = vandq_u64(bits, mant_mask);
        let idx_v = vshrq_n_u64::<45>(vaddq_u64(mant, round_half));
        let m = vreinterpretq_f64_u64(vorrq_u64(mant, one_bits));

        let e_i64 = vsubq_s64(
            vreinterpretq_s64_u64(vshrq_n_u64::<52>(bits)),
            vdupq_n_s64(1023),
        );
        let e = vcvtq_f64_s64(e_i64);

        let idx0 = vgetq_lane_u64::<0>(idx_v) as usize;
        let idx1 = vgetq_lane_u64::<1>(idx_v) as usize;
        let inv_c = vsetq_lane_f64::<1>(
            *LN129_INV_C.get_unchecked(idx1),
            vdupq_n_f64(*LN129_INV_C.get_unchecked(idx0)),
        );
        let ln_c = vsetq_lane_f64::<1>(
            *LN129_LN_C.get_unchecked(idx1),
            vdupq_n_f64(*LN129_LN_C.get_unchecked(idx0)),
        );

        let neg_one = vdupq_n_f64(-1.0);
        let r = vfmaq_f64(neg_one, m, inv_c);

        let d6 = vdupq_n_f64(-1.0 / 6.0);
        let d5 = vdupq_n_f64(0.2);
        let d4 = vdupq_n_f64(-0.25);
        let d3 = vdupq_n_f64(1.0 / 3.0);
        let d2 = vdupq_n_f64(-0.5);
        let one = vdupq_n_f64(1.0);

        let mut poly = vfmaq_f64(d5, r, d6);
        poly = vfmaq_f64(d4, r, poly);
        poly = vfmaq_f64(d3, r, poly);
        poly = vfmaq_f64(d2, r, poly);
        poly = vfmaq_f64(one, r, poly);
        let tail = vfmaq_f64(ln_c, r, poly);

        let ln2_lo = vdupq_n_f64(LN2_LO);
        let ln2_hi = vdupq_n_f64(LN2_HI);
        vfmaq_f64(vfmaq_f64(tail, e, ln2_lo), e, ln2_hi)
    }
}

/// Batch 8-lane full-precision `exp` enabling SIMD / instruction-level parallelism.
#[inline(always)]
pub fn fast_exp_f64_hp_x8(xs: [f64; 8]) -> [f64; 8] {
    if xs[0] > -707.0
        && xs[0] < 708.0
        && xs[1] > -707.0
        && xs[1] < 708.0
        && xs[2] > -707.0
        && xs[2] < 708.0
        && xs[3] > -707.0
        && xs[3] < 708.0
        && xs[4] > -707.0
        && xs[4] < 708.0
        && xs[5] > -707.0
        && xs[5] < 708.0
        && xs[6] > -707.0
        && xs[6] < 708.0
        && xs[7] > -707.0
        && xs[7] < 708.0
    {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `aarch64` mandates NEON, and `xs`/`out` are 8-element `f64` arrays (4 valid 2-lane loads/stores).
        unsafe {
            use core::arch::aarch64::*;
            let v0 = fast_exp_f64_hp_x2_neon(vld1q_f64(xs.as_ptr()));
            let v1 = fast_exp_f64_hp_x2_neon(vld1q_f64(xs.as_ptr().add(2)));
            let v2 = fast_exp_f64_hp_x2_neon(vld1q_f64(xs.as_ptr().add(4)));
            let v3 = fast_exp_f64_hp_x2_neon(vld1q_f64(xs.as_ptr().add(6)));
            let mut out = [0.0_f64; 8];
            vst1q_f64(out.as_mut_ptr(), v0);
            vst1q_f64(out.as_mut_ptr().add(2), v1);
            vst1q_f64(out.as_mut_ptr().add(4), v2);
            vst1q_f64(out.as_mut_ptr().add(6), v3);
            out
        }
        #[cfg(not(target_arch = "aarch64"))]
        [
            fast_exp_f64_hp_unchecked(xs[0]),
            fast_exp_f64_hp_unchecked(xs[1]),
            fast_exp_f64_hp_unchecked(xs[2]),
            fast_exp_f64_hp_unchecked(xs[3]),
            fast_exp_f64_hp_unchecked(xs[4]),
            fast_exp_f64_hp_unchecked(xs[5]),
            fast_exp_f64_hp_unchecked(xs[6]),
            fast_exp_f64_hp_unchecked(xs[7]),
        ]
    } else {
        [
            xs[0].exp(),
            xs[1].exp(),
            xs[2].exp(),
            xs[3].exp(),
            xs[4].exp(),
            xs[5].exp(),
            xs[6].exp(),
            xs[7].exp(),
        ]
    }
}

/// Batch 4-lane full-precision `ln` enabling SIMD / instruction-level parallelism.
#[inline(always)]
pub fn fast_ln_f64_hp_x4(xs: [f64; 4]) -> [f64; 4] {
    const MIN_NORM: f64 = 2.2250738585072014e-308;
    if xs[0] >= MIN_NORM
        && xs[0].is_finite()
        && xs[1] >= MIN_NORM
        && xs[1].is_finite()
        && xs[2] >= MIN_NORM
        && xs[2].is_finite()
        && xs[3] >= MIN_NORM
        && xs[3].is_finite()
    {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `aarch64` mandates NEON, and `xs`/`out` are 4-element `f64` arrays (2 valid 2-lane loads/stores).
        unsafe {
            use core::arch::aarch64::*;
            let v0 = fast_ln_f64_hp_x2_neon(vld1q_f64(xs.as_ptr()));
            let v1 = fast_ln_f64_hp_x2_neon(vld1q_f64(xs.as_ptr().add(2)));
            let mut out = [0.0_f64; 4];
            vst1q_f64(out.as_mut_ptr(), v0);
            vst1q_f64(out.as_mut_ptr().add(2), v1);
            out
        }
        #[cfg(not(target_arch = "aarch64"))]
        [
            fast_ln_f64_hp_unchecked(xs[0]),
            fast_ln_f64_hp_unchecked(xs[1]),
            fast_ln_f64_hp_unchecked(xs[2]),
            fast_ln_f64_hp_unchecked(xs[3]),
        ]
    } else {
        [xs[0].ln(), xs[1].ln(), xs[2].ln(), xs[3].ln()]
    }
}

/// Batch compute `ln(src[i])` into `dst[i]` using 4-lane SIMD/unrolled full-precision `fast_ln_f64_hp`.
#[inline]
pub fn fast_ln_f64_hp_slice(src: &[f64], dst: &mut [f64]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 4 <= n {
        let out = fast_ln_f64_hp_x4([src[i], src[i + 1], src[i + 2], src[i + 3]]);
        dst[i] = out[0];
        dst[i + 1] = out[1];
        dst[i + 2] = out[2];
        dst[i + 3] = out[3];
        i += 4;
    }
    while i < n {
        dst[i] = fast_ln_f64_hp(src[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_accuracy_and_edges() {
        assert_eq!(fast_exp_f64(0.0).to_bits(), 1.0_f64.to_bits());
        assert!(fast_exp_f64(f64::NAN).is_nan());
        assert_eq!(fast_exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(fast_exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(fast_exp_f64(-800.0), 0.0);
        assert_eq!(fast_exp_f64(800.0), f64::INFINITY);

        let mut max_rel = 0.0_f64;
        for i in -5000..=5000 {
            let x = (i as f64) * 0.01;
            let exact = x.exp();
            let approx = fast_exp_f64(x);
            let rel = (approx - exact).abs() / exact;
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 1e-13, "max_rel={max_rel}");

        let batch4 = fast_exp_f64x4([-2.5, 0.0, 1.25, 12.0]);
        let batch2 = fast_exp_f64x2([-2.5, 12.0]);
        assert_eq!(batch4[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(batch4[0], batch2[0]);
        assert_eq!(batch4[3], batch2[1]);
        for (&a, x) in batch4.iter().zip([-2.5_f64, 0.0, 1.25, 12.0]) {
            assert!((a - x.exp()).abs() / x.exp() < 1e-13);
        }
    }

    #[test]
    fn fast_ln_accuracy_and_edges() {
        assert_eq!(fast_ln_f64(1.0).to_bits(), 0.0_f64.to_bits());
        assert!(fast_ln_f64(0.0).is_infinite() && fast_ln_f64(0.0).is_sign_negative());
        assert!(fast_ln_f64(-1.0).is_nan());
        assert!(fast_ln_f64(f64::NAN).is_nan());
        assert_eq!(fast_ln_f64(f64::INFINITY), f64::INFINITY);
        let sub = 1e-312_f64;
        assert!((fast_ln_f64(sub) - sub.ln()).abs() == 0.0);

        let mut max_rel = 0.0_f64;
        for i in -120..=60 {
            for k in 1..20 {
                let x = (10.0_f64).powf((i as f64) * 0.1) * (1.0 + (k as f64) * 0.07);
                let exact = x.ln();
                let approx = fast_ln_f64(x);
                let denom = exact.abs().max(1e-15);
                let rel = (approx - exact).abs() / denom;
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 1e-13, "max_rel={max_rel}");

        let xs4 = [0.5_f64, 1.0, 293.15, 1000.0];
        let l4 = fast_ln_f64x4(xs4);
        let l2 = fast_ln_f64x2([xs4[0], xs4[2]]);
        assert_eq!(l4[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(l4[0], l2[0]);
        assert_eq!(l4[2], l2[1]);
        for (&a, x) in l4.iter().zip(xs4) {
            let exact = x.ln();
            assert!((a - exact).abs() / exact.abs().max(1e-15) < 1e-13);
        }
    }

    #[test]
    fn fast_pow_accuracy() {
        assert_eq!(fast_pow_f64(1.0, 0.2854), 1.0);
        for p in [1000.0_f64, 925.0, 850.0, 700.0, 500.0, 200.0, 100.0] {
            for pp in [1000.0_f64, 970.0, 910.0, 880.0] {
                let exact = (p / pp).powf(287.04 / 1005.7);
                let approx = fast_pow_f64(p / pp, 287.04 / 1005.7);
                let rel = (approx - exact).abs() / exact;
                assert!(rel < 1e-13, "p={p}, pp={pp}, rel={rel}");
            }
        }
    }

    #[test]
    fn fast_hp_accuracy_and_edges() {
        assert_eq!(fast_exp_f64_hp(0.0).to_bits(), 1.0_f64.to_bits());
        assert!(fast_exp_f64_hp(f64::NAN).is_nan());
        assert_eq!(fast_exp_f64_hp(f64::INFINITY), f64::INFINITY);
        assert_eq!(fast_exp_f64_hp(f64::NEG_INFINITY), 0.0);
        assert_eq!(fast_exp_f64_hp(-800.0), 0.0);
        assert_eq!(fast_exp_f64_hp(800.0), f64::INFINITY);

        assert_eq!(fast_ln_f64_hp(1.0).to_bits(), 0.0_f64.to_bits());
        assert!(fast_ln_f64_hp(0.0).is_infinite() && fast_ln_f64_hp(0.0).is_sign_negative());
        assert!(fast_ln_f64_hp(-1.0).is_nan());
        assert!(fast_ln_f64_hp(f64::NAN).is_nan());
        assert_eq!(fast_ln_f64_hp(f64::INFINITY), f64::INFINITY);
        let sub = 1e-312_f64;
        assert_eq!(fast_ln_f64_hp(sub), sub.ln());

        let mut max_exp_rel = 0.0_f64;
        for i in -5000..=5000 {
            let x = (i as f64) * 0.01;
            let exact = x.exp();
            let approx = fast_exp_f64_hp(x);
            max_exp_rel = max_exp_rel.max((approx - exact).abs() / exact);
        }
        assert!(max_exp_rel < 1e-15, "max_exp_rel={max_exp_rel}");

        let mut max_ln_rel = 0.0_f64;
        for i in -120..=60 {
            for k in 1..20 {
                let x = (10.0_f64).powf((i as f64) * 0.1) * (1.0 + (k as f64) * 0.07);
                let exact = x.ln();
                let approx = fast_ln_f64_hp(x);
                max_ln_rel = max_ln_rel.max((approx - exact).abs() / exact.abs().max(1.0));
            }
        }
        assert!(max_ln_rel < 1e-15, "max_ln_rel={max_ln_rel}");

        let e8 = fast_exp_f64_hp_x8([-3.0, -1.0, 0.0, 0.5, 1.5, 2.5, -10.0, 10.0]);
        assert_eq!(e8[2].to_bits(), 1.0_f64.to_bits());
        for (a, x) in e8
            .iter()
            .zip([-3.0_f64, -1.0, 0.0, 0.5, 1.5, 2.5, -10.0, 10.0])
        {
            assert!((a - x.exp()).abs() / x.exp() < 1e-15);
        }

        let xs_ln = [0.5_f64, 1.0, 293.15, 1000.0, 1013.25, 0.001, 500.0];
        let mut dst_ln = [0.0_f64; 7];
        fast_ln_f64_hp_slice(&xs_ln, &mut dst_ln);
        assert_eq!(dst_ln[1].to_bits(), 0.0_f64.to_bits());
        for (idx, (&a, &x)) in dst_ln.iter().zip(xs_ln.iter()).enumerate() {
            let err = (a - x.ln()).abs() / x.ln().abs().max(1.0);
            assert!(
                err < 1e-15,
                "idx={idx} x={x} a={a} exact={} err={err:e}",
                x.ln()
            );
        }

        for p in [1000.0_f64, 850.0, 500.0, 200.0, 100.0] {
            let exact = (1000.0 / p).powf(0.2854);
            let approx = fast_pow_f64_hp(1000.0 / p, 0.2854);
            assert!((approx - exact).abs() / exact < 1e-15);
        }
    }
}
