//! Scene-adaptive optimizer: measures the finished OkLab image (after tone mapping, denoise and
//! sharpening) and derives small, bounded corrections so every photo lands in a well-exposed,
//! well-separated, correctly colored window regardless of the scene:
//!
//! - perceptual haze/black-floor removal (dehaze),
//! - midtone (key) correction toward a scene-aware target, gentle so low-key scenes stay moody,
//! - extra tonal separation only when the histogram is flat,
//! - saturation / vibrance trim from the 90th percentile chroma (lifts muted, calms neon),
//! - residual white-balance cast measured on near-neutral pixels only.

use crate::plane::Plane;
use crate::tone::s_curve;

/// How strongly each adaptive family applies for a look (0 = off, 1 = full).
#[derive(Clone, Copy, Debug)]
pub struct AdaptStrength {
    pub tone: f32,
    pub color: f32,
    pub cast: f32,
}

impl AdaptStrength {
    pub const OFF: Self = Self { tone: 0.0, color: 0.0, cast: 0.0 };

    pub fn scaled(self, k: f32) -> Self {
        Self { tone: self.tone * k, color: self.color * k, cast: self.cast * k }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adapt {
    /// Perceptual black floor to subtract (OkLab L).
    pub black: f32,
    /// Midtone exponent: `L' = L^gamma` (< 1 brightens).
    pub gamma: f32,
    /// Extra symmetric S-curve amplitude.
    pub contrast: f32,
    pub sat_mul: f32,
    pub vib_mul: f32,
    /// Chroma offset that cancels a residual color cast.
    pub cast_a: f32,
    pub cast_b: f32,
}

impl Adapt {
    pub const NEUTRAL: Self = Self { black: 0.0, gamma: 1.0, contrast: 0.0, sat_mul: 1.0, vib_mul: 1.0, cast_a: 0.0, cast_b: 0.0 };

    #[inline]
    pub fn tone(&self, l: f32) -> f32 {
        let mut y = l.clamp(0.0, 1.0);
        if self.black > 0.0 {
            y = ((y - self.black) / (1.0 - self.black)).max(0.0);
        }
        if self.gamma != 1.0 {
            y = y.powf(self.gamma);
        }
        if self.contrast > 0.0 {
            y = s_curve(y, self.contrast);
        }
        y
    }

    /// Cast offset weight: strongest in the midtones, tapering to the black and white points.
    #[inline]
    pub fn cast_weight(l: f32) -> f32 {
        0.4 + 0.6 * (4.0 * l * (1.0 - l)).max(0.0)
    }
}

fn pct(v: &[f32], p: f32) -> f32 {
    v[((v.len() as f32 - 1.0) * p) as usize]
}

/// Analyze a (denoised, sharpened) OkLab image and plan the adaptive corrections.
pub fn analyze(l: &Plane, a: &Plane, b: &Plane, scene: u8, k: AdaptStrength) -> Adapt {
    let n = l.d.len();
    if n < 256 || (k.tone <= 0.0 && k.color <= 0.0 && k.cast <= 0.0) {
        return Adapt::NEUTRAL;
    }
    let step = ((n / 120_000).max(1)) | 1;
    let mut ls: Vec<f32> = Vec::with_capacity(n / step + 1);
    let mut cs: Vec<f32> = Vec::with_capacity(n / step + 1);
    let (mut sa, mut sb, mut nn) = (0.0f32, 0.0f32, 0usize);
    for i in (0..n).step_by(step) {
        let lv = l.d[i];
        if !lv.is_finite() {
            continue;
        }
        let (av, bv) = (a.d[i], b.d[i]);
        let c = av.hypot(bv);
        ls.push(lv);
        if lv > 0.2 && lv < 0.95 {
            cs.push(c);
        }
        if lv > 0.25 && lv < 0.92 && c < 0.035 {
            sa += av;
            sb += bv;
            nn += 1;
        }
    }
    let total = ls.len();
    if total < 128 {
        return Adapt::NEUTRAL;
    }
    ls.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let (p02, p50, p98) = (pct(&ls, 0.02), pct(&ls, 0.5), pct(&ls, 0.98));
    let night = scene == 2;

    let mut out = Adapt::NEUTRAL;

    // Tone: dehaze -> key correction -> separation.
    if k.tone > 0.0 {
        if !night {
            out.black = ((p02 - 0.07) * 0.6).clamp(0.0, 0.05) * k.tone;
        }
        let m = ((p50 - out.black) / (1.0 - out.black)).clamp(0.0, 1.0);
        let target = match scene {
            2 => 0.42,
            1 => 0.56,
            _ => 0.58,
        };
        let reach = if night { 0.18 } else { 0.35 };
        let shift = ((target - m) * reach).clamp(-0.06, 0.08) * k.tone;
        if m > 0.05 && m < 0.95 {
            out.gamma = ((m + shift).ln() / m.ln()).clamp(0.82, 1.22);
        }
        let probe = Adapt { contrast: 0.0, ..out };
        let range = probe.tone(p98) - probe.tone(p02);
        out.contrast = ((0.82 - range) * 0.45).clamp(0.0, 0.14) * k.tone;
    }

    // Color: trim saturation from the 90th percentile chroma of the midtones.
    if k.color > 0.0 && cs.len() >= 128 {
        cs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let c90 = pct(&cs, 0.9);
        let mut sat = (1.0 + (0.13 - c90) * 0.8).clamp(0.92, 1.12);
        let mut vib = (1.0 + (0.12 - c90) * 3.0).clamp(0.7, 1.4);
        // Near-monochrome scenes have nothing to boost: amplifying their chroma only adds noise.
        let gate = ((c90 - 0.012) / 0.03).clamp(0.0, 1.0);
        if sat > 1.0 {
            sat = 1.0 + (sat - 1.0) * gate;
        }
        if vib > 1.0 {
            vib = 1.0 + (vib - 1.0) * gate;
        }
        out.sat_mul = 1.0 + (sat - 1.0) * k.color;
        out.vib_mul = 1.0 + (vib - 1.0) * k.color;
    }

    // Residual cast: only when enough near-neutral pixels exist to trust the measurement.
    if k.cast > 0.0 && nn >= 300 {
        let frac = nn as f32 / total as f32;
        if frac >= 0.04 {
            let (ma, mb) = (sa / nn as f32, sb / nn as f32);
            let mag = ma.hypot(mb);
            if mag > 0.005 {
                let conf = ((frac - 0.04) / 0.12).clamp(0.25, 1.0);
                let f = (0.5 * conf * k.cast).min(0.012 / mag);
                out.cast_a = -ma * f;
                out.cast_b = -mb * f;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: AdaptStrength = AdaptStrength { tone: 1.0, color: 1.0, cast: 1.0 };

    fn planes(w: usize, h: usize, f: impl Fn(usize, usize) -> (f32, f32, f32)) -> (Plane, Plane, Plane) {
        let (mut l, mut a, mut b) = (Plane::new(w, h), Plane::new(w, h), Plane::new(w, h));
        for y in 0..h {
            for x in 0..w {
                let (lv, av, bv) = f(x, y);
                l.d[y * w + x] = lv;
                a.d[y * w + x] = av;
                b.d[y * w + x] = bv;
            }
        }
        (l, a, b)
    }

    #[test]
    fn ramp_image_with_good_exposure_stays_almost_untouched() {
        let (l, a, b) = planes(200, 100, |x, _| (0.02 + 0.96 * x as f32 / 199.0, 0.0, 0.0));
        let ad = analyze(&l, &a, &b, 0, K);
        assert_eq!((ad.sat_mul, ad.vib_mul), (1.0, 1.0));
        assert!(ad.black < 0.01 && (ad.gamma - 1.0).abs() < 0.12 && ad.contrast < 0.05, "{:?}", ad);
    }

    #[test]
    fn hazy_flat_image_gets_dehazed_and_separated() {
        let (l, a, b) = planes(200, 100, |x, _| (0.30 + 0.40 * x as f32 / 199.0, 0.0, 0.0));
        let ad = analyze(&l, &a, &b, 0, K);
        assert!(ad.black > 0.0 && ad.contrast > 0.05, "{:?}", ad);
        let spread = ad.tone(0.70) - ad.tone(0.30);
        assert!(spread > 0.43, "range {}", spread);
    }

    #[test]
    fn dark_image_is_lifted_but_not_over_lifted() {
        let (l, a, b) = planes(200, 100, |x, _| (0.05 + 0.40 * x as f32 / 199.0, 0.0, 0.0));
        let ad = analyze(&l, &a, &b, 0, K);
        assert!(ad.gamma < 1.0 && ad.gamma >= 0.82, "{:?}", ad);
        assert!(ad.tone(0.25) > 0.25 && ad.tone(0.25) < 0.40);
    }

    #[test]
    fn night_scenes_keep_their_mood() {
        let ramp = |x: usize, _| (0.03 + 0.40 * x as f32 / 199.0, 0.0, 0.0);
        let (l, a, b) = planes(200, 100, ramp);
        let day = analyze(&l, &a, &b, 0, K);
        let night = analyze(&l, &a, &b, 2, K);
        assert!(night.gamma > day.gamma, "night {:?} day {:?}", night, day);
        assert_eq!(night.black, 0.0);
    }

    #[test]
    fn muted_scene_gains_color_and_neon_scene_loses_some() {
        let muted = planes(200, 100, |x, _| (0.3 + 0.4 * x as f32 / 199.0, 0.03, 0.02));
        let neon = planes(200, 100, |x, _| (0.3 + 0.4 * x as f32 / 199.0, 0.18, 0.15));
        let m = analyze(&muted.0, &muted.1, &muted.2, 0, K);
        let n = analyze(&neon.0, &neon.1, &neon.2, 0, K);
        assert!(m.sat_mul > 1.0 && m.vib_mul > 1.0, "{:?}", m);
        assert!(n.sat_mul < 1.0 && n.vib_mul < 1.0, "{:?}", n);
    }

    #[test]
    fn neutral_pixels_with_a_cast_are_corrected() {
        let (l, a, b) = planes(200, 100, |x, _| (0.3 + 0.4 * x as f32 / 199.0, 0.004, 0.02));
        let ad = analyze(&l, &a, &b, 0, K);
        assert!(ad.cast_b < -0.003 && ad.cast_b > -0.0121, "{:?}", ad);
        assert!(ad.cast_a < 0.0);
    }

    #[test]
    fn colorful_scenes_are_never_given_a_cast() {
        let (l, a, b) = planes(200, 100, |x, _| (0.3 + 0.4 * x as f32 / 199.0, 0.12, 0.10));
        let ad = analyze(&l, &a, &b, 0, K);
        assert_eq!((ad.cast_a, ad.cast_b), (0.0, 0.0));
    }

    #[test]
    fn off_strength_is_neutral_and_tone_is_monotonic() {
        let (l, a, b) = planes(64, 64, |x, _| (x as f32 / 63.0, 0.0, 0.0));
        assert_eq!(analyze(&l, &a, &b, 0, AdaptStrength::OFF), Adapt::NEUTRAL);
        let ad = Adapt { black: 0.04, gamma: 0.9, contrast: 0.1, ..Adapt::NEUTRAL };
        let mut last = -1.0;
        for i in 0..=200 {
            let v = ad.tone(i as f32 / 200.0);
            assert!(v >= last);
            last = v;
        }
        assert!((ad.tone(1.0) - 1.0).abs() < 1e-5 && ad.tone(0.0) == 0.0);
    }
}
