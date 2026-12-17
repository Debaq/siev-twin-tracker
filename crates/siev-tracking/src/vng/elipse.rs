//! Ajuste de elipse a los puntos del borde de la pupila.
//!
//! Fitzgibbon (minimos cuadrados directo, version estable de Halir y Flusser)
//! dentro de un RANSAC: los puntos del borde que no son de la pupila (parpado,
//! pestañas, ventana) quedan fuera del consenso. La pupila parcialmente tapada
//! da asi el centro y los semiejes de la pupila entera, no de la parte visible.

use image::GrayImage;
use nalgebra::{Matrix3, Vector3};

/// Elipse: centro, semiejes `a >= b` y angulo del eje mayor en grados
/// (sistema de imagen, y hacia abajo), en (-90, 90].
#[derive(Clone, Copy, Debug)]
pub struct Elipse {
    pub cx: f32,
    pub cy: f32,
    pub a: f32,
    pub b: f32,
    pub ang: f32,
}

impl Elipse {
    /// Distancia aproximada de un punto a la elipse (a lo largo del rayo desde el centro).
    fn distancia(&self, x: f32, y: f32) -> f32 {
        let (s, c) = self.ang.to_radians().sin_cos();
        let (dx, dy) = (x - self.cx, y - self.cy);
        let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
        let rho = ((u / self.a).powi(2) + (v / self.b).powi(2)).sqrt();
        if rho < 1e-6 {
            return self.b;
        }
        (rho - 1.0).abs() * (u * u + v * v).sqrt() / rho
    }
}

/// Ajuste directo de Fitzgibbon con puntos normalizados.
pub fn ajustar(pts: &[(f32, f32)]) -> Option<Elipse> {
    let n = pts.len();
    if n < 5 {
        return None;
    }
    let (mx, my) = pts.iter().fold((0.0f64, 0.0f64), |a, p| (a.0 + p.0 as f64, a.1 + p.1 as f64));
    let (mx, my) = (mx / n as f64, my / n as f64);
    let s = (pts.iter().map(|p| (p.0 as f64 - mx).powi(2) + (p.1 as f64 - my).powi(2)).sum::<f64>() / n as f64 / 2.0)
        .sqrt()
        .max(1e-6);
    let (mut s1, mut s2, mut s3) = (Matrix3::<f64>::zeros(), Matrix3::<f64>::zeros(), Matrix3::<f64>::zeros());
    for p in pts {
        let (x, y) = ((p.0 as f64 - mx) / s, (p.1 as f64 - my) / s);
        let d1 = Vector3::new(x * x, x * y, y * y);
        let d2 = Vector3::new(x, y, 1.0);
        s1 += d1 * d1.transpose();
        s2 += d1 * d2.transpose();
        s3 += d2 * d2.transpose();
    }
    let t = -s3.try_inverse()? * s2.transpose();
    let m = s1 + s2 * t;
    let mm = Matrix3::from_rows(&[m.row(2) / 2.0, -m.row(1), m.row(0) / 2.0]);
    let mut mejor: Option<Vector3<f64>> = None;
    for l in mm.complex_eigenvalues().iter() {
        if l.im.abs() > 1e-9 * (1.0 + l.re.abs()) {
            continue;
        }
        // Autovector: espacio nulo de (M - lI) por productos cruz de filas.
        let b = mm - Matrix3::identity() * l.re;
        let (r0, r1, r2) = (b.row(0).transpose(), b.row(1).transpose(), b.row(2).transpose());
        let cands = [r0.cross(&r1), r0.cross(&r2), r1.cross(&r2)];
        let v = cands.iter().max_by(|x, y| x.norm().partial_cmp(&y.norm()).unwrap())?;
        if v.norm() < 1e-12 {
            continue;
        }
        let v = v / v.norm();
        if 4.0 * v[0] * v[2] - v[1] * v[1] > 0.0 {
            mejor = Some(v);
            break;
        }
    }
    let a1 = mejor?;
    let a2 = t * a1;
    let (ca, cb, cc, cd, ce, cf) = (a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]);
    // Centro y semiejes en el espacio normalizado.
    let det = 4.0 * ca * cc - cb * cb;
    let x0 = (cb * ce - 2.0 * cc * cd) / det;
    let y0 = (cb * cd - 2.0 * ca * ce) / det;
    let f0 = cf + 0.5 * (cd * x0 + ce * y0);
    let tr = ca + cc;
    let disc = (((ca - cc) / 2.0).powi(2) + (cb / 2.0).powi(2)).sqrt();
    let (l1, l2) = (tr / 2.0 + disc, tr / 2.0 - disc); // l1 >= l2
    if l1 <= 0.0 || l2 <= 0.0 || f0 >= 0.0 {
        return None;
    }
    let (e1, e2) = ((-f0 / l1).sqrt(), (-f0 / l2).sqrt()); // e1 <= e2
    // Eje del menor autovalor (mayor semieje): theta de la direccion de l1 + 90 grados.
    let th_l1 = 0.5 * cb.atan2(ca - cc);
    let mut ang = (th_l1 + std::f64::consts::FRAC_PI_2).to_degrees();
    while ang > 90.0 {
        ang -= 180.0;
    }
    while ang <= -90.0 {
        ang += 180.0;
    }
    let e = Elipse {
        cx: (x0 * s + mx) as f32,
        cy: (y0 * s + my) as f32,
        a: (e2 * s) as f32,
        b: (e1 * s) as f32,
        ang: ang as f32,
    };
    (e.a.is_finite() && e.b.is_finite() && e.cx.is_finite() && e.cy.is_finite()).then_some(e)
}

/// Lleva cada punto del contorno del umbral (que queda por dentro del borde real)
/// hasta el maximo del gradiente oscuro->claro hacia afuera, a lo largo del rayo
/// desde `centro`. Los puntos sin gradiente claro se descartan.
/// Coordenadas en el sistema de `img`.
pub fn refinar_borde(img: &GrayImage, pts: &[(f32, f32)], centro: (f32, f32), alcance: f32, grad_min: f32) -> Vec<(f32, f32)> {
    refinar_borde_con(img, pts, centro, alcance, grad_min, false)
}

/// Como `refinar_borde`; con `primero` toma el primer maximo local del gradiente
/// que pasa `grad_min` saliendo desde el centro, no el mas fuerte: en un iris
/// oscuro el borde iris-esclera es mas fuerte que el de pupila-iris.
pub fn refinar_borde_con(
    img: &GrayImage,
    pts: &[(f32, f32)],
    centro: (f32, f32),
    alcance: f32,
    grad_min: f32,
    primero: bool,
) -> Vec<(f32, f32)> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let raw = img.as_raw();
    let muestra = |x: f32, y: f32| -> Option<f32> {
        let (xi, yi) = (x.floor() as i32, y.floor() as i32);
        if xi < 0 || yi < 0 || xi + 1 >= w || yi + 1 >= h {
            return None;
        }
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let g = |dx: i32, dy: i32| raw[((yi + dy) * w + xi + dx) as usize] as f32;
        Some(g(0, 0) * (1.0 - fx) * (1.0 - fy) + g(1, 0) * fx * (1.0 - fy) + g(0, 1) * (1.0 - fx) * fy + g(1, 1) * fx * fy)
    };
    let mut out = Vec::with_capacity(pts.len());
    for &(px, py) in pts {
        let (dx, dy) = (px - centro.0, py - centro.1);
        let n = (dx * dx + dy * dy).sqrt();
        if n < 1e-3 {
            continue;
        }
        let (ux, uy) = (dx / n, dy / n);
        let (mut mejor_t, mut mejor_g) = (0.0f32, 0.0f32);
        let mut t = -1.5f32;
        let mut perfil: Vec<(f32, f32)> = Vec::new();
        while t <= alcance {
            if let (Some(a), Some(b)) = (muestra(px + ux * (t - 0.5), py + uy * (t - 0.5)), muestra(px + ux * (t + 0.5), py + uy * (t + 0.5))) {
                if primero {
                    perfil.push((t, b - a));
                } else if b - a > mejor_g {
                    mejor_g = b - a;
                    mejor_t = t;
                }
            }
            t += 0.5;
        }
        if primero {
            for i in 0..perfil.len() {
                let g = perfil[i].1;
                let sig = perfil.get(i + 1).map_or(f32::NEG_INFINITY, |q| q.1);
                if g >= grad_min && g >= sig {
                    (mejor_t, mejor_g) = (perfil[i].0, g);
                    break;
                }
            }
        }
        if mejor_g >= grad_min {
            out.push((px + ux * mejor_t, py + uy * mejor_t));
        }
    }
    out
}

/// Puntos de borde por rayos desde `centro`, sin depender del contorno del umbral (que queda
/// mordido por reflejos y sombras): en cada uno de `n` angulos, el primer maximo local del
/// gradiente oscuro->claro que pasa `grad_min` entre `r0` y `r1` px del centro, afinado a
/// subpixel con una parabola. Coordenadas en el sistema de `img`.
pub fn borde_por_rayos(img: &GrayImage, centro: (f32, f32), r0: f32, r1: f32, n: usize, grad_min: f32) -> Vec<(f32, f32)> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let raw = img.as_raw();
    let muestra = |x: f32, y: f32| -> Option<f32> {
        let (xi, yi) = (x.floor() as i32, y.floor() as i32);
        if xi < 0 || yi < 0 || xi + 1 >= w || yi + 1 >= h {
            return None;
        }
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let g = |dx: i32, dy: i32| raw[((yi + dy) * w + xi + dx) as usize] as f32;
        Some(g(0, 0) * (1.0 - fx) * (1.0 - fy) + g(1, 0) * fx * (1.0 - fy) + g(0, 1) * (1.0 - fx) * fy + g(1, 1) * fx * fy)
    };
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let (uy, ux) = (std::f32::consts::TAU * k as f32 / n as f32).sin_cos();
        // Muestras cada 0,5 px desde r0 - 1; gradiente en t = r0 + 0,5 i: (v[i + 4] - v[i]) / 2.
        // Se avanza de a una muestra y se corta en el primer maximo que pasa `grad_min`.
        let v = |j: usize| muestra(centro.0 + ux * (r0 - 1.0 + 0.5 * j as f32), centro.1 + uy * (r0 - 1.0 + 0.5 * j as f32));
        let mut vals: [f32; 5] = [0.0; 5]; // v[i], ..., v[i + 4]
        let mut ok = true;
        for (j, slot) in vals.iter_mut().enumerate() {
            match v(j) {
                Some(x) => *slot = x,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let pasos = ((r1 - r0) / 0.5).floor() as usize; // gradientes g[0..=pasos]
        let mut g0 = (vals[4] - vals[0]) * 0.5; // g[i - 1]
        let mut i = 1usize;
        let mut g = match v(5) {
            Some(x) if pasos >= 1 => {
                vals = [vals[1], vals[2], vals[3], vals[4], x];
                (vals[4] - vals[0]) * 0.5
            }
            _ => continue,
        };
        while i < pasos {
            let Some(x) = v(i + 5) else { break };
            vals = [vals[1], vals[2], vals[3], vals[4], x];
            let g1 = (vals[4] - vals[0]) * 0.5; // g[i + 1]
            if g >= grad_min && g >= g0 && g > g1 {
                let den = g0 - 2.0 * g + g1;
                let d = if den.abs() > 1e-6 { (0.5 * (g0 - g1) / den).clamp(-1.0, 1.0) } else { 0.0 };
                let tt = r0 + 0.5 * (i as f32 + d);
                out.push((centro.0 + ux * tt, centro.1 + uy * tt));
                break;
            }
            g0 = g;
            g = g1;
            i += 1;
        }
    }
    out
}

/// Cociente minimo b/a de una pupila plausible (vista oblicua como mucho ~40 grados).
pub const RATIO_MIN: f32 = 0.75;

/// Resultado del RANSAC.
pub struct Ajuste {
    pub elipse: Elipse,
    pub inliers: usize,
    pub total: usize,
    /// Arco del borde (grados, 0-360) cubierto por los inliers: poco arco = ajuste inestable.
    pub arco: f32,
}

/// RANSAC determinista (semilla fija). `tol` en px; `r_eq` = radio equivalente
/// de la parte visible, que acota la elipse a algo plausible. `r_ref` = (radio, tolerancia
/// relativa): si viene, el radio equivalente sqrt(a*b) debe quedar a +-tolerancia de ese radio.
pub fn ransac(
    pts: &[(f32, f32)],
    tol: f32,
    r_eq: f32,
    iter: usize,
    previa: Option<(f32, f32)>,
    r_ref: Option<(f32, f32)>,
    ratio_min: f32,
) -> Option<Ajuste> {
    ransac_con(pts, tol, r_eq, iter, previa, r_ref, ratio_min, 0.0)
}

/// Como `ransac`; `cambio_max` > 0 acota cada semieje a +-esa fraccion de la elipse `previa`
/// (0 = la cota de siempre, -25 % / +30 %): de un cuadro al siguiente la pupila casi no cambia.
#[allow(clippy::too_many_arguments)]
pub fn ransac_con(
    pts: &[(f32, f32)],
    tol: f32,
    r_eq: f32,
    iter: usize,
    previa: Option<(f32, f32)>,
    r_ref: Option<(f32, f32)>,
    ratio_min: f32,
    cambio_max: f32,
) -> Option<Ajuste> {
    let n = pts.len();
    if n < 12 {
        return None;
    }
    let (lo, hi) = if cambio_max > 0.0 { (1.0 - cambio_max, 1.0 + cambio_max) } else { (0.75, 1.3) };
    let plausible = |e: &Elipse| {
        e.b >= 1.5
            && e.b / e.a >= ratio_min
            && e.a <= 2.2 * r_eq
            && e.b >= 0.5 * r_eq
            // El tamaño de la pupila cambia despacio: con una elipse previa se acota a ±30 %.
            && previa.is_none_or(|(pa, pb)| e.a >= lo * pa && e.a <= hi * pa && e.b >= lo * pb && e.b <= hi * pb)
            && r_ref.is_none_or(|(r, t)| ((e.a * e.b).sqrt() / r - 1.0).abs() <= t)
    };
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ n as u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let paso = (n / 90).max(1);
    let sub: Vec<(f32, f32)> = pts.iter().step_by(paso).copied().collect();
    let m = sub.len();
    // Como `Elipse::distancia`, con el seno y el coseno calculados una vez por elipse.
    let cuenta = |e: &Elipse, p: &[(f32, f32)]| {
        let (s, c) = e.ang.to_radians().sin_cos();
        let (ia, ib) = (1.0 / e.a, 1.0 / e.b);
        p.iter()
            .filter(|q| {
                let (dx, dy) = (q.0 - e.cx, q.1 - e.cy);
                let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
                let rho = ((u * ia).powi(2) + (v * ib).powi(2)).sqrt();
                rho >= 1e-6 && (rho - 1.0).abs() * (u * u + v * v).sqrt() / rho <= tol
            })
            .count()
    };
    let mut mejor: Option<(Elipse, usize)> = None;
    for _ in 0..iter {
        let mut idx = [0usize; 5];
        let mut k = 0;
        let mut guard = 0;
        while k < 5 && guard < 50 {
            guard += 1;
            let i = (next() % m as u64) as usize;
            if !idx[..k].contains(&i) {
                idx[k] = i;
                k += 1;
            }
        }
        if k < 5 {
            continue;
        }
        let muestra: Vec<(f32, f32)> = idx.iter().map(|&i| sub[i]).collect();
        let Some(e) = ajustar(&muestra) else { continue };
        if !plausible(&e) {
            continue;
        }
        let c = cuenta(&e, &sub);
        if mejor.as_ref().is_none_or(|b| c > b.1) {
            mejor = Some((e, c));
        }
    }
    let (mut e, _) = mejor?;
    // Reajuste con todos los inliers (dos pasadas).
    for _ in 0..2 {
        let ins: Vec<(f32, f32)> = pts.iter().filter(|q| e.distancia(q.0, q.1) <= tol * 1.5).copied().collect();
        if let Some(e2) = ajustar(&ins) {
            if plausible(&e2) {
                e = e2;
            }
        }
    }
    let inliers = cuenta(&e, pts);
    let mut ang: Vec<f32> = pts
        .iter()
        .filter(|q| e.distancia(q.0, q.1) <= tol * 1.5)
        .map(|q| (q.1 - e.cy).atan2(q.0 - e.cx).to_degrees())
        .collect();
    ang.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut hueco = 0.0f32;
    for w in ang.windows(2) {
        hueco = hueco.max(w[1] - w[0]);
    }
    if let (Some(a0), Some(a1)) = (ang.first(), ang.last()) {
        hueco = hueco.max(360.0 - (a1 - a0));
    }
    Some(Ajuste { elipse: e, inliers, total: n, arco: 360.0 - hueco })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arco(cx: f32, cy: f32, a: f32, b: f32, ang: f32, t0: f32, t1: f32, n: usize) -> Vec<(f32, f32)> {
        let (s, c) = ang.to_radians().sin_cos();
        (0..n)
            .map(|i| {
                let t = (t0 + (t1 - t0) * i as f32 / n as f32).to_radians();
                let (u, v) = (a * t.cos(), b * t.sin());
                (cx + u * c - v * s, cy + u * s + v * c)
            })
            .collect()
    }

    #[test]
    fn ajusta_elipse_completa() {
        let e = ajustar(&arco(50.0, 40.0, 20.0, 15.0, 30.0, 0.0, 360.0, 80)).unwrap();
        assert!((e.cx - 50.0).abs() < 0.05 && (e.cy - 40.0).abs() < 0.05);
        assert!((e.a - 20.0).abs() < 0.05 && (e.b - 15.0).abs() < 0.05);
        assert!((e.ang - 30.0).abs() < 0.5, "ang {}", e.ang);
    }

    #[test]
    fn rayos_encuentran_elipse_con_reflejo_en_el_borde() {
        // Pupila oscura achatada (30 x 18, girada 20 grados) con un reflejo blanco sobre el borde.
        let (s, c) = 20.0f32.to_radians().sin_cos();
        let mut img = GrayImage::from_fn(160, 140, |x, y| {
            let (dx, dy) = (x as f32 - 80.0, y as f32 - 70.0);
            let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
            image::Luma([if (u / 30.0).powi(2) + (v / 18.0).powi(2) <= 1.0 { 10 } else { 90 }])
        });
        for y in 60..68 { for x in 104..112 { img.put_pixel(x, y, image::Luma([255])); } }
        let img = image::imageops::blur(&img, 1.5);
        let pts = borde_por_rayos(&img, (77.0, 72.0), 8.0, 45.0, 180, 2.0);
        let r = ransac_con(&pts, 1.0, 20.0, 300, None, None, 0.5, 0.0).unwrap();
        assert!((r.elipse.cx - 80.0).abs() < 0.7 && (r.elipse.cy - 70.0).abs() < 0.7, "{:?}", r.elipse);
        assert!((r.elipse.a - 30.0).abs() < 1.5 && (r.elipse.b - 18.0).abs() < 1.5, "{:?}", r.elipse);
    }

    #[test]
    fn ransac_con_parpado_recto() {
        // Pupila entera de radio 20 con la mitad superior tapada por un parpado recto.
        let mut p = arco(100.0, 100.0, 20.0, 20.0, 0.0, 0.0, 180.0, 60);
        p.extend((0..40).map(|i| (80.0 + i as f32, 100.0)));
        let r = ransac(&p, 1.0, 14.0, 60, None, None, RATIO_MIN).unwrap();
        assert!((r.elipse.cx - 100.0).abs() < 1.5 && (r.elipse.cy - 100.0).abs() < 1.5, "{:?}", r.elipse);
        assert!((r.elipse.a - 20.0).abs() < 2.0);
    }
}
