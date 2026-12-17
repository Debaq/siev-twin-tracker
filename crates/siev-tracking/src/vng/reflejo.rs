//! Reflejo corneal RELATIVO + pupila, con reglas de los dos ojos (bitacora 08-12-2026).
//!
//! El reflejo de los LEDs no tiembla como la pupila pero salta de un LED a otro.
//! Aqui no se identifica el LED: entre dos cuadros seguidos se emparejan los
//! reflejos presentes en ambos y su desplazamiento comun es el movimiento del
//! ojo (en unidades de reflejo; la pupila se mueve ~2 veces eso). La salida es
//! `g * R + mediana(pupila - g * R)` de los ultimos 0,25 s dentro de cada tramo
//! continuo de reflejo: el movimiento lo pone el reflejo y la posicion absoluta
//! la pupila. Todo causal (sirve en vivo).
//!
//! Reglas de los dos ojos, por ojo:
//! - pupila y reflejo: su senal;
//! - sin pupila pero con su reflejo (parpado tapando): sigue con su reflejo
//!   hasta 0,5 s, salvo parpadeo (el otro ojo tambien sin pupila);
//! - sin reflejo y el otro ojo confiable: una pupila a mas de 1,5 grados de lo que
//!   predice el otro ojo se descarta hasta 0,25 s; sin pupila se rellena con el
//!   otro ojo hasta 0,5 s. Otro ojo no confiable: cada ojo solo.
//! - pupila cruda (cadena del reflejo recien reiniciada) que salta mas de 2 grados:
//!   sale cuando la confirman 2 cuadros; en el borde de un parpadeo (pupila perdida
//!   hace menos de 1/12 s), 0,1 s de pupila salvo que el otro ojo haga el mismo salto.
//!
//! Version Rust de un prototipo en Python (reflejos, relativo, binoc_fusion) del repositorio de desarrollo.
//! Diferencias: sombrero de copa con cuadrado (lado 27 px a 1280) en vez de
//! elipse de 31; ganancias aprendidas en vivo (no de la prueba completa).

use image::GrayImage;
use std::collections::VecDeque;

/// Contraste minimo (imagen - apertura) de una mancha de reflejo.
const CONTRASTE_MIN: u8 = 60;
/// Contraste de un LED en la cornea: si alguno empareja, se usan solo esos.
const BRILLO_LED: u8 = 150;
const AREA_MIN: u32 = 2;
const AREA_MAX: u32 = 500;
/// Tiempos de la capa en segundos (se pasan a cuadros con los fps reales; a 120 fps
/// dan los cuadros con que se ajusto todo).
/// Mediana de (pupila - g R) y cada ventana de la ganancia.
const W_MED: f32 = 0.25;
const L_GAN: f32 = 0.25;
/// Paso entre ventanas de la ganancia y cuanto se guardan.
const PASO_GAN: f32 = 0.025;
const HIST_GAN: f32 = 15.0;
/// Cada cuanto se reajustan la ganancia pupila/reflejo y las ganancias entre ojos.
const AJUSTE: f32 = 0.5;
/// Pupilas en la cadena antes de usar su mediana (antes: pupila cruda).
const MIN_CADENA: f32 = 1.0 / 24.0;
/// Grados y tiempo seguido de desacuerdo pupila/reflejo para reiniciar la cadena.
const DESVIO_GRADOS: f32 = 1.0;
const DESVIO_T: f32 = 1.0 / 12.0;
/// Reglas de los dos ojos.
const DESV_GRADOS: f32 = 1.5;
const MAX_CORR: f32 = 0.25;
const MAX_REL: f32 = 0.5;
const MIRADA_GRADOS: f32 = 30.0;
/// Velocidades del reflejo guardadas para la ganancia entre ojos, y la minima que cuenta (grados/s).
const VEL_T: f32 = 10.0;
const VEL_MIN: f32 = 6.0;
/// Cobertura de pupila del otro ojo (para que guie) y pupila seguida que pide para el propio reflejo.
const COB_T: f32 = 2.0;
const ULT_T: f32 = 1.0 / 30.0;
/// Borde de parpadeo: pupila perdida hace menos de `SIEV_RR_PARP` s (perdida corta).
/// Ahi la pupila cruda que salta se confirma recien con `SIEV_RR_PARP_CONF` s de
/// pupila seguida (perdidas sueltas en medio no cortan la cuenta): el parpado tapando
/// la deja quieta y corrida hasta ~60 ms antes de perderla de nuevo. 0 = apagado;
/// `SIEV_RR_PARP_OTRO=1` cuenta tambien la perdida del otro ojo.
fn parpadeo_t() -> (f32, f32, bool) {
    static P: std::sync::OnceLock<(f32, f32, bool)> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        let otro = std::env::var("SIEV_RR_PARP_OTRO").is_ok_and(|v| v == "1");
        (v("SIEV_RR_PARP").unwrap_or(PARPADEO_T), v("SIEV_RR_PARP_CONF").unwrap_or(PARPADEO_CONF), otro)
    })
}
const PARPADEO_CONF: f32 = 0.1;
const PARPADEO_T: f32 = 1.0 / 12.0;
/// Diferencia minima (grados) entre los saltos de los dos ojos para no tomarlo como conjugado.
const CONJUGADO_GRADOS: f32 = 1.5;
/// Una perdida mas larga que esto no es parpadeo (ojo cerrado o no detectado).
const PARPADEO_MAX: f32 = 1.0;

/// Relleno anclado al LED identificado: muestras (pupila, reflejo) que se guardan por LED,
/// muestras minimas para darlo por identificado, LEDs por ojo, tope del relleno y edad
/// maxima de la posicion de referencia con que se identifica sin pupila.
const MUESTRAS_LED: f32 = 1.0 / 24.0;
const MIN_LED: f32 = 0.25;
const LEDS_MAX: usize = 4;
const MAX_ANCLA: f32 = 2.0;
const REF_VIEJA: f32 = 1.0;
/// Un LED que no se ve hace tanto puede reemplazarse por uno nuevo.
const LED_VIEJO: f32 = 2.0;

/// Experimentos del relleno anclado: `SIEV_RR_ANCLA=0` lo apaga; `SIEV_RR_MAXANCLA` y
/// `SIEV_RR_MAXREL` (s) cambian el tope del relleno anclado y el del integrado.
fn ancla_cfg() -> (bool, Option<f32>, Option<f32>) {
    static C: std::sync::OnceLock<(bool, Option<f32>, Option<f32>)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        (std::env::var("SIEV_RR_ANCLA").map_or(true, |v| v != "0"), v("SIEV_RR_MAXANCLA"), v("SIEV_RR_MAXREL"))
    })
}

/// Validacion con verdad conocida: `SIEV_RR_BORRAR=L,periodo[,r]` borra la pupila (con `r`
/// tambien los reflejos) durante L s cada `periodo` s desde `SIEV_RR_BORRAR_T0` (1 s), un
/// ojo por vez (OD, OI, OD...). Cuadro i = i-esimo llamado a `procesar`.
fn borrado() -> Option<(f32, f32, bool, f32)> {
    static C: std::sync::OnceLock<Option<(f32, f32, bool, f32)>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("SIEV_RR_BORRAR").ok()?;
        let p: Vec<&str> = v.split(',').collect();
        let t0 = std::env::var("SIEV_RR_BORRAR_T0").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        Some((p.first()?.parse().ok()?, p.get(1)?.parse().ok()?, p.get(2) == Some(&"r"), t0))
    })
}

/// Media movil del radio de la pupila (peso del cuadro nuevo a 120 fps, ~0,4 s) y
/// constante de tiempo del centro de la mirada.
const RADIO_A120: f32 = 0.02;
const TAU_CENTRO: f32 = 10.0;

/// Tiempos de la capa pasados a cuadros (o por cuadro) con los fps reales.
#[derive(Clone, Copy, Debug)]
struct Cuadros {
    w_med: usize,
    l_gan: usize,
    paso_gan: u64,
    max_pares: usize,
    ajuste: u32,
    min_cadena: usize,
    desvio_n: u32,
    max_corr: u32,
    max_rel: u32,
    vel_n: usize,
    vel_min: f32,
    cob_n: usize,
    ult_n: usize,
    a_radio: f32,
    div_centro: f32,
    /// 120 / fps: tamanos por cuadro (desplazamiento maximo de un LED).
    k: f32,
    conf: u32,
    parpadeo: u64,
    parpadeo_max: u64,
    conf_parpadeo: u32,
    muestras_led: usize,
    min_led: u32,
    max_ancla: u32,
    ref_vieja: u64,
    led_viejo: u64,
    fps: f32,
}

impl Cuadros {
    fn new(fps: f32) -> Self {
        let fps = if fps.is_finite() && fps > 1.0 { fps } else { 120.0 };
        let n = |s: f32| (s * fps).round().max(1.0) as usize;
        let k = 120.0 / fps;
        let paso = n(PASO_GAN);
        // Confirmacion de saltos: SIEV_RR_CONF en cuadros a 120 fps; al menos 2 (1 = sin confirmacion).
        let conf_120 = confirmacion().1;
        let conf = if conf_120 <= 1 { 1 } else { (n(conf_120 as f32 / 120.0) as u32).max(2) };
        Self {
            w_med: n(W_MED),
            l_gan: n(L_GAN),
            paso_gan: paso as u64,
            max_pares: n(HIST_GAN) / paso,
            ajuste: n(AJUSTE) as u32,
            min_cadena: n(MIN_CADENA),
            desvio_n: n(DESVIO_T) as u32,
            max_corr: n(MAX_CORR) as u32,
            max_rel: n(ancla_cfg().2.unwrap_or(MAX_REL)) as u32,
            vel_n: n(VEL_T),
            vel_min: VEL_MIN / fps,
            cob_n: n(COB_T),
            ult_n: n(ULT_T),
            a_radio: RADIO_A120 * k,
            div_centro: TAU_CENTRO * fps,
            k,
            conf,
            parpadeo: if parpadeo_t().0 > 0.0 { n(parpadeo_t().0) as u64 } else { 0 },
            parpadeo_max: n(PARPADEO_MAX) as u64,
            conf_parpadeo: (n(parpadeo_t().1) as u32).max(conf),
            muestras_led: n(std::env::var("SIEV_RR_MUESTRAS").ok().and_then(|v| v.parse().ok()).unwrap_or(MUESTRAS_LED)),
            min_led: n(MIN_LED) as u32,
            max_ancla: n(ancla_cfg().1.unwrap_or(MAX_ANCLA)) as u32,
            ref_vieja: n(REF_VIEJA) as u64,
            led_viejo: n(LED_VIEJO) as u64,
            fps,
        }
    }
}

/// Pupila cruda (sin reflejo): salto en grados desde la ultima salida que pide
/// confirmacion, y cuadros seguidos (a menos de 1 grado entre si, a 120 fps) que la dan.
/// `SIEV_RR_SALTO` / `SIEV_RR_CONF` para experimentar; 1 cuadro = sin confirmacion.
fn confirmacion() -> (f32, u32) {
    static C: std::sync::OnceLock<(f32, u32)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        (v("SIEV_RR_SALTO").unwrap_or(2.0), v("SIEV_RR_CONF").map_or(2, |c| c as u32))
    })
}

/// `SIEV_RR_KMEM=0` no recuerda la ganancia entre ojos (solo para comparar antes/despues).
fn memoria_ganancia() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("SIEV_RR_KMEM").map_or(true, |v| v != "0"))
}

/// `SIEV_RR_OTRO=0` apaga la espera del otro ojo (solo para comparar antes/despues).
fn espera_otro_ojo() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("SIEV_RR_OTRO").map_or(true, |v| v != "0"))
}

/// Como sale cada ojo en el cuadro.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Marca {
    /// Sin salida (sin pupila ni nada con que deducirla).
    #[default]
    Nada,
    /// Pupila (con o sin reflejo).
    Medida,
    /// Sin pupila: sigue con su propio reflejo (marcador fantasma).
    PropioReflejo,
    /// Sin pupila: movimiento del otro ojo (marcador fantasma).
    OtroOjo,
    /// Sin pupila: posicion absoluta desde el reflejo de un LED identificado (marcador fantasma).
    Ancla,
    /// Pupila descartada por el otro ojo: su prediccion.
    Corregida,
    /// Pupila cruda (sin reflejo) que salta lejos y aun no se confirma: sin salida.
    Descartada,
}

impl Marca {
    /// Nombre para la traza; `reinicio`: pupila cruda al empezar una cadena de reflejo.
    pub fn nombre(self, reinicio: bool) -> &'static str {
        match self {
            Marca::Nada => "nada",
            Marca::Medida if reinicio => "reinicio",
            Marca::Medida => "medida",
            Marca::PropioReflejo => "propio",
            Marca::OtroOjo => "otro",
            Marca::Ancla => "ancla",
            Marca::Corregida => "corregida",
            Marca::Descartada => "descartada",
        }
    }

    /// La posicion no viene de la pupila de este cuadro.
    pub fn es_fantasma(self) -> bool {
        matches!(self, Marca::PropioReflejo | Marca::OtroOjo | Marca::Ancla)
    }
}

#[derive(Clone, Copy, Debug)]
struct Mancha {
    x: f32,
    y: f32,
    area: u32,
    contraste: u8,
}

/// Memoria de trabajo del sombrero de copa (se reusa entre cuadros).
#[derive(Default)]
struct Scratch {
    ven: Vec<u8>,
    a: Vec<u8>,
    b: Vec<u8>,
    ero: Vec<u8>,
    abre: Vec<u8>,
    pila: Vec<(usize, u8)>,
}

/// Al volver, `b[i]` = minimo (o maximo) de `b[i], b[i + u], ..., b[i + (k - 1) u]`
/// (valido donde ese rango cabe). Por duplicacion: O(log k) pasadas vectorizables.
fn doblar<const MAX: bool>(b: &mut Vec<u8>, t: &mut Vec<u8>, u: usize, k: usize) {
    let n = b.len();
    t.resize(n, 0);
    let paso = |b: &mut Vec<u8>, t: &mut Vec<u8>, d: usize| {
        if d >= n {
            return;
        }
        for (o, (x, y)) in t[..n - d].iter_mut().zip(b[..n - d].iter().zip(&b[d..])) {
            *o = if MAX { (*x).max(*y) } else { (*x).min(*y) };
        }
        std::mem::swap(b, t);
    };
    let mut span = 1;
    while span * 2 <= k {
        paso(b, t, span * u);
        span *= 2;
    }
    if k > span {
        paso(b, t, (k - span) * u);
    }
}

/// Erosion (o dilatacion) con un cuadrado de lado `k` impar, ventana recortada al borde.
fn morfo<const MAX: bool>(src: &[u8], dst: &mut Vec<u8>, w: usize, h: usize, k: usize, a: &mut Vec<u8>, b: &mut Vec<u8>) {
    let r = k / 2;
    let neutro = if MAX { 0u8 } else { 255u8 };
    // horizontal: filas con r neutros a cada lado
    let ww = w + 2 * r;
    a.clear();
    for y in 0..h {
        a.extend(std::iter::repeat_n(neutro, r));
        a.extend_from_slice(&src[y * w..(y + 1) * w]);
        a.extend(std::iter::repeat_n(neutro, r));
    }
    doblar::<MAX>(a, b, 1, k);
    // vertical: r filas neutras arriba y abajo
    dst.clear();
    dst.extend(std::iter::repeat_n(neutro, r * w));
    for y in 0..h {
        dst.extend_from_slice(&a[y * ww..y * ww + w]);
    }
    dst.extend(std::iter::repeat_n(neutro, r * w));
    doblar::<MAX>(dst, b, w, k);
    dst.truncate(w * h);
}

/// Manchas brillantes chicas (reflejos) en un circulo de radio `rad` alrededor de
/// `(cx, cy)`, sin salir de las columnas `[xa, xb)`: sombrero de copa blanco
/// (imagen - apertura con cuadrado de lado `k`) >= 60, areas 2-500 px, centroide
/// ponderado por el contraste.
fn extraer(img: &GrayImage, cx: f32, cy: f32, rad: f32, xa: u32, xb: u32, k: usize, s: &mut Scratch) -> Vec<Mancha> {
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let x0 = ((cx - rad) as i32).max(xa as i32).max(0);
    let y0 = ((cy - rad) as i32).max(0);
    let x1 = ((cx + rad) as i32).min(xb as i32).min(iw);
    let y1 = ((cy + rad) as i32).min(ih);
    if x1 - x0 < 10 || y1 - y0 < 10 {
        return Vec::new();
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let raw = img.as_raw();
    let stride = iw as usize;
    s.ven.clear();
    for y in y0..y1 {
        let f = y as usize * stride;
        s.ven.extend_from_slice(&raw[f + x0 as usize..f + x1 as usize]);
    }
    let n = w * h;
    let (mut ero, mut abre) = (std::mem::take(&mut s.ero), std::mem::take(&mut s.abre));
    morfo::<false>(&s.ven, &mut ero, w, h, k, &mut s.a, &mut s.b);
    morfo::<true>(&ero, &mut abre, w, h, k, &mut s.a, &mut s.b);
    // contraste = imagen - apertura (en `ero`)
    for ((c, &v), &o) in ero.iter_mut().zip(&s.ven).zip(&abre) {
        *c = v.saturating_sub(o);
    }
    let mut out = Vec::new();
    let r2 = rad * rad;
    // Barrido por bloques de 32 (casi todo es fondo); cada pixel de una mancha se
    // pone en 0 al entrar a la pila, asi no hace falta una mascara de visitados.
    let mut i0 = 0;
    while i0 < n {
        if i0 % 32 == 0 && i0 + 32 <= n && ero[i0..i0 + 32].iter().fold(0u8, |m, &c| m.max(c)) < CONTRASTE_MIN {
            i0 += 32;
            continue;
        }
        if ero[i0] < CONTRASTE_MIN {
            i0 += 1;
            continue;
        }
        s.pila.clear();
        s.pila.push((i0, ero[i0]));
        ero[i0] = 0;
        let (mut a, mut sw, mut sx, mut sy, mut cmax) = (0u32, 0f64, 0f64, 0f64, 0u8);
        while let Some((i, c)) = s.pila.pop() {
            let (x, y) = (i % w, i / w);
            a += 1;
            sw += c as f64;
            sx += x as f64 * c as f64;
            sy += y as f64 * c as f64;
            cmax = cmax.max(c);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if ero[j] >= CONTRASTE_MIN {
                        s.pila.push((j, ero[j]));
                        ero[j] = 0;
                    }
                }
            }
        }
        i0 += 1;
        if !(AREA_MIN..=AREA_MAX).contains(&a) || sw <= 0.0 {
            continue;
        }
        let gx = (sx / sw) as f32 + x0 as f32;
        let gy = (sy / sw) as f32 + y0 as f32;
        if (gx - cx).powi(2) + (gy - cy).powi(2) <= r2 {
            out.push(Mancha { x: gx, y: gy, area: a, contraste: cmax });
        }
    }
    s.ero = ero;
    s.abre = abre;
    out
}

fn mediana(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Desplazamiento comun de los reflejos presentes en los dos cuadros.
fn emparejar(prev: &[Mancha], cur: &[Mancha], pred: [f32; 2], r: f32, c: [f32; 2], tol: f32, tol_sacada: f32, s: f32) -> Option<[f32; 2]> {
    // Solo a la altura de la pupila: la lagrima del parpado inferior se mueve con el parpado.
    let cerca = |m: &&Mancha| (m.x - c[0]).abs() <= 1.8 * r && (m.y - c[1]).abs() <= 0.8 * r;
    let p: Vec<&Mancha> = prev.iter().filter(cerca).collect();
    let q: Vec<&Mancha> = cur.iter().filter(cerca).collect();
    if p.is_empty() || q.is_empty() {
        return None;
    }
    let dist = |a: &Mancha, b: &Mancha| ((a.x - (b.x + pred[0])).powi(2) + (a.y - (b.y + pred[1])).powi(2)).sqrt();
    let mut d: Vec<([f32; 2], u8)> = Vec::new();
    for (i, ci) in q.iter().enumerate() {
        let (j, dij) = p.iter().enumerate().map(|(j, pj)| (j, dist(ci, pj))).fold((0, f32::MAX), |m, x| if x.1 < m.1 { x } else { m });
        if dij > tol {
            continue;
        }
        // mutuo: el mas cercano de p[j] tiene que ser este
        let mi = q.iter().enumerate().map(|(i2, c2)| (i2, dist(c2, p[j]))).fold((0, f32::MAX), |m, x| if x.1 < m.1 { x } else { m }).0;
        if mi != i {
            continue;
        }
        let ar = ci.area as f32 / p[j].area as f32;
        if !(0.5..=2.0).contains(&ar) {
            continue;
        }
        d.push(([ci.x - p[j].x, ci.y - p[j].y], ci.contraste.min(p[j].contraste)));
    }
    if d.is_empty() {
        // Regla de cuantos: con un solo LED brillante en cada cuadro es el mismo, aunque se mueva mucho.
        let pb: Vec<&&Mancha> = p.iter().filter(|m| m.contraste >= BRILLO_LED).collect();
        let qb: Vec<&&Mancha> = q.iter().filter(|m| m.contraste >= BRILLO_LED).collect();
        if pb.len() == 1 && qb.len() == 1 {
            let ar = qb[0].area as f32 / pb[0].area as f32;
            let dd = [qb[0].x - pb[0].x, qb[0].y - pb[0].y];
            if (0.5..=2.0).contains(&ar) && (dd[0] * dd[0] + dd[1] * dd[1]).sqrt() <= tol_sacada {
                return Some(dd);
            }
        }
        return None;
    }
    if d.iter().any(|x| x.1 >= BRILLO_LED) {
        d.retain(|x| x.1 >= BRILLO_LED);
    }
    let mut xs: Vec<f32> = d.iter().map(|x| x.0[0]).collect();
    let mut ys: Vec<f32> = d.iter().map(|x| x.0[1]).collect();
    let med = [mediana(&mut xs), mediana(&mut ys)];
    let ok: Vec<[f32; 2]> = d.iter().map(|x| x.0).filter(|v| ((v[0] - med[0]).powi(2) + (v[1] - med[1]).powi(2)).sqrt() <= 1.5 * s).collect();
    if ok.is_empty() {
        return None;
    }
    let n = ok.len() as f32;
    Some([ok.iter().map(|v| v[0]).sum::<f32>() / n, ok.iter().map(|v| v[1]).sum::<f32>() / n])
}

/// Ganancia robusta (Huber) y = g x por eje, solo ventanas con movimiento.
fn ganancia(pares: &VecDeque<([f32; 2], [f32; 2])>, ax: usize, min_mov: f32) -> Option<f32> {
    let v: Vec<(f32, f32)> = pares.iter().map(|(x, y)| (x[ax], y[ax])).filter(|(x, _)| x.abs() > min_mov).collect();
    if v.len() < 50 {
        return None;
    }
    let sxx: f32 = v.iter().map(|(x, _)| x * x).sum();
    let mut g = v.iter().map(|(x, y)| x * y).sum::<f32>() / sxx;
    for _ in 0..5 {
        let mut r: Vec<f32> = v.iter().map(|(x, y)| (y - g * x).abs()).collect();
        let c = 1.345 * 1.4826 * mediana(&mut r) + 1e-6;
        let (mut num, mut den) = (0f32, 0f32);
        for (x, y) in &v {
            let w = (c / ((y - g * x).abs() + 1e-6)).min(1.0);
            num += w * x * y;
            den += w * x * x;
        }
        if den > 0.0 {
            g = num / den;
        }
    }
    Some(g)
}

/// Reflejo de un LED identificado. Con la pupila p y el reflejo m de un mismo LED,
/// p - g m es casi constante (el reflejo se mueve 1/g de lo que se mueve la pupila): de
/// las muestras recientes con pupila salen donde cae su reflejo dada la pupila (para
/// reconocerlo: ojo, lado de la pupila y mirada en una sola cuenta) y donde esta la
/// pupila dado su reflejo (posicion absoluta, sin integrar velocidades).
#[derive(Default)]
struct Led {
    muestras: VecDeque<([f32; 2], [f32; 2])>,
    total: u32,
    ult: u64,
}

impl Led {
    /// mediana(m - p / g): con la pupila en p, el reflejo de este LED cae en p / g + esto.
    fn desfase(&self, g: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|a| mediana(&mut self.muestras.iter().map(|(p, m)| m[a] - p[a] / g[a]).collect::<Vec<f32>>()))
    }
    /// mediana(p - g m): con el reflejo en m, la pupila esta en g m + esto.
    fn base(&self, g: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|a| mediana(&mut self.muestras.iter().map(|(p, m)| p[a] - g[a] * m[a]).collect::<Vec<f32>>()))
    }
}

/// Asigna los reflejos `cand` a los LEDs conocidos dada la pupila `p`: el par mas cercano
/// primero, a menos de `tol` y sin otro LED ni otro reflejo casi igual de cerca (ambiguo:
/// sin asignar). Devuelve el LED de cada reflejo.
fn identificar(leds: &[Led], cand: &[[f32; 2]], p: [f32; 2], g: [f32; 2], tol: f32) -> Vec<Option<usize>> {
    let pred: Vec<[f32; 2]> = leds.iter().map(|l| {
        let d = l.desfase(g);
        [p[0] / g[0] + d[0], p[1] / g[1] + d[1]]
    }).collect();
    let dist = |i: usize, l: usize| ((cand[i][0] - pred[l][0]).powi(2) + (cand[i][1] - pred[l][1]).powi(2)).sqrt();
    let mut pares: Vec<(f32, usize, usize)> = Vec::new();
    for i in 0..cand.len() {
        for l in 0..leds.len() {
            let d = dist(i, l);
            if d < tol {
                pares.push((d, i, l));
            }
        }
    }
    pares.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut asig = vec![None; cand.len()];
    let mut usado = vec![false; leds.len()];
    for (d, i, l) in pares {
        if asig[i].is_some() || usado[l] {
            continue;
        }
        let claro = (0..leds.len()).all(|l2| l2 == l || dist(i, l2) >= d + tol) && (0..cand.len()).all(|i2| i2 == i || dist(i2, l) >= d + tol);
        if claro {
            asig[i] = Some(l);
            usado[l] = true;
        }
    }
    asig
}

/// Estado de un ojo.
#[derive(Default)]
struct Ojo {
    /// Ultima salida (posicion, cuadro) y salto pendiente de confirmar (pupila cruda).
    ult_ok: Option<([f32; 2], u64)>,
    /// Senal del otro ojo en el cuadro de `ult_ok` (para ver si el salto es conjugado).
    otro_ult: Option<[f32; 2]>,
    pend: Option<[f32; 2]>,
    npend: u32,
    /// Ultimo cuadro sin pupila y comienzo de esa perdida (contexto de parpadeo).
    /// (sin comienzo si el ojo nunca tuvo pupila antes: no es un parpadeo).
    sin_pupila: Option<u64>,
    perdida_ini: Option<u64>,
    /// Direccion del ultimo salto confirmado: los cuadros que siguen en ella pasan directo.
    dir: Option<[f32; 2]>,
    /// La senal nueva de este cuadro es la pupila cruda (menos de 5 en la cadena).
    crudo: bool,
    /// Igual, del cuadro anterior.
    crudo_prev: bool,
    prev: Vec<Mancha>,
    hay_prev: bool,
    dr_prev: Option<[f32; 2]>,
    radio: Option<f32>,
    ult_pupila: Option<[f32; 2]>,
    // ganancia
    ventana: VecDeque<(Option<[f32; 2]>, Option<[f32; 2]>)>,
    pares: VecDeque<([f32; 2], [f32; 2])>,
    desde_ajuste: u32,
    cuenta: u64,
    g: [f32; 2],
    // mediana
    r: [f32; 2],
    hist: VecDeque<[f32; 2]>,
    lejos: u32,
    // salida de la senal nueva (antes de las reglas de los dos ojos)
    m: Option<[f32; 2]>,
    m_prev: Option<[f32; 2]>,
    dr: Option<[f32; 2]>,
    // reglas de los dos ojos
    sal: Option<[f32; 2]>,
    nrel: u32,
    ncorr: u32,
    con_pupila: VecDeque<bool>, // ultimos 2 s
    vel: VecDeque<Option<[f32; 2]>>, // g * dR, ultimos 10 s
    centro: Option<[f32; 2]>,
    // relleno anclado al LED identificado
    leds: Vec<Led>,
    /// Posicion de la pupila con que se identifican los LEDs y cuadro en que se fijo.
    pref: Option<([f32; 2], u64)>,
    /// Posicion deducida de los LEDs identificados en este cuadro (solo sin pupila).
    ancla: Option<[f32; 2]>,
    /// Desfase que se le suma a `ancla`: al empezar el relleno la posicion anclada se pega
    /// a la salida anterior (asi no salta) y despues queda fijo (no deriva).
    desfase: [f32; 2],
    marca_prev: Marca,
    nancla: u32,
}

/// Lo que sale de un cuadro, por ojo [OD, OI].
#[derive(Clone, Copy, Debug, Default)]
pub struct Salida {
    pub pos: [Option<[f32; 2]>; 2],
    pub marca: [Marca; 2],
    /// La senal nueva de ese ojo es la pupila cruda (cadena de reflejo recien empezada).
    pub reinicio: [bool; 2],
}

/// Ganancia de movimiento entre ojos aprendida, [horizontal, vertical][ojo][sentido +, -]
/// (px del ojo por px del otro). Se guarda durante el examen para la prueba siguiente.
pub type GananciaOjos = [[[Option<f32>; 2]; 2]; 2];

/// Reflejo relativo + pupila + reglas de los dos ojos. Indices: 0 = OD, 1 = OI.
pub struct ReflejoRelativo {
    ojos: [Ojo; 2],
    s: Scratch,
    kdir: [[Option<f32>; 2]; 2], // [ojo A][sentido +, -] (horizontal); el vertical usa el mismo
    kdir_v: [[Option<f32>; 2]; 2],
    /// Ultima ganancia entre ojos aprendida (o la de la prueba anterior del examen): se
    /// usa mientras los ultimos 10 s no alcanzan para aprenderla.
    kdir_mem: GananciaOjos,
    cuadro: u64,
    c: Cuadros,
}

impl Default for ReflejoRelativo {
    fn default() -> Self {
        Self::new(120.0)
    }
}

impl ReflejoRelativo {
    /// `fps`: cuadros por segundo de la camara (los tiempos de la capa estan en segundos).
    pub fn new(fps: f32) -> Self {
        let mut ojos: [Ojo; 2] = Default::default();
        for o in &mut ojos {
            o.g = [2.0, 2.0];
        }
        Self { ojos, s: Scratch::default(), kdir: [[None; 2]; 2], kdir_v: [[None; 2]; 2], kdir_mem: Default::default(), cuadro: 0, c: Cuadros::new(fps) }
    }

    /// Ganancia entre ojos aprendida (para la prueba siguiente del mismo examen).
    pub fn ganancia_ojos(&self) -> GananciaOjos {
        self.kdir_mem
    }

    /// Valor inicial de la ganancia entre ojos (la aprendida en el mismo examen); sin
    /// ella se parte de 0,7 en grados.
    pub fn sembrar_ganancia_ojos(&mut self, g: GananciaOjos) {
        self.kdir_mem = g;
    }

    /// Ganancias pupila/reflejo actuales [OD, OI] x [x, y] (para diagnostico).
    pub fn ganancias(&self) -> [[f32; 2]; 2] {
        [self.ojos[0].g, self.ojos[1].g]
    }

    /// Procesa un cuadro. `img`: imagen de la camara SIN ajuste de brillo ni
    /// contraste; `zona[k]`: columnas `[x0, x1)` de la zona del ojo en `img`;
    /// `desp[k]`: lo que hay que sumar a una posicion de la imagen combinada para
    /// llevarla a `img`; `pupila[k]`: centro y radio de la pupila encontrada (px de
    /// la imagen combinada); `esc[k]`: grados por px del ojo (para los umbrales en
    /// grados); `escala_res`: ancho de captura / 1280 (tamanos en px de las pruebas
    /// a 1280). La salida vuelve en px de la imagen combinada.
    pub fn procesar(&mut self, img: &GrayImage, zona: [[u32; 2]; 2], desp: [[f32; 2]; 2], pupila: [Option<[f32; 3]>; 2], esc: [f32; 2], escala_res: f32) -> Salida {
        let pupila: [Option<[f32; 3]>; 2] = std::array::from_fn(|e| pupila[e].map(|q| [q[0] + desp[e][0], q[1] + desp[e][1], q[2]]));
        let mut out = self.procesar_img(img, zona, pupila, esc, escala_res);
        for e in 0..2 {
            out.pos[e] = out.pos[e].map(|q| [q[0] - desp[e][0], q[1] - desp[e][1]]);
        }
        out
    }

    fn procesar_img(&mut self, img: &GrayImage, zona: [[u32; 2]; 2], pupila: [Option<[f32; 3]>; 2], esc: [f32; 2], escala_res: f32) -> Salida {
        let s = escala_res.max(0.25);
        let k = ((27.0 * s).round() as usize) | 1;
        let tol = 6.0 * s;
        let c = self.c;
        // Desplazamiento maximo de un LED en un cuadro: 25 px a 1280 y 120 fps.
        let tol_sacada = 25.0 * s * c.k;
        self.cuadro += 1;
        let (mut pupila, mut sin_reflejo) = (pupila, [false; 2]);
        if let Some((l, per, refl, t0)) = borrado() {
            let t = (self.cuadro - 1) as f32 / c.fps - t0;
            if t >= 0.0 && per > 0.0 {
                let k = (t / per).floor();
                if t - k * per < l {
                    let e = k as usize % 2;
                    pupila[e] = None;
                    sin_reflejo[e] = refl;
                }
            }
        }
        let anclar = ancla_cfg().0;
        let tol_led = (6.0 * s).max(3.0);
        // ===== 1. por ojo: reflejos, movimiento relativo, ganancia, senal nueva =====
        for e in 0..2 {
            let o = &mut self.ojos[e];
            let p = pupila[e].map(|p| [p[0], p[1]]);
            if p.is_none() {
                if o.sin_pupila != Some(self.cuadro - 1) {
                    o.perdida_ini = o.radio.map(|_| self.cuadro);
                }
                o.sin_pupila = Some(self.cuadro);
            }
            if let Some(q) = pupila[e] {
                o.radio = Some(o.radio.map_or(q[2], |r| (1.0 - c.a_radio) * r + c.a_radio * q[2]));
                o.ult_pupila = Some([q[0], q[1]]);
            }
            let (xa, xb) = (zona[e][0], zona[e][1]);
            let cur = match (o.ult_pupila, o.radio) {
                (Some(c), Some(r)) if !sin_reflejo[e] => Some((extraer(img, c[0], c[1], 2.6 * r, xa, xb, k, &mut self.s), c, r)),
                _ => None,
            };
            // reflejos de LED a la altura de la pupila (para identificarlos)
            let cand: Vec<[f32; 2]> = match &cur {
                Some((m, c, r)) if anclar => {
                    let r = pupila[e].map_or(*r, |q| q[2]);
                    m.iter().filter(|m| m.contraste >= BRILLO_LED && (m.x - c[0]).abs() <= 1.8 * r && (m.y - c[1]).abs() <= 0.8 * r).map(|m| [m.x, m.y]).collect()
                }
                _ => Vec::new(),
            };
            // desplazamiento del reflejo
            let mut dr = None;
            if let Some((ref m, c, r)) = cur {
                if o.hay_prev {
                    let r_ahora = pupila[e].map_or(r, |q| q[2]);
                    dr = emparejar(&o.prev, m, o.dr_prev.unwrap_or([0.0, 0.0]), r_ahora, c, tol, tol_sacada, s);
                }
            }
            match cur {
                Some((m, _, _)) => {
                    o.prev = m;
                    o.hay_prev = true;
                }
                None => {
                    o.prev.clear();
                    o.hay_prev = false;
                }
            }
            o.dr_prev = dr;
            o.dr = dr;
            // ganancia: ventanas de L_GAN con pupila y reflejo continuos
            o.ventana.push_back((dr, p));
            if o.ventana.len() > c.l_gan {
                o.ventana.pop_front();
            }
            o.cuenta += 1;
            if o.ventana.len() == c.l_gan && o.cuenta % c.paso_gan == 0 && o.ventana.iter().all(|(d, q)| d.is_some() && q.is_some()) {
                let x: [f32; 2] = std::array::from_fn(|a| o.ventana.iter().skip(1).map(|(d, _)| d.unwrap()[a]).sum());
                let (p0, p1) = (o.ventana.front().unwrap().1.unwrap(), o.ventana.back().unwrap().1.unwrap());
                o.pares.push_back((x, [p1[0] - p0[0], p1[1] - p0[1]]));
                if o.pares.len() > c.max_pares {
                    o.pares.pop_front();
                }
            }
            o.desde_ajuste += 1;
            if o.desde_ajuste >= c.ajuste {
                o.desde_ajuste = 0;
                let g: [Option<f32>; 2] = std::array::from_fn(|a| ganancia(&o.pares, a, 1.0 * s).filter(|g| (1.0..=3.0).contains(g)));
                for a in 0..2 {
                    o.g[a] = g[a].or(g[1 - a]).unwrap_or(2.0);
                }
            }
            // senal nueva: g R + mediana(pupila - g R)
            match dr {
                None => {
                    o.r = [0.0, 0.0];
                    o.hist.clear();
                }
                Some(d) => {
                    o.r = [o.r[0] + o.g[0] * d[0], o.r[1] + o.g[1] * d[1]];
                }
            }
            let med = |h: &VecDeque<[f32; 2]>| -> [f32; 2] {
                let mut xs: Vec<f32> = h.iter().map(|v| v[0]).collect();
                let mut ys: Vec<f32> = h.iter().map(|v| v[1]).collect();
                [mediana(&mut xs), mediana(&mut ys)]
            };
            if let Some(q) = p {
                if o.hist.len() >= c.min_cadena {
                    let md = med(&o.hist);
                    let dx = q[0] - o.r[0] - md[0];
                    let dy = q[1] - o.r[1] - md[1];
                    if (dx * dx + dy * dy).sqrt() * esc[e] > DESVIO_GRADOS {
                        o.lejos += 1;
                        if o.lejos > c.desvio_n {
                            o.r = [0.0, 0.0];
                            o.hist.clear();
                            o.lejos = 0;
                        }
                    } else {
                        o.lejos = 0;
                    }
                }
                o.hist.push_back([q[0] - o.r[0], q[1] - o.r[1]]);
                if o.hist.len() > c.w_med {
                    o.hist.pop_front();
                }
            }
            o.m_prev = o.m;
            o.crudo_prev = o.crudo;
            o.crudo = p.is_some() && o.hist.len() < c.min_cadena;
            o.m = p.map(|q| {
                if o.hist.len() < c.min_cadena {
                    q
                } else {
                    let md = med(&o.hist);
                    [o.r[0] + md[0], o.r[1] + md[1]]
                }
            });
            // historia para las reglas de los dos ojos
            o.con_pupila.push_back(p.is_some());
            if o.con_pupila.len() > c.cob_n {
                o.con_pupila.pop_front();
            }
            o.vel.push_back(dr.map(|d| [o.g[0] * d[0], o.g[1] * d[1]]));
            if o.vel.len() > c.vel_n {
                o.vel.pop_front();
            }
            // LEDs identificados: con pupila (en la cadena del reflejo) se aprenden; sin
            // pupila dan la posicion absoluta (relleno anclado, sin deriva).
            o.ancla = None;
            if anclar {
                let pref = match (o.m, o.pref) {
                    (Some(q), _) => Some(q),
                    (None, Some((q, t))) if self.cuadro - t <= c.ref_vieja => {
                        let d = dr.unwrap_or([0.0, 0.0]);
                        Some([q[0] + o.g[0] * d[0], q[1] + o.g[1] * d[1]])
                    }
                    _ => None,
                };
                if let Some(pr) = pref {
                    let asig = identificar(&o.leds, &cand, pr, o.g, tol_led);
                    for (i, l) in asig.iter().enumerate() {
                        if let Some(l) = l {
                            o.leds[*l].ult = self.cuadro;
                            if p.is_some() && !o.crudo {
                                let led = &mut o.leds[*l];
                                led.muestras.push_back((pr, cand[i]));
                                if led.muestras.len() > c.muestras_led {
                                    led.muestras.pop_front();
                                }
                                led.total += 1;
                            }
                        }
                    }
                    if p.is_some() && !o.crudo {
                        // reflejo nuevo lejos de todo LED conocido: LED nuevo (o reemplaza al mas viejo)
                        let pred: Vec<[f32; 2]> = o.leds.iter().map(|l| {
                            let d = l.desfase(o.g);
                            [pr[0] / o.g[0] + d[0], pr[1] / o.g[1] + d[1]]
                        }).collect();
                        for (i, l) in asig.iter().enumerate() {
                            let m = cand[i];
                            if l.is_some() || pred.iter().any(|q| (m[0] - q[0]).powi(2) + (m[1] - q[1]).powi(2) < (2.0 * tol_led).powi(2)) {
                                continue;
                            }
                            let nuevo = Led { muestras: VecDeque::from([(pr, cand[i])]), total: 1, ult: self.cuadro };
                            if o.leds.len() < LEDS_MAX {
                                o.leds.push(nuevo);
                            } else if let Some(v) = o.leds.iter_mut().filter(|l| self.cuadro - l.ult > c.led_viejo).min_by_key(|l| l.ult) {
                                *v = nuevo;
                            }
                        }
                    } else if p.is_none() {
                        let usados: Vec<(usize, usize)> = asig.iter().enumerate().filter_map(|(i, l)| l.filter(|l| o.leds[*l].total >= c.min_led).map(|l| (i, l))).collect();
                        let est: Vec<[f32; 2]> = usados
                            .into_iter()
                            .map(|(i, l)| {
                                let b = o.leds[l].base(o.g);
                                [o.g[0] * cand[i][0] + b[0], o.g[1] * cand[i][1] + b[1]]
                            })
                            .collect();
                        if !est.is_empty() {
                            let n = est.len() as f32;
                            o.ancla = Some([est.iter().map(|q| q[0]).sum::<f32>() / n, est.iter().map(|q| q[1]).sum::<f32>() / n]);
                        }
                    }
                }
                match (o.m.or(o.ancla), o.pref) {
                    (Some(q), _) => o.pref = Some((q, self.cuadro)),
                    (None, Some((q, t))) => {
                        let d = dr.unwrap_or([0.0, 0.0]);
                        o.pref = Some(([q[0] + o.g[0] * d[0], q[1] + o.g[1] * d[1]], t));
                    }
                    _ => {}
                }
                // sin pupila, los reflejos se buscan alrededor de la posicion deducida
                if o.ancla.is_some() {
                    o.ult_pupila = o.ancla;
                }
            }
            if let Some(q) = o.m {
                o.centro = Some(o.centro.map_or(q, |m| [m[0] + (q[0] - m[0]) / c.div_centro, m[1] + (q[1] - m[1]) / c.div_centro]));
            }
        }
        // ganancias entre ojos por sentido, cada 0,5 s
        if self.cuadro % c.ajuste as u64 == 0 {
            for a in 0..2 {
                let b = 1 - a;
                for (si, signo) in [(0usize, 1.0f32), (1, -1.0)] {
                    for (eje, dest) in [(0usize, &mut self.kdir), (1, &mut self.kdir_v)] {
                        let mem = &mut self.kdir_mem[eje][a][si];
                        let mut r: Vec<f32> = self.ojos[a]
                            .vel
                            .iter()
                            .zip(self.ojos[b].vel.iter())
                            .filter_map(|(va, vb)| match (va, vb) {
                                (Some(va), Some(vb)) if vb[eje].signum() == signo && vb[eje].abs() * esc[b] > c.vel_min && va[eje].signum() == signo => Some(va[eje] / vb[eje]),
                                _ => None,
                            })
                            .collect();
                        dest[a][si] = if r.len() >= 30 { Some(mediana(&mut r)) } else { None };
                        if dest[a][si].is_some() && memoria_ganancia() {
                            *mem = dest[a][si];
                        }
                    }
                }
            }
        }
        // ===== 2. reglas de los dos ojos =====
        let mut out = Salida::default();
        // Ojo sin pupila hace poco, en una perdida corta: borde de parpadeo. Un ojo
        // perdido hace rato (cerrado, no detectado) no cuenta.
        let perdio: [bool; 2] = std::array::from_fn(|e| {
            let o = &self.ojos[e];
            c.parpadeo > 0 && matches!((o.sin_pupila, o.perdida_ini), (Some(t), Some(i)) if self.cuadro - t < c.parpadeo && t - i < c.parpadeo_max)
        });
        // El otro ojo guia solo si su senal viene de la cadena del reflejo en este cuadro y
        // en el anterior: con pupila cruda (cadena reiniciada) un cuadro basura del otro ojo
        // se volveria un salto falso en este.
        let snap: [(Option<[f32; 2]>, Option<[f32; 2]>, Option<[f32; 2]>, bool, f32, Option<[f32; 2]>, bool); 2] = std::array::from_fn(|e| {
            let o = &self.ojos[e];
            let cob = o.con_pupila.iter().filter(|x| **x).count() as f32 / o.con_pupila.len().max(1) as f32;
            let ult3 = o.con_pupila.iter().rev().take(c.ult_n).all(|x| *x);
            (o.m, o.m_prev, o.dr, ult3, cob, o.centro, !o.crudo && !o.crudo_prev)
        });
        for a in 0..2 {
            let b = 1 - a;
            // el otro ojo acaba de perder la pupila (parpadeo): tuvo pupila en los ultimos 0,5 s
            let otro_cerro = self.ojos[b].con_pupila.iter().rev().take(c.max_rel as usize).any(|x| *x);
            let (ma, _, dra, _, _, ca, _) = snap[a];
            let (mb, mb_prev, drb, b_ult3, b_cob, cb, b_cadena) = snap[b];
            let o = &mut self.ojos[a];
            let tiene_a = ma.is_some();
            let refl_a = dra.is_some();
            let sal_prev = o.sal;
            // mirada: media de los dos ojos respecto de su centro, en grados
            let dentro_mirada = match (mb, cb) {
                (Some(qb), Some(cbv)) => {
                    let gb = (qb[0] - cbv[0]) * esc[b];
                    let ga = match (ma, ca) {
                        (Some(qa), Some(cav)) => (qa[0] - cav[0]) * esc[a],
                        _ => gb,
                    };
                    (0.5 * (ga + gb)).abs() <= MIRADA_GRADOS
                }
                _ => false,
            };
            let b_ok = mb.is_some() && mb_prev.is_some() && drb.is_some() && b_cadena && dentro_mirada && b_cob >= 0.5;
            let mut marca = Marca::Nada;
            let mut sal = None;
            let ancla = if !tiene_a && o.nancla < c.max_ancla && b_ult3 { o.ancla } else { None };
            if let Some(q) = ancla {
                // Empieza el relleno desde una salida (medida o relleno integrado): el desfase la
                // deja continua. Tras un hueco sin salida sigue el desfase que habia. (Rehacerlo
                // tambien al cambiar de LEDs acumulaba error como integrar: 2-5 s 1,2 -> 2,0 grados.)
                if let Some(sp) = sal_prev {
                    if o.marca_prev != Marca::Ancla {
                        let v = o.vel.back().copied().flatten().unwrap_or([0.0, 0.0]);
                        o.desfase = [sp[0] + v[0] - q[0], sp[1] + v[1] - q[1]];
                    }
                }
                let q = [q[0] + o.desfase[0], q[1] + o.desfase[1]];
                // el relleno integrado vuelve a partir de aqui
                sal = Some(q);
                marca = Marca::Ancla;
                o.nancla += 1;
                o.nrel = 0;
            } else if !tiene_a && refl_a && sal_prev.is_some() && o.nrel < c.max_rel && b_ult3 {
                let v = o.vel.back().copied().flatten().unwrap_or([0.0, 0.0]);
                let sp = sal_prev.unwrap();
                sal = Some([sp[0] + v[0], sp[1] + v[1]]);
                marca = Marca::PropioReflejo;
                o.nrel += 1;
            } else if (tiene_a && refl_a) || !b_ok || sal_prev.is_none() {
                if let Some(q) = ma {
                    sal = Some(q);
                    marca = Marca::Medida;
                    o.nrel = 0;
                    o.nancla = 0;
                    o.desfase = [0.0, 0.0];
                }
                o.ncorr = 0;
            } else {
                let (qb, qbp, sp) = (mb.unwrap(), mb_prev.unwrap(), sal_prev.unwrap());
                let (db, dbv) = (qb[0] - qbp[0], qb[1] - qbp[1]);
                let si = |d: f32| if d >= 0.0 { 0 } else { 1 };
                let kh = self.kdir[a][si(db)].or(self.kdir_mem[0][a][si(db)]).unwrap_or(0.7 * esc[b] / esc[a].max(1e-6));
                let kv = self.kdir_v[a][si(dbv)].or(self.kdir_mem[1][a][si(dbv)]).unwrap_or(0.7 * esc[b] / esc[a].max(1e-6));
                let pred = [sp[0] + kh * db, sp[1] + kv * dbv];
                match ma {
                    None => {
                        if o.nrel < c.max_rel {
                            sal = Some(pred);
                            marca = Marca::OtroOjo;
                            o.nrel += 1;
                        }
                    }
                    Some(q) => {
                        o.nrel = 0;
                        o.nancla = 0;
                        o.desfase = [0.0, 0.0];
                        let d = ((q[0] - pred[0]).powi(2) + (q[1] - pred[1]).powi(2)).sqrt() * esc[a];
                        if d > DESV_GRADOS && o.ncorr < c.max_corr {
                            sal = Some(pred);
                            marca = Marca::Corregida;
                            o.ncorr += 1;
                        } else {
                            sal = Some(q);
                            marca = Marca::Medida;
                            o.ncorr = 0;
                        }
                    }
                }
            }
            // Pupila cruda (sin cadena de reflejo): un salto grande desde la ultima
            // salida se muestra solo cuando lo confirman `conf` cuadros seguidos. Junto a
            // un parpadeo la pupila cruda es basura y se pierde antes de confirmarse; si
            // queda quieta varios cuadros (el parpado tapando) se confirmaria y saldria un
            // pico de ida y vuelta: en el borde de parpadeo pide mas cuadros.
            let borde = perdio[a] || (parpadeo_t().2 && perdio[b]);
            let mut parpadeo = borde;
            let (salto, conf) = (confirmacion().0, c.conf);
            let dist = |p: [f32; 2], q: [f32; 2]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() * esc[a];
            let mut lejos = false;
            let otro_ausente = mb.is_none() && otro_cerro && espera_otro_ojo();
            if marca == Marca::Medida && o.crudo && conf > 1 {
                if let (Some(q), Some((l, t))) = (sal, o.ult_ok) {
                    lejos = dist(q, l) > salto && self.cuadro - t <= c.max_rel as u64;
                    // El otro ojo se movio lo mismo (en grados) desde la ultima salida: el
                    // salto es conjugado, movimiento real y no el parpado.
                    if parpadeo && lejos {
                        if let (Some(qb), Some(lb)) = (mb, o.otro_ult) {
                            let da = [(q[0] - l[0]) * esc[a], (q[1] - l[1]) * esc[a]];
                            let db = [(qb[0] - lb[0]) * esc[b], (qb[1] - lb[1]) * esc[b]];
                            let dif = ((da[0] - db[0]).powi(2) + (da[1] - db[1]).powi(2)).sqrt();
                            parpadeo = dif > (0.5 * (da[0] * da[0] + da[1] * da[1]).sqrt()).max(CONJUGADO_GRADOS);
                        }
                    }
                    // Con el otro ojo sin pupila por parpadeo (la tenia hace poco) un salto no se
                    // confirma: la sombra de las pestanas del ojo que se cierra pasa por pupila y
                    // deriva como una sacada. Espera a que el otro ojo vuelva.
                    if lejos && otro_ausente {
                        o.pend = None;
                        o.npend = 0;
                        sal = None;
                        marca = Marca::Descartada;
                    }
                    let continua = o.dir.is_some_and(|d| (q[0] - l[0]) * d[0] + (q[1] - l[1]) * d[1] > 0.0);
                    let conf = if parpadeo { c.conf_parpadeo } else { c.conf };
                    if lejos && otro_ausente {
                        // ya descartado arriba
                    } else if lejos && continua && !parpadeo {
                        o.dir = Some([q[0] - l[0], q[1] - l[1]]);
                    } else if lejos {
                        // confirma: quieto (a <= 1 grado del pendiente) o sigue alejandose en la
                        // misma direccion (una sacada avanza; un pico vuelve o se pierde)
                        let sigue = o.pend.is_some_and(|p| {
                            let avanza = (q[0] - p[0]) * (p[0] - l[0]) + (q[1] - p[1]) * (p[1] - l[1]) > 0.0;
                            dist(q, p) <= 1.0 || (avanza && dist(q, l) > dist(p, l))
                        });
                        o.npend = if sigue { o.npend + 1 } else { 1 };
                        o.pend = Some(q);
                        if o.npend < conf {
                            sal = None;
                            marca = Marca::Descartada;
                        } else {
                            o.dir = Some([q[0] - l[0], q[1] - l[1]]);
                        }
                    }
                }
            }
            // En el borde de parpadeo un cuadro sin pupila no corta la cuenta.
            if !lejos && !(borde && ma.is_none()) {
                o.pend = None;
                o.npend = 0;
                o.dir = None;
            }
            if let Some(q) = sal {
                o.ult_ok = Some((q, self.cuadro));
                o.otro_ult = mb;
            }
            // Descartado: sin posicion previa (si quedara la anterior, la prediccion con el
            // otro ojo perderia el tramo del salto y corregiria la pupila buena que sigue).
            o.sal = sal;
            o.marca_prev = marca;
            out.pos[a] = sal;
            out.marca[a] = marca;
            out.reinicio[a] = marca == Marca::Medida && o.crudo;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ojo sintetico: fondo gris, pupila oscura y un LED brillante que se mueve la mitad.
    fn cuadro(px: f32, ruido: f32) -> GrayImage {
        let (w, h) = (480u32, 200u32);
        let mut img = GrayImage::from_pixel(w, h, image::Luma([120]));
        let (cx, cy, r) = (100.0 + px + ruido, 100.0, 30.0);
        let (gx, gy) = (90.0 + 0.5 * px, 98.0);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32, y as f32);
                if (fx - cx).powi(2) + (fy - cy).powi(2) <= r * r {
                    img.put_pixel(x, y, image::Luma([15]));
                }
                if (fx - gx).powi(2) + (fy - gy).powi(2) <= 9.0 {
                    img.put_pixel(x, y, image::Luma([250]));
                }
            }
        }
        img
    }

    /// Ojo sintetico con varios LEDs: cada reflejo se mueve la mitad que la pupila (g = 2);
    /// `leds`: desplazamiento horizontal de cada LED desde el de referencia.
    fn cuadro_leds(px: f32, leds: &[f32]) -> GrayImage {
        let (w, h) = (480u32, 200u32);
        // iris oscuro: el LED fuera de la pupila tambien tiene contraste de LED en la cornea
        let mut img = GrayImage::from_pixel(w, h, image::Luma([80]));
        let (cx, cy, r) = (100.0 + px, 100.0, 30.0);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32, y as f32);
                if (fx - cx).powi(2) + (fy - cy).powi(2) <= r * r {
                    img.put_pixel(x, y, image::Luma([15]));
                }
                for d in leds {
                    if (fx - (90.0 + 0.5 * px + d)).powi(2) + (fy - 98.0).powi(2) <= 9.0 {
                        img.put_pixel(x, y, image::Luma([250]));
                    }
                }
            }
        }
        img
    }

    /// Movimiento del ojo (px de pupila) en el cuadro i: vaiven lento de +-16 px.
    fn mov(i: usize) -> f32 {
        16.0 * (i as f32 / 120.0 * 1.3).sin()
    }

    /// Sin pupila 1,5 s con el LED a la vista: el relleno sale anclado al LED (posicion
    /// absoluta), sigue el movimiento sin correrse y pasa del tope de 0,5 s del integrado.
    #[test]
    fn relleno_anclado_sigue_sin_deriva() {
        let mut f = ReflejoRelativo::new(120.0);
        let z = [[0, 240], [240, 480]];
        let mut paso = |i: usize, con: bool| {
            let px = mov(i);
            let p = [con.then_some([100.0 + px, 100.0, 30.0]), Some([340.0, 100.0, 30.0])];
            (px, f.procesar(&cuadro_leds(px, &[0.0, 50.0]), z, [[0.0, 0.0]; 2], p, [0.5, 0.5], 1.0))
        };
        for i in 0..360 {
            paso(i, true);
        }
        let mut max_err = 0f32;
        for i in 360..540 {
            let (px, s) = paso(i, false);
            assert_eq!(s.marca[0], Marca::Ancla, "cuadro {i}: {s:?}");
            max_err = max_err.max((s.pos[0].unwrap()[0] - (100.0 + px)).abs());
        }
        assert!(max_err < 1.0, "se corrio {max_err} px");
        // vuelve la pupila: medida otra vez
        assert_eq!(paso(540, true).1.marca[0], Marca::Medida);
    }

    /// Muestras del LED corridas 5 px (la pupila cambio de forma desde que se aprendieron):
    /// el relleno anclado igual empieza pegado a la ultima salida, sin salto.
    #[test]
    fn relleno_anclado_empieza_sin_salto() {
        let mut f = ReflejoRelativo::new(120.0);
        let z = [[0, 240], [240, 480]];
        let paso = |f: &mut ReflejoRelativo, i: usize, con: bool| {
            let px = mov(i);
            let p = [con.then_some([100.0 + px, 100.0, 30.0]), Some([340.0, 100.0, 30.0])];
            (px, f.procesar(&cuadro_leds(px, &[0.0, 50.0]), z, [[0.0, 0.0]; 2], p, [0.5, 0.5], 1.0))
        };
        let mut ult = 0.0;
        for i in 0..360 {
            ult = paso(&mut f, i, true).1.pos[0].unwrap()[0];
        }
        for l in &mut f.ojos[0].leds {
            l.muestras.iter_mut().for_each(|(p, _)| p[0] += 5.0);
        }
        let (px0, s) = paso(&mut f, 360, false);
        assert_eq!(s.marca[0], Marca::Ancla);
        let salto = s.pos[0].unwrap()[0] - ult - (px0 - mov(359));
        assert!(salto.abs() < 0.5, "salto de {salto} px al empezar");
        for i in 361..480 {
            let (px, s) = paso(&mut f, i, false);
            assert!((s.pos[0].unwrap()[0] - (100.0 + px)).abs() < 1.0, "cuadro {i}: {s:?}");
        }
    }

    /// Se ven los dos LEDs mientras hay pupila; sin pupila se ve solo el otro LED (el de
    /// referencia se tapa): igual se sabe cual es y la posicion sale bien.
    #[test]
    fn identifica_el_led_que_queda() {
        let mut f = ReflejoRelativo::new(120.0);
        let z = [[0, 240], [240, 480]];
        for i in 0..360 {
            let px = mov(i);
            f.procesar(&cuadro_leds(px, &[0.0, 50.0]), z, [[0.0, 0.0]; 2], [Some([100.0 + px, 100.0, 30.0]), Some([340.0, 100.0, 30.0])], [0.5, 0.5], 1.0);
        }
        for i in 360..480 {
            let px = mov(i);
            let s = f.procesar(&cuadro_leds(px, &[50.0]), z, [[0.0, 0.0]; 2], [None, Some([340.0, 100.0, 30.0])], [0.5, 0.5], 1.0);
            if i > 362 {
                assert_eq!(s.marca[0], Marca::Ancla, "cuadro {i}: {s:?}");
                assert!((s.pos[0].unwrap()[0] - (100.0 + px)).abs() < 1.0, "cuadro {i}: {s:?} vs {}", 100.0 + px);
            }
        }
    }

    /// Un brillo donde no hay ningun LED conocido (a 15 grados del LED) no ancla.
    #[test]
    fn brillo_desconocido_no_ancla() {
        let mut f = ReflejoRelativo::new(120.0);
        let z = [[0, 240], [240, 480]];
        for _ in 0..240 {
            f.procesar(&cuadro_leds(0.0, &[0.0]), z, [[0.0, 0.0]; 2], [Some([100.0, 100.0, 30.0]), Some([340.0, 100.0, 30.0])], [0.5, 0.5], 1.0);
        }
        let marcas: Vec<Marca> = (0..120)
            .map(|_| f.procesar(&cuadro_leds(0.0, &[30.0]), z, [[0.0, 0.0]; 2], [None, Some([340.0, 100.0, 30.0])], [0.5, 0.5], 1.0).marca[0])
            .collect();
        assert!(marcas.iter().all(|m| *m != Marca::Ancla), "{marcas:?}");
        assert_eq!(marcas[119], Marca::Nada);
    }

    /// Sin pupila ni reflejo propio, el ojo sigue al otro con la ganancia entre ojos
    /// sembrada (la aprendida en la prueba anterior del examen), no con 0,7.
    #[test]
    fn otro_ojo_usa_la_ganancia_sembrada() {
        // solo el OI tiene pupila y LED (se mueve la mitad); el OD es liso
        let img_oi = |px: f32| {
            let mut img = GrayImage::from_pixel(480, 200, image::Luma([80]));
            for y in 0..200u32 {
                for x in 240..480u32 {
                    let (fx, fy) = (x as f32, y as f32);
                    if (fx - (340.0 + px)).powi(2) + (fy - 100.0).powi(2) <= 900.0 {
                        img.put_pixel(x, y, image::Luma([15]));
                    }
                    if (fx - (330.0 + 0.5 * px)).powi(2) + (fy - 98.0).powi(2) <= 9.0 {
                        img.put_pixel(x, y, image::Luma([250]));
                    }
                }
            }
            img
        };
        let z = [[0, 240], [240, 480]];
        for (sem, k) in [(None, 0.7), (Some(0.5), 0.5)] {
            let mut f = ReflejoRelativo::new(120.0);
            let mut g = GananciaOjos::default();
            g[0][0] = [sem, sem];
            f.sembrar_ganancia_ojos(g);
            assert_eq!(f.ganancia_ojos(), g);
            for _ in 0..60 {
                f.procesar(&img_oi(0.0), z, [[0.0, 0.0]; 2], [Some([100.0, 100.0, 30.0]), Some([340.0, 100.0, 30.0, ])], [0.5, 0.5], 1.0);
            }
            // el OD pierde la pupila y el OI se mueve 2 px por cuadro durante 10 cuadros
            let mut ult = None;
            for i in 1..=10 {
                let px = 2.0 * i as f32;
                let s = f.procesar(&img_oi(px), z, [[0.0, 0.0]; 2], [None, Some([340.0 + px, 100.0, 30.0])], [0.5, 0.5], 1.0);
                assert_eq!(s.marca[0], Marca::OtroOjo, "{s:?}");
                ult = s.pos[0];
            }
            let mov = ult.unwrap()[0] - 100.0;
            assert!((mov - k * 20.0).abs() < 0.5, "ganancia {k}: el OD se movio {mov}");
        }
    }

    #[test]
    fn morfologia_igual_a_la_directa() {
        let (w, h, k) = (37usize, 23usize, 9usize);
        let mut x = 7u32;
        let img: Vec<u8> = (0..w * h).map(|_| { x = x.wrapping_mul(1103515245).wrapping_add(12345); (x >> 16) as u8 }).collect();
        let (mut a, mut b, mut d) = (Vec::new(), Vec::new(), Vec::new());
        morfo::<false>(&img, &mut d, w, h, k, &mut a, &mut b);
        let r = (k / 2) as i32;
        for y in 0..h as i32 {
            for xx in 0..w as i32 {
                let mut m = 255u8;
                for yy in (y - r).max(0)..=(y + r).min(h as i32 - 1) {
                    for x2 in (xx - r).max(0)..=(xx + r).min(w as i32 - 1) {
                        m = m.min(img[(yy * w as i32 + x2) as usize]);
                    }
                }
                assert_eq!(d[(y * w as i32 + xx) as usize], m, "({xx},{y})");
            }
        }
    }

    /// A 120 fps los tiempos dan los cuadros con que se ajusto la capa; a 60, la mitad.
    #[test]
    fn tiempos_en_cuadros_segun_fps() {
        let c = Cuadros::new(120.0);
        let v = (c.w_med, c.l_gan, c.paso_gan, c.max_pares, c.ajuste, c.min_cadena, c.desvio_n, c.max_corr, c.max_rel, c.vel_n, c.cob_n, c.ult_n);
        assert_eq!(v, (30, 30, 3, 600, 60, 5, 10, 30, 60, 1200, 240, 4));
        assert_eq!((c.vel_min, c.a_radio, c.div_centro, c.k, c.conf), (0.05, 0.02, 1200.0, 1.0, 2));
        let c = Cuadros::new(60.0);
        let v = (c.w_med, c.l_gan, c.ajuste, c.desvio_n, c.max_corr, c.max_rel, c.vel_n, c.cob_n, c.ult_n, c.conf);
        assert_eq!(v, (15, 15, 30, 5, 15, 30, 600, 120, 2, 2));
        assert_eq!((c.a_radio, c.div_centro, c.k), (0.04, 600.0, 2.0));
    }

    #[test]
    fn extrae_el_led() {
        let mut s = Scratch::default();
        let m = extraer(&cuadro(0.0, 0.0), 100.0, 100.0, 78.0, 0, 240, 27, &mut s);
        assert_eq!(m.len(), 1, "{m:?}");
        assert!((m[0].x - 90.0).abs() < 0.5 && (m[0].y - 98.0).abs() < 0.5);
        assert!(m[0].contraste >= BRILLO_LED);
    }

    #[test]
    fn quita_el_temblor_y_conserva_el_movimiento() {
        let mut f = ReflejoRelativo::new(120.0);
        let mut sal = Vec::new();
        // 2 s quieto con temblor de +-1 px en la pupila, luego un salto de 20 px
        for i in 0..400 {
            let px = if i < 240 { 0.0 } else { 20.0 };
            let ruido = if i % 2 == 0 { 1.0 } else { -1.0 };
            let img = cuadro(px, ruido);
            let p = [Some([100.0 + px + ruido, 100.0, 30.0]), None];
            sal.push(f.procesar(&img, [[0, 240], [240, 480]], [[0.0, 0.0]; 2], p, [0.5, 0.5], 1.0).pos[0].unwrap()[0]);
        }
        let quieto: Vec<f32> = sal[100..230].to_vec();
        let salto: f32 = quieto.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(salto < 0.3, "temblor no quitado: {salto}");
        let fin = sal[399];
        assert!((fin - 120.0).abs() < 1.0, "no siguio el salto: {fin}");
    }

    /// Sin reflejo (imagen lisa): un pico de un cuadro antes de perder la pupila no sale;
    /// una sacada (avanza cuadro a cuadro) sale desde su segundo cuadro.
    #[test]
    fn confirma_saltos_de_la_pupila_cruda() {
        let img = GrayImage::from_pixel(480, 200, image::Luma([120]));
        let z = [[0, 240], [240, 480]];
        let mut f = ReflejoRelativo::new(120.0);
        let mut paso = |x: Option<f32>| f.procesar(&img, z, [[0.0, 0.0]; 2], [x.map(|x| [x, 100.0, 30.0]), None], [0.5, 0.5], 1.0);
        for _ in 0..20 {
            assert!(paso(Some(100.0)).pos[0].is_some());
        }
        // pico de 20 px (10 grados) y se pierde la pupila: nada sale
        let s = paso(Some(120.0));
        assert!(s.pos[0].is_none() && s.marca[0] == Marca::Descartada);
        assert!(paso(None).pos[0].is_none());
        for _ in 0..20 {
            paso(Some(100.0));
        }
        // sacada de 4 cuadros de 8 px: el primero espera, el resto sale
        let sal: Vec<Option<[f32; 2]>> = [108.0, 116.0, 124.0, 132.0, 132.0].iter().map(|x| paso(Some(*x)).pos[0]).collect();
        assert!(sal[0].is_none());
        assert!(sal[1..].iter().all(|p| p.is_some()), "{sal:?}");
        assert!((sal[4].unwrap()[0] - 132.0).abs() < 0.01);
    }

    /// Sin reflejo: tras perder la pupila (borde de parpadeo) la cruda queda quieta y
    /// corrida 7 cuadros y se pierde de nuevo: no sale. Una posicion nueva que sigue sale
    /// a los 1/12 s de la perdida; sin perdida, al segundo cuadro.
    #[test]
    fn no_confirma_saltos_en_parpadeo() {
        let img = GrayImage::from_pixel(480, 200, image::Luma([120]));
        let z = [[0, 240], [240, 480]];
        let mut f = ReflejoRelativo::new(120.0);
        let mut paso = |x: Option<f32>| f.procesar(&img, z, [[0.0, 0.0]; 2], [x.map(|x| [x, 100.0, 30.0]), Some([340.0, 100.0, 30.0])], [0.5, 0.5], 1.0);
        for _ in 0..30 {
            assert!(paso(Some(100.0)).pos[0].is_some());
        }
        // se pierde; vuelve 7 cuadros 12 px (6 grados) corrida, se pierde y vuelve donde estaba
        assert!(paso(None).pos[0].is_none());
        for x in [112.0, 112.0, 112.5, 112.0, 112.3, 112.0, 112.2] {
            let s = paso(Some(x));
            assert!(s.pos[0].is_none() && s.marca[0] == Marca::Descartada, "{s:?}");
        }
        assert!(paso(None).pos[0].is_none());
        assert!(paso(Some(100.0)).pos[0].is_some());
        // posicion nueva tras una perdida: sale a los 10 cuadros de la perdida
        paso(None);
        let sal: Vec<bool> = (0..12).map(|_| paso(Some(112.0)).pos[0].is_some()).collect();
        assert!(sal[..9].iter().all(|x| !x) && sal[9..].iter().all(|x| *x), "{sal:?}");
        // pupila que parpadea (se pierde 1 de cada 3 cuadros) en un lugar nuevo: sale con
        // 12 cuadros con pupila (0,1 s), las perdidas no cortan la cuenta
        for _ in 0..30 {
            paso(Some(100.0));
        }
        let mut con = 0;
        let mut primera = None;
        for i in 0..30 {
            if i % 3 == 0 {
                paso(None);
            } else {
                con += 1;
                if paso(Some(112.0)).pos[0].is_some() && primera.is_none() {
                    primera = Some(con);
                }
            }
        }
        assert_eq!(primera, Some(12));
        // sin perdida el mismo salto quieto se confirma al segundo cuadro
        for _ in 0..30 {
            paso(Some(100.0));
        }
        assert!(paso(Some(112.0)).pos[0].is_none());
        assert!(paso(Some(112.0)).pos[0].is_some());
    }

    /// En el borde de parpadeo un salto que el otro ojo tambien hace (conjugado) no espera.
    #[test]
    fn salto_conjugado_en_parpadeo_sale() {
        let img = GrayImage::from_pixel(480, 200, image::Luma([120]));
        let z = [[0, 240], [240, 480]];
        let mut f = ReflejoRelativo::new(120.0);
        let mut paso = |a: Option<f32>, b: f32| f.procesar(&img, z, [[0.0, 0.0]; 2], [a.map(|x| [x, 100.0, 30.0]), Some([b, 100.0, 30.0])], [0.5, 0.5], 1.0);
        for _ in 0..30 {
            paso(Some(100.0), 340.0);
        }
        paso(None, 340.0);
        // los dos ojos saltan 12 px (6 grados): sale al segundo cuadro, como sin parpadeo
        assert!(paso(Some(112.0), 352.0).pos[0].is_none());
        assert!(paso(Some(112.0), 352.0).pos[0].is_some());
    }

    /// Parpadeo de los dos ojos: la sombra de las pestañas del OI pasa por pupila y deriva
    /// como una sacada. Con el OD sin pupila no se muestra; con el OD de vuelta, una sacada
    /// real si sale. (Examen 4, espontaneo sin fijacion, 68 s.)
    #[test]
    fn sombra_de_pestanas_con_el_otro_ojo_cerrado() {
        let img = GrayImage::from_pixel(480, 200, image::Luma([120]));
        let z = [[0, 240], [240, 480]];
        let mut f = ReflejoRelativo::new(120.0);
        let mut paso = |od: Option<f32>, oi: Option<f32>| {
            f.procesar(&img, z, [[0.0, 0.0]; 2], [od.map(|x| [x, 100.0, 30.0]), oi.map(|x| [x, 100.0, 30.0])], [0.5, 0.5], 1.0)
        };
        for _ in 0..20 {
            paso(Some(100.0), Some(340.0));
        }
        // se cierran los dos ojos: el OI "ve" una sombra que deriva lejos y luego se queda
        let sombra = [380.0, 400.0, 410.0, 412.0, 412.0, 412.0, 412.0, 412.0];
        for x in sombra {
            let s = paso(None, Some(x));
            assert!(s.pos[1].is_none(), "sombra mostrada: {s:?}");
        }
        // el OD vuelve en su sitio y el OI tambien: sin saltos
        let s = paso(Some(100.0), Some(340.0));
        assert!(s.pos[1].is_some_and(|p| (p[0] - 340.0).abs() < 1.0), "{s:?}");
        // sacada real del OI con el OD presente: sale desde su segundo cuadro
        for _ in 0..20 {
            paso(Some(100.0), Some(340.0));
        }
        let sal: Vec<_> = [348.0, 356.0, 364.0, 372.0].iter().map(|x| paso(Some(100.0), Some(*x)).pos[1]).collect();
        assert!(sal[1..].iter().all(|p| p.is_some()), "{sal:?}");
    }
}
