//! Mejoras opcionales del detector de pupila para imagen de baja calidad.
//! Apagadas, el detector es identico al de referencia (prueba de regresion).
//!
//! - `quitar_reflejos`: los reflejos corneales del LED IR son puntos casi
//!   blancos que cortan el contorno de la pupila al umbralizar. Se rellenan
//!   desde su borde hacia adentro con el promedio de sus vecinos no saturados.
//! - `umbral_por_valle`: en la ventana de busqueda la pupila es el primer modo
//!   oscuro del histograma. El umbral se pone en el valle entre ese modo y el
//!   siguiente (iris). A diferencia de un percentil fijo, no depende de que
//!   fraccion de la ventana ocupa la pupila.

use image::GrayImage;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpcionesDetector {
    pub quitar_reflejos: bool,
    pub umbral_valle: bool,
    pub umbral_semilla: bool,
    /// Elipse de la pupila por RANSAC sobre el borde visible (centro = el de la elipse).
    pub elipse: bool,
    /// Tolerancia relativa del tamaño de la elipse contra el radio suavizado del cuadro
    /// anterior (0 = sin limite). La pupila cambia de tamaño despacio.
    pub elipse_tam_tol: f32,
    /// Referencia de tamaño = radio suavizado del cuadro anterior (si no, media de las elipses).
    pub elipse_ref_radio: bool,
    /// Sin elipse aceptada, corrige el centro de la mancha con el desplazamiento medio elipse - mancha.
    pub elipse_offset: bool,
    /// Reflejos: rellenar con el minimo de los vecinos y no usar puntos de borde sobre el reflejo.
    pub reflejo_oscuro: bool,
    /// Cociente minimo b/a de la elipse (0 = el de siempre, 0,75).
    pub elipse_ratio_min: f32,
    /// Puntos de borde de la elipse por rayos desde el centro de la mancha: numero de rayos
    /// (0 = desde el contorno del umbral, como antes). Con 180, b/a 0,5, 300 iteraciones y cambio
    /// 0,04 el centro deja de correrse con pupila grande o reflejo en el borde (bitacora 11-12-2026).
    pub elipse_rayos: u16,
    /// Iteraciones del RANSAC de la elipse (0 = 40).
    pub elipse_iter: u16,
    /// Cambio maximo de cada semieje contra la elipse del cuadro anterior (0 = -25 % / +30 %).
    pub elipse_cambio_max: f32,
    /// Reflejos corneales de los LEDs IR y vector pupila - reflejo (solo salida; no cambia la pupila).
    pub glints: bool,
    /// Con elipse aceptada, solo se toma su centro: el radio sigue siendo el de la mancha
    /// (los filtros de tamaño y de salto estan calibrados con ese radio).
    pub elipse_solo_centro: bool,
    /// Borde de la elipse = primer maximo del gradiente desde el centro, no el mas fuerte.
    pub elipse_primer_borde: bool,
    /// Elipse rechazada si su radio sqrt(a*b) supera este factor por el radio de la
    /// mancha (0 = sin limite): el borde del iris da elipses mucho mas grandes.
    pub elipse_radio_max: f32,
    /// Centro = mancha + desplazamiento elipse-mancha suavizado, con o sin elipse en el
    /// cuadro: sin saltos al pasar de elipse a mancha.
    pub elipse_suave: bool,
    /// Elipse solo si el anillo de afuera de la mancha es mas claro que su centro por al
    /// menos esto (niveles de gris; 0 = sin condicion): sin contraste pupila-iris no hay borde.
    pub elipse_contraste_min: f32,
    /// Con la IA diciendo "cerrado", una pupila aceptada por la prueba de tamaño no
    /// desarma al juez en el cuadro siguiente: cada cuadro debe pasarla mientras la IA
    /// no vuelva a ver el iris (antes, una mancha de pestañas aceptada encadenaba FP).
    pub juez_sin_cadena: bool,
    /// Con `juez_sin_cadena`: tras este numero de cuadros creibles seguidos el juez
    /// se suelta (0 = nunca). Una reapertura real da pupilas creibles seguidas.
    pub juez_soltar: u32,
    /// Con la IA diciendo "cerrado", la pupila creible ademas debe quedar a menos de
    /// 2 radios (min. 20 px) de la ultima confirmada: no manchas en la esquina del ojo.
    pub juez_cerca: bool,
    /// Umbral por semilla con margen (`umbral_por_semilla_meseta`); 0 = el de siempre.
    pub semilla_meseta: f32,
    /// Veto de la red en el mismo cuadro: si la confianza de iris de la IA en este cuadro
    /// es menor que esto, la marca se descarta como ojo cerrado (0 = apagado).
    pub veto_ia: f32,
    /// Mapa del recorrido (`vng::mapa`): pupila lejos de lo ya recorrido, sin continuidad
    /// con el cuadro anterior ni iris de la IA, se descarta.
    pub mapa_recorrido: bool,
    /// Reflejo corneal relativo + pupila + reglas de los dos ojos (`vng::reflejo`):
    /// quita el temblor de la pupila y sigue al ojo con su reflejo si el parpado la tapa.
    pub reflejo_relativo: bool,
    /// Con el ojo abierto tambien: pupila entre 0,5 y 2 veces el radio de referencia
    /// (las pestañas y el pliegue del parpado dan manchas chicas cerca de la pupila).
    pub tamano_siempre: bool,
    /// Sin candidato redondo, la pupila es el circulo inscrito del tamaño de la
    /// anterior dentro de la mancha (`vng::inscrito`; pupila pegada al parpado).
    pub inscrito: bool,
    /// Tambien recentra un candidato poco redondo (circularidad < 0,8) en su circulo inscrito.
    pub inscrito_centro: bool,
    /// Piso del umbral de respaldo (percentil) sobre el minimo de la ventana,
    /// en niveles de gris; 0 = sin piso. Con el ojo muy oscuro el percentil cae
    /// dentro del ruido de bloques de la compresion MJPEG y la mascara de la
    /// pupila sale con agujeros cuadrados.
    pub piso_umbral: u8,
    /// Umbral automatico fijo por ojo: mediana del umbral de los primeros N
    /// cuadros con pupila clara, y fijo desde ahi; 0 = se recalcula en cada
    /// cuadro (el centroide sigue al borde que el umbral mueve: ~1° de temblor).
    pub umbral_fijo_cuadros: u16,
}

/// Rellena los reflejos especulares en el lugar.
///
/// Solo actua si lo brillante es poco (reflejos puntuales). Si una fraccion
/// grande de la ventana esta saturada no son reflejos sino piel o el
/// acolchado de la mascara, y rellenarlo seria caro e inutil.
pub fn quitar_reflejos(img: &mut GrayImage) {
    quitar_reflejos_con(img, false);
}

/// Como `quitar_reflejos`; con `oscuro` cada pixel toma el minimo de sus vecinos
/// en vez del promedio: un reflejo dentro de la pupila queda negro y no deja una
/// muesca gris en el borde. Devuelve la mascara del reflejo (con halo) si relleno algo.
pub fn quitar_reflejos_con(img: &mut GrayImage, oscuro: bool) -> Option<GrayImage> {
    const FRACCION_MAX: f32 = 0.04;
    const CAPAS_MAX: usize = 8;

    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return None;
    }
    let wu = w as usize;
    let n = (w * h) as f32;
    // Suma en enteros: igual a sumar en f32 en orden mientras no pase de 2^24
    // (todas las sumas parciales son enteros exactos en f32); si pasa, en f32.
    let suma: u64 = img.as_raw().iter().map(|&v| v as u64).sum();
    let media = if suma < (1 << 24) { suma as f32 / n } else { img.as_raw().iter().map(|&v| v as f32).sum::<f32>() / n };
    // Reflejo = casi saturado y muy por encima del nivel de la ventana.
    let umbral = (media + 60.0).clamp(170.0, 250.0) as u8;

    let brillantes = img.as_raw().iter().filter(|&&v| v >= umbral).count();
    if brillantes == 0 || brillantes as f32 > n * FRACCION_MAX {
        return None;
    }

    let mut mascara = GrayImage::new(w, h);
    for (m, &v) in mascara.iter_mut().zip(img.iter()) {
        if v >= umbral {
            *m = 255;
        }
    }
    // El halo del reflejo tambien esta aclarado: ampliar 2 px (igual a
    // dilate_mut con Norm::LInf, ver rapido.rs).
    super::rapido::dilatar(&mut mascara, 2);
    let mascara_salida = mascara.clone();

    let mut pendientes: Vec<usize> =
        mascara.as_raw().iter().enumerate().filter(|(_, &m)| m != 0).map(|(i, _)| i).collect();
    let mut cambios: Vec<(usize, u8)> = Vec::new();

    // Relleno por capas, de afuera hacia adentro, solo sobre los marcados.
    for _ in 0..CAPAS_MAX {
        if pendientes.is_empty() {
            break;
        }
        cambios.clear();
        {
            let (raw, m) = (img.as_raw(), mascara.as_raw());
            for &i in &pendientes {
                let (x, y) = ((i % wu) as i32, (i / wu) as i32);
                let (mut suma, mut cuenta, mut minimo) = (0u32, 0u32, 255u8);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (nx, ny) = (x + dx, y + dy);
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let j = ny as usize * wu + nx as usize;
                        if m[j] == 0 {
                            suma += raw[j] as u32;
                            cuenta += 1;
                            minimo = minimo.min(raw[j]);
                        }
                    }
                }
                if let Some(v) = suma.checked_div(cuenta) {
                    cambios.push((i, if oscuro { minimo } else { v as u8 }));
                }
            }
        }
        if cambios.is_empty() {
            break;
        }
        let (raw, m) = (img.as_mut(), &mut mascara);
        for &(i, v) in &cambios {
            raw[i] = v;
            m.as_mut()[i] = 0;
        }
        pendientes.retain(|&i| mascara.as_raw()[i] != 0);
    }
    Some(mascara_salida)
}

/// Umbral en el valle tras el primer modo oscuro del histograma, o `None` si
/// el histograma no muestra un modo oscuro separado.
pub fn umbral_por_valle(img: &GrayImage) -> Option<u8> {
    let mut hist = [0f32; 256];
    for p in img.pixels() {
        hist[p.0[0] as usize] += 1.0;
    }
    let n: f32 = hist.iter().sum();
    if n < 64.0 {
        return None;
    }

    // Suavizado (ventana 9) para que el ruido no fabrique picos.
    let mut hs = [0f32; 256];
    for (i, v) in hs.iter_mut().enumerate() {
        let (a, b) = (i.saturating_sub(4), (i + 4).min(255));
        *v = hist[a..=b].iter().sum::<f32>() / (b - a + 1) as f32;
    }

    // Nivel mas oscuro con presencia real (0.5 % acumulado).
    let mut acc = 0.0;
    let mut inicio = 0usize;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= n * 0.005 {
            inicio = i;
            break;
        }
    }

    // Primer maximo local desde ahi: el modo de la pupila.
    let mut pico = None;
    for i in inicio.max(1)..255 {
        if hs[i] > 0.0 && hs[i] >= hs[i - 1] && hs[i] > hs[i + 1] {
            pico = Some(i);
            break;
        }
    }
    let pico = pico?;

    // Primer minimo despues del pico, seguido de una subida clara (modo del iris).
    let mut valle = None;
    for i in (pico + 1)..255 {
        if hs[i] <= hs[i - 1] && hs[i] < hs[i + 1] {
            let sube = hs[i + 1..(i + 40).min(256)].iter().cloned().fold(0.0, f32::max);
            if sube > hs[i] * 1.25 + 0.5 {
                valle = Some(i);
                break;
            }
        }
    }
    let valle = valle?;

    // La pupila no puede ser ni una mota ni casi toda la ventana.
    let fraccion = hist[..=valle].iter().sum::<f32>() / n;
    if !(0.01..=0.45).contains(&fraccion) {
        return None;
    }
    Some(valle as u8)
}

/// Umbral por crecimiento desde el punto mas oscuro: se sube el umbral desde
/// el minimo y se mide la region conexa que contiene ese punto. Mientras es
/// la pupila crece redonda; al derramarse hacia iris o pestañas pierde
/// circularidad o toca el borde. Se elige el umbral de mejor forma.
/// Pensado para pupila de bajo contraste frente al iris (sin valle claro).
pub fn umbral_por_semilla(img: &GrayImage, area_min: u32) -> Option<u8> {
    umbral_por_semilla_meseta(img, area_min, 0.0)
}

/// Como `umbral_por_semilla`, con margen: el mejor puntaje suele ser el ultimo umbral
/// antes de derramarse (la region solo crece), y un cambio minimo de luz une la pupila
/// con la sombra del parpado. Con `meseta` > 0 se toma el umbral del medio del tramo
/// seguido, hacia abajo desde el mejor, cuyo puntaje es >= `meseta` x el mejor.
pub fn umbral_por_semilla_meseta(img: &GrayImage, area_min: u32, meseta: f32) -> Option<u8> {
    // Version incremental: la region a un umbral contiene a la del umbral
    // anterior, asi que se sigue creciendo desde la frontera en vez de inundar
    // de nuevo desde la semilla en cada paso (antes hasta 30 inundaciones
    // completas por llamada). Da exactamente el mismo umbral que la version
    // original (prueba `semilla_incremental_igual_a_la_original`).
    let (w, h) = img.dimensions();
    if w < 8 || h < 8 {
        return None;
    }
    let raw = img.as_raw();
    let (wu, hu) = (w as usize, h as usize);

    // Semilla: minimo lejos del borde.
    let mut semilla = None;
    let mut minimo = u8::MAX;
    for y in 2..hu - 2 {
        for x in 2..wu - 2 {
            let v = raw[y * wu + x];
            if v < minimo {
                minimo = v;
                semilla = Some(y * wu + x);
            }
        }
    }
    let semilla = semilla?;

    let total = wu * hu;
    // Buferes reutilizados entre llamadas (antes se reservaban en cada una).
    thread_local! {
        static BUF: std::cell::RefCell<(Vec<u8>, Vec<Vec<usize>>, Vec<(usize, usize)>)> =
            std::cell::RefCell::new((Vec::new(), vec![Vec::new(); 256], Vec::with_capacity(1024)));
    }
    BUF.with_borrow_mut(|(estado, cubos, pila)| {
        // 0 = sin ver, 1 = frontera (vecino de la region sobre el umbral), 2 = region.
        estado.clear();
        estado.resize(total, 0);
        // Frontera por intensidad: al subir el umbral entran los cubos <= umbral.
        cubos.iter_mut().for_each(Vec::clear);
        pila.clear();
        // Pixel de la region es borde al umbral t si su vecino mas claro supera t:
        // histograma de ese maximo (fijo por pixel) sobre la region.
        let mut hist_max = [0u32; 256];
        let (mut area, mut toca) = (0usize, false);
        let mut mejor: Option<(f32, u8)> = None;
        let mut puntajes: Vec<(f32, u8)> = Vec::new();

        // Agrega `i` a la region y crece por los vecinos <= t.
        let crecer = |i: usize,
                          t: u8,
                          estado: &mut [u8],
                          cubos: &mut [Vec<usize>],
                          hist_max: &mut [u32; 256],
                          pila: &mut Vec<(usize, usize)>,
                          area: &mut usize,
                          toca: &mut bool| {
            estado[i] = 2;
            // La pila guarda (x, y): sin dividir por cada pixel.
            pila.push((i % wu, i / wu));
            while let Some((x, y)) = pila.pop() {
                *area += 1;
                let mut max_vecino = 0u8;
                if x == 0 || y == 0 || x == wu - 1 || y == hu - 1 {
                    *toca = true;
                    max_vecino = u8::MAX; // vecino fuera de la imagen: siempre borde
                }
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * wu + nx as usize;
                    let v = raw[j];
                    max_vecino = max_vecino.max(v);
                    if estado[j] == 2 {
                        continue;
                    }
                    if v <= t {
                        estado[j] = 2;
                        pila.push((nx as usize, ny as usize));
                    } else if estado[j] == 0 {
                        estado[j] = 1;
                        cubos[v as usize].push(j);
                    }
                }
                hist_max[max_vecino as usize] += 1;
            }
        };

        let mut t_prev: Option<u8> = None;
        for delta in (2u16..=60).step_by(2) {
            let t = (minimo as u16 + delta).min(254) as u8;
            match t_prev {
                None => crecer(semilla, t, estado, cubos, &mut hist_max, pila, &mut area, &mut toca),
                Some(tp) => {
                    for v in (tp as usize + 1)..=(t as usize) {
                        // Crecer solo agrega a cubos > t, nunca a este: se vacia y
                        // se devuelve para conservar su capacidad.
                        let mut pendientes = std::mem::take(&mut cubos[v]);
                        for &j in &pendientes {
                            if estado[j] != 2 {
                                crecer(j, t, estado, cubos, &mut hist_max, pila, &mut area, &mut toca);
                            }
                        }
                        pendientes.clear();
                        cubos[v] = pendientes;
                    }
                }
            }
            t_prev = Some(t);
            if toca || area * 2 > total {
                break; // se derramo: los umbrales mayores solo empeoran
            }
            let borde: usize = hist_max[t as usize + 1..].iter().map(|&c| c as usize).sum();
            if area < area_min.max(12) as usize || borde == 0 {
                continue;
            }
            // Circularidad con perimetro en pixeles de borde (aprox. 2*pi*r).
            let circ = (4.0 * std::f32::consts::PI * area as f32) / (borde as f32 * borde as f32);
            // A igual forma, preferir la region mas grande (pupila completa).
            let puntaje = circ.min(1.2) * (area as f32).powf(0.25);
            if meseta > 0.0 {
                puntajes.push((puntaje, t));
            }
            if mejor.is_none_or(|(p, _)| puntaje > p) {
                mejor = Some((puntaje, t));
            }
        }
        let (p_mejor, t_mejor) = mejor?;
        if meseta <= 0.0 {
            return Some(t_mejor);
        }
        let mut t_bajo = t_mejor;
        for &(p, t) in puntajes.iter().rev().filter(|&&(_, t)| t <= t_mejor) {
            if p < p_mejor * meseta {
                break;
            }
            t_bajo = t;
        }
        Some(((t_bajo as u16 + t_mejor as u16) / 2) as u8)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use imageproc::distance_transform::Norm;
    use imageproc::morphology::dilate_mut;

    /// Version original de `quitar_reflejos_con` (referencia de igualdad).
    fn quitar_reflejos_con_ref(img: &mut GrayImage, oscuro: bool) -> Option<GrayImage> {
        const FRACCION_MAX: f32 = 0.04;
        const CAPAS_MAX: usize = 8;

        let (w, h) = img.dimensions();
        if w < 3 || h < 3 {
            return None;
        }
        let wu = w as usize;
        let n = (w * h) as f32;
        let media = img.as_raw().iter().map(|&v| v as f32).sum::<f32>() / n;
        // Reflejo = casi saturado y muy por encima del nivel de la ventana.
        let umbral = (media + 60.0).clamp(170.0, 250.0) as u8;

        let brillantes = img.as_raw().iter().filter(|&&v| v >= umbral).count();
        if brillantes == 0 || brillantes as f32 > n * FRACCION_MAX {
            return None;
        }

        let mut mascara = GrayImage::new(w, h);
        for (x, y, p) in img.enumerate_pixels() {
            if p.0[0] >= umbral {
                mascara.put_pixel(x, y, Luma([255]));
            }
        }
        // El halo del reflejo tambien esta aclarado: ampliar 2 px.
        dilate_mut(&mut mascara, Norm::LInf, 2);
        let mascara_salida = mascara.clone();

        let mut pendientes: Vec<usize> =
            mascara.as_raw().iter().enumerate().filter(|(_, &m)| m != 0).map(|(i, _)| i).collect();
        let mut cambios: Vec<(usize, u8)> = Vec::new();

        // Relleno por capas, de afuera hacia adentro, solo sobre los marcados.
        for _ in 0..CAPAS_MAX {
            if pendientes.is_empty() {
                break;
            }
            cambios.clear();
            {
                let (raw, m) = (img.as_raw(), mascara.as_raw());
                for &i in &pendientes {
                    let (x, y) = ((i % wu) as i32, (i / wu) as i32);
                    let (mut suma, mut cuenta, mut minimo) = (0u32, 0u32, 255u8);
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let (nx, ny) = (x + dx, y + dy);
                            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                                continue;
                            }
                            let j = ny as usize * wu + nx as usize;
                            if m[j] == 0 {
                                suma += raw[j] as u32;
                                cuenta += 1;
                                minimo = minimo.min(raw[j]);
                            }
                        }
                    }
                    if let Some(v) = suma.checked_div(cuenta) {
                        cambios.push((i, if oscuro { minimo } else { v as u8 }));
                    }
                }
            }
            if cambios.is_empty() {
                break;
            }
            let (raw, m) = (img.as_mut(), &mut mascara);
            for &(i, v) in &cambios {
                raw[i] = v;
                m.as_mut()[i] = 0;
            }
            pendientes.retain(|&i| mascara.as_raw()[i] != 0);
        }
        Some(mascara_salida)
    }

    /// Version original (inunda desde la semilla en cada umbral): referencia
    /// para verificar que la incremental da el mismo resultado.
    fn umbral_por_semilla_ref(img: &GrayImage, area_min: u32) -> Option<u8> {
        let (w, h) = img.dimensions();
        if w < 8 || h < 8 {
            return None;
        }
        let raw = img.as_raw();
        let (wu, hu) = (w as usize, h as usize);

        // Semilla: minimo lejos del borde.
        let mut semilla = None;
        let mut minimo = u8::MAX;
        for y in 2..hu - 2 {
            for x in 2..wu - 2 {
                let v = raw[y * wu + x];
                if v < minimo {
                    minimo = v;
                    semilla = Some(y * wu + x);
                }
            }
        }
        let semilla = semilla?;

        let total = wu * hu;
        let mut visitado = vec![0u16; total]; // marca = numero de iteracion
        let mut pila = Vec::with_capacity(1024);
        let mut mejor: Option<(f32, u8)> = None;

        for (iter, delta) in (2u16..=60).step_by(2).enumerate() {
            let t = (minimo as u16 + delta).min(254) as u8;
            let marca = iter as u16 + 1;
            pila.clear();
            pila.push(semilla);
            visitado[semilla] = marca;
            let (mut area, mut borde, mut toca) = (0usize, 0usize, false);
            while let Some(i) = pila.pop() {
                area += 1;
                let (x, y) = (i % wu, i / wu);
                if x == 0 || y == 0 || x == wu - 1 || y == hu - 1 {
                    toca = true;
                }
                let mut es_borde = false;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        es_borde = true;
                        continue;
                    }
                    let j = ny as usize * wu + nx as usize;
                    if raw[j] <= t {
                        if visitado[j] != marca {
                            visitado[j] = marca;
                            pila.push(j);
                        }
                    } else {
                        es_borde = true;
                    }
                }
                if es_borde {
                    borde += 1;
                }
            }
            if toca || area * 2 > total {
                break; // se derramo: los umbrales mayores solo empeoran
            }
            if area < area_min.max(12) as usize || borde == 0 {
                continue;
            }
            // Circularidad con perimetro en pixeles de borde (aprox. 2*pi*r).
            let circ = (4.0 * std::f32::consts::PI * area as f32) / (borde as f32 * borde as f32);
            // A igual forma, preferir la region mas grande (pupila completa).
            let puntaje = circ.min(1.2) * (area as f32).powf(0.25);
            if mejor.is_none_or(|(p, _)| puntaje > p) {
                mejor = Some((puntaje, t));
            }
        }
        mejor.map(|(_, t)| t)
    }

    /// Ojo sintetico: fondo (piel) 170, iris 90 radio 30, pupila 25 radio 10,
    /// reflejo 255 radio 3 en el borde de la pupila. Ruido +-6.
    fn ojo() -> GrayImage {
        let (w, h) = (100u32, 80u32);
        let (cx, cy) = (50.0f32, 40.0f32);
        GrayImage::from_fn(w, h, |x, y| {
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            let dr = ((x as f32 - (cx + 8.0)).powi(2) + (y as f32 - (cy - 4.0)).powi(2)).sqrt();
            let ruido = (((x * 7 + y * 13) % 13) as i32 - 6) as f32;
            let base = if dr <= 3.0 {
                255.0
            } else if d <= 10.0 {
                25.0
            } else if d <= 30.0 {
                90.0
            } else {
                170.0
            };
            Luma([(base + if base < 255.0 { ruido } else { 0.0 }).clamp(0.0, 255.0) as u8])
        })
    }

    #[test]
    fn reflejo_se_rellena_con_tono_oscuro() {
        let mut img = ojo();
        quitar_reflejos(&mut img);
        assert!(img.pixels().all(|p| p.0[0] < 200), "quedo un reflejo");
        // El centro del reflejo cae dentro de la pupila: debe quedar oscuro.
        assert!(img.get_pixel(57, 36).0[0] < 80, "valor {}", img.get_pixel(57, 36).0[0]);
    }

    #[test]
    fn sin_reflejos_no_toca_la_imagen() {
        let img = GrayImage::from_fn(40, 40, |x, y| Luma([(60 + (x + y) % 40) as u8]));
        let mut copia = img.clone();
        quitar_reflejos(&mut copia);
        assert_eq!(img, copia);
    }

    #[test]
    fn valle_separa_pupila_de_iris() {
        let mut img = ojo();
        quitar_reflejos(&mut img);
        let u = umbral_por_valle(&img).expect("sin valle");
        assert!(u > 32 && u < 84, "umbral {u} fuera del hueco pupila(25)-iris(90)");
        let bajo = img.pixels().filter(|p| p.0[0] <= u).count() as f32;
        let pupila = std::f32::consts::PI * 100.0;
        assert!((bajo - pupila).abs() / pupila < 0.35, "{bajo} px bajo umbral, pupila ~{pupila}");
    }

    #[test]
    fn semilla_encuentra_pupila_de_bajo_contraste() {
        // Pupila 8, iris 20 (solo 12 niveles de diferencia), pestañas 15 en
        // una franja que toca el borde.
        let img = GrayImage::from_fn(100, 80, |x, y| {
            let d = ((x as f32 - 50.0).powi(2) + (y as f32 - 45.0).powi(2)).sqrt();
            let ruido = (((x * 7 + y * 13) % 5) as i32 - 2) as f32;
            let base = if d <= 9.0 { 8.0 } else if y < 18 { 15.0 } else if d <= 28.0 { 20.0 } else { 60.0 };
            Luma([(base + ruido).max(0.0) as u8])
        });
        let u = umbral_por_semilla(&img, 30).expect("sin umbral");
        let bajo: Vec<_> = img.enumerate_pixels().filter(|(_, _, p)| p.0[0] <= u).collect();
        let (cx, cy) = bajo.iter().fold((0.0, 0.0), |(a, b), (x, y, _)| (a + *x as f32, b + *y as f32));
        let n = bajo.len() as f32;
        assert!(((cx / n) - 50.0).abs() < 3.0 && ((cy / n) - 45.0).abs() < 3.0, "centro ({}, {}) u={u}", cx / n, cy / n);
    }

    #[test]
    fn imagen_plana_no_da_umbral() {
        let img = GrayImage::from_pixel(50, 50, Luma([120]));
        assert_eq!(umbral_por_valle(&img), None);
    }

    /// Generador simple y fijo (sin dependencias) para imagenes de prueba.
    fn azar(semilla: &mut u64) -> u32 {
        *semilla = semilla.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*semilla >> 33) as u32
    }

    /// Ojo sintetico con contraste, tamaño, posicion, ruido y parpado variables.
    fn ojo_variado(k: &mut u64) -> GrayImage {
        let (w, h) = (40 + azar(k) % 220, 30 + azar(k) % 160);
        let cx = azar(k) % w;
        let cy = azar(k) % h;
        let r_pup = 3.0 + (azar(k) % 40) as f32;
        let r_iris = r_pup + 2.0 + (azar(k) % 30) as f32;
        let (pup, iris, piel) = ((azar(k) % 90) as f32, (azar(k) % 160) as f32, (60 + azar(k) % 196) as f32);
        let ruido = (azar(k) % 30) as i32;
        let parpado = (azar(k) % h) as f32 * (azar(k) % 2) as f32;
        let mut s2 = azar(k) as u64 | 1;
        GrayImage::from_fn(w, h, |x, y| {
            let d = ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)).sqrt();
            let base = if (y as f32) < parpado { piel } else if d <= r_pup { pup } else if d <= r_iris { iris } else { piel };
            let n = if ruido > 0 { (azar(&mut s2) % (2 * ruido as u32 + 1)) as i32 - ruido } else { 0 };
            Luma([(base as i32 + n).clamp(0, 255) as u8])
        })
    }

    /// Compara ambas versiones; devuelve si hubo umbral (para ver que la prueba no es trivial).
    fn comparar(img: &GrayImage, area_min: u32, que: &str) -> bool {
        let nueva = umbral_por_semilla(img, area_min);
        assert_eq!(
            nueva,
            umbral_por_semilla_ref(img, area_min),
            "{que} ({}x{}, area_min {area_min})",
            img.width(),
            img.height()
        );
        nueva.is_some()
    }

    #[test]
    fn semilla_incremental_igual_a_la_original() {
        // Sinteticos: ojos variados (crudos y suavizados como en el detector) y ruido puro.
        let mut k = 12345u64;
        let mut con_umbral = 0;
        for i in 0..3000 {
            let img = ojo_variado(&mut k);
            let area_min = [5, 12, 30, 80][i % 4];
            con_umbral += comparar(&img, area_min, &format!("ojo {i}")) as u32;
            con_umbral += comparar(&imageproc::filter::gaussian_blur_f32(&img, 2.5), area_min, &format!("ojo suavizado {i}")) as u32;
        }
        // Que la mayoria de los ojos sinteticos den umbral: si no, la prueba no compara nada.
        assert!(con_umbral > 1500, "solo {con_umbral} de 6000 ojos con umbral");
        for i in 0..500 {
            let (w, h) = (8 + azar(&mut k) % 120, 8 + azar(&mut k) % 120);
            let rango = 1 + azar(&mut k) % 255;
            let img = GrayImage::from_fn(w, h, |_, _| Luma([(azar(&mut k) % rango) as u8]));
            comparar(&img, 30, &format!("ruido {i}"));
        }
        comparar(&GrayImage::from_pixel(50, 50, Luma([0])), 30, "plana negra");
        comparar(&GrayImage::from_pixel(50, 50, Luma([250])), 30, "plana clara");
    }

    /// Recortes reales de las grabaciones de la mascara (si estan: no se versionan).
    /// Zona de cada ojo como en la app (960x540: OD x 0..240, OI x 240..480 de la
    /// combinada) mas ventanas chicas en posiciones al azar, crudas y suavizadas.
    #[test]
    fn semilla_incremental_igual_en_grabaciones() {
        let raiz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let mut k = 777u64;
        let (mut n, mut con_umbral) = (0, 0);
        for seq in ["mark1_dev1", "mark1_dev2", "mark1_dev3_dilated", "mark1_dev_2min"] {
            let dir = raiz.join(seq).join("pgm");
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            let mut archivos: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            archivos.sort();
            for ruta in archivos.iter().step_by(37) {
                let Ok(img) = image::open(ruta) else { continue };
                let img = img.to_luma8();
                let (w, h) = img.dimensions();
                for _ in 0..4 {
                    let cw = 24 + azar(&mut k) % (w / 2).max(25);
                    let ch = 24 + azar(&mut k) % (h / 2).max(25);
                    let x = azar(&mut k) % (w - cw.min(w - 1));
                    let y = azar(&mut k) % (h - ch.min(h - 1));
                    let r = image::imageops::crop_imm(&img, x, y, cw.min(w - x), ch.min(h - y)).to_image();
                    let que = format!("{} [{x},{y} {cw}x{ch}]", ruta.display());
                    con_umbral += comparar(&r, 30, &que) as u32;
                    con_umbral += comparar(&imageproc::filter::gaussian_blur_f32(&r, 2.5), 30, &que) as u32;
                    n += 2;
                }
            }
        }
        eprintln!("recortes reales comparados: {n}, con umbral: {con_umbral}");
    }

    /// Ojo con reflejos puntuales de los LED (saturados, con halo) sobre la pupila y el iris.
    fn ojo_con_reflejos(k: &mut u64) -> GrayImage {
        let mut img = ojo_variado(k);
        let (w, h) = img.dimensions();
        for _ in 0..(azar(k) % 6) {
            let (cx, cy, r) = (azar(k) % w, azar(k) % h, 1 + azar(k) % 4);
            let v = (180 + azar(k) % 76) as u8;
            for y in cy.saturating_sub(r + 1)..(cy + r + 2).min(h) {
                for x in cx.saturating_sub(r + 1)..(cx + r + 2).min(w) {
                    let d = (x as i32 - cx as i32).abs().max((y as i32 - cy as i32).abs()) as u32;
                    if d <= r {
                        img.put_pixel(x, y, Luma([v]));
                    } else {
                        let p = img.get_pixel(x, y).0[0];
                        img.put_pixel(x, y, Luma([p.saturating_add(40)]));
                    }
                }
            }
        }
        img
    }

    fn comparar_reflejos(img: &GrayImage, que: &str) -> bool {
        for oscuro in [false, true] {
            let (mut a, mut b) = (img.clone(), img.clone());
            let ma = quitar_reflejos_con(&mut a, oscuro);
            let mb = quitar_reflejos_con_ref(&mut b, oscuro);
            assert_eq!(a.as_raw(), b.as_raw(), "{que} oscuro={oscuro}");
            assert_eq!(ma.as_ref().map(|m| m.as_raw()), mb.as_ref().map(|m| m.as_raw()), "{que} mascara oscuro={oscuro}");
        }
        let mut c = img.clone();
        quitar_reflejos_con(&mut c, false).is_some()
    }

    #[test]
    fn reflejos_rapido_igual_al_original() {
        let mut k = 4242u64;
        let mut actuo = 0;
        for i in 0..3000 {
            actuo += comparar_reflejos(&ojo_con_reflejos(&mut k), &format!("sintetico {i}")) as u32;
        }
        assert!(actuo > 500, "solo {actuo} de 3000 con reflejos rellenados");
        let raiz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let mut n = 0;
        for seq in ["mark1_dev1", "mark1_dev2", "mark1_dev3_dilated", "mark1_dev_2min"] {
            let Ok(rd) = std::fs::read_dir(raiz.join(seq).join("pgm")) else { continue };
            let mut archivos: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            archivos.sort();
            for ruta in archivos.iter().step_by(53) {
                let Ok(img) = image::open(ruta) else { continue };
                let img = img.to_luma8();
                let (w, h) = img.dimensions();
                for _ in 0..4 {
                    let cw = 24 + azar(&mut k) % (w / 2).max(25);
                    let ch = 24 + azar(&mut k) % (h / 2).max(25);
                    let x = azar(&mut k) % (w - cw.min(w - 1));
                    let y = azar(&mut k) % (h - ch.min(h - 1));
                    let r = image::imageops::crop_imm(&img, x, y, cw.min(w - x), ch.min(h - y)).to_image();
                    comparar_reflejos(&r, &format!("{} [{x},{y} {cw}x{ch}]", ruta.display()));
                    n += 1;
                }
            }
        }
        eprintln!("reflejos: {n} recortes reales comparados");
    }
}

impl OpcionesDetector {
    /// Activa el borde de la pupila por rayos con elipse (centro = el de la elipse; sin elipse
    /// aceptada, mancha mas el desplazamiento recordado). Valores elegidos el 11-12-2026 con las
    /// grabaciones E01-E08 y las tres de desarrollo: error mediano 1,91 -> 0,66 px.
    pub fn con_borde_elipse(mut self) -> Self {
        self.elipse = true;
        self.elipse_offset = true;
        // Solo el centro: el radio sigue siendo el de la mancha, con el que estan calibrados los
        // filtros de tamaño y el juez de ojo cerrado (marcas con ojo cerrado 42 -> 29 de 2 027).
        self.elipse_solo_centro = true;
        self.elipse_rayos = 180;
        self.elipse_iter = 300;
        self.elipse_ratio_min = 0.5;
        self.elipse_cambio_max = 0.04;
        self
    }
}
