//! Reflejos corneales (glints) de los LEDs IR de la mascara.
//!
//! Son manchas casi saturadas y chicas cerca de la pupila. Su posicion en la
//! imagen depende de la mascara y de la camara, no de la mirada (el LED y la
//! camara van fijos a la cabeza): pupila - reflejo se mueve con la rotacion del
//! ojo pero no con el deslizamiento de la mascara.
//!
//! Aqui: deteccion por umbral y componentes conexas con centroide subpixel
//! ponderado por intensidad, descarte de manchas grandes (esclera, borde de la
//! cornea, piel) o lejanas, y un seguimiento que da a cada LED una identidad
//! estable de cuadro a cuadro.

use image::GrayImage;

/// Un reflejo: centroide subpixel (imagen completa), area y brillo maximo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glint {
    pub x: f32,
    pub y: f32,
    pub area: u32,
    pub pico: u8,
}

/// Area (px) de una mancha aceptable como reflejo.
const AREA_MIN: u32 = 2;
const AREA_MAX: u32 = 45;

/// Busca reflejos alrededor de la pupila `(cx, cy, r)`: ventana de `max(3,2 r, 60)` px de
/// semilado; se aceptan los que quedan a menos de `max(3 r, 55)` px del centro de la
/// pupila. Devuelve a lo sumo 4, los mas cercanos a la pupila primero.
pub fn detectar(img: &GrayImage, cx: f32, cy: f32, r: f32) -> Vec<Glint> {
    let semi = (3.2 * r).max(60.0) as i32;
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (x0, y0) = (((cx as i32) - semi).max(0), ((cy as i32) - semi).max(0));
    let (x1, y1) = (((cx as i32) + semi).min(w - 1), ((cy as i32) + semi).min(h - 1));
    if x1 - x0 < 8 || y1 - y0 < 8 {
        return Vec::new();
    }
    let (ww, hh) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
    let raw = img.as_raw();
    let px = |x: i32, y: i32| raw[(y * w + x) as usize];
    // Mismo criterio que `mejoras::quitar_reflejos`: casi saturado y muy sobre la media.
    let (mut suma, mut n) = (0u64, 0u64);
    for y in (y0..=y1).step_by(2) {
        for x in (x0..=x1).step_by(2) {
            suma += px(x, y) as u64;
            n += 1;
        }
    }
    let media = suma as f32 / n.max(1) as f32;
    let umbral = (media + 60.0).clamp(170.0, 250.0) as u8;

    let mut visto = vec![false; ww * hh];
    let mut out: Vec<Glint> = Vec::new();
    let max_d = (3.0 * r).max(55.0);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let i = (y - y0) as usize * ww + (x - x0) as usize;
            if visto[i] || px(x, y) < umbral {
                continue;
            }
            // Componente conexa (8 vecinos).
            let mut pila = vec![(x, y)];
            visto[i] = true;
            let mut pts: Vec<(i32, i32)> = Vec::new();
            while let Some((a, b)) = pila.pop() {
                pts.push((a, b));
                if pts.len() > AREA_MAX as usize + 20 {
                    break; // demasiado grande: no es un reflejo
                }
                for (da, db) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                    let (c, d) = (a + da, b + db);
                    if c < x0 || c > x1 || d < y0 || d > y1 {
                        continue;
                    }
                    let j = (d - y0) as usize * ww + (c - x0) as usize;
                    if !visto[j] && px(c, d) >= umbral {
                        visto[j] = true;
                        pila.push((c, d));
                    }
                }
            }
            let area = pts.len() as u32;
            if !(AREA_MIN..=AREA_MAX).contains(&area) {
                continue;
            }
            // Centroide ponderado: los pixeles de la mancha y su anillo de 1 px, con peso
            // = brillo sobre el piso (umbral - 40): da posicion subpixel estable.
            let piso = umbral.saturating_sub(40) as f32;
            let (minx, maxx) = (pts.iter().map(|p| p.0).min().unwrap() - 1, pts.iter().map(|p| p.0).max().unwrap() + 1);
            let (miny, maxy) = (pts.iter().map(|p| p.1).min().unwrap() - 1, pts.iter().map(|p| p.1).max().unwrap() + 1);
            let (mut sx, mut sy, mut sw, mut pico) = (0.0f32, 0.0f32, 0.0f32, 0u8);
            for b in miny.max(0)..=maxy.min(h - 1) {
                for a in minx.max(0)..=maxx.min(w - 1) {
                    let v = px(a, b);
                    if v as f32 > piso {
                        let wgt = v as f32 - piso;
                        sx += a as f32 * wgt;
                        sy += b as f32 * wgt;
                        sw += wgt;
                        pico = pico.max(v);
                    }
                }
            }
            if sw <= 0.0 {
                continue;
            }
            let g = Glint { x: sx / sw, y: sy / sw, area, pico };
            if ((g.x - cx).powi(2) + (g.y - cy).powi(2)).sqrt() <= max_d {
                out.push(g);
            }
        }
    }
    out.sort_by(|a, b| {
        let da = (a.x - cx).powi(2) + (a.y - cy).powi(2);
        let db = (b.x - cx).powi(2) + (b.y - cy).powi(2);
        da.partial_cmp(&db).unwrap()
    });
    out.truncate(4);
    out
}

/// Seguimiento de identidad: cada reflejo conserva su `id` (0..3) mientras se
/// mueva menos de `GATE` px entre cuadros; los nuevos toman el id libre mas bajo,
/// en orden de x (el LED izquierdo primero).
#[derive(Default, Clone)]
pub struct SeguidorGlints {
    pistas: Vec<Pista>,
}

#[derive(Clone, Copy)]
struct Pista {
    id: u8,
    x: f32,
    y: f32,
    sin_ver: u32,
}

const GATE: f32 = 15.0;
const OLVIDAR_TRAS: u32 = 15;

impl SeguidorGlints {
    /// Asigna ids a las detecciones del cuadro: `(x, y, id)`.
    pub fn actualizar(&mut self, det: &[Glint]) -> Vec<(Glint, u8)> {
        let mut asignado: Vec<Option<u8>> = vec![None; det.len()];
        let mut usadas = vec![false; self.pistas.len()];
        // Emparejamiento voraz por distancia.
        let mut pares: Vec<(f32, usize, usize)> = Vec::new();
        for (i, g) in det.iter().enumerate() {
            for (j, p) in self.pistas.iter().enumerate() {
                let d = ((g.x - p.x).powi(2) + (g.y - p.y).powi(2)).sqrt();
                if d <= GATE {
                    pares.push((d, i, j));
                }
            }
        }
        pares.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (_, i, j) in pares {
            if asignado[i].is_none() && !usadas[j] {
                asignado[i] = Some(self.pistas[j].id);
                usadas[j] = true;
                self.pistas[j].x = det[i].x;
                self.pistas[j].y = det[i].y;
                self.pistas[j].sin_ver = 0;
            }
        }
        for (j, u) in usadas.iter().enumerate() {
            if !u {
                self.pistas[j].sin_ver += 1;
            }
        }
        self.pistas.retain(|p| p.sin_ver <= OLVIDAR_TRAS);
        // Nuevos: de izquierda a derecha, con el id libre mas bajo.
        let mut orden: Vec<usize> = (0..det.len()).filter(|&i| asignado[i].is_none()).collect();
        orden.sort_by(|&a, &b| det[a].x.partial_cmp(&det[b].x).unwrap());
        for i in orden {
            if let Some(id) = (0u8..8).find(|id| !self.pistas.iter().any(|p| p.id == *id)) {
                self.pistas.push(Pista { id, x: det[i].x, y: det[i].y, sin_ver: 0 });
                asignado[i] = Some(id);
            }
        }
        det.iter().zip(asignado).filter_map(|(g, id)| id.map(|id| (*g, id))).collect()
    }

    /// Sin pupila (parpadeo): las pistas envejecen; si el hueco es largo se olvidan.
    pub fn reiniciar_si_largo(&mut self) {
        for p in &mut self.pistas {
            p.sin_ver += 1;
        }
        self.pistas.retain(|p| p.sin_ver <= OLVIDAR_TRAS);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn imagen_con(glints: &[(i32, i32)]) -> GrayImage {
        let mut im = GrayImage::from_pixel(200, 200, Luma([60]));
        for &(gx, gy) in glints {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    im.put_pixel((gx + dx) as u32, (gy + dy) as u32, Luma([if dx == 0 && dy == 0 { 255 } else { 235 }]));
                }
            }
        }
        im
    }

    #[test]
    fn detecta_dos_reflejos_con_centroide_subpixel() {
        let mut im = imagen_con(&[(80, 100), (120, 104)]);
        // Un pixel mas brillante a un lado desplaza el centroide hacia ese lado.
        im.put_pixel(82, 100, Luma([250]));
        let g = detectar(&im, 100.0, 100.0, 15.0);
        assert_eq!(g.len(), 2);
        let izq = g.iter().find(|g| g.x < 100.0).unwrap();
        assert!(izq.x > 80.0 && izq.x < 81.5 && (izq.y - 100.0).abs() < 0.2, "{izq:?}");
    }

    #[test]
    fn descarta_manchas_grandes_y_lejanas() {
        let mut im = imagen_con(&[(100, 100)]);
        for y in 150..170 {
            for x in 130..150 {
                im.put_pixel(x, y, Luma([255])); // mancha grande de esclera
            }
        }
        for dy in -1..=1 {
            for dx in -1..=1 {
                im.put_pixel((190 + dx) as u32, (30 + dy) as u32, Luma([255])); // chica pero lejos
            }
        }
        let g = detectar(&im, 100.0, 100.0, 15.0);
        assert_eq!(g.len(), 1);
        assert!((g[0].x - 100.0).abs() < 0.1);
    }

    #[test]
    fn identidad_estable_con_movimiento_y_perdida() {
        let mut s = SeguidorGlints::default();
        let g = |x: f32| Glint { x, y: 100.0, area: 9, pico: 255 };
        let a = s.actualizar(&[g(120.0), g(80.0)]);
        // Izquierdo = id 0, derecho = id 1.
        assert_eq!(a.iter().find(|(g, _)| g.x == 80.0).unwrap().1, 0);
        assert_eq!(a.iter().find(|(g, _)| g.x == 120.0).unwrap().1, 1);
        // Se mueven 6 px (sacada): mismas identidades.
        let b = s.actualizar(&[g(86.0), g(126.0)]);
        assert_eq!(b.iter().find(|(g, _)| g.x == 86.0).unwrap().1, 0);
        // Desaparece el izquierdo: el derecho conserva id 1.
        let c = s.actualizar(&[g(127.0)]);
        assert_eq!(c[0].1, 1);
        // Reaparece el izquierdo: toma el id libre mas bajo (0).
        let d = s.actualizar(&[g(87.0), g(128.0)]);
        assert_eq!(d.iter().find(|(g, _)| g.x == 87.0).unwrap().1, 0);
    }
}
