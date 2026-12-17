//! Mapa del recorrido de la pupila: celdas por donde ya paso la pupila confirmada
//! (IA y detector de acuerdo) en la prueba actual. Con la mascara el ojo no se mueve
//! en la imagen y la pupila no sale del iris: una pupila lejos de todo lo recorrido,
//! sin continuidad con el cuadro anterior ni iris de la IA alrededor, es una mancha
//! (esquina del ojo, pestañas, ceja), no la pupila.

/// Celdas de `celda` px sobre la imagen combinada.
pub struct MapaRecorrido {
    celda: f32,
    w: usize,
    h: usize,
    vis: Vec<bool>,
    n: u32,
    /// Llamadas a `filtro_mapa` (una por cuadro): indice del cuadro para `SIEV_MAPA_LOG`.
    pub llamadas: u64,
}

/// Cuadros confirmados antes de que el mapa empiece a filtrar (~0,5 s a 60 fps).
pub const MAPA_MIN: u32 = 30;

impl MapaRecorrido {
    pub fn new(ancho: u32, alto: u32, celda: f32) -> Self {
        let w = (ancho as f32 / celda).ceil().max(1.0) as usize;
        let h = (alto as f32 / celda).ceil().max(1.0) as usize;
        Self { celda, w, h, vis: vec![false; w * h], n: 0, llamadas: 0 }
    }

    pub fn tamano(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    pub fn limpiar(&mut self) {
        self.vis.iter_mut().for_each(|v| *v = false);
        self.n = 0;
    }

    pub fn agregar(&mut self, x: f32, y: f32) {
        let (cx, cy) = ((x / self.celda).floor(), (y / self.celda).floor());
        if cx < 0.0 || cy < 0.0 || cx as usize >= self.w || cy as usize >= self.h {
            return;
        }
        self.vis[cy as usize * self.w + cx as usize] = true;
        self.n += 1;
    }

    pub fn activo(&self) -> bool {
        self.n >= MAPA_MIN
    }

    /// Hay alguna celda recorrida a menos de `margen` px de (x, y).
    pub fn dentro(&self, x: f32, y: f32, margen: f32) -> bool {
        let m = (margen / self.celda).ceil() as i64;
        let (cx, cy) = ((x / self.celda).floor() as i64, (y / self.celda).floor() as i64);
        let m2 = (margen / self.celda + 1.0).powi(2);
        for yy in (cy - m).max(0)..=(cy + m).min(self.h as i64 - 1) {
            for xx in (cx - m).max(0)..=(cx + m).min(self.w as i64 - 1) {
                let d2 = ((xx - cx).pow(2) + (yy - cy).pow(2)) as f32;
                if d2 <= m2 && self.vis[yy as usize * self.w + xx as usize] {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtra_lejos_y_acepta_cerca() {
        let mut m = MapaRecorrido::new(640, 200, 2.0);
        for i in 0..40 {
            m.agregar(150.0 + i as f32, 100.0); // recorrido horizontal
        }
        assert!(m.activo());
        assert!(m.dentro(170.0, 108.0, 12.0), "cerca del recorrido");
        assert!(m.dentro(200.0, 100.0, 12.0), "borde del recorrido + margen");
        assert!(!m.dentro(25.0, 151.0, 12.0), "esquina del ojo");
        assert!(!m.dentro(170.0, 130.0, 12.0), "30 px abajo");
        m.limpiar();
        assert!(!m.activo());
    }

    #[test]
    fn fuera_de_imagen_no_rompe() {
        let mut m = MapaRecorrido::new(100, 50, 2.0);
        m.agregar(-5.0, 10.0);
        m.agregar(500.0, 10.0);
        assert!(!m.dentro(-50.0, -50.0, 10.0));
        assert!(!m.dentro(1e6, 1e6, 10.0));
    }
}
