//! Analisis de nistagmo en vivo: un `NystagmusAnalyzer` por ojo y por eje.
//!
//! Convencion de signos (la misma que deben usar los graficos, para que la
//! traza y las etiquetas coincidan):
//!   - Horizontal: positivo = derecha del paciente. La camara lo ve de
//!     frente, sin espejo (el OD sale a la izquierda del cuadro), asi que su
//!     derecha es -x de la imagen. No es configurable: el lado lo fija la
//!     geometria, no el usuario. Verificado 07-12-2026 con las caloricas del
//!     dataset clinico (COWS en las cuatro irrigaciones).
//!   - Vertical: positivo = arriba. La imagen crece hacia abajo, asi que se
//!     invierte y siempre.
//!
//! El nistagmo se nombra por la fase rapida; la SPV (velocidad de fase lenta)
//! conserva su signo.

use std::collections::VecDeque;

use super::nystagmus::{NystagmusAnalyzer, NystagmusBeat};

/// Hueco que corta la continuidad (parpadeo, perdida larga). Los huecos mas
/// cortos (cuadros sueltos perdidos) NO se rellenan ni cortan: el detector
/// mide velocidad con los tiempos reales de cada muestra, asi que una fase
/// lenta con cuadros faltantes se ajusta igual y una fase rapida que cae en
/// el hueco se ve como el salto que es. Rellenar o cortar aqui perdia la
/// mitad de los latidos con un 5 % de cuadros perdidos al azar.
const HUECO_MAX_S: f64 = 0.1;

/// Latidos guardados para el grafico de SPV de la sesion.
const MAX_HISTORIAL: usize = 20_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ojo {
    Od,
    Oi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eje {
    H,
    V,
}

impl Ojo {
    pub const TODOS: [Ojo; 2] = [Ojo::Od, Ojo::Oi];
    fn idx(self) -> usize {
        self as usize
    }
    pub fn nombre(self) -> &'static str {
        match self {
            Ojo::Od => "OD",
            Ojo::Oi => "OI",
        }
    }
}

impl Eje {
    pub const TODOS: [Eje; 2] = [Eje::H, Eje::V];
    fn idx(self) -> usize {
        self as usize
    }
    pub fn nombre(self) -> &'static str {
        match self {
            Eje::H => "H",
            Eje::V => "V",
        }
    }
    /// Nombre de la direccion para una velocidad con signo, en esta convencion.
    pub fn direccion(self, velocidad: f64) -> &'static str {
        match (self, velocidad > 0.0) {
            (Eje::H, true) => "derecha",
            (Eje::H, false) => "izquierda",
            (Eje::V, true) => "arriba",
            (Eje::V, false) => "abajo",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LatidoVivo {
    pub ojo: Ojo,
    pub eje: Eje,
    /// Direccion de la fase rapida (nombre del nistagmo).
    pub direccion: &'static str,
    pub beat: NystagmusBeat,
}

#[derive(Clone, Debug, Default)]
pub struct Resumen {
    pub latidos_total: usize,
    pub latidos_ventana: usize,
    /// Latidos por segundo en la ventana.
    pub frecuencia_hz: f64,
    /// Media de |SPV| en la ventana.
    pub spv_abs: f64,
    /// Direccion de fase rapida mayoritaria en la ventana (>= 3 latidos y >= 70 %).
    pub direccion: Option<&'static str>,
}

pub struct LiveNystagmus {
    analizadores: [[NystagmusAnalyzer; 2]; 2], // [ojo][eje]
    ultimo_t: [Option<f64>; 2],                // por ojo
    min_amplitud: f64,
    pub ventana_s: f64,
    /// |SPV| media minima (en la unidad de la entrada) para nombrar una
    /// direccion en el resumen: bajo ella las microsacadas y derivas normales
    /// no se informan como nistagmo. 0 = sin minimo.
    pub spv_min: f64,
    /// La entrada ya viene en grados con la convencion de signos aplicada
    /// (calibracion contra estimulos): no invertir.
    convencion_fija: bool,
    historial: VecDeque<LatidoVivo>,
    totales: [[usize; 2]; 2],
    t_actual: f64,
}

impl LiveNystagmus {
    pub fn new(min_amplitud: f64) -> Self {
        let nuevo = || NystagmusAnalyzer::new(min_amplitud);
        Self {
            analizadores: [[nuevo(), nuevo()], [nuevo(), nuevo()]],
            ultimo_t: [None, None],
            min_amplitud,
            ventana_s: 10.0,
            spv_min: 0.0,
            convencion_fija: false,
            historial: VecDeque::new(),
            totales: [[0; 2]; 2],
            t_actual: 0.0,
        }
    }

    pub fn min_amplitud(&self) -> f64 {
        self.min_amplitud
    }

    pub fn set_min_amplitud(&mut self, v: f64) {
        self.min_amplitud = v;
        for fila in &mut self.analizadores {
            for a in fila {
                a.set_min_amplitude(v);
            }
        }
    }

    /// Lleva una posicion del procesador (centrada, x e y de la imagen) a la
    /// convencion de este modulo: se invierten los dos ejes.
    pub fn a_convencion(&self, p: [f64; 2]) -> [f64; 2] {
        if self.convencion_fija {
            return p;
        }
        [-p[0], -p[1]]
    }

    /// Ver `convencion_fija`. Cambiarla reinicia el analisis.
    pub fn set_convencion_fija(&mut self, v: bool) {
        if v != self.convencion_fija {
            self.convencion_fija = v;
            self.reiniciar();
        }
    }

    pub fn reiniciar(&mut self) {
        for fila in &mut self.analizadores {
            for a in fila {
                a.reset();
            }
        }
        self.ultimo_t = [None, None];
        self.historial.clear();
        self.totales = [[0; 2]; 2];
        self.t_actual = 0.0;
    }

    /// Alimenta una muestra (t en segundos, relativo al inicio). Devuelve los
    /// latidos completados en esta muestra (un latido se completa unas pocas
    /// muestras despues de terminar su fase rapida).
    pub fn push(&mut self, t: f64, od: Option<[f64; 2]>, oi: Option<[f64; 2]>) -> Vec<LatidoVivo> {
        self.t_actual = t;
        let mut nuevos = Vec::new();
        for (ojo, pos) in [(Ojo::Od, od), (Ojo::Oi, oi)] {
            self.analizar(ojo, t, pos, &mut nuevos);
        }
        for l in &nuevos {
            self.historial.push_back(l.clone());
        }
        while self.historial.len() > MAX_HISTORIAL {
            self.historial.pop_front();
        }
        nuevos
    }

    fn analizar(&mut self, ojo: Ojo, t: f64, pos: Option<[f64; 2]>, nuevos: &mut Vec<LatidoVivo>) {
        let o = ojo.idx();
        // Sin pupila: se espera la siguiente muestra valida para saber cuanto
        // duro el hueco.
        let Some(p) = pos else { return };
        if !(p[0].is_finite() && p[1].is_finite()) {
            return;
        }
        if self.ultimo_t[o].is_some_and(|t0| t - t0 > HUECO_MAX_S) {
            for a in &mut self.analizadores[o] {
                a.break_continuity();
            }
        }
        self.ultimo_t[o] = Some(t);

        let c = self.a_convencion(p);
        for eje in Eje::TODOS {
            let e = eje.idx();
            if let Some(beat) = self.analizadores[o][e].push_sample(t, c[e]) {
                self.totales[o][e] += 1;
                nuevos.push(LatidoVivo { ojo, eje, direccion: eje.direccion(beat.fast_velocity), beat });
            }
        }
    }

    /// Todos los latidos de la sesion (acotado a los ultimos `MAX_HISTORIAL`).
    pub fn historial(&self) -> impl Iterator<Item = &LatidoVivo> {
        self.historial.iter()
    }

    pub fn resumen(&self, ojo: Ojo, eje: Eje) -> Resumen {
        let desde = self.t_actual - self.ventana_s;
        let en_ventana: Vec<&LatidoVivo> = self
            .historial
            .iter()
            .rev()
            .take_while(|l| l.beat.fast_end_time.max(l.beat.slow_end_time) >= desde)
            .filter(|l| l.ojo == ojo && l.eje == eje)
            .collect();

        let n = en_ventana.len();
        let mut r = Resumen {
            latidos_total: self.totales[ojo.idx()][eje.idx()],
            latidos_ventana: n,
            ..Default::default()
        };
        if n == 0 {
            return r;
        }
        r.frecuencia_hz = n as f64 / self.ventana_s;
        r.spv_abs = en_ventana.iter().map(|l| l.beat.slow_velocity.abs()).sum::<f64>() / n as f64;

        let positivos = en_ventana.iter().filter(|l| l.beat.fast_velocity > 0.0).count();
        let mayoria = positivos.max(n - positivos);
        if n >= 3 && mayoria as f64 >= 0.7 * n as f64 && r.spv_abs >= self.spv_min {
            r.direccion = Some(eje.direccion(if positivos * 2 >= n { 1.0 } else { -1.0 }));
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Diente de sierra en coordenadas de IMAGEN (x derecha, y abajo).
    fn sierra(n: usize, lenta: f64, rapida: f64) -> Vec<(f64, f64)> {
        let (fs, dt) = (200.0, 1.0 / 200.0);
        let (mut t, mut x, mut v) = (0.0, 0.0, Vec::new());
        for _ in 0..n {
            for _ in 0..(1.0 * fs) as usize {
                v.push((t, x));
                x += lenta * dt;
                t += dt;
            }
            for _ in 0..(0.05 * fs) as usize {
                v.push((t, x));
                x += rapida * dt;
                t += dt;
            }
        }
        v
    }

    #[test]
    fn bajo_la_spv_minima_no_se_nombra_direccion() {
        // Lenta de 5 °/s: con minimo 6 no hay nistagmo; con 4 si.
        for (min, esperado) in [(6.0, false), (4.0, true)] {
            let mut live = LiveNystagmus::new(0.5);
            live.spv_min = min;
            for (t, p) in sierra(10, 5.0, -100.0) {
                live.push(t, Some([p, 0.0]), None);
            }
            let h = live.resumen(Ojo::Od, Eje::H);
            assert!(h.latidos_ventana >= 3);
            assert_eq!(h.direccion.is_some(), esperado, "min {min}: {:?} spv {}", h.direccion, h.spv_abs);
        }
    }

    #[test]
    fn ejes_de_la_imagen_invertidos() {
        let mut live = LiveNystagmus::new(0.5);
        // En x de la imagen: lenta hacia +x, rapida hacia -x. La camara ve al
        // paciente de frente, -x es su derecha -> nistagmo "derecha" en H (asi
        // late una calorica caliente del oido derecho en el dataset clinico).
        // En y (imagen) la misma forma: lenta hacia abajo, rapida hacia arriba
        // -> nistagmo "arriba" en V.
        for (t, p) in sierra(10, 5.0, -100.0) {
            live.push(t, Some([p, p]), None);
        }
        let h = live.resumen(Ojo::Od, Eje::H);
        let v = live.resumen(Ojo::Od, Eje::V);
        assert!(h.latidos_total >= 8 && h.latidos_total <= 10, "{}", h.latidos_total);
        assert_eq!(h.direccion, Some("derecha"));
        assert_eq!(v.direccion, Some("arriba"));
        assert!((h.spv_abs - 5.0).abs() < 1.5, "spv {}", h.spv_abs);
        assert_eq!(live.resumen(Ojo::Oi, Eje::H).latidos_total, 0);
    }

    #[test]
    fn parpadeo_corta_latidos() {
        // Parpadeo (100 ms) a mitad de cada fase lenta: ningun latido puede
        // tener su fase lenta atravesando el hueco. La mitad posterior de la
        // fase lenta (0,45 s) si se mide: es fase lenta observada.
        let mut live = LiveNystagmus::new(0.5);
        let datos = sierra(6, 5.0, -100.0);
        let mut huecos = Vec::new();
        let mut latidos = Vec::new();
        for (i, (t, p)) in datos.iter().enumerate() {
            let hueco = (100..120).contains(&(i % 210));
            if hueco {
                huecos.push(*t);
            }
            latidos.extend(live.push(*t, if hueco { None } else { Some([*p, 0.0]) }, None));
        }
        assert!(!latidos.is_empty());
        for l in &latidos {
            let b = &l.beat;
            assert!(!huecos.iter().any(|&h| h > b.slow_start_time && h < b.fast_end_time), "latido atraviesa un parpadeo: {b:?}");
            // +x de la imagen = izquierda del paciente: la lenta va a -5.
            assert!((b.slow_velocity + 5.0).abs() < 0.3, "{b:?}");
        }
    }

    #[test]
    fn cuadro_suelto_perdido_no_bota_latidos() {
        let datos = sierra(6, 5.0, -100.0);
        let mut completo = LiveNystagmus::new(0.5);
        let mut con_huecos = LiveNystagmus::new(0.5);
        let (mut a, mut b) = (0, 0);
        for (i, (t, p)) in datos.iter().enumerate() {
            a += completo.push(*t, Some([*p, 0.0]), None).len();
            // 1 a 3 cuadros perdidos a mitad de cada fase lenta.
            let hueco = (100..100 + 1 + (i / 210) % 3).contains(&(i % 210));
            b += con_huecos.push(*t, if hueco { None } else { Some([*p, 0.0]) }, None).len();
        }
        assert!(a >= 4);
        assert_eq!(a, b, "latidos perdidos por cuadros sueltos");
    }

    #[test]
    fn fase_rapida_en_el_hueco_no_inventa_pendiente() {
        // Los cuadros perdidos caen justo sobre cada fase rapida: el salto se
        // ve entre la ultima muestra antes y la primera despues, asi que el
        // latido se cuenta, y la VCL sale solo de la fase lenta observada (no
        // de una pendiente interpolada a traves del hueco).
        let datos = sierra(6, 5.0, -100.0);
        let rapidas: Vec<usize> = datos.windows(2).enumerate().filter(|(_, w)| w[1].1 < w[0].1 - 0.1).map(|(i, _)| i + 1).collect();
        assert!(!rapidas.is_empty());
        let mut live = LiveNystagmus::new(0.5);
        let mut latidos = Vec::new();
        for (i, (t, p)) in datos.iter().enumerate() {
            let hueco = rapidas.iter().any(|&r| i + 2 >= r && i <= r + 2);
            latidos.extend(live.push(*t, if hueco { None } else { Some([*p, 0.0]) }, None));
        }
        assert!(latidos.len() >= 4, "{}", latidos.len());
        for l in &latidos {
            assert!((l.beat.slow_velocity + 5.0).abs() < 0.3, "{:?}", l.beat);
            assert_eq!(l.direccion, "derecha");
        }
    }
}
