//! Relleno de huecos cortos en la posicion de un ojo.
//!
//! Un cuadro suelto sin pupila (reflejo, pestaña, detector inseguro) corta la
//! continuidad y bota el latido en curso aunque el ojo se haya registrado bien
//! antes y despues. Si el hueco es corto (≤ `HUECO_RELLENABLE_S` entre la
//! ultima muestra valida y la siguiente) la fase
//! lenta casi no cambia de velocidad en ese tiempo y se rellena por
//! interpolacion lineal.
//!
//! Salvaguarda: una fase rapida (sacada) puede caer dentro del hueco. Con la
//! velocidad de antes del hueco se predice donde deberia reaparecer el ojo; si
//! reaparece lejos de esa prediccion (mas de la mitad de la amplitud minima de
//! un latido), hubo un salto adentro y el hueco NO se rellena: se corta como
//! antes. Asi nunca se convierte una fase rapida en una pendiente inventada.
//!
//! Es un filtro en flujo: retiene las muestras del hueco hasta saber como
//! termina (a lo mas `HUECO_RELLENABLE_S` de retraso). Los datos guardados no
//! se tocan; el relleno se aplica al analizar y al dibujar.

use std::collections::VecDeque;

/// Tiempo maximo entre la ultima muestra valida y la siguiente para rellenar
/// (s): hasta 5 cuadros perdidos a 120 fps, 9 a 210 fps. Un parpadeo dura
/// 100-400 ms y queda siempre cortado.
pub const HUECO_RELLENABLE_S: f64 = 0.05;

/// Muestras validas de antes del hueco usadas para estimar la velocidad.
const MUESTRAS_VELOCIDAD: usize = 8;

/// Muestra de salida: tiempo, posicion (None = hueco no rellenado) y si fue
/// rellenada.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Salida {
    pub t: f64,
    pub p: Option<[f64; 2]>,
    pub rellenada: bool,
}

pub struct Rellenador {
    /// Hueco maximo que se rellena (s).
    max_s: f64,
    /// Tolerancia entre la prediccion y la reaparicion (unidades de la posicion).
    tolerancia: f64,
    /// Ultimas muestras validas (para la velocidad y el punto de partida).
    previas: VecDeque<(f64, [f64; 2])>,
    /// Tiempos de las muestras retenidas del hueco en curso.
    retenidas: Vec<f64>,
    /// El hueco en curso ya se descarto (largo o sin muestra previa).
    descartado: bool,
}

impl Rellenador {
    /// `amplitud_min`: amplitud minima de un latido; la tolerancia es la mitad.
    pub fn new(amplitud_min: f64) -> Self {
        Self::con_limite(amplitud_min, HUECO_RELLENABLE_S)
    }

    /// Como `new`, con otro hueco maximo. Solo para dibujar: el analisis usa
    /// siempre `HUECO_RELLENABLE_S`.
    pub fn con_limite(amplitud_min: f64, max_s: f64) -> Self {
        Self { max_s, tolerancia: amplitud_min * 0.5, previas: VecDeque::new(), retenidas: Vec::new(), descartado: false }
    }

    pub fn set_amplitud_min(&mut self, amplitud_min: f64) {
        self.tolerancia = amplitud_min * 0.5;
    }

    pub fn reiniciar(&mut self) {
        self.previas.clear();
        self.retenidas.clear();
        self.descartado = false;
    }

    /// Alimenta una muestra y devuelve las que ya se pueden entregar, en orden.
    pub fn push(&mut self, t: f64, p: Option<[f64; 2]>, salida: &mut Vec<Salida>) {
        match p {
            None => {
                if self.descartado {
                    salida.push(Salida { t, p: None, rellenada: false });
                    return;
                }
                let Some(&(t0, _)) = self.previas.back() else {
                    // Sin muestra previa no hay desde donde interpolar.
                    self.descartado = true;
                    salida.push(Salida { t, p: None, rellenada: false });
                    return;
                };
                self.retenidas.push(t);
                if t - t0 > self.max_s {
                    self.descartar(salida);
                }
            }
            Some(p1) => {
                if !self.retenidas.is_empty() {
                    if t - self.previas.back().map_or(f64::INFINITY, |&(t0, _)| t0) <= self.max_s + 1e-9
                        && self.coherente(t, p1)
                    {
                        let (t0, p0) = *self.previas.back().unwrap();
                        for tr in self.retenidas.drain(..) {
                            let a = (tr - t0) / (t - t0);
                            let q = [p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1])];
                            salida.push(Salida { t: tr, p: Some(q), rellenada: true });
                        }
                    } else {
                        self.descartar(salida);
                    }
                }
                if self.descartado {
                    // Tras un corte, la velocidad previa ya no vale.
                    self.previas.clear();
                    self.descartado = false;
                }
                self.previas.push_back((t, p1));
                while self.previas.len() > MUESTRAS_VELOCIDAD {
                    self.previas.pop_front();
                }
                salida.push(Salida { t, p: Some(p1), rellenada: false });
            }
        }
    }

    /// Entrega como hueco las muestras retenidas.
    fn descartar(&mut self, salida: &mut Vec<Salida>) {
        for tr in self.retenidas.drain(..) {
            salida.push(Salida { t: tr, p: None, rellenada: false });
        }
        self.descartado = true;
    }

    /// La reaparicion calza con la velocidad de antes del hueco.
    fn coherente(&self, t: f64, p1: [f64; 2]) -> bool {
        let (t0, p0) = *self.previas.back().unwrap();
        let v = match (self.previas.front(), self.previas.len() >= 2) {
            (Some(&(ta, pa)), true) if t0 > ta => [(p0[0] - pa[0]) / (t0 - ta), (p0[1] - pa[1]) / (t0 - ta)],
            _ => [0.0, 0.0],
        };
        let dt = t - t0;
        (0..2).all(|k| (p1[k] - (p0[k] + v[k] * dt)).abs() <= self.tolerancia)
    }
}

/// Aplica el relleno a una serie completa (para graficos y analisis diferido).
/// Las muestras retenidas al final (hueco sin cerrar) se entregan como hueco.
pub fn rellenar(muestras: impl IntoIterator<Item = (f64, Option<[f64; 2]>)>, amplitud_min: f64) -> Vec<Salida> {
    rellenar_con(muestras, amplitud_min, HUECO_RELLENABLE_S)
}

/// `rellenar` con otro hueco maximo (ver `Rellenador::con_limite`).
pub fn rellenar_con(
    muestras: impl IntoIterator<Item = (f64, Option<[f64; 2]>)>,
    amplitud_min: f64,
    max_s: f64,
) -> Vec<Salida> {
    let mut r = Rellenador::con_limite(amplitud_min, max_s);
    let mut out = Vec::new();
    for (t, p) in muestras {
        r.push(t, p, &mut out);
    }
    r.descartar(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 1.0 / 200.0;

    /// Fase lenta a 5 °/s en x.
    fn lenta(i: usize) -> [f64; 2] {
        [5.0 * i as f64 * DT, 0.0]
    }

    fn serie(n: usize, hueco: std::ops::Range<usize>, pos: impl Fn(usize) -> [f64; 2]) -> Vec<(f64, Option<[f64; 2]>)> {
        (0..n).map(|i| (i as f64 * DT, if hueco.contains(&i) { None } else { Some(pos(i)) })).collect()
    }

    #[test]
    fn hueco_corto_en_fase_lenta_se_rellena() {
        let out = rellenar(serie(40, 20..25, lenta), 0.5);
        assert_eq!(out.len(), 40);
        for (i, s) in out.iter().enumerate() {
            let p = s.p.expect("todo relleno");
            assert!((p[0] - lenta(i)[0]).abs() < 1e-9, "muestra {i}: {p:?}");
            assert_eq!(s.rellenada, (20..25).contains(&i));
        }
    }

    #[test]
    fn fase_rapida_dentro_del_hueco_no_se_rellena() {
        // Fase lenta y, dentro del hueco, un salto de 3° (fase rapida).
        let pos = |i: usize| if i >= 22 { [lenta(i)[0] - 3.0, 0.0] } else { lenta(i) };
        let out = rellenar(serie(40, 20..25, pos), 0.5);
        assert_eq!(out.len(), 40);
        assert!(out[20..25].iter().all(|s| s.p.is_none() && !s.rellenada));
        assert!(out[25].p.is_some());
    }

    #[test]
    fn hueco_largo_no_se_rellena() {
        // 20 cuadros = 100 ms (parpadeo).
        let out = rellenar(serie(60, 20..40, lenta), 0.5);
        assert_eq!(out.len(), 60);
        assert!(out[20..40].iter().all(|s| s.p.is_none()));
        assert!(out.iter().all(|s| !s.rellenada));
    }

    #[test]
    fn orden_y_tiempos_se_conservan() {
        let pos = |i: usize| if i >= 31 { [lenta(i)[0] - 3.0, 0.0] } else { lenta(i) };
        let mut entrada = serie(80, 10..12, pos);
        for i in 30..33 {
            entrada[i].1 = None;
        }
        for i in 50..75 {
            entrada[i].1 = None;
        }
        let out = rellenar(entrada.clone(), 0.5);
        let t_out: Vec<f64> = out.iter().map(|s| s.t).collect();
        let t_in: Vec<f64> = entrada.iter().map(|e| e.0).collect();
        assert_eq!(t_out, t_in);
    }

    #[test]
    fn ruido_de_detector_no_impide_rellenar() {
        // ±0,05° de ruido alternado sobre la fase lenta.
        let pos = |i: usize| [lenta(i)[0] + if i % 2 == 0 { 0.05 } else { -0.05 }, 0.0];
        let out = rellenar(serie(40, 20..26, pos), 0.5);
        assert!(out[20..26].iter().all(|s| s.rellenada));
    }

    #[test]
    fn hueco_al_inicio_queda_como_hueco() {
        let out = rellenar(serie(20, 0..3, lenta), 0.5);
        assert!(out[0..3].iter().all(|s| s.p.is_none()));
        assert!(out[3..].iter().all(|s| s.p.is_some() && !s.rellenada));
    }
}
