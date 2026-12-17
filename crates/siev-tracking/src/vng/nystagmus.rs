//! Deteccion de latidos de nistagmo y velocidad de componente lenta (VCL/SPV).
//!
//! Metodo estandar de VNG, por velocidad:
//!
//! 1. Velocidad por pendiente de minimos cuadrados en una ventana centrada de
//!    ~25 ms EN TIEMPO (no en muestras): 3 muestras a 45 Hz, 5 a 120 Hz, 7 a
//!    220 Hz. Usa los tiempos reales, asi que tolera cuadros perdidos.
//! 2. Fase rapida = tramo donde la velocidad se aparta de la de la fase lenta
//!    (mediana de las ultimas ~150 ms de fase lenta) mas que un umbral
//!    adaptativo: max(20 °/s, 4,5 × ruido de velocidad estimado en linea), con
//!    histeresis (entra en la mitad del umbral, se confirma al superarlo).
//! 3. Fase lenta = tramo entre dos fases rapidas, recortando un margen en cada
//!    extremo. VCL = pendiente por minimos cuadrados de la posicion en ese
//!    tramo (con una pasada de rechazo de atipicos a 3 σ).
//! 4. Un latido = fase lenta + la fase rapida que la cierra. Cuenta si el
//!    salto de la fase rapida es ≥ `min_amplitude`, la fase lenta dura
//!    ≥ 100 ms, va en sentido opuesto a la rapida, su pendiente es
//!    significativa (> 2 errores estandar) y su desplazamiento es al menos el
//!    20 % del salto (descarta ondas cuadradas y sacadas sueltas en fijacion).
//!
//! En vivo (`push_sample`) el latido se emite al terminar su fase rapida, con
//! un retardo de media ventana de velocidad mas unas pocas muestras. Costo por
//! muestra O(1) (ventanas acotadas, sin asignaciones tras el arranque); el
//! ajuste de la fase lenta es O(n) una vez por latido.

use std::collections::VecDeque;
use serde::{Serialize, Deserialize};

/// A single nystagmus beat: one slow phase + one fast phase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NystagmusBeat {
    /// Tramo de la fase lenta usado para la VCL (ya recortado).
    pub slow_start_time: f64,
    pub slow_end_time: f64,
    /// Slow Phase Velocity (°/s) — THE clinically important number
    pub slow_velocity: f64,
    /// +1.0 = rightward/upward, -1.0 = leftward/downward
    pub slow_direction: f64,

    pub fast_start_time: f64,
    pub fast_end_time: f64,
    /// Velocidad media de la fase rapida (salto / duracion), con signo.
    pub fast_velocity: f64,

    /// Total amplitude of the beat (degrees)
    pub amplitude: f64,
    /// Direction of the fast phase: "right" (+) or "left" (-)
    pub direction: String,

    /// Deflection points (time, position) that bound this beat: inicio de la
    /// fase lenta, inicio de la fase rapida y fin de la fase rapida.
    pub deflection_points: Vec<(f64, f64)>,
}

/// Result from batch analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NystagmusResult {
    pub beats: Vec<NystagmusBeat>,
    pub deflection_points: Vec<(f64, f64)>,
    pub average_spv: f64,
    pub beat_count: usize,
}

/// Puntos de deflexion retenidos en modo tiempo real.
const MAX_DEFLECTIONS: usize = 64;
/// Media ventana de velocidad (s).
const VEL_MEDIA_VENTANA_S: f64 = 0.015;
/// Tope de media ventana en muestras (≈ 1 kHz).
const VEL_H_MAX: usize = 15;
/// Umbral absoluto minimo de fase rapida respecto de la fase lenta (unidades/s).
const UMBRAL_ABS: f64 = 20.0;
/// Umbral = max(UMBRAL_ABS, K_SIGMA × ruido de velocidad).
const K_SIGMA: f64 = 4.5;
/// Ventana de la mediana de velocidad de fase lenta (s) y su tope en muestras.
const BASE_S: f64 = 0.15;
const BASE_N: usize = 32;
/// Constante de tiempo del estimador de ruido de velocidad (s).
const RUIDO_TAU_S: f64 = 0.5;
/// Una candidata que no llega al umbral alto y dura mas que esto es un
/// cambio de velocidad de la fase lenta (s).
const CAMBIO_BASE_S: f64 = 0.1;
/// Una "fase rapida" mas larga que esto no es una sacada: se descarta.
const FAST_MAX_S: f64 = 0.4;
/// Duracion minima de la fase lenta ajustada (s) y muestras minimas.
const SLOW_MIN_S: f64 = 0.1;
const SLOW_MIN_N: usize = 4;
/// Margen recortado en cada extremo de la fase lenta (s, minimo 1 muestra).
const MARGEN_S: f64 = 0.01;
/// Desplazamiento minimo de la fase lenta relativo al salto rapido.
const SLOW_DESPL_MIN: f64 = 0.2;
/// Tramo promediado a cada lado de la fase rapida para medir el salto (s).
const PROMEDIO_SALTO_S: f64 = 0.03;
/// Minimo de muestras promediadas a cada lado.
const PROMEDIO_SALTO_MIN: u64 = 3;
/// Muestras de fase lenta antes de fiarse del estimador de ruido (hasta
/// entonces el umbral se multiplica por 1,5).
const RUIDO_MIN_N: u32 = 20;
/// La fase lenta debe ser recta: desviacion de residuos ≤ max(este factor ×
/// salto, RECTA_SIGMAS × ruido de posicion). Descarta fases lentas que
/// esconden una fase rapida no detectada o un seguimiento curvo.
const RECTA_SALTO: f64 = 0.25;
const RECTA_SIGMAS: f64 = 2.5;
/// Candidata que no supero el umbral alto pero dura a lo mas esto (s): se
/// acepta como fase rapida si su salto supera SALTO_SIGMAS × su ruido.
const CORTA_MAX_S: f64 = 0.06;
const SALTO_SIGMAS: f64 = 6.0;
/// Esas candidatas ademas deben ir al menos este factor mas rapido que la
/// fase lenta.
const RAPIDA_VS_LENTA: f64 = 3.0;
/// Hueco temporal que corta la continuidad (s).
const HUECO_MAX_S: f64 = 0.1;
/// Muestras retenidas antes del inicio de la fase lenta (ventana de velocidad
/// y promedio del salto).
const PREVIAS: usize = 2 * VEL_H_MAX + 2;
/// Tope de muestras de una fase lenta (las mas antiguas se descartan).
const SEG_MAX: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Candidata {
    inicio: u64,
    signo: f64,
    confirmada: bool,
}

/// Stateful nystagmus analyzer supporting both real-time and batch processing.
/// Ver el comentario del modulo para el algoritmo.
pub struct NystagmusAnalyzer {
    min_amplitude: f64,

    /// Muestras (t, x) desde `seg_idx0` (indice absoluto).
    seg: VecDeque<(f64, f64)>,
    seg_idx0: u64,
    /// Indice absoluto de la proxima muestra.
    n_total: u64,
    /// Proximo centro de ventana a clasificar.
    sig_centro: u64,
    dt_est: f64,

    /// Velocidades recientes de fase lenta (anillo) para la mediana.
    base: [f64; BASE_N],
    base_len: usize,
    base_pos: usize,
    /// Media de |v - base| en fase lenta (estimador de ruido).
    ruido_abs: f64,
    ruido_n: u32,

    inicio_lenta: u64,
    cand: Option<Candidata>,
    /// Fase rapida terminada (inicio, fin, exigente) que espera las muestras
    /// posteriores para medir el salto.
    pendiente: Option<(u64, u64, bool)>,
    /// Latido listo que no se pudo devolver en la muestra anterior.
    diferido: Option<NystagmusBeat>,

    deflection_points: Vec<(f64, f64)>,
    beat_count: usize,
    spv_sum: f64,
}

impl NystagmusAnalyzer {
    pub fn new(min_amplitude: f64) -> Self {
        Self {
            min_amplitude,
            seg: VecDeque::with_capacity(1024),
            seg_idx0: 0,
            n_total: 0,
            sig_centro: 0,
            dt_est: 0.0,
            base: [0.0; BASE_N],
            base_len: 0,
            base_pos: 0,
            ruido_abs: 0.0,
            ruido_n: 0,
            inicio_lenta: 0,
            cand: None,
            pendiente: None,
            diferido: None,
            deflection_points: Vec::new(),
            beat_count: 0,
            spv_sum: 0.0,
        }
    }

    /// Feed a single sample (real-time). Returns a beat if one was just completed.
    pub fn push_sample(&mut self, time: f64, position: f64) -> Option<NystagmusBeat> {
        if !time.is_finite() || !position.is_finite() {
            return None;
        }
        if let Some(&(t_ant, _)) = self.seg.back() {
            let dt = time - t_ant;
            if dt <= 0.0 {
                return None; // fuera de orden o repetida
            }
            if dt > HUECO_MAX_S {
                self.break_continuity();
            } else if self.dt_est <= 0.0 {
                self.dt_est = dt;
            } else {
                // Promedio lento: un cuadro perdido suelto apenas lo mueve.
                self.dt_est += 0.05 * (dt - self.dt_est);
            }
        }
        if self.seg.is_empty() {
            self.seg_idx0 = self.n_total;
            self.sig_centro = self.n_total;
            self.inicio_lenta = self.n_total;
        }
        self.seg.push_back((time, position));
        self.n_total += 1;

        if self.seg.len() > SEG_MAX {
            self.seg.pop_front();
            self.seg_idx0 += 1;
            self.inicio_lenta = self.inicio_lenta.max(self.seg_idx0 + PREVIAS as u64);
            if let Some(c) = &mut self.cand {
                c.inicio = c.inicio.max(self.seg_idx0 + 1);
            }
        }

        if self.dt_est <= 0.0 {
            return None;
        }
        let h = self.media_ventana();
        let mut latido = self.diferido.take();
        let emitir = |b: Option<NystagmusBeat>, latido: &mut Option<NystagmusBeat>, diferido: &mut Option<NystagmusBeat>| {
            if let Some(b) = b {
                if latido.is_none() { *latido = Some(b) } else { *diferido = Some(b) }
            }
        };
        let b = self.resolver(false);
        emitir(b, &mut latido, &mut self.diferido);
        // Normalmente un centro por muestra; mas si la ventana se achico.
        while self.sig_centro + (h as u64) < self.n_total {
            let c = self.sig_centro;
            self.sig_centro += 1;
            if c < self.seg_idx0 + h as u64 {
                continue; // sin muestras suficientes a la izquierda
            }
            let b = self.clasificar(c, h);
            emitir(b, &mut latido, &mut self.diferido);
            let b = self.resolver(false);
            emitir(b, &mut latido, &mut self.diferido);
        }
        latido
    }

    fn n_promedio(&self) -> u64 {
        ((PROMEDIO_SALTO_S / self.dt_est).round() as u64).max(PROMEDIO_SALTO_MIN)
    }

    /// Cierra la fase rapida pendiente si ya hay muestras posteriores
    /// suficientes (o de inmediato con `forzar`).
    fn resolver(&mut self, forzar: bool) -> Option<NystagmusBeat> {
        let (fs, fe, exigente) = self.pendiente?;
        if !forzar && self.n_total - 1 < fe + self.n_promedio() {
            return None;
        }
        self.pendiente = None;
        self.cerrar_rapida(fs, fe, exigente)
    }

    fn media_ventana(&self) -> usize {
        ((VEL_MEDIA_VENTANA_S / self.dt_est).round() as usize).clamp(1, VEL_H_MAX)
    }

    fn muestra(&self, idx: u64) -> (f64, f64) {
        self.seg[(idx - self.seg_idx0) as usize]
    }

    /// Pendiente de minimos cuadrados en la ventana [c-h, c+h].
    fn velocidad(&self, c: u64, h: usize) -> f64 {
        let i0 = (c - self.seg_idx0) as usize - h;
        let n = 2 * h + 1;
        let (tc, _) = self.seg[i0 + h];
        let (mut st, mut sx, mut stt, mut stx) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..n {
            let (t, x) = self.seg[i0 + k];
            let t = t - tc;
            st += t;
            sx += x;
            stt += t * t;
            stx += t * x;
        }
        let nf = n as f64;
        let den = stt - st * st / nf;
        if den <= 0.0 {
            return 0.0;
        }
        (stx - st * sx / nf) / den
    }

    fn velocidad_base(&self) -> f64 {
        let k = ((BASE_S / self.dt_est).round() as usize).clamp(3, BASE_N).min(self.base_len);
        if k == 0 {
            return 0.0;
        }
        let mut v = [0.0f64; BASE_N];
        for (j, slot) in v.iter_mut().enumerate().take(k) {
            *slot = self.base[(self.base_pos + BASE_N - 1 - j) % BASE_N];
        }
        let v = &mut v[..k];
        let mid = k / 2;
        v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        v[mid]
    }

    fn umbral(&self) -> f64 {
        let u = UMBRAL_ABS.max(K_SIGMA * self.sigma_v());
        if self.ruido_n < RUIDO_MIN_N { 1.5 * u } else { u }
    }

    /// Desviacion estandar estimada del ruido de velocidad.
    fn sigma_v(&self) -> f64 {
        1.2533 * self.ruido_abs
    }

    /// Desviacion estandar estimada del ruido de posicion, deducida de la de
    /// velocidad y la geometria de la ventana (σv = σx / sqrt(Σ(t - tc)²)).
    fn sigma_x(&self) -> f64 {
        let h = self.media_ventana() as f64;
        self.sigma_v() * self.dt_est * (h * (h + 1.0) * (2.0 * h + 1.0) / 3.0).sqrt()
    }

    fn muestra_lenta(&mut self, v: f64, dv: f64) {
        self.base[self.base_pos] = v;
        self.base_pos = (self.base_pos + 1) % BASE_N;
        self.base_len = (self.base_len + 1).min(BASE_N);
        // Promedio acumulado al principio, despues exponencial.
        self.ruido_n = self.ruido_n.saturating_add(1);
        let a = (self.dt_est / RUIDO_TAU_S).clamp(0.002, 0.2).max(1.0 / self.ruido_n as f64);
        // Recorte a 2,5 σ: las muestras de fase lenta pegadas a una fase
        // rapida (bajo el umbral de entrada pero arrastradas por la ventana)
        // inflaban el ruido, y con el el umbral, en un circulo vicioso.
        let m = if self.ruido_n > 10 { dv.abs().min(2.5 * self.sigma_v()) } else { dv.abs() };
        self.ruido_abs += a * (m - self.ruido_abs);
    }

    /// Clasifica el centro `c` (fase lenta o rapida) y cierra latidos.
    fn clasificar(&mut self, c: u64, h: usize) -> Option<NystagmusBeat> {
        let v = self.velocidad(c, h);
        let dv = v - self.velocidad_base();
        let alto = self.umbral();
        let bajo = 0.5 * alto;
        let signo = dv.signum();

        match self.cand {
            None => {
                let mut latido = None;
                if dv.abs() > bajo && self.base_len > 0 {
                    latido = self.resolver(true);
                    self.cand = Some(Candidata { inicio: c, signo, confirmada: dv.abs() > alto });
                } else {
                    self.muestra_lenta(v, dv);
                }
                latido
            }
            Some(mut cd) => {
                if signo == cd.signo && dv.abs() > bajo {
                    cd.confirmada |= dv.abs() > alto;
                    let dur = self.muestra(c).0 - self.muestra(cd.inicio).0;
                    if !cd.confirmada && dur > CAMBIO_BASE_S {
                        // Desvio moderado y sostenido: cambio la velocidad de
                        // la fase lenta (arranque, seguimiento), no hay sacada.
                        self.cand = None;
                        self.fijar_base(v);
                    } else if dur > FAST_MAX_S {
                        // Demasiado larga para una sacada: no es un latido.
                        // La fase lenta vuelve a empezar aqui.
                        self.cand = None;
                        self.fijar_base(v);
                        self.reiniciar_lenta(c);
                    } else {
                        self.cand = Some(cd);
                    }
                    return None;
                }
                self.cand = None;
                // Sin confirmar por velocidad pico, una candidata corta igual
                // puede ser una fase rapida si el salto medido es claro: a
                // 45 Hz una fase rapida de 2° cae en 1-2 muestras y la
                // derivada la ve a medias.
                let corta = self.muestra(c - 1).0 - self.muestra(cd.inicio).0 <= CORTA_MAX_S;
                let mut latido = None;
                if cd.confirmada || corta {
                    latido = self.resolver(true);
                    self.pendiente = Some((cd.inicio, c - 1, !cd.confirmada));
                }
                if dv.abs() > bajo {
                    if latido.is_none() {
                        latido = self.resolver(true);
                    }
                    // Cambio de signo sin pasar por la fase lenta: puede ser
                    // el comienzo de otra candidata (p. ej. ruido justo antes
                    // de una fase rapida real).
                    self.cand = Some(Candidata { inicio: c, signo, confirmada: dv.abs() > alto });
                } else {
                    self.muestra_lenta(v, dv);
                }
                latido
            }
        }
    }

    /// Reemplaza la velocidad de fase lenta de referencia por `v`.
    fn fijar_base(&mut self, v: f64) {
        self.base = [v; BASE_N];
        self.base_len = BASE_N;
    }

    fn reiniciar_lenta(&mut self, idx: u64) {
        self.inicio_lenta = idx;
        let desde = idx.saturating_sub(PREVIAS as u64).max(self.seg_idx0);
        while self.seg_idx0 < desde {
            self.seg.pop_front();
            self.seg_idx0 += 1;
        }
    }

    /// Tiempo y posicion medios de las muestras [a, b] (indices absolutos).
    fn promedio(&self, a: u64, b: u64) -> (f64, f64) {
        let (mut st, mut s, mut n) = (0.0, 0.0, 0.0);
        for i in a..=b {
            let (t, x) = self.muestra(i);
            st += t;
            s += x;
            n += 1.0;
        }
        (st / n, s / n)
    }

    /// Fase rapida confirmada en [fs, fe]: evalua el latido que cierra.
    /// `exigente`: la candidata no supero el umbral alto; el salto debe
    /// ademas superar SALTO_SIGMAS veces su propio ruido.
    fn cerrar_rapida(&mut self, fs: u64, fe: u64, exigente: bool) -> Option<NystagmusBeat> {
        let fs = fs.max(self.seg_idx0 + 1);
        let fe = fe.max(fs);
        let ultimo = self.n_total - 1;
        // Salto = posicion media ~30 ms despues menos ~30 ms antes, descontando
        // lo que la fase lenta avanza en esos tramos.
        let n_prom = self.n_promedio();
        let (t_antes, antes) = self.promedio(fs.saturating_sub(n_prom).max(self.seg_idx0), fs - 1);
        let (t_despues, despues) = self.promedio(fe + 1, (fe + n_prom).min(ultimo));
        let deriva = self.velocidad_base() * ((self.muestra(fs).0 - t_antes) + (t_despues - self.muestra(fe).0));
        let salto = despues - antes - deriva;
        let n_desp = ((fe + n_prom).min(ultimo) - fe) as f64;
        let ruido_salto = self.sigma_x() * (1.0 / n_prom as f64 + 1.0 / n_desp).sqrt();
        let minimo = if exigente { self.min_amplitude.max(SALTO_SIGMAS * ruido_salto) } else { self.min_amplitude };
        if salto.abs() < minimo {
            // Movimiento chico (ruido, microsacada): sigue la misma fase lenta.
            return None;
        }

        let margen = ((MARGEN_S / self.dt_est).round() as u64).max(1);
        let a = self.inicio_lenta + margen;
        let b = fs.saturating_sub(1 + margen);
        let latido = if b > a { self.armar_latido(a, b, fs, fe, salto, exigente) } else { None };
        if let Some(l) = &latido {
            self.deflection_points.extend_from_slice(&l.deflection_points);
            if self.deflection_points.len() > MAX_DEFLECTIONS {
                let sobra = self.deflection_points.len() - MAX_DEFLECTIONS;
                self.deflection_points.drain(..sobra);
            }
            self.beat_count += 1;
            self.spv_sum += l.slow_velocity.abs();
        }
        // Haya o no latido valido, tras un salto real empieza otra fase lenta.
        self.reiniciar_lenta(fe + 1);
        latido
    }

    fn armar_latido(&self, a: u64, b: u64, fs: u64, fe: u64, salto: f64, exigente: bool) -> Option<NystagmusBeat> {
        let n = (b - a + 1) as usize;
        let (ta, _) = self.muestra(a);
        let (tb, _) = self.muestra(b);
        if n < SLOW_MIN_N || tb - ta < SLOW_MIN_S {
            return None;
        }
        let i0 = (a - self.seg_idx0) as usize;
        let (pend, ord, sd, se) = ajuste_robusto(self.seg.range(i0..i0 + n), ta)?;
        if pend * salto >= 0.0 || pend.abs() <= 2.0 * se {
            return None; // la fase lenta no va contra la rapida o no es significativa
        }
        if sd > (RECTA_SALTO * salto.abs()).max(RECTA_SIGMAS * self.sigma_x()) {
            return None; // no es un tramo recto
        }
        let despl_lenta = (pend * (tb - ta)).abs();
        if despl_lenta < SLOW_DESPL_MIN * salto.abs() {
            return None;
        }
        let (t_fs, x_fs) = self.muestra(fs);
        let (t_fe, x_fe) = self.muestra(fe);
        let dur_rapida = (t_fe - t_fs).max(self.dt_est);
        if exigente && (salto / dur_rapida).abs() < RAPIDA_VS_LENTA * pend.abs() {
            // Sin pico de velocidad claro, la "fase rapida" debe al menos ser
            // varias veces mas rapida que la lenta (descarta inversiones de
            // un seguimiento rapido). No se exige a las confirmadas: su
            // duracion medida incluye el arrastre de la ventana y la
            // velocidad media sale subestimada (a 50 °/s se perdian latidos).
            return None;
        }
        Some(NystagmusBeat {
            slow_start_time: ta,
            slow_end_time: tb,
            slow_velocity: pend,
            slow_direction: pend.signum(),
            fast_start_time: t_fs,
            fast_end_time: t_fe,
            fast_velocity: salto / dur_rapida,
            amplitude: salto.abs().max(despl_lenta),
            direction: if salto > 0.0 { "right" } else { "left" }.to_string(),
            deflection_points: vec![(ta, ord), (t_fs, x_fs), (t_fe, x_fe)],
        })
    }

    /// Analyze a complete dataset in batch mode
    pub fn analyze_batch(data: &[(f64, f64)], min_amplitude: f64) -> NystagmusResult {
        let mut an = NystagmusAnalyzer::new(min_amplitude);
        let mut beats = Vec::new();
        let mut deflection_points = Vec::new();
        for &(t, x) in data {
            if let Some(b) = an.push_sample(t, x) {
                deflection_points.extend_from_slice(&b.deflection_points);
                beats.push(b);
            }
        }
        let beat_count = beats.len();
        let average_spv = if beat_count > 0 {
            beats.iter().map(|b| b.slow_velocity.abs()).sum::<f64>() / beat_count as f64
        } else {
            0.0
        };
        NystagmusResult { beats, deflection_points, average_spv, beat_count }
    }

    pub fn get_deflection_points(&self) -> &[(f64, f64)] {
        &self.deflection_points
    }

    pub fn get_beat_count(&self) -> usize {
        self.beat_count
    }

    pub fn get_average_spv(&self) -> f64 {
        if self.beat_count > 0 {
            self.spv_sum / self.beat_count as f64
        } else {
            0.0
        }
    }

    /// Corta la continuidad de la senal (parpadeo, perdida de pupila) sin
    /// borrar las estadisticas acumuladas. Un latido no puede atravesar un hueco.
    pub fn break_continuity(&mut self) {
        self.seg.clear();
        self.cand = None;
        self.pendiente = None;
        self.deflection_points.clear();
        // La velocidad de fase lenta y el ruido se conservan: tras un
        // parpadeo el nistagmo sigue igual.
    }

    pub fn set_min_amplitude(&mut self, min_amplitude: f64) {
        self.min_amplitude = min_amplitude;
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.min_amplitude);
    }
}

// ============================================
// Helper functions
// ============================================

/// Recta de minimos cuadrados x = ord + pend·(t - t0) con una pasada de
/// rechazo de atipicos (|residuo| > 3 σ). Devuelve (pendiente, posicion
/// ajustada en t0, desviacion de residuos, error estandar de la pendiente).
fn ajuste_robusto<'a, I>(tramo: I, t0: f64) -> Option<(f64, f64, f64, f64)>
where
    I: Iterator<Item = &'a (f64, f64)> + Clone,
{
    // lim = (pendiente, ordenada, tolerancia) del ajuste anterior.
    let ajuste = |lim: Option<(f64, f64, f64)>| -> Option<(f64, f64, f64, f64)> {
        let dentro = |t: f64, x: f64| lim.is_none_or(|(p, o, l)| (x - o - p * t).abs() <= l);
        let (mut n, mut st, mut sx, mut stt, mut stx) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(t, x) in tramo.clone() {
            let t = t - t0;
            if dentro(t, x) {
                n += 1.0;
                st += t;
                sx += x;
                stt += t * t;
                stx += t * x;
            }
        }
        if n < SLOW_MIN_N as f64 {
            return None;
        }
        let sxx_t = stt - st * st / n;
        if sxx_t <= 0.0 {
            return None;
        }
        let pend = (stx - st * sx / n) / sxx_t;
        let ord = (sx - pend * st) / n;
        let mut ss = 0.0;
        for &(t, x) in tramo.clone() {
            let t = t - t0;
            if dentro(t, x) {
                let r = x - ord - pend * t;
                ss += r * r;
            }
        }
        let sd = (ss / (n - 2.0).max(1.0)).sqrt();
        Some((pend, ord, sd, sd / sxx_t.sqrt()))
    };
    let primero = ajuste(None)?;
    if primero.2 <= 0.0 {
        return Some(primero);
    }
    Some(ajuste(Some((primero.0, primero.1, 3.0 * primero.2))).unwrap_or(primero))
}
// ============================================
// Tests
// ============================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Generate synthetic nystagmus data: sawtooth pattern
    /// Slow rightward drift followed by fast leftward saccade
    fn generate_sawtooth(
        n_beats: usize,
        slow_vel: f64,       // deg/s (positive = rightward)
        fast_vel: f64,       // deg/s (negative = leftward)
        slow_duration: f64,  // seconds
        fast_duration: f64,  // seconds
        sample_rate: f64,    // Hz
    ) -> Vec<(f64, f64)> {
        let mut data = Vec::new();
        let mut t = 0.0;
        let mut pos = 0.0;
        let dt = 1.0 / sample_rate;

        for _ in 0..n_beats {
            // Slow phase
            let slow_samples = (slow_duration * sample_rate) as usize;
            for _ in 0..slow_samples {
                data.push((t, pos));
                pos += slow_vel * dt;
                t += dt;
            }
            // Fast phase
            let fast_samples = (fast_duration * sample_rate) as usize;
            for _ in 0..fast_samples {
                data.push((t, pos));
                pos += fast_vel * dt;
                t += dt;
            }
        }

        data
    }

    #[test]
    fn test_batch_detects_beats() {
        // 10 beats: slow rightward at 5°/s for 1s, fast leftward at -100°/s for 0.05s
        let data = generate_sawtooth(10, 5.0, -100.0, 1.0, 0.05, 200.0);
        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);

        assert!(result.beat_count > 0, "Should detect at least some beats");
        assert!(result.beat_count >= 5, "Should detect most of the 10 beats, got {}", result.beat_count);

        // SPV should be close to 5°/s
        for beat in &result.beats {
            let spv = beat.slow_velocity.abs();
            assert!(spv > 1.0 && spv < 15.0,
                "SPV should be roughly 5°/s, got {:.1}", spv);
        }

        assert!(result.average_spv > 1.0 && result.average_spv < 15.0,
            "Average SPV should be roughly 5°/s, got {:.1}", result.average_spv);
    }

    #[test]
    fn test_batch_leftward_nystagmus() {
        // Slow leftward, fast rightward
        let data = generate_sawtooth(8, -8.0, 150.0, 0.8, 0.04, 200.0);
        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);

        assert!(result.beat_count > 0, "Should detect beats");

        // Direction should be "right" (fast phase is rightward)
        for beat in &result.beats {
            assert_eq!(beat.direction, "right", "Fast phase should be rightward");
            assert!(beat.slow_velocity < 0.0, "Slow velocity should be negative (leftward)");
        }
    }

    #[test]
    fn test_no_nystagmus_in_flat_signal() {
        let data: Vec<(f64, f64)> = (0..1000)
            .map(|i| {
                let t = i as f64 / 200.0;
                (t, 0.0) // Flat signal
            })
            .collect();

        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);
        assert_eq!(result.beat_count, 0, "Flat signal should have no beats");
    }

    #[test]
    fn test_noise_filtered_out() {
        // Small noise (amplitude < min_amplitude of 0.5°)
        let data: Vec<(f64, f64)> = (0..1000)
            .map(|i| {
                let t = i as f64 / 200.0;
                let noise = (i as f64 * 0.3).sin() * 0.2; // 0.2° amplitude
                (t, noise)
            })
            .collect();

        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);
        assert_eq!(result.beat_count, 0, "Sub-threshold noise should not produce beats");
    }

    #[test]
    fn test_realtime_push_sample() {
        let data = generate_sawtooth(5, 5.0, -100.0, 1.0, 0.05, 200.0);
        let mut analyzer = NystagmusAnalyzer::new(0.5);
        let mut beats = Vec::new();

        for (t, pos) in &data {
            if let Some(beat) = analyzer.push_sample(*t, *pos) {
                beats.push(beat);
            }
        }

        assert!(beats.len() > 0, "Real-time should detect at least some beats");
        assert!(analyzer.get_beat_count() > 0);
        assert!(analyzer.get_average_spv() > 1.0);
    }

    #[test]
    fn test_realtime_no_double_counting() {
        // 10 latidos reales: el modo en vivo no puede contar mas que eso, y
        // debe coincidir (+-1) con el analisis por lotes.
        let data = generate_sawtooth(10, 5.0, -100.0, 1.0, 0.05, 200.0);
        let mut analyzer = NystagmusAnalyzer::new(0.5);
        let beats: Vec<_> = data.iter().filter_map(|(t, p)| analyzer.push_sample(*t, *p)).collect();
        let batch = NystagmusAnalyzer::analyze_batch(&data, 0.5);

        assert!(beats.len() <= 10, "doble conteo: {} latidos de 10", beats.len());
        assert!(beats.len() >= 8, "se perdieron latidos: {}", beats.len());
        assert!((beats.len() as i64 - batch.beat_count as i64).abs() <= 1,
            "vivo={} lotes={}", beats.len(), batch.beat_count);
        for b in &beats {
            assert!((b.slow_velocity - 5.0).abs() < 1.5, "SPV {:.2}", b.slow_velocity);
            assert_eq!(b.direction, "left");
        }
    }

    #[test]
    fn test_break_continuity_keeps_stats() {
        let data = generate_sawtooth(4, 5.0, -100.0, 1.0, 0.05, 200.0);
        let mut analyzer = NystagmusAnalyzer::new(0.5);
        for (t, p) in &data {
            analyzer.push_sample(*t, *p);
        }
        let n = analyzer.get_beat_count();
        assert!(n > 0);
        analyzer.break_continuity();
        assert_eq!(analyzer.get_beat_count(), n);
        assert!(analyzer.get_deflection_points().is_empty());
    }

    #[test]
    fn test_deflection_points_detected() {
        let data = generate_sawtooth(5, 5.0, -100.0, 1.0, 0.05, 200.0);
        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);

        assert!(result.deflection_points.len() >= 5,
            "Should detect deflection points, got {}", result.deflection_points.len());
    }

    #[test]
    fn test_amplitude_correct() {
        // Slow phase: 5°/s * 1s = 5° amplitude per beat
        let data = generate_sawtooth(5, 5.0, -100.0, 1.0, 0.05, 200.0);
        let result = NystagmusAnalyzer::analyze_batch(&data, 0.5);

        for beat in &result.beats {
            assert!(beat.amplitude > 2.0 && beat.amplitude < 10.0,
                "Beat amplitude should be ~5°, got {:.1}", beat.amplitude);
        }
    }

    // ------------------------------------------------------------------
    // Banco sintetico realista: SPV conocida, fases rapidas con perfil de
    // velocidad en campana (secuencia principal), ruido gaussiano, cuadros
    // perdidos al azar y parpadeos.
    // ------------------------------------------------------------------

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn g(&mut self) -> f64 {
            let (a, b) = (self.u().max(1e-12), self.u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        }
    }

    /// Posicion sin ruido de un nistagmo en sierra: fase lenta a `spv` °/s
    /// durante `t_lenta` s y fase rapida de vuelta con duracion de secuencia
    /// principal (20 ms + 2,5 ms/°) y perfil coseno. Devuelve (posicion,
    /// numero de latidos completos hasta `dur`).
    fn sierra_real(spv: f64, t_lenta: f64) -> (impl Fn(f64) -> f64, f64) {
        let amp = spv.abs() * t_lenta;
        let t_rapida = 0.020 + 0.0025 * amp;
        let per = t_lenta + t_rapida;
        let f = move |t: f64| {
            let ph = t - (t / per).floor() * per;
            let s = spv.signum();
            if ph < t_lenta {
                spv * ph
            } else {
                let u = (ph - t_lenta) / t_rapida;
                s * amp * (1.0 - (1.0 - (std::f64::consts::PI * u).cos()) / 2.0)
            }
        };
        (f, per)
    }

    /// Muestrea `pos` a `fs` Hz durante `dur` s con ruido `sigma`, perdiendo
    /// `perdida` de los cuadros al azar y un parpadeo de 300 ms cada 7 s.
    /// Devuelve las muestras validas (los huecos quedan como saltos de tiempo).
    fn muestrear(pos: &dyn Fn(f64) -> f64, fs: f64, dur: f64, sigma: f64, perdida: f64, semilla: u64) -> Vec<(f64, f64)> {
        let mut r = Rng(semilla);
        let mut v = Vec::new();
        for i in 0..(dur * fs) as usize {
            // Jitter de reloj de camara de +-10 % del periodo.
            let t = (i as f64 + 0.1 * (r.u() - 0.5)) / fs;
            let parpadeo = t % 7.0 > 6.0 && t % 7.0 < 6.3;
            if parpadeo || r.u() < perdida {
                continue;
            }
            v.push((t, pos(t) + sigma * r.g()));
        }
        v
    }

    fn analizar_en_vivo(datos: &[(f64, f64)]) -> Vec<NystagmusBeat> {
        let mut a = NystagmusAnalyzer::new(0.5);
        datos.iter().filter_map(|&(t, x)| a.push_sample(t, x)).collect()
    }

    #[test]
    fn spv_conocida_con_ruido_y_huecos() {
        let dur = 30.0;
        let mut tabla = String::new();
        for fs in [45.0, 120.0, 220.0] {
            let tol = if fs < 60.0 { 0.15 } else { 0.10 };
            for (spv, t_lenta) in [(3.0, 0.6), (8.0, 0.5), (15.0, 0.4), (30.0, 0.3)] {
                for signo in [1.0, -1.0] {
                    let spv = spv * signo;
                    let (pos, per) = sierra_real(spv, t_lenta);
                    let datos = muestrear(&pos, fs, dur, 0.2, 0.05, 0x5eed ^ (fs as u64) ^ ((spv * 10.0) as i64 as u64));
                    let beats = analizar_en_vivo(&datos);
                    // Latidos esperables: los que no tocan un parpadeo (4 en 30 s,
                    // cada uno se lleva a lo mas 2 latidos).
                    let esperados = (dur / per).floor() - 4.0 * 2.0;
                    let n = beats.len() as f64;
                    let media = beats.iter().map(|b| b.slow_velocity).sum::<f64>() / n.max(1.0);
                    tabla += &format!("fs={fs:>3} spv={spv:+5.1} n={n:>3}/{esperados:>3} media={media:+6.2}\n");
                    assert!(n >= 0.9 * esperados, "pocos latidos fs={fs} spv={spv}: {n} de {esperados}\n{tabla}");
                    assert!(n <= (dur / per).ceil(), "latidos de mas fs={fs} spv={spv}: {n}\n{tabla}");
                    assert!((media - spv).abs() <= tol * spv.abs(), "SPV fs={fs} real={spv} medida={media:.2}\n{tabla}");
                    for b in &beats {
                        assert!(b.slow_velocity * spv > 0.0, "fase lenta invertida {b:?}");
                        assert!(b.fast_velocity * spv < 0.0, "fase rapida invertida {b:?}");
                        assert!(b.amplitude >= 0.5);
                        assert!(b.slow_start_time < b.slow_end_time && b.slow_end_time <= b.fast_start_time);
                        assert!(b.fast_start_time <= b.fast_end_time);
                    }
                }
            }
        }
        eprintln!("{tabla}");
    }

    #[test]
    fn sin_latidos_en_fijacion_con_ruido() {
        for fs in [45.0, 120.0, 220.0] {
            let datos = muestrear(&|_| 0.0, fs, 60.0, 0.2, 0.03, 7 + fs as u64);
            let n = analizar_en_vivo(&datos).len();
            assert_eq!(n, 0, "latidos falsos en fijacion a {fs} Hz");
            // Ruido mas fuerte (0,3°): tampoco.
            let datos = muestrear(&|_| 0.0, fs, 60.0, 0.3, 0.05, 11 + fs as u64);
            assert_eq!(analizar_en_vivo(&datos).len(), 0, "latidos falsos con 0,3° a {fs} Hz");
        }
    }

    #[test]
    fn sin_latidos_en_seguimiento_sinusoidal() {
        for fs in [45.0, 120.0, 220.0] {
            for (f, a) in [(0.2, 10.0), (0.4, 10.0), (0.1, 20.0)] {
                let pos = move |t: f64| a * (2.0 * std::f64::consts::PI * f * t).sin();
                let datos = muestrear(&pos, fs, 40.0, 0.2, 0.03, 3 + fs as u64);
                let b = analizar_en_vivo(&datos);
                assert!(b.is_empty(), "latidos falsos en seguimiento {f} Hz ±{a}° a {fs} Hz: {b:?}");
            }
        }
    }

    #[test]
    fn vertical_igual_que_horizontal() {
        // El analizador es por eje: la misma sierra en "vertical" (arriba = +)
        // da la misma SPV; se prueba con otra semilla de ruido.
        let (pos, _) = sierra_real(-8.0, 0.5);
        let datos = muestrear(&pos, 120.0, 30.0, 0.2, 0.03, 99);
        let beats = analizar_en_vivo(&datos);
        assert!(beats.len() >= 45, "{}", beats.len());
        let media = beats.iter().map(|b| b.slow_velocity).sum::<f64>() / beats.len() as f64;
        assert!((media + 8.0).abs() < 0.8, "{media}");
        assert!(beats.iter().all(|b| b.direction == "right"));
    }

    #[test]
    fn vivo_y_lotes_coinciden() {
        let (pos, _) = sierra_real(15.0, 0.4);
        let datos = muestrear(&pos, 120.0, 20.0, 0.2, 0.03, 5);
        let vivo = analizar_en_vivo(&datos);
        let lotes = NystagmusAnalyzer::analyze_batch(&datos, 0.5);
        assert_eq!(vivo.len(), lotes.beat_count);
        for (a, b) in vivo.iter().zip(&lotes.beats) {
            assert_eq!(a.fast_start_time, b.fast_start_time);
            assert_eq!(a.slow_velocity, b.slow_velocity);
        }
    }

    #[test]
    fn umbral_de_amplitud() {
        // Latidos de 0,4° no cuentan con amplitud minima 0,5°.
        let (pos, _) = sierra_real(1.0, 0.4);
        let datos = muestrear(&pos, 120.0, 20.0, 0.0, 0.0, 1);
        assert_eq!(analizar_en_vivo(&datos).len(), 0);
    }

    /// Barrido largo (≈ 3 h de señal): latidos falsos en fijacion y
    /// seguimiento y peor error de SPV en 10 semillas. Correr a mano con
    /// `cargo test -p siev-tracking barrido_semillas -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn barrido_semillas() {
        let mut falsos = 0;
        let mut seg = 0.0;
        for semilla in 100..120u64 {
            for fs in [45.0, 120.0, 220.0] {
                let n = analizar_en_vivo(&muestrear(&|_| 0.0, fs, 60.0, 0.25, 0.05, semilla)).len();
                if n > 0 { eprintln!("fijacion fs {fs}: {n}"); }
                falsos += n;
                seg += 60.0;
                for (f, a) in [(0.2, 10.0), (0.4, 10.0), (0.5, 15.0)] {
                    let pos = move |t: f64| a * (2.0 * std::f64::consts::PI * f * t).sin();
                    let b = analizar_en_vivo(&muestrear(&pos, fs, 40.0, 0.2, 0.05, semilla));
                    for x in &b { eprintln!("seguimiento fs {fs} f {f} a {a}: spv {:.1} salto {:.2} vr {:.0} dur {:.3}", x.slow_velocity, x.amplitude, x.fast_velocity, x.fast_end_time - x.fast_start_time); }
                    falsos += b.len();
                    seg += 40.0;
                }
            }
        }
        eprintln!("falsos={falsos} en {seg} s");
        let mut peor = (0.0f64, 1.0f64);
        for semilla in 200..210u64 {
            for fs in [45.0, 120.0, 220.0] {
                for (spv, tl) in [(2.0, 0.8), (3.0, 0.6), (8.0, 0.5), (15.0, 0.4), (30.0, 0.3), (50.0, 0.25)] {
                    let (pos, per) = sierra_real(spv, tl);
                    let b = analizar_en_vivo(&muestrear(&pos, fs, 30.0, 0.2, 0.05, semilla));
                    let m = b.iter().map(|x| x.slow_velocity).sum::<f64>() / b.len().max(1) as f64;
                    let err = (m - spv).abs() / spv;
                    let frac = b.len() as f64 / ((30.0 / per).floor() - 8.0);
                    if err > peor.0 { peor.0 = err; }
                    if frac < peor.1 { peor.1 = frac; }
                    if err > 0.1 || frac < 0.9 { eprintln!("semilla {semilla} fs {fs} spv {spv}: n {} ({frac:.2}) media {m:.2}", b.len()); }
                }
            }
        }
        eprintln!("peor error {:.3} peor fraccion {:.2}", peor.0, peor.1);
    }
}
