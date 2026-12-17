//! Corre el pipeline con la camara real unos segundos, sin interfaz, para
//! medir en vivo (fps, carga, ms por etapa: lineas [PERF] cada 1 s).
//!
//! uso: cargo run --profile banco --example vivo -- [indice] [ancho] [alto] [fps] [segundos]
//!   por defecto: 2 960 540 120 10
//! SIEV_IA=<modelo .bin> activa la IA (si no, solo matematicas).
//! Configuracion parecida a la de la app: geometria por defecto, umbral
//! automatico (semilla), quitar reflejos, zona fija con filtros de ojo cerrado.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use siev_tracking::bus::EventBus;
use siev_tracking::math::processor::EyeProcessor;
use siev_tracking::vng::mejoras::OpcionesDetector;
use siev_tracking::vng::native_video::{NativeVideoManager, ZonaFijaCfg};

fn main() {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|v| v.parse().ok()).collect();
    let arg = |i: usize, d: u32| a.get(i).copied().unwrap_or(d);
    let (cam, ancho, alto, fps, seg) = (arg(0, 2), arg(1, 960), arg(2, 540), arg(3, 120), arg(4, 10));

    let (bus, rx) = EventBus::new();
    let nv = NativeVideoManager::new(Arc::new(bus), Arc::new(Mutex::new(EyeProcessor::new())), Arc::new(Mutex::new(None)));
    nv.set_nose_width(0.25);
    nv.set_eye_height(0.25);
    nv.set_manual_roi_right(0.19, 0.67, 0.91, 0.16);
    nv.set_manual_roi_left(0.17, 0.68, 0.14, 0.86);
    nv.set_thresholds(0, 0);
    nv.set_detector_options(OpcionesDetector { quitar_reflejos: true, umbral_semilla: true, ..Default::default() });
    nv.set_zona_fija_cfg(ZonaFijaCfg::default().con_filtros_fp());
    let modelo = std::env::var("SIEV_IA").unwrap_or_default();
    nv.set_usar_ia(!modelo.is_empty());
    nv.set_zona_fija(!modelo.is_empty());

    // Vaciar el bus en otro hilo, como la interfaz.
    let corriendo = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let c2 = corriendo.clone();
    let vaciar = std::thread::spawn(move || {
        while c2.load(std::sync::atomic::Ordering::Relaxed) {
            while rx.events.try_recv().is_ok() {}
            while rx.frames.try_recv().is_ok() {}
            std::thread::sleep(Duration::from_millis(10));
        }
    });

    nv.start_capture(cam, ancho, alto, fps, modelo).expect("no se pudo iniciar la captura");
    std::thread::sleep(Duration::from_secs(seg as u64));
    nv.stop_capture();
    // El hilo de captura debe terminar (camara suelta) poco despues de detener.
    let t = Instant::now();
    std::thread::sleep(Duration::from_millis(500));
    let r = nv.rendimiento();
    println!("[VIVO] ultimo rendimiento: fps {:.1} carga {:.0} % ia_cada {}", r.fps, r.carga * 100.0, r.ia_cada);
    corriendo.store(false, std::sync::atomic::Ordering::Relaxed);
    let _ = vaciar.join();
    // Reabrir la misma camara confirma que el hilo anterior la solto.
    let (bus2, _rx2) = EventBus::new();
    let nv2 = NativeVideoManager::new(Arc::new(bus2), Arc::new(Mutex::new(EyeProcessor::new())), Arc::new(Mutex::new(None)));
    nv2.start_capture(cam, ancho, alto, fps, String::new()).expect("no se pudo reabrir");
    std::thread::sleep(Duration::from_secs(2));
    let r2 = nv2.rendimiento();
    nv2.stop_capture();
    std::thread::sleep(Duration::from_millis(500));
    println!("[VIVO] reapertura tras {:.1} s: fps {:.1}", t.elapsed().as_secs_f32(), r2.fps);
}
