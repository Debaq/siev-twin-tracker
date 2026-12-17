//! Corre una secuencia PGM por el pipeline real y resume el nistagmo detectado.
//!
//!   cargo run --release -p siev-tracking --example nistagmo_pgm -- <carpeta> [umbral_od umbral_oi] [amp_min]
//!
//! Defaults: fixtures/seq_eyes_800, umbrales 47 57 (los de la regresion), amplitud 0.5.
//!
//! Variables opcionales:
//!   SIEV_IA=<modelo.onnx>   activa el anclaje por IA
//!   SIEV_FRAME_OUT=<png>      guarda el ultimo cuadro de vista previa (con cajas)
//!   SIEV_MEJORAS=reflejos,valle,semilla  activa las mejoras del detector
//!   SIEV_ZONA_FIJA=1          zona fija por paciente (requiere SIEV_IA)
//!   <dir> puede ser un clip .mjpeg (mide tambien la decodificacion)
//!   SIEV_DEPURACION=1         detalle del detector por segundo ([PERF-DET] en stdout)
//!   SIEV_IA_MARGEN=0.3        margen de la caja de iris (fraccion del diametro)
//!   SIEV_FRAMES_DIR=<dir>     guarda ~12 cuadros de vista previa repartidos
//!   SIEV_GEOM_APP=1           geometria de la app para cuadros crudos de camara
//!   SIEV_VOLCAR=<csv>         vuelca por cuadro: indice, px crudos OD (x,y) y OI (x,y)
//!                             (vacio = sin pupila); para analizar con los tiempos reales

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use siev_tracking::bus::{EventBus, TrackEvent};
use siev_tracking::math::processor::EyeProcessor;
use siev_tracking::vng::live::{Eje, LiveNystagmus, Ojo};
use siev_tracking::vng::native_video::NativeVideoManager;
use siev_tracking::vng::trace::PgmSequence;

fn main() {
    siev_tracking::vng::native_video::set_detalle_detector(std::env::var_os("SIEV_DEPURACION").is_some());
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(a.first().cloned().unwrap_or_else(|| "fixtures/seq_eyes_800".into()));
    let thr_r: u8 = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(47);
    let thr_l: u8 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(57);
    let amp: f64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(0.5);

    // Un archivo .mjpeg (cuadros de la camara tal cual) pasa por la misma
    // decodificacion que en vivo: mide el cuadro completo.
    let seq = if dir.extension().is_some_and(|e| e == "mjpeg") {
        PgmSequence::open_mjpeg(&dir, 120.0).expect("clip MJPEG ilegible")
    } else {
        PgmSequence::open(&dir, 200.0).expect("secuencia PGM ilegible")
    };
    let n = seq.len();
    let (bus, rx) = EventBus::new_with_capacity(n * 2 + 16);
    let nv = NativeVideoManager::new(Arc::new(bus), Arc::new(Mutex::new(EyeProcessor::new())), Arc::new(Mutex::new(None)));
    if std::env::var_os("SIEV_GEOM_APP").is_some() {
        // Cuadros crudos de camara: la geometria por defecto de la app (siev.db).
        nv.set_nose_width(0.25);
        nv.set_eye_height(0.25);
        nv.set_manual_roi_right(0.19, 0.67, 0.91, 0.16);
        nv.set_manual_roi_left(0.17, 0.68, 0.14, 0.86);
    } else {
        // Mismos parametros geometricos que la prueba de regresion (fuente = cuadro combinado).
        nv.set_nose_width(0.0);
        nv.set_eye_height(0.5);
        nv.set_manual_roi_right(0.1, 0.9, 0.9, 0.1);
        nv.set_manual_roi_left(0.1, 0.9, 0.1, 0.9);
    }
    nv.set_thresholds(thr_r, thr_l);

    // SIEV_MEJORAS=reflejos,valle
    let mej = std::env::var("SIEV_MEJORAS").unwrap_or_default();
    nv.set_detector_options(siev_tracking::vng::mejoras::OpcionesDetector {
        quitar_reflejos: mej.contains("reflejos"),
        reflejo_oscuro: mej.contains("refosc"),
        umbral_valle: mej.contains("valle"),
        umbral_semilla: mej.contains("semilla"),
        elipse: mej.contains("elipse"),
        elipse_ref_radio: mej.contains("elref_radio"),
        elipse_offset: mej.contains("eloff"),
        elipse_ratio_min: std::env::var("SIEV_EL_RATIO").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        elipse_tam_tol: std::env::var("SIEV_EL_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        glints: mej.contains("glints"),
        elipse_solo_centro: mej.contains("elcentro"),
        elipse_primer_borde: mej.contains("elprimer"),
        juez_sin_cadena: mej.contains("juezsc"),
        juez_cerca: mej.contains("juezcerca"),
        semilla_meseta: std::env::var("SIEV_SEM_MESETA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        veto_ia: std::env::var("SIEV_VETO_IA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        mapa_recorrido: mej.contains("mapa"),
        // Solo si se pide con su nombre: antes "reflejos" lo encendia por coincidencia de texto y la
        // medida congelada corrio con el; no toca los centros evaluados y cuesta ~0,13 ms (17-12-2026).
        reflejo_relativo: mej.split(',').any(|m| m.trim() == "reflejo_rel"),
        tamano_siempre: mej.contains("tamsiempre"),
        inscrito: mej.contains("inscrito"),
        inscrito_centro: mej.contains("inscentro"),
        piso_umbral: std::env::var("SIEV_PISO").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        umbral_fijo_cuadros: std::env::var("SIEV_UMBRAL_FIJO").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        juez_soltar: std::env::var("SIEV_JUEZ_SOLTAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_suave: mej.contains("elsuave"),
        elipse_radio_max: std::env::var("SIEV_EL_RADIO_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        elipse_contraste_min: std::env::var("SIEV_EL_CONTRASTE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        // SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_CAMBIO=0.04 (con elipse,eloff,refosc y SIEV_EL_RATIO=0.5): borde por rayos.
        elipse_rayos: std::env::var("SIEV_EL_RAYOS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_iter: std::env::var("SIEV_EL_ITER").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_cambio_max: std::env::var("SIEV_EL_CAMBIO").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
    });

    nv.set_ia_closed_eye_judge(std::env::var("SIEV_JUEZ").map(|v| v != "0").unwrap_or(true));
    // SIEV_IA_CADA=N: la red corre cada N cuadros (por defecto 10 en secuencias).
    if let Some(n) = std::env::var("SIEV_IA_CADA").ok().and_then(|v| v.parse().ok()) {
        nv.set_ia_cada(n);
    }
    if let Some(m) = std::env::var("SIEV_IA_MARGEN").ok().and_then(|v| v.parse().ok()) {
        nv.set_ia_margin(m);
    }

    // SIEV_ZONA_FIJA=1: la IA solo ubica el iris al inicio; despues, matematicas en la zona fija.
    nv.set_zona_fija(std::env::var("SIEV_ZONA_FIJA").map(|v| v != "0" && !v.is_empty()).unwrap_or(false));
    {
        let mut c = siev_tracking::vng::native_video::ZonaFijaCfg::default();
        let f = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(v) = f("SIEV_ZF_H") { c.alcance_h_deg = v; }
        if let Some(v) = f("SIEV_ZF_V") { c.alcance_v_deg = v; }
        if let Some(v) = f("SIEV_ZF_K") { c.k_estable = v as usize; }
        if let Some(v) = f("SIEV_ZF_SIN_PUPILA") { c.seg_sin_pupila = v as f64; }
        if let Some(v) = f("SIEV_ZF_BORDE") { c.seg_borde = v as f64; }
        c.juez_ia = std::env::var("SIEV_ZF_JUEZ").map(|v| v == "1").unwrap_or(false);
        // SIEV_ZF_FP=adq,contraste,radio,oscuro,salto (filtros de falsos positivos)
        let fp = std::env::var("SIEV_ZF_FP").unwrap_or_default();
        let tiene = |k: &str| fp.split(',').any(|x| x == k);
        if tiene("adq") { c.fp_contraste_adq = f("SIEV_ZF_ADQ").unwrap_or(2.0); }
        if tiene("contraste") { c.fp_contraste = f("SIEV_ZF_CONTRASTE").unwrap_or(1.6); }
        c.fp_radio = tiene("radio");
        if tiene("oscuro") { c.fp_oscuro = f("SIEV_ZF_OSCURO").unwrap_or(0.6); }
        c.fp_salto = tiene("salto");
        c.fp_radio_siempre = tiene("radio_siempre");
        if let Some(v) = f("SIEV_ZF_RMIN") { c.fp_radio_min = v; }
        if let Some(v) = f("SIEV_ZF_RMAX") { c.fp_radio_max = v; }
        if tiene("mejor") { c = c.con_filtros_fp(); }
        nv.set_zona_fija_cfg(c);
    }

    let modelo = std::env::var("SIEV_IA").ok();
    if modelo.is_some() {
        nv.set_usar_ia(true);
    }
    let modelo = modelo.unwrap_or_else(|| "/nonexistent/sin-ia".into());

    let trace = std::env::temp_dir().join(format!("siev_nistagmo_pgm_{}.jsonl", std::process::id()));
    let nv = Arc::new(nv);
    let corrida = {
        let nv = nv.clone();
        std::thread::spawn(move || nv.run_pgm_sequence(seq, trace, modelo).expect("corrida fallida"))
    };
    // Drenar cuadros de vista previa mientras corre; quedarse con uno de la mitad.
    let mut cuadros = Vec::new();
    while !corrida.is_finished() {
        if let Ok(f) = rx.frames.recv_timeout(std::time::Duration::from_millis(50)) {
            cuadros.push(f);
        }
    }
    corrida.join().unwrap();
    if let Ok(dir) = std::env::var("SIEV_FRAMES_DIR") {
        // Muestra pareja de cuadros de vista previa a lo largo de la secuencia.
        std::fs::create_dir_all(&dir).expect("no se pudo crear el directorio");
        let paso = (cuadros.len() / 12).max(1);
        for (i, f) in cuadros.iter().step_by(paso).enumerate() {
            f.save(format!("{dir}/{i:02}.png")).expect("no se pudo guardar el cuadro");
        }
        println!("{} cuadros de muestra en {dir}", cuadros.len().div_ceil(paso));
    }
    if let (Ok(ruta), Some(f)) = (std::env::var("SIEV_FRAME_OUT"), cuadros.get(cuadros.len() / 2)) {
        f.save(&ruta).expect("no se pudo guardar el cuadro");
        println!("cuadro guardado en {ruta} ({} capturados)", cuadros.len());
    }

    let mut live = LiveNystagmus::new(amp);
    live.ventana_s = n as f64 / 200.0;
    let (mut t0, mut muestras, mut con_od, mut con_oi) = (None, 0, 0, 0);
    let mut volcado = std::env::var("SIEV_VOLCAR").ok().map(|r| {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(r).expect("no se pudo crear el volcado"));
        writeln!(f, "cuadro,od_x,od_y,oi_x,oi_y").unwrap();
        f
    });
    let (mut t_vol0, dt_nominal) = (None, 1.0 / 120.0);
    while let Ok(ev) = rx.events.try_recv() {
        if let TrackEvent::EyeData(d) = ev {
            if let Some(f) = &mut volcado {
                use std::io::Write;
                // Timestamps sinteticos equiespaciados: el indice de cuadro sale de ahi.
                let i = ((d.timestamp - *t_vol0.get_or_insert(d.timestamp)) / dt_nominal).round() as i64;
                let c = |p: Option<[f64; 2]>, k: usize| p.map(|v| v[k].to_string()).unwrap_or_default();
                writeln!(f, "{i},{},{},{},{}", c(d.raw_right, 0), c(d.raw_right, 1), c(d.raw_left, 0), c(d.raw_left, 1)).unwrap();
            }
            if !d.is_calibrated {
                continue;
            }
            let t = d.timestamp - *t0.get_or_insert(d.timestamp);
            muestras += 1;
            con_od += d.right.is_some() as usize;
            con_oi += d.left.is_some() as usize;
            live.push(t, d.right, d.left);
        }
    }
    println!("{n} cuadros, {muestras} muestras analizadas (OD {con_od}, OI {con_oi} con pupila), amp min {amp} px");
    for ojo in Ojo::TODOS {
        for eje in Eje::TODOS {
            let r = live.resumen(ojo, eje);
            println!(
                "{} {}: {:3} latidos  {:.2} Hz  |SPV| {:6.1} px/s  dir {}",
                ojo.nombre(), eje.nombre(), r.latidos_total, r.frecuencia_hz, r.spv_abs, r.direccion.unwrap_or("—")
            );
        }
    }
}
