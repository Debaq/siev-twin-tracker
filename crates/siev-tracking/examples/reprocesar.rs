//! Repasa videos crudos (`.mjpeg` exportados de la app) por el pipeline con la
//! configuracion de la app (`~/.config/siev-vng/config.json`, o SIEV_CONFIG) y
//! da el % de cuadros con pupila por ojo, por clip y por segundo.
//!
//!   cargo run --release -p siev-tracking --example reprocesar -- <clip.mjpeg>...
//!
//! Por defecto cada clip parte con un pipeline nuevo. SIEV_CONTINUO=1 los pasa
//! todos seguidos por UN pipeline (como en vivo, donde la captura no se
//! reinicia entre pruebas): si en vivo falla y aqui no, es estado acumulado.
//!
//! Variables: SIEV_CSV=<ruta> (por segundo: clip,segundo,od_pct,oi_pct),
//! SIEV_TRAZAS=<dir> (traza por cuadro de cada clip, sin SIEV_CONTINUO),
//! SIEV_MISMO_EXAMEN=1 (pipeline y procesador nuevos por clip, pero un solo
//! `NativeVideoManager`: como pruebas seguidas de un examen, conserva lo que el manager
//! guarda entre pruebas, p. ej. la ganancia entre ojos de la capa del reflejo),
//! SIEV_FPS (defecto 120), SIEV_IA_CADA (IA cada n cuadros, defecto 1: en vivo
//! el regulador la deja en 1 mientras la carga lo permite), SIEV_FRAMES_DIR=<dir> (guarda la vista previa con
//! zonas y pupila cada SIEV_FRAMES_CADA cuadros de vista previa, defecto 600;
//! o TODOS los cuadros entre SIEV_FRAMES_DESDE y SIEV_FRAMES_HASTA, para ver la cruz gris).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use siev_tracking::bus::{EventBus, TrackEvent};
use siev_tracking::math::processor::EyeProcessor;
use siev_tracking::vng::mejoras::OpcionesDetector;
use siev_tracking::vng::native_video::{NativeVideoManager, ZonaFijaCfg};
use siev_tracking::vng::trace::PgmSequence;

/// Lo mismo que `Config::aplicar` de la app, leyendo el JSON guardado.
fn aplicar(m: &NativeVideoManager, c: &Value) -> String {
    let f = |v: &Value| v.as_f64().unwrap_or_default() as f32;
    let (cam, o, d, ia) = (&c["camara"], &c["ojos"], &c["detector"], &c["ia"]);
    m.set_brightness(cam["brillo"].as_i64().unwrap_or(0) as i32);
    m.set_contrast(f(&cam["contraste"]));
    let umbral = |auto: &str, u: &str| if o[auto].as_bool().unwrap_or(true) { 0 } else { o[u].as_u64().unwrap_or(0) as u8 };
    m.set_thresholds(umbral("auto_od", "umbral_od"), umbral("auto_oi", "umbral_oi"));
    let r = &o["roi_od"];
    m.set_manual_roi_right(f(&r["top"]), f(&r["bottom"]), f(&r["nasal"]), f(&r["temporal"]));
    let r = &o["roi_oi"];
    m.set_manual_roi_left(f(&r["top"]), f(&r["bottom"]), f(&r["nasal"]), f(&r["temporal"]));
    m.set_nose_width(f(&o["franja_nasal"]));
    m.set_eye_height(f(&o["alto_ojo"]));
    m.set_smooth(f(&d["suavizado"]));
    m.set_min_circularity(f(&d["min_circularidad"]));
    m.set_min_area(d["min_area"].as_u64().unwrap_or(0) as u32);
    m.set_max_area_ratio(f(&d["max_area_ratio"]));
    m.set_blink_detection(d["parpadeo"].as_bool().unwrap_or(true));
    m.set_blink_white_ratio(f(&d["parpadeo_blanco"]));
    m.set_lost_tolerance(d["tolerancia_perdida"].as_u64().unwrap_or(0) as u32);
    m.set_velocity_margin_factor(f(&d["margen_velocidad"]));
    m.set_aspect_ratio_min(f(&d["aspecto_min"]));
    m.set_aspect_ratio_max(f(&d["aspecto_max"]));
    let metodo = d["metodo_auto"].as_str().unwrap_or("Region");
    // SIEV_MEJORAS=elipse,refosc,eloff,elref_radio,elcentro (experimentos; sin la variable, lo de la config).
    // SIEV_EL_RATIO y SIEV_EL_TOL como en nistagmo_pgm.
    let mej = std::env::var("SIEV_MEJORAS").unwrap_or_default();
    let fenv = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let opciones = OpcionesDetector {
        quitar_reflejos: d["quitar_reflejos"].as_bool().unwrap_or(false),
        umbral_valle: metodo == "Valle",
        umbral_semilla: metodo != "Percentil",
        elipse: mej.contains("elipse"),
        reflejo_oscuro: mej.contains("refosc") || d["reflejo_oscuro"].as_bool().unwrap_or(false),
        elipse_offset: mej.contains("eloff"),
        elipse_ref_radio: mej.contains("elref_radio"),
        elipse_solo_centro: mej.contains("elcentro"),
        elipse_primer_borde: mej.contains("elprimer"),
        juez_sin_cadena: mej.contains("juezsc"),
        juez_cerca: mej.contains("juezcerca"),
        // 0,9 como la app (config.rs); SIEV_SEM_MESETA=0 da el umbral de antes.
        semilla_meseta: std::env::var("SIEV_SEM_MESETA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.9),
        veto_ia: std::env::var("SIEV_VETO_IA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        mapa_recorrido: mej.contains("mapa"),
        reflejo_relativo: mej.contains("reflejo") || d["reflejo_relativo"].as_bool().unwrap_or(false),
        tamano_siempre: mej.contains("tamsiempre"),
        inscrito: mej.contains("inscrito"),
        inscrito_centro: mej.contains("inscentro"),
        piso_umbral: std::env::var("SIEV_PISO").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        umbral_fijo_cuadros: std::env::var("SIEV_UMBRAL_FIJO").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        juez_soltar: std::env::var("SIEV_JUEZ_SOLTAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_suave: mej.contains("elsuave"),
        elipse_radio_max: std::env::var("SIEV_EL_RADIO_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        elipse_contraste_min: std::env::var("SIEV_EL_CONTRASTE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        elipse_ratio_min: fenv("SIEV_EL_RATIO"),
        elipse_tam_tol: fenv("SIEV_EL_TOL"),
        // SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_CAMBIO=0.04 (con elipse,eloff,refosc y SIEV_EL_RATIO=0.5): borde por rayos.
        elipse_rayos: std::env::var("SIEV_EL_RAYOS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_iter: std::env::var("SIEV_EL_ITER").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        elipse_cambio_max: std::env::var("SIEV_EL_CAMBIO").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
        ..Default::default()
    };
    // `borde_elipse` de la config (por defecto desde la revision 2 del detector); SIEV_MEJORAS manda si viene.
    let borde = mej.is_empty() && d["borde_elipse"].as_bool().unwrap_or(false);
    m.set_detector_options(if borde { opciones.con_borde_elipse() } else { opciones });
    // SIEV_ZF_SIN=oscuro,radio apaga filtros de la zona fija (experimentos).
    let mut zf = ZonaFijaCfg::default().con_filtros_fp();
    let sin = std::env::var("SIEV_ZF_SIN").unwrap_or_default();
    if sin.contains("oscuro") { zf.fp_oscuro = 0.0; }
    if sin.contains("radio") { zf.fp_radio_siempre = false; }
    m.set_zona_fija_cfg(zf);
    m.set_zona_fija(d["zona_fija"].as_bool().unwrap_or(false));
    let modelo = ia["modelo"].as_str().unwrap_or("").to_string();
    m.set_usar_ia(ia["usar"].as_bool().unwrap_or(false) && !modelo.is_empty());
    m.set_ia_margin(f(&ia["margen"]));
    m.set_ia_closed_eye_judge(ia["juez"].as_bool().unwrap_or(true));
    if modelo.is_empty() { "/nonexistent/sin-ia".into() } else { modelo }
}

/// Corre los clips seguidos por un pipeline nuevo; devuelve, por cuadro,
/// (con pupila OD, con pupila OI).
fn correr(clips: &[PathBuf], cfg: &Value, fps: f64, compartido: Option<&(Arc<NativeVideoManager>, siev_tracking::bus::BusReceiver, Arc<Mutex<EyeProcessor>>)>) -> (Vec<usize>, Vec<[bool; 2]>) {
    let (seq, por_clip) = PgmSequence::open_mjpegs(clips, fps).expect("clips ilegibles");
    let n = seq.len();
    let propio;
    let (nv, rx) = match compartido {
        Some((nv, rx, proc_)) => {
            // el procesador (centro, filtros) parte de cero como en un pipeline nuevo
            *proc_.lock().unwrap() = EyeProcessor::new();
            (nv.clone(), rx)
        }
        None => {
            let (bus, rx) = EventBus::new_with_capacity(4096);
            let nv = NativeVideoManager::new(Arc::new(bus), Arc::new(Mutex::new(EyeProcessor::new())), Arc::new(Mutex::new(None)));
            propio = rx;
            (Arc::new(nv), &propio)
        }
    };
    let modelo = aplicar(&nv, cfg);
    nv.set_ia_cada(std::env::var("SIEV_IA_CADA").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
    let dir_cuadros = std::env::var("SIEV_FRAMES_DIR").ok();
    let cada: usize = std::env::var("SIEV_FRAMES_CADA").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    if let Some(d) = &dir_cuadros {
        std::fs::create_dir_all(d).expect("no se pudo crear el directorio");
        nv.set_capas(true, true);
        if std::env::var_os("SIEV_FRAMES_DESDE").is_some() {
            nv.set_preview_every_frame(true);
        }
        nv.set_show_debug(std::env::var_os("SIEV_MASCARAS").is_some());
    }
    let prefijo = clips[0].file_stem().unwrap_or_default().to_string_lossy().to_string();
    let mut vistas = 0usize;
    let traza = std::env::temp_dir().join(format!("siev_reprocesar_{}.jsonl", std::process::id()));
    let corrida = {
        let (nv, traza) = (nv.clone(), traza.clone());
        std::thread::spawn(move || nv.run_pgm_sequence(seq, traza, modelo).expect("corrida fallida"))
    };
    let mut hay = vec![[false; 2]; n];
    let t0 = 1_700_000_000.0;
    let mut atender = |ev: TrackEvent| {
        if let TrackEvent::EyeData(d) = ev {
            let i = ((d.timestamp - t0) * fps).round() as usize;
            if let Some(h) = hay.get_mut(i) {
                *h = [d.raw_right.is_some(), d.raw_left.is_some()];
            }
        }
    };
    while !corrida.is_finished() {
        while let Ok(f) = rx.frames.try_recv() {
            if let Some(d) = &dir_cuadros {
                let (desde, hasta): (usize, usize) = (
                    std::env::var("SIEV_FRAMES_DESDE").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
                    std::env::var("SIEV_FRAMES_HASTA").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                );
                if (vistas >= desde && vistas <= hasta) || (desde == usize::MAX && vistas % cada == 0) {
                    let _ = f.save(format!("{d}/{prefijo}_{vistas:06}.png"));
                }
            }
            vistas += 1;
        }
        match rx.events.recv_timeout(std::time::Duration::from_millis(20)) {
            Ok(ev) => atender(ev),
            Err(_) => continue,
        }
    }
    corrida.join().unwrap();
    while let Ok(ev) = rx.events.try_recv() {
        atender(ev);
    }
    // SIEV_TRAZAS=<dir>: guarda la traza por cuadro (raw_x/y/radius en px de la
    // imagen combinada de ojos) como <dir>/<examen>_<prueba>.jsonl.
    match std::env::var("SIEV_TRAZAS") {
        Ok(d) => {
            let c = &clips[0];
            let carpeta = c.parent().and_then(|p| p.file_name()).map(|p| format!("{}_", p.to_string_lossy())).unwrap_or_default();
            std::fs::create_dir_all(&d).expect("no se pudo crear SIEV_TRAZAS");
            let dest = PathBuf::from(d).join(format!("{carpeta}{}.jsonl", c.file_stem().unwrap_or_default().to_string_lossy()));
            if std::fs::rename(&traza, &dest).is_err() {
                std::fs::copy(&traza, &dest).expect("no se pudo guardar la traza");
                let _ = std::fs::remove_file(&traza);
            }
        }
        Err(_) => {
            let _ = std::fs::remove_file(traza);
        }
    }
    (por_clip, hay)
}

fn pct(v: &[[bool; 2]], k: usize) -> f64 {
    100.0 * v.iter().filter(|h| h[k]).count() as f64 / v.len().max(1) as f64
}

fn main() {
    let clips: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    assert!(!clips.is_empty(), "uso: reprocesar <clip.mjpeg>...");
    let ruta_cfg = std::env::var("SIEV_CONFIG").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap()).join(".config/siev-vng/config.json")
    });
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&ruta_cfg).expect("config ilegible")).expect("config no es JSON");
    let fps: f64 = std::env::var("SIEV_FPS").ok().and_then(|v| v.parse().ok()).unwrap_or(120.0);
    let continuo = std::env::var("SIEV_CONTINUO").is_ok_and(|v| v != "0");

    // (clip, cuadros con/sin pupila)
    let mut resultados: Vec<(PathBuf, Vec<[bool; 2]>)> = Vec::new();
    let inicio = std::time::Instant::now();
    if continuo {
        let (por_clip, hay) = correr(&clips, &cfg, fps, None);
        let mut i = 0;
        for (c, k) in clips.iter().zip(por_clip) {
            resultados.push((c.clone(), hay[i..i + k].to_vec()));
            i += k;
        }
    } else {
        let compartido = std::env::var("SIEV_MISMO_EXAMEN").is_ok_and(|v| v != "0").then(|| {
            let (bus, rx) = EventBus::new_with_capacity(4096);
            let proc_ = Arc::new(Mutex::new(EyeProcessor::new()));
            (Arc::new(NativeVideoManager::new(Arc::new(bus), proc_.clone(), Arc::new(Mutex::new(None)))), rx, proc_)
        });
        for c in &clips {
            let (_, hay) = correr(std::slice::from_ref(c), &cfg, fps, compartido.as_ref());
            resultados.push((c.clone(), hay));
        }
    }
    eprintln!("{:.0} s de proceso, modo {}", inicio.elapsed().as_secs_f64(), if continuo { "continuo" } else { "pipeline nuevo por clip" });

    let mut csv = std::env::var("SIEV_CSV").ok().map(|r| {
        let mut f = std::io::BufWriter::new(std::fs::File::create(r).expect("no se pudo crear el CSV"));
        use std::io::Write;
        writeln!(f, "clip,segundo,od_pct,oi_pct").unwrap();
        f
    });
    println!("{:<32} {:>7} {:>6} {:>6}   OI por decimo del clip", "clip", "cuadros", "OD %", "OI %");
    for (c, hay) in &resultados {
        // examen/prueba: en un dataset los nombres de prueba se repiten entre examenes.
        let carpeta = c.parent().and_then(|p| p.file_name()).map(|p| format!("{}/", p.to_string_lossy())).unwrap_or_default();
        let nombre = format!("{carpeta}{}", c.file_stem().unwrap_or_default().to_string_lossy());
        let decimos: Vec<String> = hay.chunks(hay.len().div_ceil(10).max(1)).map(|t| format!("{:3.0}", pct(t, 1))).collect();
        println!("{:<32} {:>7} {:>6.1} {:>6.1}   {}", nombre, hay.len(), pct(hay, 0), pct(hay, 1), decimos.join(" "));
        if let Some(f) = &mut csv {
            use std::io::Write;
            for (s, t) in hay.chunks(fps as usize).enumerate() {
                writeln!(f, "{nombre},{s},{:.1},{:.1}", pct(t, 0), pct(t, 1)).unwrap();
            }
        }
    }
}
