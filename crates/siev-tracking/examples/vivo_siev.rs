//! SIEV en vivo con la mascara: el pipeline de la app con la configuracion congelada del paper
//! (commit 59d0a4e: red r06a en cada cuadro, juez de ojo cerrado, umbral por semilla con meseta
//! 0,9, reflejos, borde por elipse con solo el centro), la vista y una grabacion opcional.
//! Gemelo de `tools/comparacion/vivo_pure.cpp` (PuReST en vivo).
//!
//!   cargo run --release -p siev-tracking --example vivo_siev -- [/dev/videoN] [carpeta_salida]
//!   o tools/comparacion/vivo_siev.sh
//!
//! Sin dispositivo busca la camara de la mascara ("GS CAM"). Pide MJPEG 960x540 a 120 cuadros/s.
//! SIEV_IA=<modelo.bin> cambia la red (por defecto model/siev_ojo_r06a.bin).
//! Teclas en la terminal: g = grabar / parar, f = foto de la vista, q = salir. La vista se muestra con ffplay.
//! Grabacion: <base>.mjpeg (JPEG tal como los manda la camara, todos los cuadros), <base>.tiempos
//! (instante de cada cuadro del video, en orden) y <base>.csv
//! (t_s,od_x,od_y,oi_x,oi_y en px de la imagen completa 960x540, vacio = sin marca), una fila por cuadro.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use siev_tracking::bus::{EventBus, TrackEvent};
use siev_tracking::math::processor::EyeProcessor;
use siev_tracking::vng::mejoras::OpcionesDetector;
use siev_tracking::vng::native_video::{NativeVideoManager, SalidaVideo};

/// Indice N de /dev/videoN de la mascara (interfaz de captura, no la de metadatos).
fn buscar_mascara() -> Option<u32> {
    let mut v: Vec<u32> = std::fs::read_dir("/sys/class/video4linux").ok()?.flatten().filter_map(|e| {
        let nombre = std::fs::read_to_string(e.path().join("name")).unwrap_or_default();
        let indice = std::fs::read_to_string(e.path().join("index")).unwrap_or_default();
        (nombre.contains("GS CAM") && indice.trim() == "0")
            .then(|| e.file_name().to_string_lossy().trim_start_matches("video").parse().ok())
            .flatten()
    }).collect();
    v.sort();
    v.first().copied()
}

fn ahora() -> String {
    chrono::Local::now().format("%Y%m%d_%H%M%S").to_string()
}

/// Terminal sin eco ni espera de Enter; se restaura al salir.
struct Terminal;
impl Terminal {
    fn crudo() -> Self {
        let _ = Command::new("stty").args(["-icanon", "-echo", "min", "1"]).stdin(Stdio::inherit()).stderr(Stdio::null()).status();
        Terminal
    }
}
impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = Command::new("stty").args(["icanon", "echo"]).stdin(Stdio::inherit()).stderr(Stdio::null()).status();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cam = match a.first().filter(|s| !s.is_empty()) {
        Some(d) => d.trim_start_matches("/dev/video").parse().expect("dispositivo: /dev/videoN"),
        None => match buscar_mascara() {
            Some(n) => n,
            None => {
                eprintln!("no encuentro la mascara (\"GS CAM\"). Conectala o pasa el dispositivo: vivo_siev /dev/videoN");
                std::process::exit(1);
            }
        },
    };
    let salida = PathBuf::from(a.get(1).cloned().unwrap_or_else(|| "capturas_siev".into()));
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let modelo = std::env::var("SIEV_IA")
        .unwrap_or_else(|_| repo.join("model/siev_ojo_r06a.bin").to_string_lossy().into_owned());
    if !std::path::Path::new(&modelo).exists() {
        eprintln!("no encuentro la red: {modelo} (SIEV_IA=<modelo.bin>)");
        std::process::exit(1);
    }

    // --- pipeline con la configuracion de la medida (tools/comparacion/correr_final_mark1.sh) ---
    let (bus, rx) = EventBus::new_with_capacity(8192);
    let nv = NativeVideoManager::new(Arc::new(bus), Arc::new(Mutex::new(EyeProcessor::new())), Arc::new(Mutex::new(None)));
    nv.set_nose_width(0.25);
    nv.set_eye_height(0.25);
    nv.set_manual_roi_right(0.19, 0.67, 0.91, 0.16);
    nv.set_manual_roi_left(0.17, 0.68, 0.14, 0.86);
    nv.set_thresholds(0, 0);
    nv.set_detector_options(
        OpcionesDetector {
            quitar_reflejos: true,
            reflejo_oscuro: true,
            umbral_semilla: true,
            semilla_meseta: 0.9,
            ..Default::default()
        }
        .con_borde_elipse(),
    );
    nv.set_ia_closed_eye_judge(true);
    nv.set_usar_ia(true);
    nv.set_ia_cada(1);
    nv.set_zona_fija(false);
    nv.set_capas(true, true);
    let nv = Arc::new(nv);

    // --- teclas ---
    let _term = Terminal::crudo();
    let (tx_tecla, rx_tecla) = mpsc::channel::<u8>();
    std::thread::spawn(move || {
        let mut b = [0u8; 1];
        while std::io::stdin().read(&mut b).map(|n| n == 1).unwrap_or(false) {
            if tx_tecla.send(b[0]).is_err() {
                break;
            }
        }
    });

    // --- vista: el cuadro de vista previa de la app (con zonas y pupila) a ffplay ---
    let fin = Arc::new(AtomicBool::new(false));
    let ventana_cerrada = Arc::new(AtomicBool::new(false));
    let ultima: Arc<Mutex<Option<image::RgbImage>>> = Arc::new(Mutex::new(None));
    let vista = {
        let (fin, cerrada, ultima) = (fin.clone(), ventana_cerrada.clone(), ultima.clone());
        let frames = rx.frames;
        std::thread::spawn(move || {
            let mut ffplay: Option<std::process::Child> = None;
            while !fin.load(Ordering::Relaxed) {
                let Ok(img) = frames.recv_timeout(Duration::from_millis(100)) else { continue };
                if ffplay.is_none() {
                    ffplay = Command::new("ffplay")
                        .args(["-loglevel", "error", "-window_title", "SIEV en vivo", "-f", "rawvideo", "-pixel_format", "rgb24",
                               "-video_size", &format!("{}x{}", img.width(), img.height()), "-framerate", "30",
                               "-fflags", "nobuffer", "-autoexit", "-i", "-"])
                        .stdin(Stdio::piped()).stderr(Stdio::null()).spawn().ok();
                }
                let Some(p) = ffplay.as_mut() else { cerrada.store(true, Ordering::Relaxed); break };
                let fallo = p.stdin.as_mut().map(|s| s.write_all(img.as_raw()).is_err()).unwrap_or(true);
                *ultima.lock().unwrap() = Some(img);
                if fallo {
                    cerrada.store(true, Ordering::Relaxed);
                    break;
                }
            }
            if let Some(mut p) = ffplay {
                drop(p.stdin.take());
                let _ = p.wait();
            }
        })
    };

    // MODO=640x400@210 pide otro modo a la camara (por defecto el de la medida, 960x540@120)
    let (mw, mh, mf) = std::env::var("MODO").ok().and_then(|m| {
        let (wh, f) = m.split_once('@')?;
        let (w, h) = wh.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?, f.parse().ok()?))
    }).unwrap_or((960u32, 540u32, 120u32));
    nv.start_capture(cam, mw, mh, mf, modelo.clone()).expect("no se pudo abrir la camara");
    eprintln!("modo pedido {mw}x{mh}@{mf}");
    eprintln!("/dev/video{cam}: SIEV en vivo (red {})", PathBuf::from(&modelo).file_name().unwrap().to_string_lossy());
    eprintln!("teclas en esta terminal: g = grabar / parar, f = foto, q = salir");

    // Offsets de la imagen combinada a la imagen completa (geometria de la app): como evaluar_mark1.py.
    // (medidos a 960x540; a otro tamaño se escalan)
    let (ex, ey) = (mw as f64 / 960.0, mh as f64 / 540.0);
    let off_od: [f64; 2] = [0.0, 54.0 * ey];
    let off_oi: [f64; 2] = [240.0 * ex, 54.0 * ey];
    let mut csv: Option<std::io::BufWriter<std::fs::File>> = None;
    let mut escritor: Option<std::thread::JoinHandle<u64>> = None;
    let mut base = PathBuf::new();
    let (mut n_seg, mut od_seg, mut oi_seg) = (0u32, 0u32, 0u32);
    let (mut ng, mut od_g, mut oi_g, mut t_g0) = (0u64, 0u64, 0u64, Instant::now());
    let mut t_seg = Instant::now();

    'principal: loop {
        while let Ok(ev) = rx.events.try_recv() {
            let TrackEvent::EyeData(d) = ev else { continue };
            n_seg += 1;
            od_seg += d.raw_right.is_some() as u32;
            oi_seg += d.raw_left.is_some() as u32;
            if let Some(w) = csv.as_mut() {
                // el pipeline entrega y invertida (hacia arriba); aqui se vuelve a px de imagen (hacia abajo)
                let c = |p: Option<[f64; 2]>, o: [f64; 2]| p.map(|p| format!("{:.3},{:.3}", p[0] + o[0], -p[1] + o[1])).unwrap_or_else(|| ",".into());
                let _ = writeln!(w, "{:.6},{},{}", d.timestamp, c(d.raw_right, off_od), c(d.raw_left, off_oi));
                ng += 1;
                od_g += d.raw_right.is_some() as u64;
                oi_g += d.raw_left.is_some() as u64;
            }
        }
        if t_seg.elapsed() >= Duration::from_secs(1) {
            let s = t_seg.elapsed().as_secs_f64();
            let pct = |k: u32| if n_seg > 0 { 100 * k / n_seg } else { 0 };
            let rec = if csv.is_some() { format!(" | REC {:.0} s", t_g0.elapsed().as_secs_f64()) } else { String::new() };
            let r = nv.rendimiento();
            eprint!("\r{:5.1} cuadros/s | con marca OD {:3} % OI {:3} % | carga {:3.0} % | red cada {}{}      ",
                    n_seg as f64 / s, pct(od_seg), pct(oi_seg), r.carga * 100.0, r.ia_cada, rec);
            (n_seg, od_seg, oi_seg) = (0, 0, 0);
            t_seg = Instant::now();
        }
        if ventana_cerrada.load(Ordering::Relaxed) {
            break;
        }
        while let Ok(k) = rx_tecla.try_recv() {
            match k {
                b'q' | 27 => break 'principal,
                b'f' => {
                    if let Some(img) = ultima.lock().unwrap().clone() {
                        std::fs::create_dir_all(&salida).expect("no puedo crear la carpeta de salida");
                        let ruta = salida.join(format!("siev_{}.png", ahora()));
                        match img.save(&ruta) {
                            Ok(()) => eprintln!("\nfoto: {}", ruta.display()),
                            Err(e) => eprintln!("\nno pude guardar la foto: {e}"),
                        }
                    }
                }
                b'g' if csv.is_none() => {
                    std::fs::create_dir_all(&salida).expect("no puedo crear la carpeta de salida");
                    base = salida.join(format!("siev_{}", ahora()));
                    let mut w = std::io::BufWriter::new(std::fs::File::create(base.with_extension("csv")).unwrap());
                    let _ = writeln!(w, "t_s,od_x,od_y,oi_x,oi_y");
                    csv = Some(w);
                    let (tx, rxj) = mpsc::sync_channel::<(f64, Vec<u8>)>(512);
                    let (ruta, ruta_t) = (base.with_extension("mjpeg"), base.with_extension("tiempos"));
                    escritor = Some(std::thread::spawn(move || {
                        // .tiempos: el instante de cada cuadro del video, el mismo t_s del CSV
                        let mut f = std::io::BufWriter::new(std::fs::File::create(ruta).unwrap());
                        let mut ft = std::io::BufWriter::new(std::fs::File::create(ruta_t).unwrap());
                        let mut n = 0;
                        for (t, j) in rxj {
                            let _ = f.write_all(&j);
                            let _ = writeln!(ft, "{t:.6}");
                            n += 1;
                        }
                        n
                    }));
                    nv.set_salida_video(Some(SalidaVideo { recorte: None, fps: mf as f64, margen: 0.0, crudo: Some(tx) }));
                    (ng, od_g, oi_g, t_g0) = (0, 0, 0, Instant::now());
                    eprintln!("\ngrabando en {}.{{mjpeg,csv}}", base.display());
                }
                b'g' => {
                    nv.set_salida_video(None);
                    let n_vid = escritor.take().map(|h| h.join().unwrap_or(0)).unwrap_or(0);
                    drop(csv.take());
                    let pct = |k: u64| if ng > 0 { 100 * k / ng } else { 0 };
                    eprintln!("\nlisto: {ng} cuadros en {:.1} s ({} en el video, {} perdidos); con marca OD {} %, OI {} %",
                              t_g0.elapsed().as_secs_f64(), n_vid, nv.video_perdidos(), pct(od_g), pct(oi_g));
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    if csv.is_some() {
        nv.set_salida_video(None);
        if let Some(h) = escritor.take() {
            let _ = h.join();
        }
        drop(csv.take());
        eprintln!("\nlisto: {ng} cuadros en {}", base.display());
    }
    nv.stop_capture();
    fin.store(true, Ordering::Relaxed);
    let _ = vista.join();
    eprintln!();
}
