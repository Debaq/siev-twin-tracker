//! Prueba del IMU por serial: MODE_VHIT N segundos y despues Euler N segundos.
//! Imprime tasa real, intervalo entre muestras (p50/p95/max), % de lineas invalidas
//! y guarda un CSV.
//!
//!   cargo run --profile banco -p siev-tracking --example imu_serial -- [puerto] [segundos] [csv]
//!
//! Defaults: /dev/ttyUSB0, 5 s por modo, CSV en el directorio temporal.
//! Con la variable IMU_RAPIDO=1 (o =460) agrega una fase MODE_FAST (firmware >= 0.3.0):
//! tasa real, perdidas por contador, jitter con el micros() del micro y datos unicos/s.

use std::io::Write;
use std::time::{Duration, Instant};

use siev_tracking::vng::imu::{ComandoImu, DatoImu, EventoImu, Imu};

#[derive(Default)]
struct Stats {
    t: Vec<f64>,
    invalidas: usize,
    textos: usize,
    /// Modo rapido: contador y micros() del micro por muestra, y datos crudos.
    seq: Vec<u16>,
    micro: Vec<f64>,
    datos: Vec<[f32; 6]>,
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize]
}

fn informe(nombre: &str, s: &Stats, dur: f64) {
    let n = s.t.len();
    let tot = n + s.invalidas;
    println!("--- {nombre} ---");
    println!("muestras validas {n}, invalidas {} ({:.2} %), textos {}", s.invalidas, 100.0 * s.invalidas as f64 / tot.max(1) as f64, s.textos);
    if n < 3 {
        return;
    }
    let span = s.t[n - 1] - s.t[0];
    println!("tasa real: {:.1} muestras/s (ventana {:.2} s, pedido {dur} s)", (n - 1) as f64 / span, span);
    let mut dt: Vec<f64> = s.t.windows(2).map(|w| (w[1] - w[0]) * 1000.0).collect();
    let ceros = dt.iter().filter(|d| **d < 0.05).count();
    let mut dt_nz = dt.clone();
    println!(
        "intervalo entre muestras (ms): p50 {:.2}  p95 {:.2}  max {:.2}  | {:.1} % con intervalo < 0,05 ms (misma lectura del puerto)",
        pct(&mut dt, 0.5), pct(&mut dt, 0.95), pct(&mut dt, 1.0), 100.0 * ceros as f64 / dt_nz.len() as f64
    );
    // Intervalo entre lecturas distintas del puerto (rafagas): la cadencia que ve el host.
    dt_nz.retain(|d| *d >= 0.05);
    if dt_nz.len() > 2 {
        println!("intervalo entre rafagas (ms): p50 {:.2}  p95 {:.2}  max {:.2}  ({} rafagas)", pct(&mut dt_nz.clone(), 0.5), pct(&mut dt_nz.clone(), 0.95), pct(&mut dt_nz, 1.0), s.t.len() - ceros);
    }
}

/// Modo rapido: perdidas por contador, jitter por micros() del micro y datos unicos por segundo.
fn informe_rapido(s: &Stats) {
    use siev_tracking::vng::imu::perdidas_entre;
    let n = s.seq.len();
    if n < 3 {
        println!("rapido: sin tramas");
        return;
    }
    let perdidas: u32 = s.seq.windows(2).map(|w| perdidas_entre(w[0], w[1])).sum();
    println!("contador: {n} tramas, {perdidas} perdidas ({:.3} %)", 100.0 * perdidas as f64 / (n as u32 + perdidas) as f64);
    let mut dt: Vec<f64> = s.micro.windows(2).map(|w| (w[1] - w[0]) * 1000.0).collect();
    println!("intervalo del micro (ms): p50 {:.3}  p95 {:.3}  max {:.3}", pct(&mut dt, 0.5), pct(&mut dt, 0.95), pct(&mut dt, 1.0));
    let span = s.micro[n - 1] - s.micro[0];
    let cambios = |ks: std::ops::Range<usize>| s.datos.windows(2).filter(|w| ks.clone().any(|k| w[0][k] != w[1][k])).count();
    println!(
        "tasa del micro {:.1} tramas/s; datos nuevos por segundo: acc {:.1}, giro {:.1}",
        (n - 1) as f64 / span, cambios(0..3) as f64 / span, cambios(3..6) as f64 / span
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ruta = a.first().cloned().unwrap_or_else(|| "/dev/ttyUSB0".into());
    let seg: f64 = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(5.0);
    let csv = a.get(2).cloned().unwrap_or_else(|| std::env::temp_dir().join("imu_serial.csv").to_string_lossy().into());

    let imu = Imu::abrir(&ruta, 115200).unwrap_or_else(|e| {
        eprintln!("{e}\n(si el puerto esta ocupado puede estar abierta la app SIEV; no la cierro)");
        std::process::exit(1);
    });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&csv).expect("csv"));
    writeln!(f, "t_mono,t_epoch,modo,v0,v1,v2,v3,v4,v5").unwrap();

    // Esperar el arranque del firmware (abrir el CH340 puede reiniciar el ESP8266).
    let inicio = Instant::now();
    let mut listo = false;
    while inicio.elapsed() < Duration::from_secs(4) && !listo {
        if let Ok(EventoImu::Texto(t)) = imu.eventos.recv_timeout(Duration::from_millis(100)) {
            println!("[fw] {t}");
            listo |= t.contains("listo");
        }
    }
    println!("firmware listo: {listo} ({:.1} s)", inicio.elapsed().as_secs_f64());

    let mut fase = |nombre: &str, cmd: ComandoImu, dur: f64| -> Stats {
        let rapido = matches!(cmd, ComandoImu::ModoRapido | ComandoImu::ModoRapido460);
        // Vaciar lo pendiente y cambiar de modo.
        while imu.eventos.try_recv().is_ok() {}
        imu.enviar(cmd).expect("enviar");
        let mut s = Stats::default();
        let t_ini = Instant::now();
        let mut ack = false;
        while t_ini.elapsed().as_secs_f64() < dur {
            match imu.eventos.recv_timeout(Duration::from_millis(200)) {
                Ok(EventoImu::Muestra(m)) => {
                    // Descartar lo que llega antes del acuse del nuevo modo (formato viejo).
                    let es_vhit = matches!(m.dato, DatoImu::Vhit { .. });
                    let es_rapido = matches!(m.dato, DatoImu::Rapido { .. });
                    if !ack && !es_rapido || (!rapido && es_rapido) || (!rapido && es_vhit != (cmd == ComandoImu::ModoVhit)) {
                        continue;
                    }
                    s.t.push(m.t_mono);
                    match m.dato {
                        DatoImu::Rapido { seq, t_micro, acc, gyro } => {
                            s.seq.push(seq);
                            s.micro.push(t_micro);
                            s.datos.push([acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]]);
                            writeln!(f, "{:.6},{:.6},rapido,{seq},{t_micro:.6},{},{},{},{},{},{}", m.t_mono, m.t_epoch, acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]).unwrap()
                        }
                        DatoImu::Euler { yaw, pitch, roll } => writeln!(f, "{:.6},{:.6},euler,{yaw},{pitch},{roll},,,", m.t_mono, m.t_epoch).unwrap(),
                        DatoImu::Vhit { acc, gyro } => writeln!(f, "{:.6},{:.6},vhit,{},{},{},{},{},{}", m.t_mono, m.t_epoch, acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]).unwrap(),
                    }
                }
                Ok(EventoImu::Texto(t)) => {
                    s.textos += 1;
                    if t.starts_with("Modo ") {
                        ack = true;
                    }
                    println!("[fw] {t}");
                }
                Ok(EventoImu::Invalida { .. }) => {
                    if ack {
                        s.invalidas += 1;
                    }
                }
                Ok(EventoImu::Desconectado(e)) => {
                    println!("DESCONECTADO: {e}");
                    break;
                }
                Err(_) => {}
            }
        }
        informe(nombre, &s, dur);
        if rapido {
            informe_rapido(&s);
        }
        s
    };

    let v = fase("vHIT (500 Hz nominal)", ComandoImu::ModoVhit, seg);
    // Estadistica de reposo: media y desvio del giroscopio / aceleracion (placa quieta).
    let _ = v;
    if let Ok(r) = std::env::var("IMU_RAPIDO") {
        let (nombre, cmd) = if r == "460" { ("rapido 460800", ComandoImu::ModoRapido460) } else { ("rapido 921600", ComandoImu::ModoRapido) };
        fase(nombre, cmd, seg);
    }
    fase("Euler (10 Hz nominal)", ComandoImu::ModoEuler, seg);
    f.flush().unwrap();
    println!("CSV: {csv}");
}
