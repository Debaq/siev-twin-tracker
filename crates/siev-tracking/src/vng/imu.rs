//! IMU de la mascara (ESP8266 + BNO055) por serial.
//!
//! Protocolo del firmware `tes_tesis_arduino` v0.2.2, 115200 baudios, lineas de
//! texto terminadas en `\r\n`:
//! - Euler (modo normal, ~10 Hz): `yaw,pitch,roll` en grados.
//! - vHIT (`MODE_VHIT`, 500 Hz nominal): `ax,ay,az,gx,gy,gz`, aceleracion lineal
//!   en m/s^2 y giroscopio en rad/s.
//! - Todo lo demas son textos del firmware (acuses, ayuda, "Controlador listo!").
//!
//! Modo rapido (firmware v0.3.0, `MODE_FAST`): tramas binarias de 21 bytes a 921600
//! (o 460800) baudios, con contador de muestra y `micros()` del micro; ver
//! `firmware/tes_tesis_arduino/README.md` (en esta rama desde 02-12-2026). El lector cambia de
//! baudios solo al ver el acuse "Modo FAST activado (N baudios" y vuelve a 115200
//! al ver "Modo Euler/VHIT activado" dentro del flujo.
//!
//! Las lineas no traen marca de tiempo: se estampan en el host al leer, con un
//! reloj monotonico (`t_mono`, segundos desde la apertura) y el mismo instante en
//! segundos epoch (`t_epoch`, apertura UTC + monotonico), que es el reloj de
//! pared que usa `native_video` para los cuadros de camara. Las lineas que llegan
//! en una misma lectura del puerto comparten el instante de la lectura: la
//! cadencia fina entre muestras no se puede recuperar solo del host.

use std::io::{Read, Write};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Modo de datos que se espera del firmware.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModoImu {
    Euler,
    Vhit,
}

/// Una linea ya clasificada.
#[derive(Clone, Debug, PartialEq)]
pub enum Linea {
    Euler { yaw: f32, pitch: f32, roll: f32 },
    Vhit { acc: [f32; 3], gyro: [f32; 3] },
    /// Texto del firmware (acuses, ayuda, arranque).
    Texto(String),
    /// Parece dato numerico pero esta cortada o corrupta.
    Invalida(String),
}

/// Clasifica una linea (sin `\r\n`). Con `modo` conocido solo vale el numero de
/// campos de ese modo (una linea vHIT cortada en 3 campos no se confunde con
/// Euler); con `None` valen ambos.
pub fn parsear_linea(linea: &str, modo: Option<ModoImu>) -> Linea {
    let l = linea.trim();
    if l.is_empty() {
        return Linea::Texto(String::new());
    }
    let numerica = l.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+' | 'e' | 'E')) && l.contains(',');
    if !numerica {
        return Linea::Texto(l.to_string());
    }
    let campos: Vec<Option<f32>> = l.split(',').map(|c| c.parse::<f32>().ok().filter(|v| v.is_finite())).collect();
    if campos.iter().any(|c| c.is_none()) {
        return Linea::Invalida(l.to_string());
    }
    let v: Vec<f32> = campos.into_iter().flatten().collect();
    match (v.len(), modo) {
        (3, None | Some(ModoImu::Euler)) => Linea::Euler { yaw: v[0], pitch: v[1], roll: v[2] },
        (6, None | Some(ModoImu::Vhit)) => Linea::Vhit { acc: [v[0], v[1], v[2]], gyro: [v[3], v[4], v[5]] },
        _ => Linea::Invalida(l.to_string()),
    }
}

/// Muestra con su instante en el host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatoImu {
    Euler { yaw: f32, pitch: f32, roll: f32 },
    Vhit { acc: [f32; 3], gyro: [f32; 3] },
    /// Modo rapido: acc en m/s^2 (con gravedad), giroscopio en rad/s, contador de
    /// muestra del micro y su `micros()` extendido a 64 bits (segundos).
    Rapido { seq: u16, t_micro: f64, acc: [f32; 3], gyro: [f32; 3] },
}

#[derive(Clone, Copy, Debug)]
pub struct MuestraImu {
    /// Segundos desde que se abrio el puerto (monotonico).
    pub t_mono: f64,
    /// Segundos epoch (apertura UTC + monotonico): mismo reloj que los cuadros.
    pub t_epoch: f64,
    pub dato: DatoImu,
}

/// Lo que publica el hilo lector.
#[derive(Clone, Debug)]
pub enum EventoImu {
    Muestra(MuestraImu),
    /// Texto del firmware.
    Texto(String),
    /// Linea numerica cortada o corrupta (con su instante monotonico).
    Invalida { t_mono: f64, linea: String },
    /// El puerto dejo de responder (cable, alimentacion). El hilo termina.
    Desconectado(String),
}

/// Comandos del firmware que expone la app. No incluye `CAL` (calibracion
/// interactiva larga) ni `DELAY_xx`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComandoImu {
    ModoVhit,
    ModoEuler,
    /// Modo binario rapido a 921600 baudios (firmware >= 0.3.0).
    ModoRapido,
    /// Idem a 460800 baudios, si el enlace no aguanta 921600.
    ModoRapido460,
    Zero,
    /// Alterna pausa / reanuda (el firmware lo maneja como interruptor).
    Pausa,
    Led12(bool),
    Led14(bool),
    Ayuda,
}

impl ComandoImu {
    pub fn texto(self) -> &'static str {
        match self {
            Self::ModoVhit => "MODE_VHIT",
            Self::ModoEuler => "MODE_EULER",
            Self::ModoRapido => "MODE_FAST",
            Self::ModoRapido460 => "MODE_FAST_460",
            Self::Zero => "ZERO",
            Self::Pausa => "PAUSE",
            // Los LEDs del firmware son activos en bajo, pero el comando ON los enciende.
            Self::Led12(true) => "L_12_ON",
            Self::Led12(false) => "L_12_OFF",
            Self::Led14(true) => "L_14_ON",
            Self::Led14(false) => "L_14_OFF",
            Self::Ayuda => "-h",
        }
    }
}

/// Conexion con el IMU: hilo lector + escritura de comandos.
pub struct Imu {
    pub eventos: Receiver<EventoImu>,
    escritor: Mutex<Box<dyn serialport::SerialPort>>,
    modo: Arc<Mutex<Option<ModoImu>>>,
    parar: Arc<std::sync::atomic::AtomicBool>,
}

impl Imu {
    /// Abre el puerto (p. ej. `/dev/ttyUSB0`, 115200) y arranca el hilo lector.
    /// Abrir el CH340 puede reiniciar el ESP8266 (DTR): el firmware tarda ~1-2 s en
    /// decir "Controlador listo!".
    pub fn abrir(ruta: &str, baudios: u32) -> Result<Self, String> {
        let puerto = serialport::new(ruta, baudios)
            .timeout(Duration::from_millis(20))
            .open()
            .map_err(|e| format!("no se pudo abrir {ruta}: {e}"))?;
        let escritor = puerto.try_clone().map_err(|e| format!("no se pudo clonar el puerto: {e}"))?;
        let (tx, rx) = channel();
        let modo = Arc::new(Mutex::new(None));
        let parar = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (m2, p2) = (modo.clone(), parar.clone());
        let t0 = Instant::now();
        let epoch0 = chrono::Utc::now().timestamp_micros() as f64 / 1e6;
        std::thread::spawn(move || hilo_lector(puerto, tx, m2, p2, t0, epoch0));
        Ok(Self { eventos: rx, escritor: Mutex::new(escritor), modo, parar })
    }

    pub fn enviar(&self, c: ComandoImu) -> Result<(), String> {
        // Hasta el acuse del firmware se aceptan ambos formatos de linea.
        if matches!(c, ComandoImu::ModoVhit | ComandoImu::ModoEuler | ComandoImu::ModoRapido | ComandoImu::ModoRapido460) {
            *self.modo.lock().unwrap() = None;
        }
        let mut p = self.escritor.lock().unwrap();
        if matches!(c, ComandoImu::ModoRapido | ComandoImu::ModoRapido460) {
            // Firmware >= 0.3.2: leer solo el giroscopio. El BNO055 estira el reloj
            // I2C ~2 ms por transaccion + ~0,28 ms por byte: el bloque de 18 bytes
            // da 142 Hz y solo el giro (6 bytes) 272 Hz. El acelerometro llega en 0.
            // Pausa entre comandos: el firmware junta lineas que llegan pegadas.
            p.write_all(b"LEER_GIRO\n").map_err(|e| e.to_string())?;
            p.flush().map_err(|e| e.to_string())?;
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
        p.write_all(format!("{}\n", c.texto()).as_bytes()).map_err(|e| e.to_string())?;
        p.flush().map_err(|e| e.to_string())
    }
}

/// Puertos serie USB que pueden ser la mascara: primero los conversores USB a
/// serie conocidos (CH340, CP210x, FTDI), despues cualquier otro USB.
pub fn puertos_usb() -> Vec<String> {
    let Ok(puertos) = serialport::available_ports() else { return Vec::new() };
    let mut v: Vec<(bool, String)> = puertos
        .into_iter()
        .filter_map(|p| match p.port_type {
            serialport::SerialPortType::UsbPort(u) => Some((!matches!(u.vid, 0x1a86 | 0x10c4 | 0x0403), p.port_name)),
            _ => None,
        })
        .collect();
    v.sort();
    v.into_iter().map(|(_, n)| n).collect()
}

impl Drop for Imu {
    fn drop(&mut self) {
        self.parar.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

// ---------------------------------------------------------------- modo rapido

/// CRC-8 (polinomio 0x07, init 0) de la trama rapida.
pub fn crc8(datos: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in datos {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
        }
    }
    c
}

pub const LARGO_TRAMA: usize = 21;
/// Aceleracion cruda del BNO055: 100 LSB = 1 m/s^2.
pub const LSB_POR_MS2: f32 = 100.0;
/// Giroscopio crudo del BNO055: 16 LSB = 1 grado/s (a cualquier rango).
pub const LSB_POR_DPS: f32 = 16.0;

/// Trama rapida ya verificada, en crudo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TramaRapida {
    pub seq: u16,
    pub micros: u32,
    pub acc: [i16; 3],
    pub gyro: [i16; 3],
}

impl TramaRapida {
    pub fn acc_ms2(&self) -> [f32; 3] {
        self.acc.map(|v| v as f32 / LSB_POR_MS2)
    }
    pub fn gyro_rads(&self) -> [f32; 3] {
        self.gyro.map(|v| (v as f32 / LSB_POR_DPS).to_radians())
    }

    /// Serializa como el firmware (sirve para simular el flujo en pruebas).
    pub fn codificar(&self) -> [u8; LARGO_TRAMA] {
        let mut f = [0u8; LARGO_TRAMA];
        f[0] = 0xAA;
        f[1] = 0x55;
        f[2..4].copy_from_slice(&self.seq.to_le_bytes());
        f[4..8].copy_from_slice(&self.micros.to_le_bytes());
        for i in 0..3 {
            f[8 + 2 * i..10 + 2 * i].copy_from_slice(&self.acc[i].to_le_bytes());
            f[14 + 2 * i..16 + 2 * i].copy_from_slice(&self.gyro[i].to_le_bytes());
        }
        f[20] = crc8(&f[2..20]);
        f
    }
}

/// Verifica y decodifica 21 bytes (cabecera + crc).
pub fn parsear_trama(f: &[u8]) -> Option<TramaRapida> {
    if f.len() != LARGO_TRAMA || f[0] != 0xAA || f[1] != 0x55 || crc8(&f[2..20]) != f[20] {
        return None;
    }
    let i = |k: usize| i16::from_le_bytes([f[k], f[k + 1]]);
    Some(TramaRapida {
        seq: u16::from_le_bytes([f[2], f[3]]),
        micros: u32::from_le_bytes([f[4], f[5], f[6], f[7]]),
        acc: [i(8), i(10), i(12)],
        gyro: [i(14), i(16), i(18)],
    })
}

/// Muestras perdidas entre dos contadores consecutivos (el contador es u16 y da la vuelta).
pub fn perdidas_entre(anterior: u16, nuevo: u16) -> u32 {
    nuevo.wrapping_sub(anterior).wrapping_sub(1) as u32
}

/// Lo que sale del flujo mezclado texto + binario.
#[derive(Clone, Debug, PartialEq)]
pub enum SalidaRapida {
    Trama(TramaRapida),
    /// Linea de texto (p. ej. el acuse que cierra el modo rapido).
    Linea(String),
}

/// Decodificador del flujo del modo rapido: busca `AA 55`, valida el crc y, si no
/// cuadra, avanza un byte y resincroniza. Los bytes fuera de trama se tratan como
/// texto. Cuenta lo que descarta.
#[derive(Default)]
pub struct DecodificadorRapido {
    buf: Vec<u8>,
    texto: Vec<u8>,
    pub tramas_ok: u64,
    pub crc_malos: u64,
    pub bytes_fuera_de_trama: u64,
}

impl DecodificadorRapido {
    pub fn alimentar(&mut self, bytes: &[u8]) -> Vec<SalidaRapida> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.buf.len() {
            if self.buf[i] == 0xAA && i + 1 < self.buf.len() && self.buf[i + 1] == 0x55 {
                if i + LARGO_TRAMA > self.buf.len() {
                    break; // trama incompleta: esperar mas bytes
                }
                if let Some(t) = parsear_trama(&self.buf[i..i + LARGO_TRAMA]) {
                    self.tramas_ok += 1;
                    out.push(SalidaRapida::Trama(t));
                    i += LARGO_TRAMA;
                    continue;
                }
                self.crc_malos += 1;
            } else if self.buf[i] == 0xAA && i + 1 == self.buf.len() {
                break; // posible inicio de cabecera
            }
            // Byte suelto: texto o ruido.
            let b = self.buf[i];
            i += 1;
            if b == b'\n' {
                let l = String::from_utf8_lossy(&self.texto).trim().to_string();
                self.texto.clear();
                if !l.is_empty() {
                    out.push(SalidaRapida::Linea(l));
                }
            } else if b != b'\r' {
                self.bytes_fuera_de_trama += 1;
                if self.texto.len() < 512 {
                    self.texto.push(b);
                }
            }
        }
        self.buf.drain(..i);
        out
    }
}

/// Baudios que anuncia el acuse "Modo FAST activado (921600 baudios, binario)".
pub fn baudios_del_acuse(texto: &str) -> Option<u32> {
    let t = texto.strip_prefix("Modo FAST activado (")?;
    t.split_whitespace().next()?.parse().ok()
}

fn hilo_lector(
    mut puerto: Box<dyn serialport::SerialPort>,
    tx: Sender<EventoImu>,
    modo: Arc<Mutex<Option<ModoImu>>>,
    parar: Arc<std::sync::atomic::AtomicBool>,
    t0: Instant,
    epoch0: f64,
) {
    let mut buf = [0u8; 4096];
    let mut linea: Vec<u8> = Vec::with_capacity(128);
    // Modo rapido: decodificador binario, extension del micros de 32 bits y latido.
    let mut rapido = false;
    let mut dec = DecodificadorRapido::default();
    let (mut ult_us, mut vueltas, mut crc_prev) = (0u32, 0u64, 0u64);
    let mut ult_latido = Instant::now();
    while !parar.load(std::sync::atomic::Ordering::SeqCst) {
        // El firmware vuelve solo a 115200 si no recibe nada en 3 s: un salto de linea por segundo.
        if rapido && ult_latido.elapsed() >= Duration::from_secs(1) {
            let _ = puerto.write_all(b"\n");
            ult_latido = Instant::now();
        }
        let n = match puerto.read(&mut buf) {
            Ok(0) => {
                let _ = tx.send(EventoImu::Desconectado("el puerto cerro".into()));
                return;
            }
            Ok(n) => n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted) => continue,
            Err(e) => {
                let _ = tx.send(EventoImu::Desconectado(e.to_string()));
                return;
            }
        };
        let t_mono = t0.elapsed().as_secs_f64();
        if rapido {
            for sal in dec.alimentar(&buf[..n]) {
                let ev = match sal {
                    SalidaRapida::Trama(t) => {
                        if t.micros < ult_us {
                            vueltas += 1;
                        }
                        ult_us = t.micros;
                        let t_micro = ((vueltas << 32) + t.micros as u64) as f64 / 1e6;
                        EventoImu::Muestra(MuestraImu {
                            t_mono,
                            t_epoch: epoch0 + t_mono,
                            dato: DatoImu::Rapido { seq: t.seq, t_micro, acc: t.acc_ms2(), gyro: t.gyro_rads() },
                        })
                    }
                    SalidaRapida::Linea(l) => {
                        // El acuse que cierra el modo rapido llega aun a la velocidad rapida.
                        if l.starts_with("Modo Euler") || l.starts_with("Modo VHIT") {
                            let _ = puerto.set_baud_rate(115200);
                            rapido = false;
                            *modo.lock().unwrap() = Some(if l.starts_with("Modo VHIT") { ModoImu::Vhit } else { ModoImu::Euler });
                        }
                        EventoImu::Texto(l)
                    }
                };
                if tx.send(ev).is_err() {
                    return;
                }
            }
            if dec.crc_malos > crc_prev {
                crc_prev = dec.crc_malos;
                let _ = tx.send(EventoImu::Invalida { t_mono, linea: format!("crc rapido ({} en total)", dec.crc_malos) });
            }
            continue;
        }
        for &b in &buf[..n] {
            if b == b'\n' {
                let s = String::from_utf8_lossy(&linea).to_string();
                linea.clear();
                let modo_actual = *modo.lock().unwrap(); // copia: el guard no debe vivir dentro del match
                let ev = match parsear_linea(&s, modo_actual) {
                    Linea::Euler { yaw, pitch, roll } => {
                        Some(EventoImu::Muestra(MuestraImu { t_mono, t_epoch: epoch0 + t_mono, dato: DatoImu::Euler { yaw, pitch, roll } }))
                    }
                    Linea::Vhit { acc, gyro } => {
                        Some(EventoImu::Muestra(MuestraImu { t_mono, t_epoch: epoch0 + t_mono, dato: DatoImu::Vhit { acc, gyro } }))
                    }
                    Linea::Texto(t) if t.is_empty() => None,
                    Linea::Texto(t) => {
                        // Acuses del firmware fijan el modo esperado.
                        if let Some(baudios) = baudios_del_acuse(&t) {
                            // Modo rapido: cambiar de baudios y pasar al decodificador binario.
                            let _ = puerto.set_baud_rate(baudios);
                            rapido = true;
                            dec = DecodificadorRapido::default();
                            (ult_us, vueltas, crc_prev) = (0, 0, 0);
                            ult_latido = Instant::now();
                            *modo.lock().unwrap() = None;
                            let _ = tx.send(EventoImu::Texto(t));
                            break; // el resto de la lectura ya es binario
                        }
                        if t.starts_with("Modo VHIT") {
                            *modo.lock().unwrap() = Some(ModoImu::Vhit);
                        } else if t.starts_with("Modo Euler") {
                            *modo.lock().unwrap() = Some(ModoImu::Euler);
                        }
                        Some(EventoImu::Texto(t))
                    }
                    Linea::Invalida(l) => Some(EventoImu::Invalida { t_mono, linea: l }),
                };
                if let Some(ev) = ev {
                    if tx.send(ev).is_err() {
                        return; // nadie escucha
                    }
                }
            } else if b != b'\r' {
                if linea.len() < 512 {
                    linea.push(b);
                } else {
                    linea.clear(); // basura sin salto de linea
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_y_vhit() {
        assert_eq!(parsear_linea("12.34,-5.00,0.10\r", None), Linea::Euler { yaw: 12.34, pitch: -5.0, roll: 0.1 });
        assert_eq!(
            parsear_linea("0.01,-0.02,9.80,0.00,0.01,-0.01", None),
            Linea::Vhit { acc: [0.01, -0.02, 9.8], gyro: [0.0, 0.01, -0.01] }
        );
    }

    #[test]
    fn textos_del_firmware() {
        for t in ["Controlador listo!", "Modo VHIT activado (500Hz)", "  Modo Euler: yaw,pitch,roll (grados)", "Posición actual establecida como cero", "ovf", "nan,1,2"] {
            assert!(matches!(parsear_linea(t, None), Linea::Texto(_)), "{t}");
        }
        assert_eq!(parsear_linea("", None), Linea::Texto(String::new()));
    }

    #[test]
    fn lineas_cortadas_o_corruptas() {
        // Con el modo desconocido: numero de campos que no es 3 ni 6, o numeros rotos.
        for t in ["1,2", "1,2,3,4", "0.01,-0.02,9.80,0.00,0.0", "0.01,-0.02,9.80,0.00,0.01,-0.01,3", "1.2.3,4,5", "1,,3", "--1,2,3"] {
            assert!(matches!(parsear_linea(t, None), Linea::Invalida(_)), "{t}");
        }
        // Una linea vHIT cortada justo en 3 campos es valida como Euler solo si no se sabe el modo.
        assert!(matches!(parsear_linea("0.01,-0.02,9.8", Some(ModoImu::Vhit)), Linea::Invalida(_)));
    }

    #[test]
    fn el_modo_conocido_filtra() {
        assert!(matches!(parsear_linea("1,2,3", Some(ModoImu::Vhit)), Linea::Invalida(_)));
        assert!(matches!(parsear_linea("1,2,3,4,5,6", Some(ModoImu::Euler)), Linea::Invalida(_)));
        assert!(matches!(parsear_linea("1,2,3", Some(ModoImu::Euler)), Linea::Euler { .. }));
    }

    fn trama(seq: u16, micros: u32) -> TramaRapida {
        TramaRapida { seq, micros, acc: [1, -2, 981], gyro: [160, -320, 0] }
    }

    #[test]
    fn crc8_vector_conocido() {
        // CRC-8 (poly 0x07, init 0) de "123456789" = 0xF4.
        assert_eq!(crc8(b"123456789"), 0xF4);
    }

    #[test]
    fn trama_ida_y_vuelta_y_escalas() {
        let t = trama(513, 4_000_000_123);
        let b = t.codificar();
        assert_eq!(b.len(), 21);
        assert_eq!(&b[..2], &[0xAA, 0x55]);
        assert_eq!(parsear_trama(&b), Some(t));
        // 981 LSB = 9,81 m/s^2; 160 LSB = 10 dps; -320 LSB = -20 dps
        let a = t.acc_ms2();
        assert!((a[2] - 9.81).abs() < 1e-5 && (a[1] + 0.02).abs() < 1e-6);
        let g = t.gyro_rads();
        assert!((g[0] - 10f32.to_radians()).abs() < 1e-6 && (g[1] + 20f32.to_radians()).abs() < 1e-6);
    }

    #[test]
    fn trama_con_bit_cambiado_se_rechaza() {
        let mut b = trama(1, 2).codificar();
        b[9] ^= 0x01;
        assert_eq!(parsear_trama(&b), None);
        let mut c = trama(1, 2).codificar();
        c[20] ^= 0x80;
        assert_eq!(parsear_trama(&c), None);
    }

    #[test]
    fn decodificador_en_trozos_con_ruido_y_texto() {
        let mut flujo: Vec<u8> = b"basura\xAA\r\n".to_vec(); // ruido con un 0xAA suelto
        for k in 0..5u16 {
            flujo.extend_from_slice(&trama(k, 1000 * k as u32).codificar());
        }
        flujo.extend_from_slice(b"Modo Euler activado\r\n");
        let mut d = DecodificadorRapido::default();
        let mut salidas = Vec::new();
        for trozo in flujo.chunks(7) {
            salidas.extend(d.alimentar(trozo));
        }
        let tramas: Vec<u16> = salidas.iter().filter_map(|s| if let SalidaRapida::Trama(t) = s { Some(t.seq) } else { None }).collect();
        assert_eq!(tramas, vec![0, 1, 2, 3, 4]);
        assert!(salidas.contains(&SalidaRapida::Linea("Modo Euler activado".into())));
        assert_eq!((d.tramas_ok, d.crc_malos), (5, 0));
    }

    #[test]
    fn decodificador_resincroniza_tras_trama_corrupta() {
        let mut flujo = trama(0, 0).codificar().to_vec();
        let mut mala = trama(1, 1000).codificar();
        mala[12] ^= 0xFF; // payload corrupto
        flujo.extend_from_slice(&mala);
        flujo.extend_from_slice(&trama(2, 2000).codificar());
        let mut d = DecodificadorRapido::default();
        let tramas: Vec<u16> = d
            .alimentar(&flujo)
            .iter()
            .filter_map(|s| if let SalidaRapida::Trama(t) = s { Some(t.seq) } else { None })
            .collect();
        assert_eq!(tramas, vec![0, 2]);
        assert_eq!(d.crc_malos, 1);
    }

    #[test]
    fn perdidas_por_contador() {
        assert_eq!(perdidas_entre(10, 11), 0);
        assert_eq!(perdidas_entre(10, 14), 3);
        assert_eq!(perdidas_entre(65535, 0), 0); // da la vuelta
        assert_eq!(perdidas_entre(65534, 1), 2);
    }

    #[test]
    fn acuse_de_baudios() {
        assert_eq!(baudios_del_acuse("Modo FAST activado (921600 baudios, binario)"), Some(921600));
        assert_eq!(baudios_del_acuse("Modo FAST activado (460800 baudios, binario)"), Some(460800));
        assert_eq!(baudios_del_acuse("Modo VHIT activado (500Hz)"), None);
    }

    #[test]
    fn comandos() {
        assert_eq!(ComandoImu::Led12(true).texto(), "L_12_ON");
        assert_eq!(ComandoImu::Led14(false).texto(), "L_14_OFF");
        assert_eq!(ComandoImu::ModoVhit.texto(), "MODE_VHIT");
        assert_eq!(ComandoImu::ModoRapido.texto(), "MODE_FAST");
        assert_eq!(ComandoImu::ModoRapido460.texto(), "MODE_FAST_460");
    }
}
