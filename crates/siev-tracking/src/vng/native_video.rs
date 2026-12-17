use std::sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering}};
use std::thread;
use nokhwa::pixel_format::LumaFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType, CameraFormat, FrameFormat, Resolution, ApiBackend};
use nokhwa::query;
use nokhwa::Camera;
use image::{GrayImage, ImageBuffer, Rgb, Luma, DynamicImage};
use imageproc::point::Point;
use imageproc::contours::find_contours;
use zune_jpeg::JpegDecoder;
use zune_core::options::DecoderOptions;
use zune_core::colorspace::ColorSpace;
#[cfg(feature = "onnx")]
use ort::session::Session;
#[cfg(feature = "onnx")]
use ndarray::Array4;

/// Sin la feature `onnx` no hay ONNX Runtime: tipo vacio (nunca se construye).
#[cfg(not(feature = "onnx"))]
enum Session {}
use serde::{Serialize, Deserialize};
use crate::bus::{EventBus, TrackEvent};
use crate::math::processor::{RawEyeData, EyeProcessor};
use crate::storage::recorder::SessionRecorder;
// FASE 1' (andamiaje temporal, se elimina en Fase 4/5)
use crate::vng::trace::{PgmSequence, TraceWriter, TraceRecord};
use crate::vng::mejoras::{self, OpcionesDetector};
use std::path::PathBuf;

// V4L2 directo como fallback cuando nokhwa falla (framerates fraccionarios, etc.)
use v4l::video::Capture as V4lCapture;
use v4l::io::traits::CaptureStream as V4lCaptureStream;

/// Información de una cámara detectada
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraInfo {
    pub index: u32,
    pub name: String,
    pub description: String,
}

/// Formato de cámara soportado
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraFormatInfo {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub format: String,  // "MJPEG", "YUYV", etc.
}

/// Lista las cámaras disponibles en el sistema
/// Nota: No intentamos abrir las cámaras aquí porque pueden estar en uso
pub fn list_cameras() -> Result<Vec<CameraInfo>, String> {
    let cameras = query(ApiBackend::Auto)
        .map_err(|e| format!("Error listando cámaras: {:?}", e))?;

    // Filtrar cámaras por índice par (en V4L2, los índices impares suelen ser metadata)
    // /dev/video0 = video, /dev/video1 = metadata de video0
    // /dev/video2 = video, /dev/video3 = metadata de video2, etc.
    let valid_cameras: Vec<CameraInfo> = cameras
        .into_iter()
        .filter_map(|c| {
            let idx = match c.index() {
                CameraIndex::Index(i) => *i,
                CameraIndex::String(s) => s.parse().unwrap_or(0),
            };

            // Solo incluir índices pares (nodos de video reales)
            if idx % 2 == 0 {
                Some(CameraInfo {
                    index: idx,
                    name: c.human_name().to_string(),
                    description: c.description().to_string(),
                })
            } else {
                None
            }
        })
        .collect();

    Ok(valid_cameras)
}

/// Formatos que sirven para VNG, para cualquier camara de mascara:
/// - MJPEG (los crudos tipo YUYV no dan fps altos por USB). Si la camara no
///   tiene MJPEG se conservan sus otros formatos para no dejarla inutil.
/// - Al menos `fps_min` cuadros por segundo y 640 px de ancho (mas chico la
///   pupila queda de pocos px).
/// - Sin repetidos; por resolucion, solo su mayor fps, y a igual ancho y fps,
///   solo el de mas alto (640x400 y 640x360: el que muestra mas imagen).
///
/// Orden: mas fps primero; a igual fps, mas resolucion.
pub fn formatos_utiles(formatos: Vec<CameraFormatInfo>, fps_min: u32) -> Vec<CameraFormatInfo> {
    let hay_mjpeg = formatos.iter().any(|f| f.format == "MJPEG");
    const ANCHO_MIN: u32 = 640;
    let mut v: Vec<CameraFormatInfo> = formatos
        .into_iter()
        .filter(|f| f.fps >= fps_min && f.width >= ANCHO_MIN && (!hay_mjpeg || f.format == "MJPEG"))
        .collect();
    // Por resolucion, el de mas fps primero; despues se descarta el resto.
    v.sort_by(|a, b| (a.width, a.height).cmp(&(b.width, b.height)).then(b.fps.cmp(&a.fps)));
    v.dedup_by(|a, b| a.width == b.width && a.height == b.height);
    // A igual ancho y fps, el de mas alto.
    v.sort_by(|a, b| (a.width, a.fps).cmp(&(b.width, b.fps)).then(b.height.cmp(&a.height)));
    v.dedup_by(|a, b| a.width == b.width && a.fps == b.fps);
    v.sort_by(|a, b| b.fps.cmp(&a.fps).then((b.width * b.height).cmp(&(a.width * a.height))));
    v
}

/// Camara integrada del computador (no es de una mascara), por su nombre.
pub fn es_camara_integrada(nombre: &str) -> bool {
    let n = nombre.to_lowercase();
    ["integrated", "integrada", "built-in", "builtin", "facetime", "internal"].iter().any(|k| n.contains(k))
}

/// Lista los formatos soportados por una cámara específica
pub fn list_camera_formats(camera_id: u32) -> Result<Vec<CameraFormatInfo>, String> {
    // Intentar con nokhwa primero
    match list_camera_formats_nokhwa(camera_id) {
        Ok(formats) => Ok(formats),
        Err(nokhwa_err) => {
            // Fallback a v4l directo (maneja framerates fraccionarios)
            println!("[SIEV] nokhwa falló para cámara {}, usando v4l directo: {}", camera_id, nokhwa_err);
            list_camera_formats_v4l(camera_id)
        }
    }
}

fn list_camera_formats_nokhwa(camera_id: u32) -> Result<Vec<CameraFormatInfo>, String> {
    let index = CameraIndex::Index(camera_id);

    let format = RequestedFormat::new::<LumaFormat>(RequestedFormatType::None);
    let mut camera = Camera::new(index, format)
        .map_err(|e| format!("Error abriendo cámara {}: {:?}", camera_id, e))?;

    let formats = camera.compatible_camera_formats()
        .map_err(|e| format!("Error obteniendo formatos: {:?}", e))?;

    let mut result: Vec<CameraFormatInfo> = formats
        .into_iter()
        .filter(|f| f.format() == FrameFormat::MJPEG)
        .map(|f| CameraFormatInfo {
            width: f.resolution().width(),
            height: f.resolution().height(),
            fps: f.frame_rate(),
            format: format!("{:?}", f.format()),
        })
        .collect();

    result.sort_by(|a, b| {
        let res_a = a.width * a.height;
        let res_b = b.width * b.height;
        res_b.cmp(&res_a).then(b.fps.cmp(&a.fps))
    });
    result.dedup_by(|a, b| a.width == b.width && a.height == b.height && a.fps == b.fps);

    Ok(result)
}

/// Fallback: lista formatos usando v4l directo (soporta framerates fraccionarios)
fn list_camera_formats_v4l(camera_id: u32) -> Result<Vec<CameraFormatInfo>, String> {
    let dev = v4l::Device::new(camera_id as usize)
        .map_err(|e| format!("Error abriendo dispositivo V4L2 {}: {:?}", camera_id, e))?;

    let formats = V4lCapture::enum_formats(&dev)
        .map_err(|e| format!("Error listando formatos v4l: {:?}", e))?;

    let mut result = Vec::new();
    let mjpg = v4l::FourCC::new(b"MJPG");

    for fmt_desc in &formats {
        let is_mjpeg = fmt_desc.fourcc == mjpg;
        let format_name = if is_mjpeg { "MJPEG".to_string() } else { format!("{}", fmt_desc.fourcc) };

        let framesizes = V4lCapture::enum_framesizes(&dev, fmt_desc.fourcc).unwrap_or_default();

        for size in &framesizes {
            match &size.size {
                v4l::framesize::FrameSizeEnum::Discrete(d) => {
                    let intervals = V4lCapture::enum_frameintervals(&dev, fmt_desc.fourcc, d.width, d.height)
                        .unwrap_or_default();

                    for interval in &intervals {
                        match &interval.interval {
                            v4l::frameinterval::FrameIntervalEnum::Discrete(frac) => {
                                if frac.numerator > 0 {
                                    let fps = (frac.denominator as f64 / frac.numerator as f64).round() as u32;
                                    if fps > 0 {
                                        result.push(CameraFormatInfo {
                                            width: d.width,
                                            height: d.height,
                                            fps,
                                            format: format_name.clone(),
                                        });
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Si no hay intervalos reportados, agregar con fps=30 por defecto
                    if V4lCapture::enum_frameintervals(&dev, fmt_desc.fourcc, d.width, d.height)
                        .unwrap_or_default().is_empty()
                    {
                        result.push(CameraFormatInfo {
                            width: d.width,
                            height: d.height,
                            fps: 30,
                            format: format_name.clone(),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    result.sort_by(|a, b| {
        let res_a = a.width * a.height;
        let res_b = b.width * b.height;
        res_b.cmp(&res_a).then(b.fps.cmp(&a.fps))
    });
    result.dedup_by(|a, b| a.width == b.width && a.height == b.height && a.fps == b.fps);

    Ok(result)
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct RustPupilResult {
    pub center_x: f32,
    pub center_y: f32,
    pub radius: f32,
    pub confidence: f32,
    pub found: bool,
    /// Elipse ajustada al borde visible: semiejes a >= b y angulo del eje mayor (grados).
    pub elipse: Option<[f32; 3]>,
    /// Memoria de la elipse que se arrastra cuadro a cuadro: [radio, dx, dy] = media movil de
    /// sqrt(a*b) y del desplazamiento centro elipse - centro mancha de las elipses aceptadas.
    #[serde(skip)]
    pub r_elipse: Option<[f32; 3]>,
}

/// Cuadro de la camara (o de la secuencia) ya decodificado por el hilo de
/// captura: imagen Luma, bytes JPEG originales (para el video crudo; vacio con
/// PGM), instante del cuadro (s Unix) y lo que tardo la decodificacion.
struct CuadroDecodificado {
    img: GrayImage,
    bytes: Vec<u8>,
    t: f64,
    t_decod: std::time::Duration,
    /// Franja nasal y alto de ojo con que se decodifico: el procesamiento usa
    /// estos mismos (las zonas fuera de ellas quedan sin decodificar).
    geom: (f32, f32),
}

/// Bandera de marcha de una captura concreta: sigue en marcha mientras
/// `running` este arriba y no se haya iniciado otra captura despues (la
/// generacion cambia en cada inicio). Asi un hilo viejo que aun no termina no
/// sigue corriendo junto al nuevo.
#[derive(Clone)]
struct Vivo {
    running: Arc<AtomicBool>,
    generacion: Arc<AtomicU64>,
    mia: u64,
}

impl Vivo {
    fn load(&self, o: Ordering) -> bool {
        self.running.load(o) && self.generacion.load(o) == self.mia
    }

    /// Solo la captura vigente toca la bandera compartida.
    fn store(&self, v: bool, o: Ordering) {
        if self.generacion.load(o) == self.mia {
            self.running.store(v, o);
        }
    }
}

/// Zonas de los dos ojos en el cuadro de la camara `[x0, y0, x1, y1)`, con la
/// misma formula que el PASO 1 del procesamiento (extraer ROIs). El hilo de
/// captura solo decodifica del todo los bloques que las tocan.
fn zonas_ojos(w: u32, h: u32, nose_w: f32, eye_h: f32) -> [[usize; 4]; 2] {
    let roi_nose = (w as f32 * nose_w) as u32;
    let roi_y = (h as f32 * 0.1) as u32;
    let roi_height = (h as f32 * eye_h * 2.0) as u32;
    let roi_eye_width = w.saturating_sub(roi_nose) / 2;
    let y2 = (roi_y + roi_height).min(h) as usize;
    [
        [0, roi_y as usize, roi_eye_width as usize, y2],
        [(roi_eye_width + roi_nose) as usize, roi_y as usize, w as usize, y2],
    ]
}

/// Cuadro para el video de la prueba: recorte de las zonas de los dos ojos
/// (OD a la izquierda, OI a la derecha), con el instante del cuadro (s Unix,
/// el mismo que lleva la muestra de la traza).
pub struct CuadroVideo {
    pub t: f64,
    pub img: GrayImage,
}

/// Destino del video de la prueba en curso. Los envios no bloquean: si el
/// codificador se atrasa el cuadro se descarta y se cuenta (`video_perdidos`),
/// para no quitarle tiempo al seguimiento.
pub struct SalidaVideo {
    /// Recorte de los ojos (para AV1), a lo mas `fps` cuadros por segundo.
    pub recorte: Option<std::sync::mpsc::SyncSender<CuadroVideo>>,
    pub fps: f64,
    /// Margen alrededor de la zona de busqueda de cada ojo (fraccion de su tamaño).
    pub margen: f32,
    /// JPEG crudos de la camara, todos los cuadros (modo investigacion).
    pub crudo: Option<std::sync::mpsc::SyncSender<(f64, Vec<u8>)>>,
}

/// Recortes fijos del video para una prueba: caja OD y OI en la imagen
/// combinada (zona de busqueda manual mas margen) y tamaño del cuadro.
fn cajas_video(r: [u32; 4], l: [u32; 4], mitad: u32, ancho: u32, alto: u32, margen: f32) -> ([u32; 4], [u32; 4], u32, u32) {
    let ampliar = |b: [u32; 4], x0: u32, x1: u32| {
        let (mx, my) = (((b[2] - b[0]) as f32 * margen) as u32, ((b[3] - b[1]) as f32 * margen) as u32);
        let mut c = [b[0].saturating_sub(mx).max(x0), b[1].saturating_sub(my), (b[2] + mx).min(x1), (b[3] + my).min(alto)];
        // Par: el codificador trabaja en bloques; evita bordes de un pixel.
        c[2] = c[0] + ((c[2] - c[0]) & !1).max(2);
        c[3] = c[1] + ((c[3] - c[1]) & !1).max(2);
        c[2] = c[2].min(x1);
        c[3] = c[3].min(alto);
        c
    };
    let (mut cr, mut cl) = (ampliar(r, 0, mitad), ampliar(l, mitad, ancho));
    // Alto completo de la imagen para los dos ojos: el video muestra lo
    // mismo que se vio en vivo (con la zona de busqueda + margen, un ojo que
    // bajaba quedaba cortado abajo; con zonas de distinto alto, franja negra).
    let (y0, y1) = (0, alto & !1);
    for c in [&mut cr, &mut cl] {
        c[1] = y0;
        c[3] = y1;
    }
    let w = ((cr[2] - cr[0]) + (cl[2] - cl[0])) & !1;
    let h = ((cr[3] - cr[1]).max(cl[3] - cl[1])) & !1;
    (cr, cl, w.max(2), h.max(2))
}

/// Estado del regulador de rendimiento del pipeline en vivo.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rendimiento {
    /// Fraccion del tiempo que el pipeline estuvo ocupado (ultimo segundo).
    pub carga: f32,
    /// La IA corre cada N cuadros (1 = todos).
    pub ia_cada: u32,
    /// Ni con la IA al minimo da abasto: hay que bajar los fps de la camara.
    pub sobrecargado: bool,
    /// Cuadros procesados por segundo.
    pub fps: f32,
    /// ms por cuadro de cada etapa (ultimo segundo), en el orden de `ETAPAS`.
    pub etapas_ms: [f32; 6],
    /// Detalle interno de la etapa de deteccion (ultimo segundo).
    pub detector: DetalleDetector,
    /// Cuenta de segundos medidos: cambia cuando hay una medicion nueva.
    pub seq: u64,
}

/// Etapas del pipeline que se cronometran (diagnostico de rendimiento).
pub const ETAPAS: [&str; 6] = ["decodificar", "imagen de ojos", "IA", "deteccion", "envio", "vista previa"];

/// Pasos internos del detector que se cronometran; "seleccion" es el resto
/// (evaluar contornos, elipse, retornos tempranos).
pub const PASOS_DETECTOR: [&str; 7] = ["recorte", "reflejos", "suavizado", "umbral", "morfologia", "contornos", "seleccion"];

/// Modo depuracion: el detector mide sus pasos internos (apagado por defecto;
/// se activa en Ajustes > Diagnostico para ver el problema de un cliente).
static DETALLE_DET: AtomicBool = AtomicBool::new(false);

/// Activa o apaga el detalle del detector en el registro de rendimiento.
pub fn set_detalle_detector(activo: bool) {
    DETALLE_DET.store(activo, Ordering::Relaxed);
}

/// Que hizo el detector en el ultimo segundo (diagnostico de rendimiento).
#[derive(Clone, Copy, Debug, Default)]
pub struct DetalleDetector {
    /// El modo depuracion estaba activo (si no, el resto vale 0).
    pub activo: bool,
    /// Llamadas al detector por cuadro (2 = una por ojo; mas = reintentos y rescates).
    pub llamadas: f32,
    /// Rescates en la zona completa por cuadro.
    pub rescates: f32,
    /// Pixeles buscados por llamada (promedio).
    pub px_por_llamada: f32,
    /// % de llamadas que buscaron en la zona completa (sin ventana de seguimiento).
    pub zona_completa_pct: f32,
    /// Contornos hallados por llamada.
    pub contornos: f32,
    /// % de cuadros con pupila [OD, OI].
    pub pupila_pct: [f32; 2],
    /// ms por cuadro de cada paso de `PASOS_DETECTOR`.
    pub ms_pasos: [f32; 7],
}

#[derive(Default)]
struct AcumDetector {
    llamadas: u64,
    rescates: u64,
    px: u64,
    zona_completa: u64,
    contornos: u64,
    pupila: [u64; 2],
    t_pasos: [std::time::Duration; 6],
    t_total: std::time::Duration,
}

thread_local! {
    static ACUM_DET: std::cell::RefCell<AcumDetector> = std::cell::RefCell::new(AcumDetector::default());
}

thread_local! {
    /// Diagnostico (`SIEV_MOTIVO`): ultimo motivo de rechazo y umbrales [semilla, usado].
    static MOTIVO: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
    static UMBRAL_DIAG: std::cell::Cell<(i16, u8)> = const { std::cell::Cell::new((-1, 0)) };
    /// Radio de referencia del ojo que se esta detectando (para el circulo inscrito):
    /// el radio del cuadro anterior se achica si se acepta una mancha chica.
    static RADIO_ESPERADO: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
    static INSCRITO_DIAG: std::cell::Cell<(f32, f32)> = const { std::cell::Cell::new((0.0, 0.0)) };
}

/// Mediana de los radios confiables; None con menos de 30.
fn mediana_radios(r: &std::collections::VecDeque<f32>) -> Option<f32> {
    if r.len() < 30 {
        return None;
    }
    let mut v: Vec<f32> = r.iter().copied().collect();
    let m = v.len() / 2;
    v.select_nth_unstable_by(m, |a, b| a.total_cmp(b));
    Some(v[m])
}

fn motivo(m: &'static str) {
    MOTIVO.with(|c| c.set(m));
}

fn motivo_leer() -> &'static str {
    MOTIVO.with(|c| c.get())
}

fn acum_det(f: impl FnOnce(&mut AcumDetector)) {
    if DETALLE_DET.load(Ordering::Relaxed) {
        ACUM_DET.with(|a| f(&mut a.borrow_mut()));
    }
}

/// Cuenta una llamada al detector y su tiempo total al salir de ella.
struct GuardiaDetector(std::time::Instant);

impl Drop for GuardiaDetector {
    fn drop(&mut self) {
        let d = self.0.elapsed();
        acum_det(|a| {
            a.llamadas += 1;
            a.t_total += d;
        });
    }
}

/// Entrega el detalle acumulado en `cuadros` cuadros y lo reinicia.
fn tomar_detalle_detector(cuadros: f32) -> DetalleDetector {
    if !DETALLE_DET.load(Ordering::Relaxed) {
        ACUM_DET.with(|a| *a.borrow_mut() = AcumDetector::default());
        return DetalleDetector::default();
    }
    ACUM_DET.with(|a| {
        let a = std::mem::take(&mut *a.borrow_mut());
        let n = cuadros.max(1.0);
        let llam = a.llamadas.max(1) as f32;
        let mut ms_pasos = [0f32; 7];
        let mut suma = std::time::Duration::ZERO;
        for (m, t) in ms_pasos.iter_mut().zip(a.t_pasos) {
            *m = t.as_secs_f32() * 1000.0 / n;
            suma += t;
        }
        ms_pasos[6] = a.t_total.saturating_sub(suma).as_secs_f32() * 1000.0 / n;
        DetalleDetector {
            activo: true,
            llamadas: a.llamadas as f32 / n,
            rescates: a.rescates as f32 / n,
            px_por_llamada: a.px as f32 / llam,
            zona_completa_pct: a.zona_completa as f32 * 100.0 / llam,
            contornos: a.contornos as f32 / llam,
            pupila_pct: [a.pupila[0] as f32 * 100.0 / n, a.pupila[1] as f32 * 100.0 / n],
            ms_pasos,
        }
    })
}

/// ROI manual para un ojo: límites superior, inferior, nasal y temporal
/// Los valores son relativos (0.0 a 1.0) respecto al área de cada ojo en la imagen combinada
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ManualEyeRoi {
    pub top: f32,      // Límite superior (0.0 = arriba)
    pub bottom: f32,   // Límite inferior (1.0 = abajo)
    pub nasal: f32,    // Límite nasal (hacia el centro de la cara)
    pub temporal: f32, // Límite temporal (hacia afuera)
}

impl Default for ManualEyeRoi {
    fn default() -> Self {
        Self {
            top: 0.1,
            bottom: 0.9,
            nasal: 0.1,
            temporal: 0.9,
        }
    }
}

/// Parametros de la zona fija por paciente (ver `NativeVideoManager::zona_fija`).
#[derive(Clone, Copy, Debug)]
pub struct ZonaFijaCfg {
    /// Diametro real del iris, para sacar los px/mm de cada ojo.
    pub iris_mm: f32,
    /// Radio del globo ocular (mm).
    pub globo_mm: f32,
    /// Recorrido maximo de la mirada (grados) en horizontal y vertical.
    pub alcance_h_deg: f32,
    pub alcance_v_deg: f32,
    /// Inferencias de la IA seguidas y coherentes para dar la ubicacion por estable.
    pub k_estable: usize,
    /// Dispersion maxima de la ubicacion (fraccion del radio del iris).
    pub tol_estable: f32,
    /// Segundos sin pupila para volver a ubicar.
    pub seg_sin_pupila: f64,
    /// Segundos con la pupila pegada al borde de la zona para volver a ubicar.
    pub seg_borde: f64,
    /// Fraccion de la zona (por lado) que cuenta como borde.
    pub frac_borde: f32,
    /// Durante el examen la IA sigue corriendo (cada `ia_cada`) solo como juez de
    /// ojo cerrado: no mueve cajas ni pista.
    pub juez_ia: bool,
    /// Filtros de falsos positivos con ojo cerrado (sin IA); 0 / false = apagado.
    /// Contraste pupila-anillo (media del anillo 1,5-2,3 r sobre media interior)
    /// minimo al ADQUIRIR la pupila (sin pista de cuadros anteriores).
    pub fp_contraste_adq: f32,
    /// Idem, exigido tambien mientras se sigue la pupila.
    pub fp_contraste: f32,
    /// Al adquirir, el radio debe estar en [0,6, 1,6] x el radio de pupilas confiables.
    pub fp_radio: bool,
    /// Radio dentro de [fp_radio_min, fp_radio_max] x el radio de pupilas confiables, tambien siguiendo.
    pub fp_radio_siempre: bool,
    pub fp_radio_min: f32,
    pub fp_radio_max: f32,
    /// Ojo cerrado si la fraccion de pixeles oscuros de la zona cae bajo este
    /// factor de la del ojo abierto del paciente.
    pub fp_oscuro: f32,
    /// Al adquirir, la pupila no puede estar mas lejos de la ultima que 80 px + 600 px/s.
    pub fp_salto: bool,
}

impl ZonaFijaCfg {
    /// Mejor combinacion medida en real2 (02-12-2026): zona oscura 0,6 + radio
    /// entre 0,3 y 2,5 veces el de las pupilas confiables.
    pub fn con_filtros_fp(mut self) -> Self {
        self.fp_oscuro = 0.6;
        self.fp_radio_siempre = true;
        self.fp_radio_min = 0.3;
        self.fp_radio_max = 2.5;
        self
    }
}

impl Default for ZonaFijaCfg {
    fn default() -> Self {
        Self {
            iris_mm: 11.7,
            globo_mm: 12.0,
            alcance_h_deg: 30.0,
            alcance_v_deg: 18.0,
            k_estable: 8,
            tol_estable: 0.3,
            seg_sin_pupila: 1.0,
            seg_borde: 2.0,
            frac_borde: 0.1,
            juez_ia: false,
            fp_contraste_adq: 0.0,
            fp_contraste: 0.0,
            fp_radio: false,
            fp_radio_siempre: false,
            fp_radio_min: 0.4,
            fp_radio_max: 2.0,
            fp_oscuro: 0.0,
            fp_salto: false,
        }
    }
}

/// Estado de la zona fija de un ojo.
#[derive(Default)]
struct ZonaOjo {
    zona: Option<[u32; 4]>,
    /// La IA esta (re)ubicando este ojo.
    activa: bool,
    buf: Vec<[f32; 3]>,
    /// Ubicacion estable (iris [cx, cy, r]) con que se armo la zona.
    est: Option<[f32; 3]>,
    /// Referencias del ojo abierto del paciente (pupilas confiables).
    radio_hist: Option<f32>,
    oscuro_ref: Option<f32>,
    ult_pos: Option<(f32, f32, f64)>,
    sin_pupila_desde: Option<f64>,
    borde_desde: Option<f64>,
}

impl ZonaOjo {
    /// Las referencias del ojo abierto se vuelven a aprender.
    fn olvidar_referencias(&mut self) {
        self.radio_hist = None;
        self.oscuro_ref = None;
    }
}

/// Radio de pupila creible para un iris de radio `r_iris` (pupila de 2 a 8 mm
/// en un iris de ~11,7 mm, con holgura).
fn radio_pupila_creible(r: f32, r_iris: f32) -> bool {
    r >= 0.12 * r_iris && r <= 0.85 * r_iris
}

pub struct NativeVideoManager {
    running: Arc<AtomicBool>,
    /// Sube en cada inicio de captura (ver `Vivo`).
    generacion: Arc<AtomicU64>,
    starting: Arc<AtomicBool>,  // Bloquea nuevas llamadas mientras se está iniciando
    bus: Arc<EventBus>,
    eye_processor: Arc<Mutex<EyeProcessor>>,
    threshold: Arc<Mutex<[u8; 2]>>,      // [right, left]
    erode: Arc<Mutex<[u8; 2]>>,          // [right, left]
    nose_width: Arc<Mutex<f32>>,
    eye_height: Arc<Mutex<f32>>,
    /// Pedido de olvidar el ancla de la IA (nueva prueba / paciente).
    reiniciar_ancla: Arc<AtomicBool>,
    /// Ganancia de movimiento entre ojos (capa del reflejo) aprendida en el examen en
    /// curso: valor inicial de la capa en la prueba siguiente. Solo en memoria.
    ganancia_ojos: Arc<Mutex<crate::vng::reflejo::GananciaOjos>>,
    /// Examen en curso (`fijar_examen`) y pedido de olvidar la ganancia al cambiarlo.
    examen_actual: Mutex<Option<i64>>,
    olvidar_ganancia: Arc<AtomicBool>,
    /// Margen de la caja de iris de la IA, en fraccion del diametro del iris.
    ia_margen: Arc<Mutex<f32>>,
    /// Si la IA no ve el iris de un ojo, ese ojo se da por cerrado.
    ia_juez: Arc<AtomicBool>,
    /// Vista previa en cada cuadro (y sin descartar): para videos de depuracion.
    preview_cada_cuadro: Arc<AtomicBool>,
    usar_ia: Arc<AtomicBool>,
    /// Zona fija por paciente: la IA solo ubica el iris al inicio (y al
    /// re-ubicar); durante el examen trabaja el detector clasico.
    zona_fija: Arc<AtomicBool>,
    zona_cfg: Arc<Mutex<ZonaFijaCfg>>,
    ia_cada: Arc<Mutex<u32>>,
    rendimiento: Arc<Mutex<Rendimiento>>,
    // ROI manual para cada ojo [derecho, izquierdo]
    manual_roi_right: Arc<Mutex<ManualEyeRoi>>,
    manual_roi_left: Arc<Mutex<ManualEyeRoi>>,
    // Suavizado gaussiano (sigma)
    smooth_sigma: Arc<Mutex<f32>>,
    // Ajustes de imagen
    brightness: Arc<Mutex<i32>>,  // -100 a +100
    contrast: Arc<Mutex<f32>>,    // 0.0 a 3.0 (1.0 = sin cambio)
    // Modo debug: muestra máscaras de umbralización
    show_debug: Arc<AtomicBool>,
    /// Capas sobre la vista previa (bits `CAPA_*`).
    capas: Arc<AtomicU32>,
    // Session recorder for eye data
    active_recorder: Arc<Mutex<Option<SessionRecorder>>>,
    /// Video de la prueba en curso (AV1 del recorte y/o MJPEG crudo).
    salida_video: Arc<Mutex<Option<SalidaVideo>>>,
    salida_video_gen: Arc<AtomicU64>,
    video_perdidos: Arc<AtomicU64>,
    // Capture dimensions (for video recorder initialization)
    capture_width: Arc<Mutex<u32>>,
    capture_height: Arc<Mutex<u32>>,
    // Combined ROI image dimensions (actual output frame size)
    combined_w: Arc<AtomicU32>,
    combined_h: Arc<AtomicU32>,
    // Tracking parameters (configurable from UI)
    min_circularity: Arc<Mutex<f32>>,
    min_area: Arc<Mutex<u32>>,
    max_area_ratio: Arc<Mutex<f32>>,
    blink_detection: Arc<AtomicBool>,
    blink_white_ratio: Arc<Mutex<f32>>,
    lost_tolerance: Arc<Mutex<u32>>,
    velocity_margin_factor: Arc<Mutex<f32>>,
    aspect_ratio_min: Arc<Mutex<f32>>,
    aspect_ratio_max: Arc<Mutex<f32>>,
    // Mejoras para imagen de baja calidad (apagadas = detector de referencia)
    opciones_detector: Arc<Mutex<OpcionesDetector>>,
}

/// Capa de la vista previa: zona de busqueda de cada ojo con su etiqueta.
pub const CAPA_ZONAS: u32 = 1;
/// Capa de la vista previa: cruz sobre la pupila detectada.
pub const CAPA_PUPILA: u32 = 2;

/// Hilo de inferencia: recibe el cuadro combinado mas reciente (si esta
/// ocupado, el cuadro se descarta) y devuelve las cajas de anclaje.
struct HiloIa {
    tx: std::sync::mpsc::SyncSender<GrayImage>,
    rx: std::sync::mpsc::Receiver<Option<ResultadoIa>>,
}

impl HiloIa {
    #[cfg(not(feature = "onnx"))]
    fn spawn(session: Session) -> Self {
        match session {}
    }

    #[cfg(feature = "onnx")]
    fn spawn(mut session: Session) -> Self {
        let (tx, rx_img) = std::sync::mpsc::sync_channel::<GrayImage>(1);
        let (tx_res, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            // Termina solo cuando el bucle de captura suelta el emisor.
            // Responde siempre, tambien "no vi nada": eso indica ojo cerrado.
            while let Ok(img) = rx_img.recv() {
                // Un panico en la inferencia no debe matar el hilo en silencio:
                // se avisa y el cuadro cuenta como "no vio nada".
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    NativeVideoManager::inferencia_onnx(&mut session, &img)
                }))
                .unwrap_or_else(|_| {
                    eprintln!("[IA] Panico en la inferencia ONNX; cuadro sin resultado");
                    None
                });
                if tx_res.send(r).is_err() {
                    break;
                }
            }
        });
        Self { tx, rx }
    }

    fn enviar(&self, img: &GrayImage) {
        let _ = self.tx.try_send(img.clone());
    }

    /// Ultima respuesta disponible, si llego alguna desde la llamada anterior.
    /// `Some(None)` = la IA corrio y no encontro ningun ojo.
    fn recibir(&self) -> Option<Option<ResultadoIa>> {
        self.rx.try_iter().last()
    }
}

/// Resultado de la IA por ojo.
struct ResultadoIa {
    /// Caja del ojo [x1, y1, x2, y2] en la imagen combinada.
    eye_right: Option<[u32; 4]>,
    eye_left: Option<[u32; 4]>,
    /// Iris [cx, cy, radio]. El bucle amplia la caja con `ia_margen`.
    iris_right: Option<[f32; 3]>,
    iris_left: Option<[f32; 3]>,
}

/// Elipse de la pupila: arco minimo del borde visible (grados) y desplazamiento maximo
/// del centro respecto del de la mancha (en radios). Medidos en el banco (02-12-2026).
const ELIPSE_ARCO_MIN: f32 = 120.0;
const ELIPSE_DESPLAZ_MAX: f32 = 0.45;

impl NativeVideoManager {
    pub fn new(
        bus: Arc<EventBus>,
        eye_processor: Arc<Mutex<EyeProcessor>>,
        active_recorder: Arc<Mutex<Option<SessionRecorder>>>,
    ) -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            generacion: Arc::new(AtomicU64::new(0)),
            starting: Arc::new(AtomicBool::new(false)),
            bus,
            eye_processor,
            threshold: Arc::new(Mutex::new([40, 40])),
            erode: Arc::new(Mutex::new([1, 1])),
            nose_width: Arc::new(Mutex::new(0.25)),
            eye_height: Arc::new(Mutex::new(0.25)),
            reiniciar_ancla: Arc::new(AtomicBool::new(false)),
            ganancia_ojos: Arc::new(Mutex::new(Default::default())),
            examen_actual: Mutex::new(None),
            olvidar_ganancia: Arc::new(AtomicBool::new(false)),
            // 0.05-0.3 rinden igual con la pista de la IA (mark1_dev_2min);
            // 0.15 deja la ventana mas chica sin perder el ojo al moverse.
            ia_margen: Arc::new(Mutex::new(0.15)),
            ia_juez: Arc::new(AtomicBool::new(true)),
            preview_cada_cuadro: Arc::new(AtomicBool::new(false)),
            usar_ia: Arc::new(AtomicBool::new(false)),
            zona_fija: Arc::new(AtomicBool::new(false)),
            zona_cfg: Arc::new(Mutex::new(ZonaFijaCfg::default())),
            ia_cada: Arc::new(Mutex::new(10)),
            rendimiento: Arc::new(Mutex::new(Rendimiento::default())),
            manual_roi_right: Arc::new(Mutex::new(ManualEyeRoi::default())),
            manual_roi_left: Arc::new(Mutex::new(ManualEyeRoi::default())),
            smooth_sigma: Arc::new(Mutex::new(2.5)),
            brightness: Arc::new(Mutex::new(0)),
            contrast: Arc::new(Mutex::new(1.0)),
            show_debug: Arc::new(AtomicBool::new(false)),
            capas: Arc::new(AtomicU32::new(CAPA_ZONAS | CAPA_PUPILA)),
            active_recorder,
            salida_video: Arc::new(Mutex::new(None)),
            salida_video_gen: Arc::new(AtomicU64::new(0)),
            video_perdidos: Arc::new(AtomicU64::new(0)),
            capture_width: Arc::new(Mutex::new(0)),
            capture_height: Arc::new(Mutex::new(0)),
            combined_w: Arc::new(AtomicU32::new(0)),
            combined_h: Arc::new(AtomicU32::new(0)),
            min_circularity: Arc::new(Mutex::new(0.55)),
            min_area: Arc::new(Mutex::new(30)),
            max_area_ratio: Arc::new(Mutex::new(0.6)),
            blink_detection: Arc::new(AtomicBool::new(true)),
            blink_white_ratio: Arc::new(Mutex::new(0.60)),
            lost_tolerance: Arc::new(Mutex::new(5)),
            velocity_margin_factor: Arc::new(Mutex::new(2.0)),
            aspect_ratio_min: Arc::new(Mutex::new(0.4)),
            aspect_ratio_max: Arc::new(Mutex::new(2.5)),
            opciones_detector: Arc::new(Mutex::new(OpcionesDetector::default())),
        }
    }

    pub fn set_brightness(&self, value: i32) {
        if let Ok(mut b) = self.brightness.lock() {
            *b = value.clamp(-100, 100);
            println!("[IMAGE] Brillo: {}", *b);
        }
    }

    pub fn set_contrast(&self, value: f32) {
        if let Ok(mut c) = self.contrast.lock() {
            // Convertir de 0-100 a 0.5-2.0
            *c = 0.5 + (value / 100.0) * 1.5;
            println!("[IMAGE] Contraste: {:.2}", *c);
        }
    }

    pub fn set_threshold(&self, value: u8) {
        if let Ok(mut t) = self.threshold.lock() {
            t[0] = value;
            t[1] = value;
            println!("[THRESHOLD] Configurado ambos ojos a: {}", value);
        }
    }

    /// Configura el threshold para cada ojo por separado
    pub fn set_thresholds(&self, right: u8, left: u8) {
        if let Ok(mut t) = self.threshold.lock() {
            t[0] = right;
            t[1] = left;
            println!("[THRESHOLD] Der={}, Izq={}", right, left);
        }
    }

    pub fn set_nose_width(&self, value: f32) {
        if let Ok(mut n) = self.nose_width.lock() {
            // Fraccion del ancho: fuera de [0, 1] el recorte no tiene sentido
            // (con >1 el ancho de los ojos se desbordaba y reservaba sin limite).
            *n = value.clamp(0.0, 1.0);
        }
    }

    pub fn set_eye_height(&self, value: f32) {
        if let Ok(mut e) = self.eye_height.lock() {
            // Con >= 0.45 la zona ya cubre todo el alto: 1.0 no recorta nada valido.
            *e = value.clamp(0.0, 1.0);
        }
    }

    /// Con IA activa: si no ve el iris de un ojo, no se acepta pupila en ese
    /// ojo (evita falsos positivos en pestañas con el ojo cerrado).
    pub fn set_ia_closed_eye_judge(&self, enabled: bool) {
        self.ia_juez.store(enabled, Ordering::SeqCst);
    }

    /// Emite la vista previa de cada cuadro (normalmente ~30 por segundo).
    pub fn set_preview_every_frame(&self, enabled: bool) {
        self.preview_cada_cuadro.store(enabled, Ordering::SeqCst);
    }

    /// Margen alrededor del iris detectado por la IA (fraccion del diametro).
    pub fn set_ia_margin(&self, value: f32) {
        if let Ok(mut e) = self.ia_margen.lock() {
            *e = value.clamp(0.0, 1.5);
        }
    }

    /// Configura la ROI manual del ojo derecho
    pub fn set_manual_roi_right(&self, top: f32, bottom: f32, nasal: f32, temporal: f32) {
        if let Ok(mut roi) = self.manual_roi_right.lock() {
            roi.top = top.clamp(0.0, 1.0);
            roi.bottom = bottom.clamp(0.0, 1.0);
            roi.nasal = nasal.clamp(0.0, 1.0);
            roi.temporal = temporal.clamp(0.0, 1.0);
            println!("[ROI] Ojo derecho configurado: top={:.2}, bottom={:.2}, nasal={:.2}, temporal={:.2}",
                roi.top, roi.bottom, roi.nasal, roi.temporal);
        }
    }

    /// Configura la ROI manual del ojo izquierdo
    pub fn set_manual_roi_left(&self, top: f32, bottom: f32, nasal: f32, temporal: f32) {
        if let Ok(mut roi) = self.manual_roi_left.lock() {
            roi.top = top.clamp(0.0, 1.0);
            roi.bottom = bottom.clamp(0.0, 1.0);
            roi.nasal = nasal.clamp(0.0, 1.0);
            roi.temporal = temporal.clamp(0.0, 1.0);
            println!("[ROI] Ojo izquierdo configurado: top={:.2}, bottom={:.2}, nasal={:.2}, temporal={:.2}",
                roi.top, roi.bottom, roi.nasal, roi.temporal);
        }
    }

    /// Obtiene las ROIs manuales actuales
    pub fn get_manual_rois(&self) -> (ManualEyeRoi, ManualEyeRoi) {
        let right = self.manual_roi_right.lock().map(|r| *r).unwrap_or_default();
        let left = self.manual_roi_left.lock().map(|l| *l).unwrap_or_default();
        (right, left)
    }

    /// Cada cuantos cuadros corre la IA (1 = todos). Por defecto 10.
    /// Estado del regulador de rendimiento (con camara en vivo).
    pub fn rendimiento(&self) -> Rendimiento {
        *self.rendimiento.lock().unwrap()
    }

    /// Zona fija por paciente (requiere IA activada: solo la usa para ubicar).
    /// Empieza (Some) o termina (None) el video de la prueba. Al terminar se
    /// sueltan los canales y los hilos que codifican cierran sus archivos.
    /// Reinicia el contador de cuadros perdidos.
    pub fn set_salida_video(&self, salida: Option<SalidaVideo>) {
        *self.salida_video.lock().unwrap() = salida;
        self.video_perdidos.store(0, Ordering::SeqCst);
        self.salida_video_gen.fetch_add(1, Ordering::SeqCst);
    }

    /// Cuadros que no entraron al video porque el codificador iba atrasado.
    pub fn video_perdidos(&self) -> u64 {
        self.video_perdidos.load(Ordering::SeqCst)
    }

    pub fn set_zona_fija(&self, enabled: bool) {
        self.zona_fija.store(enabled, Ordering::SeqCst);
    }

    pub fn set_zona_fija_cfg(&self, cfg: ZonaFijaCfg) {
        *self.zona_cfg.lock().unwrap() = cfg;
    }

    pub fn set_ia_cada(&self, cada: u32) {
        *self.ia_cada.lock().unwrap() = cada.max(1);
    }

    /// Activa o desactiva la IA
    pub fn set_usar_ia(&self, enabled: bool) {
        self.usar_ia.store(enabled, Ordering::SeqCst);
        println!("[IA] {}", if enabled { "Activado" } else { "Desactivado - usando ROI manual" });
    }

    /// Que se dibuja sobre la vista previa: la zona de cada ojo (circulo de
    /// la IA o caja manual, con su etiqueta) y la cruz de la pupila detectada.
    pub fn set_capas(&self, zonas: bool, pupila: bool) {
        let v = if zonas { CAPA_ZONAS } else { 0 } | if pupila { CAPA_PUPILA } else { 0 };
        self.capas.store(v, Ordering::Relaxed);
    }

    /// Activa o desactiva el modo debug (muestra máscaras de umbralización)
    pub fn set_show_debug(&self, enabled: bool) {
        self.show_debug.store(enabled, Ordering::SeqCst);
        println!("[DEBUG] Modo debug {}", if enabled { "activado - mostrando máscaras" } else { "desactivado" });
    }

    /// Configura el sigma del suavizado gaussiano (mínimo 0.1)
    pub fn set_smooth(&self, sigma: f32) {
        if let Ok(mut s) = self.smooth_sigma.lock() {
            // Mínimo 0.1 para evitar panic; NaN pasaria el clamp: va el default.
            *s = if sigma.is_finite() { sigma.clamp(0.1, 10.0) } else { 2.5 };
            println!("[SMOOTH] Sigma configurado a: {:.1}", *s);
        }
    }

    /// Obtiene el valor actual de smooth
    pub fn get_smooth(&self) -> f32 {
        self.smooth_sigma.lock().map(|s| *s).unwrap_or(2.5)
    }

    pub fn set_min_circularity(&self, value: f32) {
        if let Ok(mut v) = self.min_circularity.lock() {
            *v = value.clamp(0.2, 0.9);
        }
    }

    pub fn set_min_area(&self, value: u32) {
        if let Ok(mut v) = self.min_area.lock() {
            *v = value.clamp(10, 200);
        }
    }

    pub fn set_max_area_ratio(&self, value: f32) {
        if let Ok(mut v) = self.max_area_ratio.lock() {
            *v = value.clamp(0.2, 0.9);
        }
    }

    pub fn set_blink_detection(&self, enabled: bool) {
        self.blink_detection.store(enabled, Ordering::SeqCst);
    }

    pub fn set_blink_white_ratio(&self, value: f32) {
        if let Ok(mut v) = self.blink_white_ratio.lock() {
            *v = value.clamp(0.3, 0.9);
        }
    }

    pub fn set_lost_tolerance(&self, value: u32) {
        if let Ok(mut v) = self.lost_tolerance.lock() {
            *v = value.clamp(2, 30);
        }
    }

    pub fn set_velocity_margin_factor(&self, value: f32) {
        if let Ok(mut v) = self.velocity_margin_factor.lock() {
            *v = value.clamp(0.5, 5.0);
        }
    }

    pub fn set_aspect_ratio_min(&self, value: f32) {
        if let Ok(mut v) = self.aspect_ratio_min.lock() {
            *v = value.clamp(0.1, 1.0);
        }
    }

    pub fn set_aspect_ratio_max(&self, value: f32) {
        if let Ok(mut v) = self.aspect_ratio_max.lock() {
            *v = value.clamp(1.0, 5.0);
        }
    }

    pub fn start_capture(&self, camera_id: u32, width: u32, height: u32, fps: u32, model_path: String) -> Result<(), String> {
        self.start_capture_inner(camera_id, width, height, fps, model_path, None, None)
    }

    /// FASE 1' (andamiaje temporal). Reproduce una secuencia PGM por el bucle de
    /// captura real y escribe la traza. Sincrono: retorna al agotarse la secuencia.
    pub fn run_pgm_sequence(&self, seq: PgmSequence, trace_path: PathBuf, model_path: String) -> Result<(), String> {
        let (w, h) = (seq.width, seq.height);
        self.start_capture_inner(0, w, h, 0, model_path, Some(seq), Some(trace_path))
    }

    fn start_capture_inner(&self, camera_id: u32, width: u32, height: u32, fps: u32, model_path: String, sequence: Option<PgmSequence>, trace_path: Option<PathBuf>) -> Result<(), String> {
        // Usar compare_exchange para evitar múltiples llamadas concurrentes
        if self.starting.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            // Ya hay otra llamada en progreso, ignorar esta
            return Ok(());
        }

        // Si ya está corriendo, primero detener y esperar
        if self.running.load(Ordering::SeqCst) {
            self.running.store(false, Ordering::SeqCst);
            // Esperar a que el thread anterior libere la cámara
            std::thread::sleep(std::time::Duration::from_millis(300));
        }

        // Nueva generacion: un hilo anterior que siga vivo se da por detenido.
        let mia = self.generacion.fetch_add(1, Ordering::SeqCst) + 1;
        self.running.store(true, Ordering::SeqCst);
        println!("[SIEV] Iniciando captura: cámara={}, {}x{}@{}", camera_id, width, height, fps);

        // Liberar el flag de starting
        self.starting.store(false, Ordering::SeqCst);
        let running = Vivo { running: self.running.clone(), generacion: self.generacion.clone(), mia };
        let running_fin = running.clone();
        let bus = self.bus.clone();
        let bus_fin = self.bus.clone();
        let eye_proc = self.eye_processor.clone();
        let threshold_ref = self.threshold.clone();
        let erode_ref = self.erode.clone();
        let nose_ref = self.nose_width.clone();
        let eye_h_ref = self.eye_height.clone();
        let ia_margen_ref = self.ia_margen.clone();
        let ia_juez_ref = self.ia_juez.clone();
        let preview_todo_ref = self.preview_cada_cuadro.clone();
        let usar_ia_ref = self.usar_ia.clone();
        let zona_fija_ref = self.zona_fija.clone();
        let zona_cfg_ref = self.zona_cfg.clone();
        let ia_cada_ref = self.ia_cada.clone();
        let rendimiento_ref = self.rendimiento.clone();
        let manual_roi_right_ref = self.manual_roi_right.clone();
        let manual_roi_left_ref = self.manual_roi_left.clone();
        let smooth_ref = self.smooth_sigma.clone();
        let brightness_ref = self.brightness.clone();
        let contrast_ref = self.contrast.clone();
        let show_debug_ref = self.show_debug.clone();
        let capas_ref = self.capas.clone();
        let recorder_ref = self.active_recorder.clone();
        let salida_video_ref = self.salida_video.clone();
        let salida_video_gen_ref = self.salida_video_gen.clone();
        let video_perdidos_ref = self.video_perdidos.clone();
        let capture_w_ref = self.capture_width.clone();
        let capture_h_ref = self.capture_height.clone();
        let combined_w_ref = self.combined_w.clone();
        let combined_h_ref = self.combined_h.clone();
        let min_circularity_ref = self.min_circularity.clone();
        let min_area_ref = self.min_area.clone();
        let max_area_ratio_ref = self.max_area_ratio.clone();
        let blink_detection_ref = self.blink_detection.clone();
        let blink_white_ratio_ref = self.blink_white_ratio.clone();
        let lost_tolerance_ref = self.lost_tolerance.clone();
        let velocity_margin_factor_ref = self.velocity_margin_factor.clone();
        let aspect_ratio_min_ref = self.aspect_ratio_min.clone();
        let aspect_ratio_max_ref = self.aspect_ratio_max.clone();
        let opciones_ref = self.opciones_detector.clone();
        let reiniciar_ancla = self.reiniciar_ancla.clone();
        let ganancia_ojos_ref = self.ganancia_ojos.clone();
        let olvidar_ganancia = self.olvidar_ganancia.clone();

        let sequence_mode = sequence.is_some();
        let work = move || {
            // FASE 1': fuente en disco y tap de traza (andamiaje temporal)
            let mut seq = sequence;
            // Cuadros por segundo para los tiempos de la capa del reflejo: los de la
            // secuencia, o los pedidos a la camara (120 si no se sabe).
            let fps_capa = seq.as_ref().map_or(if fps > 0 { fps as f32 } else { 120.0 }, |s| s.fps() as f32);
            let mut trace = trace_path.as_ref().and_then(|p| TraceWriter::create(p).ok());

            // Productor: captura y decodifica en su propio hilo, asi la
            // decodificacion del cuadro siguiente corre mientras se procesa el
            // actual (el maximo de fps depende de la etapa mas lenta, no de la
            // suma). Canal de 1: a lo mas un cuadro decodificado en espera; el
            // orden de los cuadros no cambia (secuencias reproducibles).
            let (tx_cuadro, rx_cuadro) = std::sync::mpsc::sync_channel::<CuadroDecodificado>(1);
            let productor = {
                let running = running.clone();
                let bus = bus.clone();
                let capture_w_ref = capture_w_ref.clone();
                let capture_h_ref = capture_h_ref.clone();
                let nose_ref = nose_ref.clone();
                let eye_h_ref = eye_h_ref.clone();
                // Decodificar del todo solo las zonas de los ojos (SIEV_DECOD_ZONAS=0 lo apaga).
                let decod_zonas = std::env::var("SIEV_DECOD_ZONAS").map(|v| v != "0").unwrap_or(true);
                let mut seq = seq.take();
                thread::Builder::new().name("siev-captura".into()).spawn(move || {
                    // La camara se abre y se usa solo en este hilo.
                    // Abrir cámara con fallback de formatos
                    let index = CameraIndex::Index(camera_id);

                    // Lista de formatos a intentar (el solicitado primero, luego fallbacks)
                    let formats_to_try = [
                        (width, height, fps),
                        (width, height, 240),  // Mismo tamaño, FPS alto
                        (width, height, 120),  // Mismo tamaño, FPS medio
                        (width, height, 60),   // Mismo tamaño, FPS bajo
                        (640, 480, 120),       // Formato común
                        (640, 480, 60),
                        (640, 400, 240),
                        (640, 360, 240),
                        (800, 600, 120),
                        (1280, 720, 120),
                    ];

                    let mut nokhwa_camera: Option<Camera> = None;
                    let mut v4l_stream: Option<v4l::io::mmap::Stream> = None;
                    let mut actual_format = (width, height);

                    // Intentar nokhwa primero
                    for (w, h, f) in formats_to_try {
                        if seq.is_some() { break; }  // FASE 1': fuente en disco, no se abre camara
                        let format = CameraFormat::new(Resolution::new(w, h), FrameFormat::MJPEG, f);
                        let requested = RequestedFormat::new::<LumaFormat>(RequestedFormatType::Closest(format));

                        match Camera::new(index.clone(), requested) {
                            Ok(mut c) => {
                                if c.open_stream().is_ok() {
                                    if w != width || h != height || f != fps {
                                        println!("[SIEV] Formato {}x{}@{} no disponible, usando {}x{}@{}", width, height, fps, w, h, f);
                                    }
                                    actual_format = (w, h);
                                    nokhwa_camera = Some(c);
                                    break;
                                }
                            }
                            Err(_) => continue,
                        }
                    }

                    // Si nokhwa falló, intentar v4l directo
                    if nokhwa_camera.is_none() && seq.is_none() {
                        println!("[SIEV] nokhwa falló para cámara {}, intentando v4l directo...", camera_id);
                        if let Ok(dev) = v4l::Device::new(camera_id as usize) {
                            let mjpg = v4l::FourCC::new(b"MJPG");
                            let mut opened = false;

                            for &(w, h, _f) in &formats_to_try {
                                let fmt = v4l::Format::new(w, h, mjpg);
                                match V4lCapture::set_format(&dev, &fmt) {
                                    Ok(actual) if actual.fourcc == mjpg => {
                                        match v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4) {
                                            Ok(stream) => {
                                                actual_format = (actual.width, actual.height);
                                                println!("[SIEV] Cámara {} abierta con v4l directo: {}x{}", camera_id, actual.width, actual.height);
                                                v4l_stream = Some(stream);
                                                opened = true;
                                                break;
                                            }
                                            Err(e) => {
                                                println!("[SIEV] v4l stream falló para {}x{}: {:?}", w, h, e);
                                                continue;
                                            }
                                        }
                                    }
                                    _ => continue,
                                }
                            }

                            if !opened {
                                // Intentar sin especificar formato (usar el default de la cámara)
                                if let Ok(current_fmt) = V4lCapture::format(&dev) {
                                    if let Ok(stream) = v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4) {
                                        actual_format = (current_fmt.width, current_fmt.height);
                                        println!("[SIEV] Cámara {} abierta con formato default v4l: {}x{} {:?}",
                                            camera_id, current_fmt.width, current_fmt.height, current_fmt.fourcc);
                                        v4l_stream = Some(stream);
                                    }
                                }
                            }
                        }
                    }

                    // Si no se pudo abrir la cámara, entrar en modo polling
                    if nokhwa_camera.is_none() && v4l_stream.is_none() && seq.is_none() {
                        println!("[SIEV] Cámara {} no disponible, esperando conexión...", camera_id);
                        bus.broadcast(&TrackEvent::CameraStatus {
                            status: "disconnected".to_string(),
                        });

                        loop {
                            if !running.load(Ordering::SeqCst) {
                                println!("[SIEV] Polling de cámara cancelado");
                                return;
                            }

                            std::thread::sleep(std::time::Duration::from_millis(500));

                            if !running.load(Ordering::SeqCst) {
                                return;
                            }

                            // Intentar abrir la cámara de nuevo
                            for &(w, h, f) in &formats_to_try {
                                let format = CameraFormat::new(Resolution::new(w, h), FrameFormat::MJPEG, f);
                                let requested = RequestedFormat::new::<LumaFormat>(RequestedFormatType::Closest(format));

                                match Camera::new(index.clone(), requested) {
                                    Ok(mut c) => {
                                        if c.open_stream().is_ok() {
                                            actual_format = (w, h);
                                            nokhwa_camera = Some(c);
                                            break;
                                        }
                                    }
                                    Err(_) => continue,
                                }
                            }

                            // Si nokhwa no funcionó, intentar v4l
                            if nokhwa_camera.is_none() {
                                if let Ok(dev) = v4l::Device::new(camera_id as usize) {
                                    let mjpg = v4l::FourCC::new(b"MJPG");
                                    for &(w, h, _f) in &formats_to_try {
                                        let fmt = v4l::Format::new(w, h, mjpg);
                                        if let Ok(actual) = V4lCapture::set_format(&dev, &fmt) {
                                            if actual.fourcc == mjpg {
                                                if let Ok(stream) = v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4) {
                                                    actual_format = (actual.width, actual.height);
                                                    v4l_stream = Some(stream);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if nokhwa_camera.is_some() || v4l_stream.is_some() {
                                println!("[SIEV] Cámara {} detectada, iniciando captura", camera_id);
                                bus.broadcast(&TrackEvent::CameraStatus {
                                    status: "connected".to_string(),
                                });
                                break;
                            }
                        }

                        // Si salimos del loop sin cámara (por stop), retornar
                        if nokhwa_camera.is_none() && v4l_stream.is_none() {
                            running.store(false, Ordering::SeqCst);
                            return;
                        }
                    }

                    if v4l_stream.is_some() {
                        println!("[SIEV] Usando captura v4l directa");
                    }

                    // Notificar al frontend que la cámara está conectada
                    bus.broadcast(&TrackEvent::CameraStatus {
                        status: "connected".to_string(),
                    });

                    // Mutables: si la camara entrega otra resolucion que la pedida
                    // (o cambia al reconectar), mandan las dimensiones del JPEG.
                    let (mut width, mut height) = actual_format;

                    // Store capture dimensions for external use (e.g., video recorder)
                    {
                        let mut cw = capture_w_ref.lock().unwrap_or_else(|e| e.into_inner());
                        *cw = width;
                        let mut ch = capture_h_ref.lock().unwrap_or_else(|e| e.into_inner());
                        *ch = height;
                    }

                    // NOTA: No configuramos auto-exposición aquí porque causa panic en algunas webcams
                    // La exposición se puede ajustar manualmente desde la UI si es necesario

                    // Pre-configuración de Zune-JPEG
                    let zune_options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);

                    let mut consecutive_errors: u32 = 0;
                    const MAX_CONSECUTIVE_ERRORS: u32 = 10;
                    // Cuadros llegados pero inservibles (JPEG truncado o corrupto,
                    // tamano inesperado) seguidos; tras CUADROS_MALOS_MAX se avisa
                    // camara desconectada hasta que vuelva un cuadro bueno.
                    let mut cuadros_malos: u32 = 0;
                    let mut aviso_malos = false;
                    const CUADROS_MALOS_MAX: u32 = 60;
                    'captura: while running.load(Ordering::SeqCst) {
                        // FASE 1': si hay secuencia en disco, sustituye a la camara
                        // Clip MJPEG: los bytes pasan por el mismo decode que la camara.
                        let mut seq_jpeg: Option<(Vec<u8>, f64)> = None;
                        let seq_frame: Option<(GrayImage, f64)> = if let Some(ref mut s) = seq {
                            if s.es_jpeg() {
                                match s.next_jpeg() {
                                    Some(v) => seq_jpeg = Some(v),
                                    None => break 'captura,
                                }
                                None
                            } else {
                                match s.next_frame() {
                                    Some(v) => Some(v),
                                    None => break 'captura,  // secuencia agotada
                                }
                            }
                        } else {
                            None
                        };
                        let t_seq_jpeg = seq_jpeg.as_ref().map(|(_, t)| *t);

                        // Capturar frame desde nokhwa o v4l
                        let frame_bytes: Vec<u8> = if seq_frame.is_some() {
                            Vec::new()
                        } else if let Some((b, _)) = seq_jpeg {
                            b
                        } else if let Some(ref mut cam) = nokhwa_camera {
                            match cam.frame() {
                                Ok(f) => {
                                    consecutive_errors = 0;
                                    f.buffer().to_vec()
                                }
                                Err(e) => {
                                    consecutive_errors += 1;
                                    if consecutive_errors == 1 || consecutive_errors % 30 == 0 {
                                        println!("[CAM] Error capturando: {:?} (errores consecutivos: {})", e, consecutive_errors);
                                    }
                                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                                        println!("[CAM] Cámara desconectada, entrando en modo reconexión...");
                                        // Soltar la cámara actual
                                        drop(nokhwa_camera.take());
                                        bus.broadcast(&TrackEvent::CameraStatus {
                                            status: "disconnected".to_string(),
                                        });

                                        // Polling de reconexión
                                        loop {
                                            if !running.load(Ordering::SeqCst) { break 'captura; }
                                            std::thread::sleep(std::time::Duration::from_millis(500));
                                            if !running.load(Ordering::SeqCst) { break 'captura; }

                                            for &(w, h, f) in &formats_to_try {
                                                let format = CameraFormat::new(Resolution::new(w, h), FrameFormat::MJPEG, f);
                                                let requested = RequestedFormat::new::<LumaFormat>(RequestedFormatType::Closest(format));
                                                if let Ok(mut c) = Camera::new(index.clone(), requested) {
                                                    if c.open_stream().is_ok() {
                                                        println!("[CAM] Cámara reconectada: {}x{}@{}", w, h, f);
                                                        nokhwa_camera = Some(c);
                                                        break;
                                                    }
                                                }
                                            }

                                            if nokhwa_camera.is_some() {
                                                bus.broadcast(&TrackEvent::CameraStatus {
                                                    status: "connected".to_string(),
                                                });
                                                consecutive_errors = 0;
                                                break;
                                            }

                                            // Intentar v4l si nokhwa no funcionó
                                            if let Ok(dev) = v4l::Device::new(camera_id as usize) {
                                                let mjpg = v4l::FourCC::new(b"MJPG");
                                                for &(w, h, _f) in &formats_to_try {
                                                    let fmt = v4l::Format::new(w, h, mjpg);
                                                    if let Ok(actual) = V4lCapture::set_format(&dev, &fmt) {
                                                        if actual.fourcc == mjpg {
                                                            if let Ok(stream) = v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4) {
                                                                println!("[CAM] Cámara reconectada via v4l: {}x{}", actual.width, actual.height);
                                                                v4l_stream = Some(stream);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }

                                            if v4l_stream.is_some() {
                                                bus.broadcast(&TrackEvent::CameraStatus {
                                                    status: "connected".to_string(),
                                                });
                                                consecutive_errors = 0;
                                                break;
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                        } else if let Some(ref mut stream) = v4l_stream {
                            match V4lCaptureStream::next(stream) {
                                Ok((buf, meta)) => {
                                    consecutive_errors = 0;
                                    buf[..(meta.bytesused as usize).min(buf.len())].to_vec()
                                }
                                Err(e) => {
                                    consecutive_errors += 1;
                                    if consecutive_errors == 1 || consecutive_errors % 30 == 0 {
                                        println!("[CAM] Error capturando v4l: {:?} (errores consecutivos: {})", e, consecutive_errors);
                                    }
                                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                                        println!("[CAM] Cámara v4l desconectada, entrando en modo reconexión...");
                                        drop(v4l_stream.take());
                                        bus.broadcast(&TrackEvent::CameraStatus {
                                            status: "disconnected".to_string(),
                                        });

                                        loop {
                                            if !running.load(Ordering::SeqCst) { break 'captura; }
                                            std::thread::sleep(std::time::Duration::from_millis(500));
                                            if !running.load(Ordering::SeqCst) { break 'captura; }

                                            // Intentar nokhwa primero
                                            for &(w, h, f) in &formats_to_try {
                                                let format = CameraFormat::new(Resolution::new(w, h), FrameFormat::MJPEG, f);
                                                let requested = RequestedFormat::new::<LumaFormat>(RequestedFormatType::Closest(format));
                                                if let Ok(mut c) = Camera::new(index.clone(), requested) {
                                                    if c.open_stream().is_ok() {
                                                        println!("[CAM] Cámara reconectada via nokhwa: {}x{}@{}", w, h, f);
                                                        nokhwa_camera = Some(c);
                                                        break;
                                                    }
                                                }
                                            }

                                            if nokhwa_camera.is_some() {
                                                bus.broadcast(&TrackEvent::CameraStatus {
                                                    status: "connected".to_string(),
                                                });
                                                consecutive_errors = 0;
                                                break;
                                            }

                                            // Intentar v4l
                                            if let Ok(dev) = v4l::Device::new(camera_id as usize) {
                                                let mjpg = v4l::FourCC::new(b"MJPG");
                                                for &(w, h, _f) in &formats_to_try {
                                                    let fmt = v4l::Format::new(w, h, mjpg);
                                                    if let Ok(actual) = V4lCapture::set_format(&dev, &fmt) {
                                                        if actual.fourcc == mjpg {
                                                            if let Ok(s) = v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4) {
                                                                println!("[CAM] Cámara reconectada via v4l: {}x{}", actual.width, actual.height);
                                                                v4l_stream = Some(s);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }

                                            if v4l_stream.is_some() {
                                                bus.broadcast(&TrackEvent::CameraStatus {
                                                    status: "connected".to_string(),
                                                });
                                                consecutive_errors = 0;
                                                break;
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                        } else {
                            break 'captura;
                        };

                        // Hora del cuadro en vivo: al llegar de la camara.
                        let t_llegada = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
                        // DECODIFICACIÓN TURBO (Zune-JPEG)
                        // FASE 1': el PGM ya viene en Luma8; se omite el decode por
                        // completo, sin pasar por ninguna conversion de color.
                        let t_dec = std::time::Instant::now();
                        let geom = (*nose_ref.lock().unwrap_or_else(|e| e.into_inner()), *eye_h_ref.lock().unwrap_or_else(|e| e.into_inner()));
                        let (img, t) = if let Some((im, t)) = seq_frame {
                            (im, t)
                        } else {
                            let mut decoder = JpegDecoder::new_with_options(&frame_bytes, zune_options);
                            if decod_zonas {
                                decoder.set_siev_zonas(zonas_ojos(width, height, geom.0, geom.1));
                            }

                            // Cuadro malo: se descarta y se cuenta. Un JPEG corrupto
                            // puede hacer entrar en panico al decodificador: no debe
                            // matar el hilo de captura.
                            macro_rules! cuadro_malo {
                                ($motivo:expr) => {{
                                    cuadros_malos += 1;
                                    if cuadros_malos == 1 {
                                        eprintln!("[CAM] Cuadro descartado: {}", $motivo);
                                    }
                                    if cuadros_malos == CUADROS_MALOS_MAX && !aviso_malos {
                                        eprintln!("[CAM] {} cuadros inservibles seguidos ({}): camara desconectada", cuadros_malos, $motivo);
                                        aviso_malos = true;
                                        bus.broadcast(&TrackEvent::CameraStatus { status: "disconnected".to_string() });
                                    }
                                    continue;
                                }};
                            }

                            let pixels = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decoder.decode())) {
                                Ok(Ok(p)) => p,
                                Ok(Err(e)) => cuadro_malo!(format!("JPEG ilegible: {e:?}")),
                                Err(_) => cuadro_malo!("panico al decodificar el JPEG"),
                            };

                            // La resolucion real manda (la camara puede no respetar la
                            // pedida). Si cambio, se adopta y este cuadro se descarta:
                            // sus zonas de ojos se decodificaron con la geometria vieja.
                            if let Some((dw, dh)) = decoder.dimensions() {
                                let (dw, dh) = (dw as u32, dh as u32);
                                if (dw, dh) != (width, height) && dw > 0 && dh > 0 {
                                    println!("[CAM] La camara entrega {}x{} (se esperaba {}x{})", dw, dh, width, height);
                                    width = dw;
                                    height = dh;
                                    if let Ok(mut cw) = capture_w_ref.lock() { *cw = width; }
                                    if let Ok(mut ch) = capture_h_ref.lock() { *ch = height; }
                                    continue;
                                }
                            }

                            match ImageBuffer::<Luma<u8>, Vec<u8>>::from_vec(width, height, pixels) {
                                Some(i) => {
                                    if aviso_malos {
                                        bus.broadcast(&TrackEvent::CameraStatus { status: "connected".to_string() });
                                    }
                                    cuadros_malos = 0;
                                    aviso_malos = false;
                                    (i, t_seq_jpeg.unwrap_or(t_llegada))
                                }
                                None => cuadro_malo!(format!("el cuadro no mide {}x{}", width, height)),
                            }
                        };
                        let cuadro = CuadroDecodificado { img, bytes: frame_bytes, t, t_decod: t_dec.elapsed(), geom };
                        if tx_cuadro.send(cuadro).is_err() {
                            break 'captura; // el procesamiento termino
                        }
                    }
                    // Limpiar recursos de la camara
                    if let Some(ref mut cam) = nokhwa_camera {
                        cam.stop_stream().ok();
                    }
                    // v4l_stream se limpia automáticamente al hacer drop
                    drop(v4l_stream);
                }).expect("no se pudo crear el hilo de captura")
            };

            // Cargar el modelo de la IA
            println!("[SIEV] Intentando cargar modelo: {}", model_path);
            // .bin = siev_ojo con inferencia propia en Rust (sin ONNX Runtime)
            let mut ojo_rust = if model_path.ends_with(".bin") {
                let ruta = std::path::Path::new(&model_path);
                match super::siev_ojo::SievOjo::cargar(ruta).and_then(|a| Ok([a, super::siev_ojo::SievOjo::cargar(ruta)?])) {
                    Ok(r) => {
                        println!("[SIEV] ✓ siev_ojo (Rust) cargado: {}", model_path);
                        Some(r)
                    }
                    Err(e) => {
                        eprintln!("[SIEV] ✗ Error cargando siev_ojo: {e}");
                        None
                    }
                }
            } else {
                None
            };
            let mut buf_ojo: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
            // Un hilo por ojo para la IA (SIEV_IA_PARALELO=1). Apagado por defecto:
            // con el recorte de 64x64 crear el hilo cuesta lo que ahorra (medido con piso_vng).
            let ia_paralelo = std::env::var("SIEV_IA_PARALELO").is_ok_and(|v| v == "1");
            // Modo recorte: la IA corre en 64x64 alrededor de la zona conocida (SIEV_IA_ROI=0 lo apaga).
            let ia_roi = std::env::var("SIEV_IA_ROI").map(|v| v != "0").unwrap_or(true);
            let (mut ia_seg, mut ia_n) = (0f64, 0u64);
            // Suavizado temporal de la pista de la IA (quita el temblor); SIEV_IA_SUAVE=0 lo apaga.
            let suavizar_ia = std::env::var("SIEV_IA_SUAVE").map(|v| v != "0").unwrap_or(true);
            let mut ia_suave: [Option<[f32; 3]>; 2] = [None, None];
            #[cfg(feature = "onnx")]
            let session = if ojo_rust.is_some() { None } else { match Session::builder()
                .and_then(|b| b.with_intra_threads(1))
                .and_then(|b| b.commit_from_file(&model_path))
            {
                Ok(s) => {
                    println!(
                        "[SIEV] ✓ Modelo ONNX cargado: entradas {:?}, salidas {:?}",
                        s.inputs().iter().map(|i| format!("{} {:?}", i.name(), i.dtype())).collect::<Vec<_>>(),
                        s.outputs().iter().map(|o| format!("{} {:?}", o.name(), o.dtype())).collect::<Vec<_>>()
                    );
                    Some(s)
                }
                Err(e) => {
                    eprintln!("[SIEV] ✗ Error cargando modelo: {:?}", e);
                    None
                }
            } };
            #[cfg(not(feature = "onnx"))]
            let session: Option<Session> = {
                if ojo_rust.is_none() && model_path.ends_with(".onnx") {
                    eprintln!("[SIEV] ✗ modelo .onnx requiere compilar con --features onnx; use siev_ojo_r03.bin");
                }
                None
            };

            if session.is_none() && ojo_rust.is_none() {
                eprintln!("[SIEV] IA no cargada. Usando modo manual. Ruta: {}", model_path);
            }

            let mut session = session;
            // Con camara la IA corre en su propio hilo: una inferencia tarda
            // ~35 ms y, dentro del bucle, hacia perder cuadros (224 -> 150 fps).
            // Con secuencias PGM sigue sincrona para que la corrida sea
            // reproducible cuadro a cuadro.
            let hilo_ia = if sequence_mode { None } else { session.take().map(HiloIa::spawn) };
            let mut last_ui_time = std::time::Instant::now();
            let mut last_fps_time = std::time::Instant::now();
            let mut frame_count: u64 = 0;
            let mut fps_frame_count: u32 = 0;
            let mut total_proc_time = std::time::Duration::from_secs(0);
            // Decodificacion (en el hilo de captura) de los cuadros procesados.
            let mut total_decod_time = std::time::Duration::from_secs(0);
            let mut t_etapas = [std::time::Duration::ZERO; 6];
            let mut seq_rend = 0u64;

            // Buffers reutilizables para zero-allocation
            let mut scratch_gray_right = GrayImage::new(1, 1);
            let mut scratch_thresh_right = GrayImage::new(1, 1);
            let mut scratch_gray_left = GrayImage::new(1, 1);
            let mut scratch_thresh_left = GrayImage::new(1, 1);

            // Cajas de la IA (coordenadas en la imagen combinada)
            // [x1, y1, x2, y2] para cada ojo en la imagen combinada
            let mut caja_ia_right: Option<[u32; 4]> = None;
            let mut caja_ia_left: Option<[u32; 4]> = None;
            // Pista de la IA: centro y radio del iris [cx, cy, r]
            let mut pista_right: Option<[f32; 3]> = None;
            let mut pista_left: Option<[f32; 3]> = None;
            // Ultimo veredicto de la IA por ojo: Some(false) = no vio el iris.
            let mut ia_visible: [Option<bool>; 2] = [None, None];
            // Inferencias seguidas en que la IA no vio el iris (histeresis del tutor).
            let mut ia_sin_iris: [u32; 2] = [0, 0];
            // Regulador de rendimiento: indice en la escala de "IA cada N cuadros".
            let (mut reg_paso, mut reg_baja) = (0usize, 0u32);
            if !sequence_mode && ojo_rust.is_some() {
                *ia_cada_ref.lock().unwrap_or_else(|e| e.into_inner()) = 1;
            }
            // El clasico encontro pupila (dentro de la zona) en el cuadro anterior.
            let mut pupila_ok: [bool; 2] = [false, false];
            // Pupila aceptada en el cuadro anterior solo por la prueba de tamaño, con
            // la IA diciendo "cerrado" (`juez_sin_cadena`): no desarma al juez.
            let mut por_juez: [bool; 2] = [false, false];
            // Cuadros creibles seguidos con el juez armado (`juez_soltar`).
            let mut n_juez: [u32; 2] = [0, 0];
            // Centro de la ultima pupila confirmada sin el juez (`juez_cerca`).
            let mut pos_ref: [Option<(f32, f32)>; 2] = [None, None];
            // Mapa del recorrido por ojo y pupila final del cuadro anterior (`mapa_recorrido`).
            let mut mapas: [Option<crate::vng::mapa::MapaRecorrido>; 2] = [None, None];
            let mut prev_final: [Option<(f32, f32)>; 2] = [None, None];
            // Reflejo corneal relativo + reglas de los dos ojos (`reflejo_relativo`).
            // Arranca con la ganancia entre ojos del examen en curso (si ya se aprendio).
            if olvidar_ganancia.swap(false, Ordering::SeqCst) {
                *ganancia_ojos_ref.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
            }
            let mut reflejo_rel = crate::vng::reflejo::ReflejoRelativo::new(fps_capa);
            reflejo_rel.sembrar_ganancia_ojos(*ganancia_ojos_ref.lock().unwrap_or_else(|e| e.into_inner()));
            // Rechazos seguidos por tamaño (`tamano_siempre`): tras 60 con la IA viendo el
            // iris, la referencia se olvida (no quedar trabada en una mancha, ver 04-12).
            let mut rechazos_tam: [u32; 2] = [0, 0];
            // Radios de las ultimas pupilas confiables (redondas, IA viendo el ojo abierto):
            // su mediana es el tamaño esperado del circulo inscrito. Una media movil
            // se iba achicando con las manchas chicas de las pestañas.
            let mut radios_conf: [std::collections::VecDeque<f32>; 2] = Default::default();
            // Salto de la IA lejos de la ultima zona: candidato y cuantas veces se repitio.
            let mut ia_candidato: [Option<([f32; 3], u32)>; 2] = [None, None];
            // Ancla de cada ojo: posicion media del iris confirmada por IA + pupila.
            // La mascara va fija a la cabeza: el ojo no se mueve en la imagen.
            let mut ia_ancla: [Option<[f32; 3]>; 2] = [None, None];

            // Zona fija por paciente (solo con `zona_fija`): estado por ojo.
            // Reflejos corneales (opcion `glints`): seguidores de identidad por ojo.
            let mut seg_glints: [crate::vng::glints::SeguidorGlints; 2] = Default::default();
            let mut zf: [ZonaOjo; 2] = [ZonaOjo { activa: true, ..Default::default() }, ZonaOjo { activa: true, ..Default::default() }];

            // Variables de estado persistente para matemáticas refinadas
            let mut last_threshold_right = 40u8;
            let mut last_threshold_left = 40u8;
            // `umbral_fijo_cuadros`: umbral automatico aprendido por ojo (mediana de
            // los primeros cuadros con pupila clara) y fijo desde ahi.
            let mut umbral_fijo: [Option<u8>; 2] = [None, None];
            let mut umbral_muestras: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            let mut last_pupil_right: Option<RustPupilResult> = None;
            // Video de la prueba: generacion vista, recortes fijos y ultimo envio.
            let mut video_gen = 0u64;
            let mut video_cajas: Option<([u32; 4], [u32; 4], u32, u32, u32, u32)> = None;
            let mut video_ult_t = f64::NEG_INFINITY;
            let mut last_pupil_left: Option<RustPupilResult> = None;
            let mut velocity_right: (f32, f32) = (0.0, 0.0);
            let mut velocity_left: (f32, f32) = (0.0, 0.0);
            let mut lost_count_right: u32 = 0;
            let mut lost_count_left: u32 = 0;
            // Radio de la ultima pupila confirmada por ojo (sobrevive a las
            // perdidas): con el juez diciendo "cerrado" solo se acepta una
            // pupila de ese tamaño.
            let mut radio_ref: [Option<f32>; 2] = [None, None];
            // Inicio del parpadeo en tiempo del cuadro (s), no del reloj del PC:
            // offline los cuadros pasan mas rapido que en vivo y el corte de
            // 500 ms caia en otro cuadro segun la carga (banco no reproducible).
            let mut blink_start_right: Option<f64> = None;
            let mut blink_start_left: Option<f64> = None;

            println!("[SIEV] Iniciando bucle de captura...");

            'capture_loop: while running.load(Ordering::SeqCst) {
                // Nueva prueba: la mascara pudo reacomodarse, el ancla se reaprende.
                if reiniciar_ancla.swap(false, Ordering::SeqCst) {
                    ia_ancla = [None, None];
                    ia_candidato = [None, None];
                    // La luz cambia entre pruebas (calorica a oscuras): la pupila tambien.
                    zf.iter_mut().for_each(ZonaOjo::olvidar_referencias);
                    mapas.iter_mut().flatten().for_each(|m| m.limpiar());
                    // La ganancia entre ojos es del paciente: pasa a la prueba nueva.
                    let g = reflejo_rel.ganancia_ojos();
                    reflejo_rel = crate::vng::reflejo::ReflejoRelativo::new(fps_capa);
                    reflejo_rel.sembrar_ganancia_ojos(g);
                }
                // Otro examen (paciente): la ganancia entre ojos se aprende de cero.
                if olvidar_ganancia.swap(false, Ordering::SeqCst) {
                    *ganancia_ojos_ref.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
                    reflejo_rel = crate::vng::reflejo::ReflejoRelativo::new(fps_capa);
                }
                // Cuadro ya decodificado por el hilo de captura (None = fin).
                let Ok(CuadroDecodificado { img, bytes: frame_bytes, t: t_cuadro, t_decod, geom }) = rx_cuadro.recv() else {
                    break 'capture_loop;
                };

                let start_proc = std::time::Instant::now();
                // Cronometro por etapa: cada `cortar!` suma lo transcurrido a una etapa.
                let mut marca = start_proc;
                macro_rules! cortar {
                    ($i:expr) => {{
                        let ahora = std::time::Instant::now();
                        t_etapas[$i] += ahora - marca;
                        marca = ahora;
                    }};
                }

                // La decodificacion corrio en el otro hilo: cuenta en su etapa.
                t_etapas[0] += t_decod;
                total_decod_time += t_decod;

                if frame_count == 0 {
                    println!("[CAM] Primer frame capturado: {}x{}", img.width(), img.height());
                }

                let (w, h) = (img.width(), img.height());

                // Obtener parámetros
                // Geometria con que se decodifico el cuadro (ver `zonas_ojos`).
                let (nose_w, eye_h) = geom;
                let thresholds = *threshold_ref.lock().unwrap_or_else(|e| e.into_inner());
                let thresholds: [u8; 2] = std::array::from_fn(|k| if thresholds[k] == 0 { umbral_fijo[k].unwrap_or(0) } else { thresholds[k] });
                let erodes = *erode_ref.lock().unwrap_or_else(|e| e.into_inner());
                let ia_n_cada = *ia_cada_ref.lock().unwrap_or_else(|e| e.into_inner());
                let smooth_sigma = *smooth_ref.lock().unwrap_or_else(|e| e.into_inner());
                let brightness_val = *brightness_ref.lock().unwrap_or_else(|e| e.into_inner());
                let contrast_val = *contrast_ref.lock().unwrap_or_else(|e| e.into_inner());
                let min_circularity_val = *min_circularity_ref.lock().unwrap_or_else(|e| e.into_inner());
                let min_area_val = *min_area_ref.lock().unwrap_or_else(|e| e.into_inner());
                let max_area_ratio_val = *max_area_ratio_ref.lock().unwrap_or_else(|e| e.into_inner());
                let blink_detection_val = blink_detection_ref.load(Ordering::SeqCst);
                let blink_white_ratio_val = *blink_white_ratio_ref.lock().unwrap_or_else(|e| e.into_inner());
                let lost_tolerance_val = *lost_tolerance_ref.lock().unwrap_or_else(|e| e.into_inner());
                let velocity_margin_factor_val = *velocity_margin_factor_ref.lock().unwrap_or_else(|e| e.into_inner());
                let aspect_ratio_min_val = *aspect_ratio_min_ref.lock().unwrap_or_else(|e| e.into_inner());
                let aspect_ratio_max_val = *aspect_ratio_max_ref.lock().unwrap_or_else(|e| e.into_inner());
                let opciones_val = *opciones_ref.lock().unwrap_or_else(|e| e.into_inner());
                static DIAG_MOTIVO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let diag_motivo = *DIAG_MOTIVO.get_or_init(|| std::env::var_os("SIEV_MOTIVO").is_some());

                cortar!(0);
                // ===== PASO 1: Extraer ROIs de ambos ojos =====
                // (misma formula que `zonas_ojos`: si cambia aqui, cambiar alla)
                let roi_nose = (w as f32 * nose_w) as u32;
                let roi_y = (h as f32 * 0.1) as u32;
                let roi_height = (h as f32 * eye_h * 2.0) as u32;
                let eyes_width = w.saturating_sub(roi_nose);
                let roi_eye_width = eyes_width / 2;

                // ROI ojo derecho (izquierda de la imagen)
                let roi_r_x1 = 0;
                let roi_r_x2 = roi_eye_width;
                let roi_r_y1 = roi_y;
                let roi_r_y2 = (roi_y + roi_height).min(h);

                // ROI ojo izquierdo (derecha de la imagen)
                let roi_l_x1 = roi_eye_width + roi_nose;
                let roi_l_x2 = w;
                let roi_l_y1 = roi_y;
                let roi_l_y2 = (roi_y + roi_height).min(h);

                // Extraer sub-imágenes
                let roi_right_w = roi_r_x2 - roi_r_x1;
                let roi_right_h = roi_r_y2 - roi_r_y1;
                let roi_left_w = roi_l_x2 - roi_l_x1;
                let roi_left_h = roi_l_y2 - roi_l_y1;

                if roi_right_w == 0 || roi_right_h == 0 || roi_left_w == 0 || roi_left_h == 0 {
                    continue;
                }

                // ===== PASO 2: Crear imagen combinada =====
                let combined_width = roi_right_w + roi_left_w;
                let combined_height = roi_right_h.max(roi_left_h);
                let mut combined = GrayImage::new(combined_width, combined_height);

                // Almacenar dimensiones combinadas para el video recorder
                combined_w_ref.store(combined_width, Ordering::Relaxed);
                combined_h_ref.store(combined_height, Ordering::Relaxed);

                // Optimización: Copia por bloques (memcpy) por cada fila
                let img_stride = w as usize;
                let combined_stride = combined_width as usize;
                let img_raw = img.as_raw();
                let combined_raw = combined.as_flat_samples_mut().samples;

                // Copiar ROI derecho (lado izquierdo de combined)
                for y in 0..roi_right_h {
                    let src_start = ((roi_r_y1 + y) as usize * img_stride) + roi_r_x1 as usize;
                    let src_end = src_start + roi_right_w as usize;
                    let dst_start = y as usize * combined_stride;
                    let dst_end = dst_start + roi_right_w as usize;
                    
                    if src_end <= img_raw.len() && dst_end <= combined_raw.len() {
                        combined_raw[dst_start..dst_end].copy_from_slice(&img_raw[src_start..src_end]);
                    }
                }

                // Copiar ROI izquierdo (lado derecho de combined)
                for y in 0..roi_left_h {
                    let src_start = ((roi_l_y1 + y) as usize * img_stride) + roi_l_x1 as usize;
                    let src_end = src_start + roi_left_w as usize;
                    let dst_start = (y as usize * combined_stride) + roi_right_w as usize;
                    let dst_end = dst_start + roi_left_w as usize;
                    
                    if src_end <= img_raw.len() && dst_end <= combined_raw.len() {
                        combined_raw[dst_start..dst_end].copy_from_slice(&img_raw[src_start..src_end]);
                    }
                }

                // ===== PASO 2.5: Aplicar brillo y contraste optimizado =====
                Self::apply_brightness_contrast_luma(&mut combined, brightness_val, contrast_val);

                cortar!(1);
                // ===== PASO 3: Ejecutar la IA cada N cuadros =====
                let usar_ia = usar_ia_ref.load(Ordering::SeqCst);
                // Confianza de la red en ESTE cuadro (None si la red no corrio): `veto_ia`.
                let mut ia_conf: Option<[f32; 2]> = None;
                let zf_on = usar_ia && zona_fija_ref.load(Ordering::SeqCst);
                let zf_cfg = *zona_cfg_ref.lock().unwrap_or_else(|e| e.into_inner());
                // Zona fija con los dos ojos ubicados: la IA descansa.
                if zf_on && !zf[0].activa && !zf[1].activa && !zf_cfg.juez_ia {
                } else if usar_ia {
                    let mut respuesta: Option<Option<ResultadoIa>> = None;
                    if let Some(ref mut red) = ojo_rust {
                        if frame_count % ia_n_cada as u64 == 0 {
                            // centro del recorte: ultima zona del iris o el ancla; si la IA
                            // lleva rato sin ver el iris, cada 20 cuadros mira la mitad entera.
                            let centro = |k: usize, pista: Option<[f32; 3]>| -> Option<(f32, f32)> {
                                if !ia_roi || (ia_sin_iris[k] > 0 && ia_sin_iris[k] % 20 == 0) {
                                    return None;
                                }
                                pista.or(ia_ancla[k]).map(|p| (p[0], p[1]))
                            };
                            let centros = [centro(0, pista_right), centro(1, pista_left)];
                            let t_ia = std::time::Instant::now();
                            // La red se entreno con cuadros de 640 px reducidos 2x: a
                            // otra resolucion se reduce en proporcion para que vea
                            // el ojo del mismo tamaño (960 -> 3x).
                            let reduccion = 2.0 * w as f32 / 640.0;
                            let (res_ia, conf_ia) =
                                Self::run_siev_ojo_rust(red, &combined, &mut buf_ojo, centros, ia_paralelo, reduccion);
                            respuesta = Some(res_ia);
                            ia_conf = Some(conf_ia);
                            ia_seg += t_ia.elapsed().as_secs_f64();
                            ia_n += 1;
                            if ia_n % 2000 == 0 {
                                eprintln!("[IA] siev_ojo Rust: {:.3} ms por cuadro (2 ojos), {} cuadros", ia_seg * 1000.0 / ia_n as f64, ia_n);
                            }
                        }
                    } else if let Some(ref mut sess) = session {
                        #[cfg(feature = "onnx")]
                        if frame_count % ia_n_cada as u64 == 0 {
                            respuesta = Some(Self::inferencia_onnx(sess, &combined));
                        }
                        #[cfg(not(feature = "onnx"))]
                        match *sess {}
                    } else if let Some(ref w) = hilo_ia {
                        if frame_count % ia_n_cada as u64 == 0 {
                            w.enviar(&combined);
                        }
                        respuesta = w.recibir();
                    }
                    // La IA no puede saltar lejos de la ultima zona sin confirmarlo
                    // (p. ej. la ceja con el ojo cerrado): se acepta si repite el
                    // lugar en IA_CONFIRMAR inferencias seguidas.
                    if let Some(Some(ref mut res)) = respuesta {
                        res.iris_right = Self::compuerta_salto(res.iris_right, pista_right, ia_ancla[0], &mut ia_candidato[0]);
                        res.iris_left = Self::compuerta_salto(res.iris_left, pista_left, ia_ancla[1], &mut ia_candidato[1]);
                        if res.iris_right.is_none() {
                            res.eye_right = None;
                        }
                        if res.iris_left.is_none() {
                            res.eye_left = None;
                        }
                        if res.iris_right.is_none() && res.iris_left.is_none() {
                            respuesta = Some(None);
                        }
                    }
                    if let Some(ref r) = respuesta {
                        ia_visible = [
                            Some(r.as_ref().is_some_and(|x| x.iris_right.is_some() || x.eye_right.is_some())),
                            Some(r.as_ref().is_some_and(|x| x.iris_left.is_some() || x.eye_left.is_some())),
                        ];
                        for k in 0..2 {
                            ia_sin_iris[k] = if ia_visible[k] == Some(false) { ia_sin_iris[k] + 1 } else { 0 };
                        }
                        if zf_on {
                            let (cw, ch) = (combined.width() as f32, combined.height() as f32);
                            for k in 0..2 {
                                if !zf[k].activa {
                                    continue;
                                }
                                let iris = r.as_ref().and_then(|x| if k == 0 { x.iris_right } else { x.iris_left });
                                let Some(i) = iris else {
                                    zf[k].buf.clear();
                                    continue;
                                };
                                zf[k].buf.push(i);
                                if zf[k].buf.len() > 4 * zf_cfg.k_estable {
                                    zf[k].buf.remove(0);
                                }
                                if let Some(est) = Self::ubicacion_estable(&zf[k].buf, &zf_cfg) {
                                    let (izq, der) = if k == 0 { (0.0, cw / 2.0) } else { (cw / 2.0, cw) };
                                    zf[k].est = Some(est);
                                    zf[k].zona = Some(Self::zona_fija_desde_iris(est, &zf_cfg, izq, der, ch));
                                    zf[k].activa = false;
                                    // Pista matematica: sigue a la pupila dentro del iris (radio
                                    // de la ubicacion), como la IA perdida; sin IA por cuadro.
                                    if k == 0 { pista_right = Some(est); } else { pista_left = Some(est); }
                                    zf[k].buf.clear();
                                    zf[k].sin_pupila_desde = None;
                                    zf[k].borde_desde = None;
                                }
                            }
                        }
                    }
                    if matches!(respuesta, Some(None)) {
                        ia_suave = [None, None];
                    }
                    if let Some(mut result) = respuesta.flatten() {
                        if suavizar_ia {
                            result.iris_right = Self::suavizar_iris(&mut ia_suave[0], result.iris_right);
                            result.iris_left = Self::suavizar_iris(&mut ia_suave[1], result.iris_left);
                        }
                        if result.iris_right.is_some() || result.iris_left.is_some() {
                            // Detector de iris: caja = iris + margen, sin cruzar
                            // a la mitad del otro ojo.
                            let margen = *ia_margen_ref.lock().unwrap_or_else(|e| e.into_inner());
                            let (cw, ch) = (combined.width() as f32, combined.height() as f32);
                            let mitad = cw / 2.0;
                            let ampliar = |iris: Option<[f32; 3]>, izq: f32, der: f32| -> Option<[u32; 4]> {
                                let [cx, cy, r] = iris?;
                                let m = r * (1.0 + 2.0 * margen);
                                let b = [
                                    (cx - m).clamp(izq, der),
                                    (cy - m).clamp(0.0, ch),
                                    (cx + m).clamp(izq, der),
                                    (cy + m).clamp(0.0, ch),
                                ];
                                (b[2] - b[0] >= 8.0 && b[3] - b[1] >= 8.0).then(|| b.map(|v| v as u32))
                            };
                            // Ojo que la IA no ve: se conserva su ultima zona (tutor).
                            if result.iris_right.is_some() {
                                caja_ia_right = ampliar(result.iris_right, 0.0, mitad);
                                pista_right = result.iris_right;
                            }
                            if result.iris_left.is_some() {
                                caja_ia_left = ampliar(result.iris_left, mitad, cw);
                                pista_left = result.iris_left;
                            }
                        } else {
                            caja_ia_right = result.eye_right;
                            caja_ia_left = result.eye_left;
                        }
                    }
                } else {
                    // IA apagada: nada de cajas ni pistas viejas.
                    ia_visible = [None, None];
                    caja_ia_right = None;
                    caja_ia_left = None;
                    pista_right = None;
                    pista_left = None;
                }
                if zf_on {
                    // El ojo ya ubicado trabaja sin IA: ni caja ni pista ni juez.
                    if !zf[0].activa {
                        caja_ia_right = None;
                        ia_visible[0] = None;
                        if !zf_cfg.juez_ia { ia_sin_iris[0] = 0; }
                        ia_suave[0] = None;
                    }
                    if !zf[1].activa {
                        caja_ia_left = None;
                        ia_visible[1] = None;
                        if !zf_cfg.juez_ia { ia_sin_iris[1] = 0; }
                        ia_suave[1] = None;
                    }
                }

                cortar!(2);
                // ===== PASO 4: Definir regiones de búsqueda de pupila =====
                // Obtener ROIs manuales
                let manual_right = *manual_roi_right_ref.lock().unwrap_or_else(|e| e.into_inner());
                let manual_left = *manual_roi_left_ref.lock().unwrap_or_else(|e| e.into_inner());

                // Calcular cajas de búsqueda
                let roi_ojo_right = {
                    let x1 = (roi_right_w as f32 * manual_right.temporal) as u32;
                    let x2 = (roi_right_w as f32 * manual_right.nasal) as u32;
                    let y1 = (combined_height as f32 * manual_right.top) as u32;
                    let y2 = (combined_height as f32 * manual_right.bottom) as u32;
                    [x1, y1, x2.max(x1 + 1), y2.max(y1 + 1)]
                };
                let search_box_right = if zf_on && !zf[0].activa {
                    zf[0].zona.unwrap_or(roi_ojo_right)
                } else {
                    caja_ia_right.or(if zf_on { zf[0].zona } else { None }).unwrap_or(roi_ojo_right)
                };

                let roi_ojo_left = {
                    let left_start = roi_right_w;
                    let left_width = roi_left_w;
                    let x1 = left_start + (left_width as f32 * manual_left.nasal) as u32;
                    let x2 = left_start + (left_width as f32 * manual_left.temporal) as u32;
                    let y1 = (combined_height as f32 * manual_left.top) as u32;
                    let y2 = (combined_height as f32 * manual_left.bottom) as u32;
                    [x1, y1, x2.max(x1 + 1), y2.max(y1 + 1)]
                };
                // Video de la prueba (no bloquea; si se atrasa, cuenta perdidos).
                {
                    let g = salida_video_gen_ref.load(Ordering::SeqCst);
                    if g != video_gen {
                        video_gen = g;
                        video_cajas = None;
                        video_ult_t = f64::NEG_INFINITY;
                    }
                    if let Ok(guard) = salida_video_ref.try_lock() {
                        if let Some(sv) = guard.as_ref() {
                            if let Some(tx) = &sv.crudo {
                                // La camara entrega el bufer entero (1,8 MB con restos de
                                // cuadros viejos); se guarda solo el JPEG (~100 KB).
                                let n = largo_jpeg(&frame_bytes).unwrap_or(frame_bytes.len());
                                if n > 0 && tx.try_send((t_cuadro, frame_bytes[..n].to_vec())).is_err() {
                                    video_perdidos_ref.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            if let Some(tx) = &sv.recorte {
                                // Los recortes se fijan al primer cuadro: el tamaño del video no cambia.
                                if video_cajas.is_none() {
                                    let (cr, cl, w, h) = cajas_video(roi_ojo_right, roi_ojo_left, roi_right_w, combined_width, combined_height, sv.margen);
                                    video_cajas = Some((cr, cl, w, h, combined_width, combined_height));
                                }
                                let periodo = 1.0 / sv.fps.max(1.0);
                                if let Some((cr, cl, w, h, cw, ch)) = video_cajas {
                                    if cw == combined_width && ch == combined_height && t_cuadro - video_ult_t >= periodo * 0.9 {
                                        video_ult_t = t_cuadro;
                                        let mut img = GrayImage::new(w, h);
                                        let wr = (cr[2] - cr[0]).min(w);
                                        for (x0, caja, ancho) in [(0u32, cr, wr), (wr, cl, w - wr)] {
                                            let ancho = ancho.min(caja[2] - caja[0]);
                                            for y in 0..(caja[3] - caja[1]).min(h) {
                                                let src = ((caja[1] + y) * combined_width + caja[0]) as usize;
                                                let dst = (y * w + x0) as usize;
                                                img.as_mut()[dst..dst + ancho as usize]
                                                    .copy_from_slice(&combined.as_raw()[src..src + ancho as usize]);
                                            }
                                        }
                                        if tx.try_send(CuadroVideo { t: t_cuadro, img }).is_err() {
                                            video_perdidos_ref.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let search_box_left = if zf_on && !zf[1].activa {
                    zf[1].zona.unwrap_or(roi_ojo_left)
                } else {
                    caja_ia_left.or(if zf_on { zf[1].zona } else { None }).unwrap_or(roi_ojo_left)
                };

                // ===== PASO 5: Detectar pupilas con Predicción + Validación =====
                // IA como tutora, no juez absoluto. Tres estados por ojo:
                //  - IA ve el iris: circulo verde, el clasico busca dentro.
                //  - IA perdida (no lo ve): circulo magenta en la ultima zona y
                //    el clasico sigue buscando ahi.
                //  - Ojo cerrado: IA_HISTERESIS inferencias seguidas sin iris Y
                //    el clasico sin pupila en el cuadro anterior. No se busca ni
                //    se dibuja nada.
                // La pupila solo vale dentro del circulo del iris: si cae fuera,
                // la marca desaparece en vez de saltar a otro lado.
                const IA_HISTERESIS: u32 = 5;
                let juez = ia_juez_ref.load(Ordering::SeqCst);
                let mut ia_cerrado = [
                    juez && ia_sin_iris[0] >= IA_HISTERESIS && (!pupila_ok[0] || por_juez[0]),
                    juez && ia_sin_iris[1] >= IA_HISTERESIS && (!pupila_ok[1] || por_juez[1]),
                ];
                // Zona fija sin IA: ojo cerrado = la zona se queda casi sin pixeles oscuros.
                let mut frac_osc = [None::<f32>; 2];
                if zf_on && zf_cfg.fp_oscuro > 0.0 {
                    for k in 0..2 {
                        if zf[k].activa {
                            continue;
                        }
                        let Some(z) = zf[k].zona else { continue };
                        let f = Self::fraccion_oscura(&combined, z);
                        frac_osc[k] = Some(f);
                        if zf[k].oscuro_ref.is_some_and(|r| f < r * zf_cfg.fp_oscuro) {
                            ia_cerrado[k] = true;
                        }
                    }
                }
                let cerrado = Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: -1.0, found: false, elipse: None, r_elipse: None });
                // Veto de la red en el mismo cuadro: con confianza de iris muy baja no hay
                // pupila que medir, sin esperar la racha de IA_HISTERESIS (las marcas sobre
                // pestañas del ojo cerrado duran 1-5 cuadros).
                let veto_ia = [0, 1].map(|k| {
                    juez && opciones_val.veto_ia > 0.0 && ia_conf.is_some_and(|c| c[k] < opciones_val.veto_ia)
                });

                // El detector corre siempre; el juez de la IA solo clasifica una
                // perdida como ojo cerrado. Antes saltaba el detector y, si la IA
                // dudaba (ojo muy abierto, mirada arriba), el ojo quedaba "cerrado"
                // con la pupila a la vista.
                RADIO_ESPERADO.with(|c| c.set(mediana_radios(&radios_conf[0])));
                let pupil_right = Self::tutor_ia(Self::detect_pupil_math_refined(
                    &combined,
                    search_box_right,
                    thresholds[0],
                    &mut last_threshold_right,
                    erodes[0],
                    smooth_sigma,
                    last_pupil_right,
                    velocity_right,
                    &mut scratch_gray_right,
                    &mut scratch_thresh_right,
                    min_circularity_val,
                    min_area_val,
                    max_area_ratio_val,
                    blink_detection_val,
                    blink_white_ratio_val,
                    velocity_margin_factor_val,
                    aspect_ratio_min_val,
                    aspect_ratio_max_val,
                    opciones_val,
                    pista_right,
                ), pista_right);
                let mot_det = motivo_leer();
                let umb_det = UMBRAL_DIAG.with(|c| c.get());
                let ins_det = INSCRITO_DIAG.with(|c| c.replace((0.0, 0.0)));
                let mut mot_post: &'static str = "-";
                // La caja de la IA llega atrasada (asincrona, suavizada, con
                // compuerta de saltos): tras una mirada rapida la pupila queda
                // fuera y se marcaba parpadeo con el ojo abierto. Sin pupila en
                // la caja se busca en la zona completa del ojo; solo vale una
                // pupila redonda y del tamaño del iris.
                // Zona fija: el rescate busca en la zona fija (no en la manual) con umbral fresco.
                let zona_rescate_right = if zf_on && !zf[0].activa { Some(search_box_right) } else if caja_ia_right.is_some() { Some(roi_ojo_right) } else { None };
                let pupil_right = if let (Some(zona_r), false) = (zona_rescate_right, pupil_right.is_some_and(|p| p.found)) {
                    let mut umbral = last_threshold_right;
                    acum_det(|a| a.rescates += 1);
                    let r2 = Self::detect_pupil_una_vez(
                        &combined, zona_r, thresholds[0], &mut umbral, false, erodes[0], smooth_sigma, None,
                        (0.0, 0.0), &mut scratch_gray_right, &mut scratch_thresh_right, min_circularity_val, min_area_val,
                        max_area_ratio_val, blink_detection_val, blink_white_ratio_val, velocity_margin_factor_val,
                        aspect_ratio_min_val, aspect_ratio_max_val, opciones_val, pista_right,
                    );
                    let mot_resc = if r2.is_some_and(|p| p.found) { "no_rescatable" } else { motivo_leer() };
                    if r2.is_some_and(|p| Self::pupila_rescatable(&p, pista_right, radio_ref[0], min_circularity_val, zona_r)) {
                        last_threshold_right = umbral;
                        mot_post = "rescatada";
                        r2
                    } else {
                        if mot_post == "-" { mot_post = mot_resc; }
                        pupil_right
                    }
                } else {
                    pupil_right
                };
                let pupil_right = if zf_on && !zf[0].activa {
                    Self::validar_fp(pupil_right, &combined, &zf_cfg, &zf[0], last_pupil_right.is_some(), t_cuadro)
                } else {
                    pupil_right
                };
                if opciones_val.umbral_fijo_cuadros > 0
                    && thresholds[0] == 0
                    && pupil_right.is_some_and(|p| p.found && p.confidence >= 0.7)
                {
                    let m = &mut umbral_muestras[0];
                    m.push(last_threshold_right);
                    if m.len() >= opciones_val.umbral_fijo_cuadros as usize {
                        m.sort_unstable();
                        umbral_fijo[0] = Some(m[m.len() / 2]);
                    }
                }
                let pupil_right = match pupil_right {
                    // Tamaño siempre: la pupila no cambia a la mitad ni al doble de un cuadro a otro.
                    Some(p) if p.found && veto_ia[0] => {
                        let _ = p;
                        mot_post = "veto_ia";
                        cerrado
                    }
                    Some(p) if p.found
                        && !ia_cerrado[0]
                        && opciones_val.tamano_siempre
                        && radio_ref[0].is_some_and(|r| p.radius < 0.5 * r || p.radius > 2.0 * r) =>
                    {
                        rechazos_tam[0] += 1;
                        mot_post = "tamano";
                        if rechazos_tam[0] >= 60 && ia_visible[0] == Some(true) {
                            radio_ref[0] = None;
                            rechazos_tam[0] = 0;
                        }
                        Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None })
                    }
                    Some(p) if p.found && !ia_cerrado[0] => {
                        rechazos_tam[0] = 0;
                        por_juez[0] = false;
                        n_juez[0] = 0;
                        pos_ref[0] = Some((p.center_x, p.center_y));
                        // Con `tamano_siempre` la referencia nace solo de una pupila confiable con
                        // la IA viendo el iris: si nacia de una mancha (ojo cerrado al inicio de
                        // la calorica) rechazaba despues la pupila real.
                        let inscrito_ok = !(opciones_val.inscrito || opciones_val.inscrito_centro) || p.confidence >= 0.7;
                        // Del tamaño de una pupila dentro del iris de la IA (no manchas de pestañas).
                        let tam_pupila = pista_right.is_some_and(|[_, _, ri]| p.radius >= 0.25 * ri && p.radius <= 0.8 * ri);
                        if (opciones_val.inscrito || opciones_val.inscrito_centro) && p.confidence >= 0.7 && ia_visible[0] == Some(true) && tam_pupila {
                            radios_conf[0].push_back(p.radius);
                            if radios_conf[0].len() > 240 {
                                radios_conf[0].pop_front();
                            }
                        }
                        if inscrito_ok && (radio_ref[0].is_some() || !opciones_val.tamano_siempre || (p.confidence >= 0.7 && ia_visible[0] == Some(true))) {
                            radio_ref[0] = Some(radio_ref[0].map_or(p.radius, |r| r * 0.9 + p.radius * 0.1));
                        }
                        Some(p)
                    }
                    // La IA cree el ojo cerrado: solo vale una pupila redonda y
                    // del tamaño conocido (no pestañas ni pliegues de piel).
                    Some(p) if p.found => {
                        let creible = p.confidence >= 0.7
                            && radio_ref[0].is_some()
                            && Self::tamano_creible(p.radius, pista_right, radio_ref[0])
                            && !(opciones_val.juez_cerca
                                && pos_ref[0].zip(radio_ref[0]).is_some_and(|((x, y), r)| {
                                    ((p.center_x - x).powi(2) + (p.center_y - y).powi(2)).sqrt() > (2.0 * r).max(20.0)
                                }));
                        n_juez[0] = if creible { n_juez[0] + 1 } else { 0 };
                        por_juez[0] = creible
                            && opciones_val.juez_sin_cadena
                            && (opciones_val.juez_soltar == 0 || n_juez[0] < opciones_val.juez_soltar);
                        if !creible { mot_post = "juez_no_creible"; }
                        if creible { Some(p) } else { cerrado }
                    }
                    p if ia_cerrado[0] => {
                        let _ = p;
                        mot_post = "juez_cerrado";
                        cerrado
                    }
                    p => p,
                };
                let antes_mapa = pupil_right.is_some_and(|p| p.found);
                let pupil_right = Self::filtro_mapa(
                    pupil_right,
                    &mut mapas[0],
                    &mut prev_final[0],
                    (combined.width(), combined.height()),
                    ia_visible[0] == Some(true) && !ia_cerrado[0],
                    radio_ref[0],
                    opciones_val.mapa_recorrido,
                );
                if antes_mapa && !pupil_right.is_some_and(|p| p.found) { mot_post = "mapa"; }
                if diag_motivo {
                    let (us, uu) = umb_det;
                    let est = match pupil_right { Some(p) if p.confidence == -1.0 => "blink", Some(p) if p.found => "detected", Some(_) => "lost", None => "none" };
                    eprintln!("MOT {frame_count} right {est} {} {mot_post} {us} {uu} {:.1} {:.1} {:.2}", if mot_det.is_empty() { "ok" } else { mot_det }, ins_det.0, ins_det.1, ia_conf.map_or(-1.0, |c| c[0]));
                }
                // Actualizar estado de tracking (ojo derecho)
                if let Some(ref pr) = pupil_right {
                    if pr.confidence == -1.0 {
                        // Parpadeo detectado: congelar estado
                        if blink_start_right.is_none() {
                            blink_start_right = Some(t_cuadro);
                        } else if blink_start_right.is_some_and(|t0| t_cuadro - t0 > 0.5) {
                            // Parpadeo muy largo -> reset
                            last_pupil_right = None;
                            velocity_right = (0.0, 0.0);
                            blink_start_right = None;
                        }
                        // No degradar velocidad ni incrementar lost_count
                    } else if pr.found {
                        blink_start_right = None;
                        if let Some(ref prev) = last_pupil_right {
                            if prev.found {
                                let nvx = pr.center_x - prev.center_x;
                                let nvy = pr.center_y - prev.center_y;
                                velocity_right.0 = velocity_right.0 * 0.5 + nvx * 0.5;
                                velocity_right.1 = velocity_right.1 * 0.5 + nvy * 0.5;
                            }
                        }
                        // B5: Suavizado temporal del radio
                        let mut smoothed_pr = *pr;
                        if let Some(ref prev) = last_pupil_right {
                            if prev.found {
                                smoothed_pr.radius = prev.radius * 0.7 + pr.radius * 0.3;
                            }
                        }
                        last_pupil_right = Some(smoothed_pr);
                        acum_det(|a| a.pupila[0] += 1);
                        lost_count_right = 0;
                    } else {
                        blink_start_right = None;
                        velocity_right.0 *= 0.8;
                        velocity_right.1 *= 0.8;
                        lost_count_right += 1;
                        if lost_count_right > lost_tolerance_val {
                            last_pupil_right = None;
                            velocity_right = (0.0, 0.0);
                        }
                    }
                }

                // El detector corre siempre; el juez de la IA solo clasifica una
                // perdida como ojo cerrado. Antes saltaba el detector y, si la IA
                // dudaba (ojo muy abierto, mirada arriba), el ojo quedaba "cerrado"
                // con la pupila a la vista.
                RADIO_ESPERADO.with(|c| c.set(mediana_radios(&radios_conf[1])));
                let pupil_left = Self::tutor_ia(Self::detect_pupil_math_refined(
                    &combined,
                    search_box_left,
                    thresholds[1],
                    &mut last_threshold_left,
                    erodes[1],
                    smooth_sigma,
                    last_pupil_left,
                    velocity_left,
                    &mut scratch_gray_left,
                    &mut scratch_thresh_left,
                    min_circularity_val,
                    min_area_val,
                    max_area_ratio_val,
                    blink_detection_val,
                    blink_white_ratio_val,
                    velocity_margin_factor_val,
                    aspect_ratio_min_val,
                    aspect_ratio_max_val,
                    opciones_val,
                    pista_left,
                ), pista_left);
                let mot_det = motivo_leer();
                let umb_det = UMBRAL_DIAG.with(|c| c.get());
                let ins_det = INSCRITO_DIAG.with(|c| c.replace((0.0, 0.0)));
                let mut mot_post: &'static str = "-";
                // La caja de la IA llega atrasada (asincrona, suavizada, con
                // compuerta de saltos): tras una mirada rapida la pupila queda
                // fuera y se marcaba parpadeo con el ojo abierto. Sin pupila en
                // la caja se busca en la zona completa del ojo; solo vale una
                // pupila redonda y del tamaño del iris.
                // Zona fija: el rescate busca en la zona fija (no en la manual) con umbral fresco.
                let zona_rescate_left = if zf_on && !zf[1].activa { Some(search_box_left) } else if caja_ia_left.is_some() { Some(roi_ojo_left) } else { None };
                let pupil_left = if let (Some(zona_r), false) = (zona_rescate_left, pupil_left.is_some_and(|p| p.found)) {
                    let mut umbral = last_threshold_left;
                    acum_det(|a| a.rescates += 1);
                    let r2 = Self::detect_pupil_una_vez(
                        &combined, zona_r, thresholds[1], &mut umbral, false, erodes[1], smooth_sigma, None,
                        (0.0, 0.0), &mut scratch_gray_left, &mut scratch_thresh_left, min_circularity_val, min_area_val,
                        max_area_ratio_val, blink_detection_val, blink_white_ratio_val, velocity_margin_factor_val,
                        aspect_ratio_min_val, aspect_ratio_max_val, opciones_val, pista_left,
                    );
                    let mot_resc = if r2.is_some_and(|p| p.found) { "no_rescatable" } else { motivo_leer() };
                    if r2.is_some_and(|p| Self::pupila_rescatable(&p, pista_left, radio_ref[1], min_circularity_val, zona_r)) {
                        last_threshold_left = umbral;
                        mot_post = "rescatada";
                        r2
                    } else {
                        if mot_post == "-" { mot_post = mot_resc; }
                        pupil_left
                    }
                } else {
                    pupil_left
                };
                let pupil_left = if zf_on && !zf[1].activa {
                    Self::validar_fp(pupil_left, &combined, &zf_cfg, &zf[1], last_pupil_left.is_some(), t_cuadro)
                } else {
                    pupil_left
                };
                if opciones_val.umbral_fijo_cuadros > 0
                    && thresholds[1] == 0
                    && pupil_left.is_some_and(|p| p.found && p.confidence >= 0.7)
                {
                    let m = &mut umbral_muestras[1];
                    m.push(last_threshold_left);
                    if m.len() >= opciones_val.umbral_fijo_cuadros as usize {
                        m.sort_unstable();
                        umbral_fijo[1] = Some(m[m.len() / 2]);
                    }
                }
                let pupil_left = match pupil_left {
                    // Tamaño siempre: la pupila no cambia a la mitad ni al doble de un cuadro a otro.
                    Some(p) if p.found && veto_ia[1] => {
                        let _ = p;
                        mot_post = "veto_ia";
                        cerrado
                    }
                    Some(p) if p.found
                        && !ia_cerrado[1]
                        && opciones_val.tamano_siempre
                        && radio_ref[1].is_some_and(|r| p.radius < 0.5 * r || p.radius > 2.0 * r) =>
                    {
                        rechazos_tam[1] += 1;
                        mot_post = "tamano";
                        if rechazos_tam[1] >= 60 && ia_visible[1] == Some(true) {
                            radio_ref[1] = None;
                            rechazos_tam[1] = 0;
                        }
                        Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None })
                    }
                    Some(p) if p.found && !ia_cerrado[1] => {
                        rechazos_tam[1] = 0;
                        por_juez[1] = false;
                        n_juez[1] = 0;
                        pos_ref[1] = Some((p.center_x, p.center_y));
                        // Con `tamano_siempre` la referencia nace solo de una pupila confiable con
                        // la IA viendo el iris: si nacia de una mancha (ojo cerrado al inicio de
                        // la calorica) rechazaba despues la pupila real.
                        let inscrito_ok = !(opciones_val.inscrito || opciones_val.inscrito_centro) || p.confidence >= 0.7;
                        // Del tamaño de una pupila dentro del iris de la IA (no manchas de pestañas).
                        let tam_pupila = pista_left.is_some_and(|[_, _, ri]| p.radius >= 0.25 * ri && p.radius <= 0.8 * ri);
                        if (opciones_val.inscrito || opciones_val.inscrito_centro) && p.confidence >= 0.7 && ia_visible[1] == Some(true) && tam_pupila {
                            radios_conf[1].push_back(p.radius);
                            if radios_conf[1].len() > 240 {
                                radios_conf[1].pop_front();
                            }
                        }
                        if inscrito_ok && (radio_ref[1].is_some() || !opciones_val.tamano_siempre || (p.confidence >= 0.7 && ia_visible[1] == Some(true))) {
                            radio_ref[1] = Some(radio_ref[1].map_or(p.radius, |r| r * 0.9 + p.radius * 0.1));
                        }
                        Some(p)
                    }
                    // La IA cree el ojo cerrado: solo vale una pupila redonda y
                    // del tamaño conocido (no pestañas ni pliegues de piel).
                    Some(p) if p.found => {
                        let creible = p.confidence >= 0.7
                            && radio_ref[1].is_some()
                            && Self::tamano_creible(p.radius, pista_left, radio_ref[1])
                            && !(opciones_val.juez_cerca
                                && pos_ref[1].zip(radio_ref[1]).is_some_and(|((x, y), r)| {
                                    ((p.center_x - x).powi(2) + (p.center_y - y).powi(2)).sqrt() > (2.0 * r).max(20.0)
                                }));
                        n_juez[1] = if creible { n_juez[1] + 1 } else { 0 };
                        por_juez[1] = creible
                            && opciones_val.juez_sin_cadena
                            && (opciones_val.juez_soltar == 0 || n_juez[1] < opciones_val.juez_soltar);
                        if !creible { mot_post = "juez_no_creible"; }
                        if creible { Some(p) } else { cerrado }
                    }
                    p if ia_cerrado[1] => {
                        let _ = p;
                        mot_post = "juez_cerrado";
                        cerrado
                    }
                    p => p,
                };
                let antes_mapa = pupil_left.is_some_and(|p| p.found);
                let pupil_left = Self::filtro_mapa(
                    pupil_left,
                    &mut mapas[1],
                    &mut prev_final[1],
                    (combined.width(), combined.height()),
                    ia_visible[1] == Some(true) && !ia_cerrado[1],
                    radio_ref[1],
                    opciones_val.mapa_recorrido,
                );
                if antes_mapa && !pupil_left.is_some_and(|p| p.found) { mot_post = "mapa"; }
                if diag_motivo {
                    let (us, uu) = umb_det;
                    let est = match pupil_left { Some(p) if p.confidence == -1.0 => "blink", Some(p) if p.found => "detected", Some(_) => "lost", None => "none" };
                    eprintln!("MOT {frame_count} left {est} {} {mot_post} {us} {uu} {:.1} {:.1} {:.2}", if mot_det.is_empty() { "ok" } else { mot_det }, ins_det.0, ins_det.1, ia_conf.map_or(-1.0, |c| c[1]));
                }
                // Actualizar estado de tracking (ojo izquierdo)
                if let Some(ref pl) = pupil_left {
                    if pl.confidence == -1.0 {
                        // Parpadeo detectado: congelar estado
                        if blink_start_left.is_none() {
                            blink_start_left = Some(t_cuadro);
                        } else if blink_start_left.is_some_and(|t0| t_cuadro - t0 > 0.5) {
                            last_pupil_left = None;
                            velocity_left = (0.0, 0.0);
                            blink_start_left = None;
                        }
                    } else if pl.found {
                        blink_start_left = None;
                        if let Some(ref prev) = last_pupil_left {
                            if prev.found {
                                let nvx = pl.center_x - prev.center_x;
                                let nvy = pl.center_y - prev.center_y;
                                velocity_left.0 = velocity_left.0 * 0.5 + nvx * 0.5;
                                velocity_left.1 = velocity_left.1 * 0.5 + nvy * 0.5;
                            }
                        }
                        // B5: Suavizado temporal del radio
                        let mut smoothed_pl = *pl;
                        if let Some(ref prev) = last_pupil_left {
                            if prev.found {
                                smoothed_pl.radius = prev.radius * 0.7 + pl.radius * 0.3;
                            }
                        }
                        last_pupil_left = Some(smoothed_pl);
                        acum_det(|a| a.pupila[1] += 1);
                        lost_count_left = 0;
                    } else {
                        blink_start_left = None;
                        velocity_left.0 *= 0.8;
                        velocity_left.1 *= 0.8;
                        lost_count_left += 1;
                        if lost_count_left > lost_tolerance_val {
                            last_pupil_left = None;
                            velocity_left = (0.0, 0.0);
                        }
                    }
                }

                pupila_ok = [pupil_right.is_some_and(|p| p.found), pupil_left.is_some_and(|p| p.found)];
                // Reflejos de los LEDs y vector pupila - reflejo (solo para la traza).
                let mut glints_out: [Option<Vec<[f32; 3]>>; 2] = [None, None];
                let mut gvec_out: [Option<[f32; 2]>; 2] = [None, None];
                if opciones_val.glints {
                    for (k, pupila) in [(0usize, pupil_right), (1usize, pupil_left)] {
                        match pupila.filter(|p| p.found) {
                            Some(p) => {
                                let det = crate::vng::glints::detectar(&combined, p.center_x, p.center_y, p.radius);
                                let con_id = seg_glints[k].actualizar(&det);
                                if !con_id.is_empty() {
                                    let n = con_id.len() as f32;
                                    let (mx, my) = con_id.iter().fold((0.0, 0.0), |a, (g, _)| (a.0 + g.x, a.1 + g.y));
                                    gvec_out[k] = Some([p.center_x - mx / n, p.center_y - my / n]);
                                }
                                glints_out[k] = Some(con_id.iter().map(|(g, id)| [g.x, g.y, *id as f32]).collect());
                            }
                            None => seg_glints[k].reiniciar_si_largo(),
                        }
                    }
                }
                // Zona fija: cuando hay que volver a ubicar (sin pupila o pegada al borde).
                if zf_on {
                    let (cw, ch) = (combined.width() as f32, combined.height() as f32);
                    for (k, pupila) in [(0usize, pupil_right), (1usize, pupil_left)] {
                        if zf[k].activa {
                            continue;
                        }
                        let Some(z) = zf[k].zona else { continue };
                        let (izq, der) = if k == 0 { (0.0, cw / 2.0) } else { (cw / 2.0, cw) };
                        let p = pupila.filter(|p| p.found);
                        if let Some(q) = p {
                            zf[k].ult_pos = Some((q.center_x, q.center_y, t_cuadro));
                            // Solo pupilas creibles para el iris ubicado: una manchita
                            // falsa aprendida como radio de referencia hacia rechazar
                            // despues la pupila real para siempre (04-12-2026).
                            if q.confidence >= 0.8 && !ia_cerrado[k] && zf[k].est.is_some_and(|e| radio_pupila_creible(q.radius, e[2])) {
                                let ema = |v: Option<f32>, n: f32| Some(v.map_or(n, |v| v * 0.98 + n * 0.02));
                                zf[k].radio_hist = ema(zf[k].radio_hist, q.radius);
                                if let Some(f) = frac_osc[k] {
                                    zf[k].oscuro_ref = ema(zf[k].oscuro_ref, f);
                                }
                            }
                        }
                        // Sin pupila y sin rastro: la pista vuelve al centro de la ubicacion
                        // (si quedara lejos, el tutor descartaria la pupila al reaparecer).
                        let sin_rastro = if k == 0 { last_pupil_right.is_none() } else { last_pupil_left.is_none() };
                        if p.is_none() && sin_rastro {
                            if let Some(e) = zf[k].est {
                                if k == 0 { pista_right = Some(e); } else { pista_left = Some(e); }
                            }
                        }
                        zf[k].sin_pupila_desde = if p.is_some() { None } else { zf[k].sin_pupila_desde.or(Some(t_cuadro)) };
                        // Borde: solo los lados que no son el limite de la mitad de imagen.
                        let al_borde = p.is_some_and(|p| {
                            let mx = zf_cfg.frac_borde * (z[2] - z[0]) as f32;
                            let my = zf_cfg.frac_borde * (z[3] - z[1]) as f32;
                            (z[0] as f32 > izq + 2.0 && p.center_x < z[0] as f32 + mx)
                                || ((z[2] as f32) < der - 2.0 && p.center_x > z[2] as f32 - mx)
                                || (z[1] > 2 && p.center_y < z[1] as f32 + my)
                                || ((z[3] as f32) < ch - 2.0 && p.center_y > z[3] as f32 - my)
                        });
                        zf[k].borde_desde = if al_borde { zf[k].borde_desde.or(Some(t_cuadro)) } else { None };
                        let reubicar = zf[k].sin_pupila_desde.is_some_and(|t| t_cuadro - t > zf_cfg.seg_sin_pupila)
                            || zf[k].borde_desde.is_some_and(|t| t_cuadro - t > zf_cfg.seg_borde);
                        if reubicar {
                            zf[k].activa = true;
                            zf[k].buf.clear();
                            zf[k].olvidar_referencias();
                            // La mascara pudo moverse: el ancla y los candidatos se reaprenden.
                            ia_ancla[k] = None;
                            ia_candidato[k] = None;
                            ia_sin_iris[k] = 0;
                        }
                    }
                }
                // IA perdida (sin cerrar): el circulo sigue a la marca matematica.
                // Con pupila se centra en ella (radio de la IA); sin pupila avanza
                // con la velocidad que traia la pupila (se frena sola). Siempre
                // dentro del rango del ancla: el ojo no salta.
                {
                    let margen = *ia_margen_ref.lock().unwrap_or_else(|e| e.into_inner());
                    let (cw, ch) = (combined.width() as f32, combined.height() as f32);
                    let mitad = cw / 2.0;
                    for (k, pista, caja, pupila, vel) in [
                        (0, &mut pista_right, &mut caja_ia_right, pupil_right, velocity_right),
                        (1, &mut pista_left, &mut caja_ia_left, pupil_left, velocity_left),
                    ] {
                        if ia_visible[k] == Some(true) || ia_cerrado[k] {
                            continue;
                        }
                        let Some(mut p) = *pista else { continue };
                        match pupila {
                            Some(r) if r.found => {
                                p[0] = r.center_x;
                                p[1] = r.center_y;
                            }
                            _ => {
                                p[0] += vel.0;
                                p[1] += vel.1;
                            }
                        }
                        if let Some(a) = ia_ancla[k] {
                            p[0] = p[0].clamp(a[0] - 2.0 * a[2], a[0] + 2.0 * a[2]);
                            p[1] = p[1].clamp(a[1] - a[2], a[1] + a[2]);
                        }
                        *pista = Some(p);
                        ia_suave[k] = Some(p);
                        let (izq, der) = if k == 0 { (0.0, mitad) } else { (mitad, cw) };
                        *caja = Self::caja_iris(p, margen, izq, der, ch).or(*caja);
                    }
                }

                // El ancla aprende solo de cuadros con IA y pupila de acuerdo.
                for (k, pista) in [(0, pista_right), (1, pista_left)] {
                    if let (true, Some(true), Some(p)) = (pupila_ok[k], ia_visible[k], pista) {
                        ia_ancla[k] = Some(match ia_ancla[k] {
                            None => p,
                            Some(a) => std::array::from_fn(|i| a[i] + 0.01 * (p[i] - a[i])),
                        });
                    }
                }

                // Convertir coordenadas
                let mut pupil_pos: [Option<[f64; 2]>; 2] = [None, None];
                if let Some(pr) = pupil_right {
                    if pr.found { pupil_pos[1] = Some([pr.center_x as f64, (pr.center_y as f64) * -1.0]); }
                }
                if let Some(pl) = pupil_left {
                    if pl.found { pupil_pos[0] = Some([pl.center_x as f64, (pl.center_y as f64) * -1.0]); }
                }
                // Reflejo relativo: quita el temblor y deduce la posicion sin pupila
                // (parpado tapando, o con el otro ojo). Trabaja sobre la imagen sin
                // brillo/contraste; las posiciones vuelven en px de la combinada.
                let mut fantasma: [Option<[f32; 2]>; 2] = [None, None];
                let mut origen_rr: [Option<&'static str>; 2] = [None, None];
                if opciones_val.reflejo_relativo {
                    let p = |r: Option<RustPupilResult>| r.filter(|r| r.found).map(|r| [r.center_x, r.center_y, r.radius]);
                    let (esc_r, esc_l) = eye_proc.lock().unwrap_or_else(|e| e.into_inner()).degree_scale();
                    let por_defecto = 0.35 * 1280.0 / w as f32;
                    let esc = [esc_r.map_or(por_defecto, |e| e[0] as f32), esc_l.map_or(por_defecto, |e| e[0] as f32)];
                    let desp = [
                        [roi_r_x1 as f32, roi_r_y1 as f32],
                        [roi_l_x1 as f32 - roi_right_w as f32, roi_l_y1 as f32],
                    ];
                    let sal = reflejo_rel.procesar(&img, [[0, w / 2], [w / 2, w]], desp, [p(pupil_right), p(pupil_left)], esc, w as f32 / 1280.0);
                    // la ganancia entre ojos queda guardada para la proxima prueba (o captura)
                    if frame_count % 60 == 0 {
                        if let Ok(mut g) = ganancia_ojos_ref.try_lock() {
                            *g = reflejo_rel.ganancia_ojos();
                        }
                    }
                    // pupil_pos: [0] = OI, [1] = OD; la salida: [0] = OD, [1] = OI.
                    for (e, k) in [(0usize, 1usize), (1, 0)] {
                        pupil_pos[k] = sal.pos[e].map(|q| [q[0] as f64, -(q[1] as f64)]);
                        origen_rr[e] = Some(sal.marca[e].nombre(sal.reinicio[e]));
                        if sal.marca[e].es_fantasma() {
                            fantasma[e] = sal.pos[e];
                        }
                    }
                }

                cortar!(3);
                // ===== PASO 6: Enviar datos de ojos =====
                let raw_data = RawEyeData {
                    left_eye: pupil_pos[0],
                    right_eye: pupil_pos[1],
                    processed: None,
                    // Mismo instante que el video de la prueba (t_cuadro).
                    timestamp: t_cuadro,
                };

                let processed = {
                    let mut p = eye_proc.lock().unwrap_or_else(|e| e.into_inner());
                    p.process(raw_data)
                };
                // FASE 1': copia de los dos campos que consume el tap, antes de
                // que `processed` pueda moverse al recorder. Ambos son Copy.
                let (trace_filt_l, trace_filt_r) = (processed.left, processed.right);
                bus.broadcast(&TrackEvent::EyeData(processed.clone()));

                // Send to session recorder if active
                if let Ok(guard) = recorder_ref.lock() {
                    if let Some(ref rec) = *guard {
                        rec.record(processed);
                    }
                }

                cortar!(4);
                // ===== PASO 7: Enviar imagen a UI (30 FPS) =====
                let show_debug = show_debug_ref.load(Ordering::SeqCst);
                if last_ui_time.elapsed().as_millis() > 33 || preview_todo_ref.load(Ordering::Relaxed) {
                    // Convertir a RGB solo para visualización
                    let mut display = DynamicImage::ImageLuma8(combined.clone()).to_rgb8();

                    // Si modo debug está activo, superponer máscaras de umbralización
                    if show_debug {
                        // El overlay dinámico ahora debe ajustarse a la última ROI de búsqueda (Offset relativo)
                        let get_mask_box = |p: Option<RustPupilResult>, base_roi: [u32; 4], mask_w: u32, mask_h: u32| -> [u32; 4] {
                            if let Some(prev) = p {
                                if prev.found {
                                    let margin = (prev.radius * 2.5) as u32;
                                    let px = (prev.center_x - base_roi[0] as f32) as i32;
                                    let py = (prev.center_y - base_roi[1] as f32) as i32;
                                    let sx = (base_roi[0] as i32 + px - margin as i32).max(base_roi[0] as i32) as u32;
                                    let sy = (base_roi[1] as i32 + py - margin as i32).max(base_roi[1] as i32) as u32;
                                    [sx, sy, sx + mask_w, sy + mask_h]
                                } else { base_roi }
                            } else { base_roi }
                        };

                        let box_r = get_mask_box(last_pupil_right, search_box_right, scratch_thresh_right.width(), scratch_thresh_right.height());
                        let box_l = get_mask_box(last_pupil_left, search_box_left, scratch_thresh_left.width(), scratch_thresh_left.height());

                        Self::overlay_mask(&mut display, &scratch_thresh_right, box_r, [255, 0, 0], 0.5);
                        Self::overlay_mask(&mut display, &scratch_thresh_left, box_l, [0, 191, 255], 0.5);
                    }

                    let capas = capas_ref.load(Ordering::Relaxed);
                    // Zona de cada ojo: circulo verde = la IA ve el iris, magenta =
                    // IA perdida (ultima zona), caja amarilla = zona manual (sin
                    // IA). Ojo cerrado: nada. Sin cruz de la IA: competia con la
                    // cruz de la pupila y parecia un error de seguimiento.
                    for (k, caja, pista, etiqueta) in [
                        (0, search_box_right, pista_right, [255, 0, 0]),
                        (1, search_box_left, pista_left, [0, 191, 255]),
                    ] {
                        if ia_cerrado[k] || capas & CAPA_ZONAS == 0 {
                            continue;
                        }
                        match pista {
                            Some(p) => {
                                let c = if ia_visible[k] == Some(true) { [0, 255, 0] } else { [230, 0, 230] };
                                Self::draw_circle(&mut display, p[0], p[1], p[2], c);
                            }
                            None => Self::draw_box(&mut display, caja, [255, 255, 0]),
                        }
                        Self::draw_label(&mut display, caja[0] + 2, caja[1] + 2, if k == 0 { "OD" } else { "OI" }, etiqueta);
                    }

                    // Dibujar pupilas detectadas EN ESTE cuadro (perdida = sin marca)
                    if let Some(pr) = pupil_right.filter(|_| capas & CAPA_PUPILA != 0) {
                        if pr.found {
                            Self::draw_crosshair(&mut display, pr.center_x as u32, pr.center_y as u32, pr.radius as u32, [255, 0, 0]);
                        }
                    }
                    if let Some(pl) = pupil_left.filter(|_| capas & CAPA_PUPILA != 0) {
                        if pl.found {
                            Self::draw_crosshair(&mut display, pl.center_x as u32, pl.center_y as u32, pl.radius as u32, [0, 191, 255]);
                        }
                    }

                    // Posicion deducida sin pupila (reflejo propio u otro ojo): marca gris.
                    for (k, f) in fantasma.iter().enumerate() {
                        if let (Some(q), true) = (f, capas & CAPA_PUPILA != 0) {
                            let r = if k == 0 { last_pupil_right } else { last_pupil_left }.map_or(10.0, |p| p.radius);
                            Self::draw_cruz_fantasma(&mut display, q[0].max(0.0) as u32, q[1].max(0.0) as u32, r as u32);
                        }
                    }

                    // Enviar RGB directo a la GUI (mismo proceso: sin JPEG)
                    bus.broadcast_frame(display);

                    last_ui_time = std::time::Instant::now();
                }

                cortar!(5);
                let _ = marca;
                // Mide cuánto tardó SOLO el procesamiento (CPU pura)
                let processing_duration = start_proc.elapsed();
                total_proc_time += processing_duration;

                // ===== FASE 1': TAP DE TRAZA (andamiaje temporal) =====
                // Deliberadamente DESPUES de cerrar `processing_duration`: el
                // tap no entra en ninguna ventana cronometrada.
                if let Some(ref mut tw) = trace {
                    let emit = |tw: &mut TraceWriter,
                                eye: &'static str,
                                raw: &Option<RustPupilResult>,
                                trk: &Option<RustPupilResult>,
                                vel: (f32, f32),
                                lost: u32,
                                thr: u8,
                                boxr: [u32; 4],
                                filt: Option<[f64; 2]>,
                                gl: (Option<Vec<[f32; 3]>>, Option<[f32; 2]>),
                                origen: Option<&'static str>| {
                        let status = match raw {
                            Some(r) if r.confidence == -1.0 => "blink",
                            Some(r) if r.found => "detected",
                            Some(_) => "lost",
                            None => "none",
                        };
                        let found = raw.map(|r| r.found).unwrap_or(false);
                        tw.write(&TraceRecord {
                            frame_idx: frame_count,
                            eye,
                            status,
                            raw_x: if found { raw.map(|r| r.center_x) } else { None },
                            raw_y: if found { raw.map(|r| r.center_y) } else { None },
                            raw_radius: if found { raw.map(|r| r.radius) } else { None },
                            raw_confidence: raw.map(|r| r.confidence),
                            raw_elipse: if found { raw.and_then(|r| r.elipse) } else { None },
                            raw_glints: gl.0,
                            raw_gvec: gl.1,
                            trk_x: trk.filter(|t| t.found).map(|t| t.center_x),
                            trk_y: trk.filter(|t| t.found).map(|t| t.center_y),
                            trk_radius_smoothed: trk.filter(|t| t.found).map(|t| t.radius),
                            velocity_x: vel.0,
                            velocity_y: vel.1,
                            lost_count: lost,
                            threshold_used: thr,
                            search_box: boxr,
                            filtered_x: filt.map(|f| f[0]),
                            filtered_y: filt.map(|f| f[1]),
                            origen,
                        });
                    };

                    emit(tw, "right", &pupil_right, &last_pupil_right, velocity_right,
                         lost_count_right, last_threshold_right, search_box_right, trace_filt_r,
                         (glints_out[0].take(), gvec_out[0]), origen_rr[0]);
                    emit(tw, "left", &pupil_left, &last_pupil_left, velocity_left,
                         lost_count_left, last_threshold_left, search_box_left, trace_filt_l,
                         (glints_out[1].take(), gvec_out[1]), origen_rr[1]);
                }

                frame_count += 1;
                fps_frame_count += 1;

                // Calcular métricas cada 1 segundo exacto (Tiempo de pared)
                let elapsed_since_last_log = last_fps_time.elapsed();
                
                if elapsed_since_last_log.as_secs_f32() >= 1.0 {
                    // 1. FPS Reales (Frames entregados / Tiempo real transcurrido)
                    let wall_fps = fps_frame_count as f32 / elapsed_since_last_log.as_secs_f32();
                    
                    // 2. Latencia Promedio (Cuánto tarda la CPU en "pensar" por frame)
                    // (procesamiento + decodificacion del cuadro, aunque corran en hilos distintos)
                    let avg_proc_ms = ((total_proc_time + total_decod_time).as_micros() as f32 / fps_frame_count as f32) / 1000.0;
                    
                    // 3. Carga de CPU del Pipeline (Load)
                    // Decodificar y procesar corren en hilos distintos: manda el mas ocupado.
                    let carga_proc = total_proc_time.as_secs_f32() / elapsed_since_last_log.as_secs_f32();
                    let carga_decod = total_decod_time.as_secs_f32() / elapsed_since_last_log.as_secs_f32();
                    let cpu_load_percent = carga_proc.max(carga_decod) * 100.0;

                    let n = fps_frame_count.max(1) as f32;
                    let mut etapas_ms = [0f32; 6];
                    for (e, t) in etapas_ms.iter_mut().zip(t_etapas.iter_mut()) {
                        *e = t.as_secs_f32() * 1000.0 / n;
                        *t = std::time::Duration::ZERO;
                    }
                    let detector = tomar_detalle_detector(n);
                    println!("[PERF] FPS Reales: {:.1} | Latencia CPU: {:.3}ms | Carga Pipeline: {:.1}% | etapas ms {:?}",
                             wall_fps, avg_proc_ms, cpu_load_percent, etapas_ms);
                    if detector.activo { println!("[PERF-DET] llamadas/cuadro {:.2} | rescates/cuadro {:.2} | px/llamada {:.0} | zona completa {:.0}% | contornos/llamada {:.1} | pupila OD {:.0}% OI {:.0}% | ms {:?}",
                             detector.llamadas, detector.rescates, detector.px_por_llamada, detector.zona_completa_pct,
                             detector.contornos, detector.pupila_pct[0], detector.pupila_pct[1], detector.ms_pasos); }
                    seq_rend += 1;

                    // Regulador (camara en vivo + IA propia): si el pipeline ocupa
                    // mas del 70 % del tiempo, la IA corre cada mas cuadros (la
                    // tutora, el ancla y el seguimiento cubren los intermedios);
                    // bajo 40 % durante 3 s vuelve a subir.
                    if !sequence_mode && ojo_rust.is_some() {
                        const PASOS: [u32; 6] = [1, 2, 3, 5, 8, 10];
                        let carga = cpu_load_percent / 100.0;
                        if carga > 0.7 && reg_paso + 1 < PASOS.len() {
                            reg_paso += 1;
                            reg_baja = 0;
                        } else if carga < 0.4 {
                            reg_baja += 1;
                            if reg_baja >= 3 && reg_paso > 0 {
                                reg_paso -= 1;
                                reg_baja = 0;
                            }
                        } else {
                            reg_baja = 0;
                        }
                        *ia_cada_ref.lock().unwrap_or_else(|e| e.into_inner()) = PASOS[reg_paso];
                        *rendimiento_ref.lock().unwrap_or_else(|e| e.into_inner()) = Rendimiento {
                            carga,
                            ia_cada: PASOS[reg_paso],
                            sobrecargado: carga > 0.9 && reg_paso + 1 == PASOS.len(),
                            fps: wall_fps,
                            etapas_ms,
                            detector,
                            seq: seq_rend,
                        };
                    } else if !sequence_mode {
                        // Sin IA propia no hay regulador, pero el diagnostico sigue.
                        let carga = cpu_load_percent / 100.0;
                        *rendimiento_ref.lock().unwrap_or_else(|e| e.into_inner()) = Rendimiento {
                            carga,
                            ia_cada: 0,
                            sobrecargado: carga > 0.9,
                            fps: wall_fps,
                            etapas_ms,
                            detector,
                            seq: seq_rend,
                        };
                    }

                    // Reiniciar contadores
                    last_fps_time = std::time::Instant::now();
                    total_proc_time = std::time::Duration::from_secs(0);
                    total_decod_time = std::time::Duration::from_secs(0);
                    fps_frame_count = 0;
                }
            }

            // Soltar el canal destraba al productor si espera para enviar;
            // al terminar suelta la camara.
            drop(rx_cuadro);
            let _ = productor.join();
            if let Some(tw) = trace.take() { tw.finish(); }
        };

        if sequence_mode {
            // FASE 1': sincrono, para que la prueba pueda esperar el resultado
            work();
            self.running.store(false, Ordering::SeqCst);
        } else {
            thread::spawn(move || {
                // Si la captura termina por su cuenta (panico, camara perdida sin
                // reconexion, etc.) y nadie la detuvo, la app debe enterarse: se
                // baja la bandera y se avisa camara desconectada.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
                if running_fin.load(Ordering::SeqCst) {
                    eprintln!("[SIEV] La captura termino sin detenerla{}", if r.is_err() { " (panico)" } else { "" });
                    running_fin.store(false, Ordering::SeqCst);
                    bus_fin.broadcast(&TrackEvent::CameraStatus { status: "disconnected".to_string() });
                }
            });
        }

        Ok(())
    }

    /// Inferencia ONNX del modelo propio siev_ojo (entrada gris de 1 canal).
    #[cfg(feature = "onnx")]
    fn inferencia_onnx(session: &mut Session, img: &GrayImage) -> Option<ResultadoIa> {
        let canales = session
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_shape())
            .and_then(|s| s.get(1).copied())
            .unwrap_or(0);
        if canales != 1 {
            eprintln!("[IA] Modelo ONNX no soportado: se espera siev_ojo (entrada gris de 1 canal)");
            return None;
        }
        Self::run_siev_ojo(session, img)
    }

    /// Modelo propio siev_ojo (tools/modelo_ojo): red convolucional que da el
    /// centro y radio del iris por ojo. Entrada: cada mitad de la imagen
    /// combinada reducida 2x (la del OI espejada, lado nasal a la derecha),
    /// rellenada a multiplos de 16. Salida [2, 4, H/4, W/4]: logit de centro,
    /// dx, dy, r/16. Iris presente si la confianza del pico >= umbral
    /// (`SIEV_OJO_UMBRAL`, 0,7 por defecto: con ojo cerrado r01 da ~0,6).
    #[cfg(feature = "onnx")]
    fn run_siev_ojo(session: &mut Session, img: &GrayImage) -> Option<ResultadoIa> {
        let umbral: f32 = std::env::var("SIEV_OJO_UMBRAL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7);
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mitad = w / 2;
        let (hw, hh) = (mitad / 2, h / 2);
        if hw < 8 || hh < 8 {
            return None;
        }
        let (w16, h16) = (hw.div_ceil(16) * 16, hh.div_ceil(16) * 16);
        let raw = img.as_raw();
        let mut input = Array4::<f32>::zeros((2, 1, h16, w16));
        for lado in 0..2 {
            for y in 0..h16 {
                let sy = y.min(hh - 1) * 2;
                for x in 0..w16 {
                    let sx = x.min(hw - 1) * 2;
                    let mut suma = 0u32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let hx = sx + dx;
                            let ox = if lado == 0 { hx } else { w - 1 - hx };
                            suma += raw[(sy + dy) * w + ox] as u32;
                        }
                    }
                    input[[lado, 0, y, x]] = suma as f32 / 4.0;
                }
            }
        }
        let tensor = ort::value::Value::from_array(input).ok()?;
        let outputs = session.run(ort::inputs![tensor]).ok()?;
        let mapa = outputs.get("mapa")?.try_extract_array::<f32>().ok()?;
        let (ho, wo) = (mapa.shape()[2], mapa.shape()[3]);
        let iris = |lado: usize| -> Option<[f32; 3]> {
            let (mut mejor, mut iy, mut ix) = (f32::MIN, 0, 0);
            for y in 0..ho {
                for x in 0..wo {
                    let v = mapa[[lado, 0, y, x]];
                    if v > mejor {
                        (mejor, iy, ix) = (v, y, x);
                    }
                }
            }
            let conf = 1.0 / (1.0 + (-mejor).exp());
            if conf < umbral {
                return None;
            }
            let cx = (ix as f32 + mapa[[lado, 1, iy, ix]]) * 8.0;
            let cy = (iy as f32 + mapa[[lado, 2, iy, ix]]) * 8.0;
            let r = mapa[[lado, 3, iy, ix]] * 32.0;
            let cx = if lado == 0 { cx } else { w as f32 - cx };
            Some([cx, cy, r.max(2.0)])
        };
        let (iris_right, iris_left) = (iris(0), iris(1));
        if iris_right.is_none() && iris_left.is_none() {
            return None;
        }
        let caja = |i: Option<[f32; 3]>| {
            i.map(|[cx, cy, r]| [(cx - r).max(0.0) as u32, (cy - r).max(0.0) as u32, (cx + r) as u32, (cy + r) as u32])
        };
        Some(ResultadoIa {
            eye_right: caja(iris_right),
            eye_left: caja(iris_left),
            iris_right,
            iris_left,
        })
    }

    /// siev_ojo con la inferencia propia en Rust (`siev_ojo.rs`). Misma
    /// salida que `run_siev_ojo`. Una red por ojo; con `paralelo` cada ojo va
    /// en su propio hilo.
    /// `centros`: por ojo, centro (en la combinada) del recorte de 64x64 de red
    /// (128x128 px de la combinada); None = mitad completa.
    fn run_siev_ojo_rust(
        redes: &mut [super::siev_ojo::SievOjo; 2],
        img: &GrayImage,
        bufs: &mut [Vec<f32>; 2],
        centros: [Option<(f32, f32)>; 2],
        paralelo: bool,
        reduccion: f32,
    ) -> (Option<ResultadoIa>, [f32; 2]) {
        static UMBRAL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        // 0,5: sin falsos positivos en ojos cerrados en la validacion de r02/r03
        let umbral = *UMBRAL.get_or_init(|| std::env::var("SIEV_OJO_UMBRAL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5));
        let [r0, r1] = redes;
        let [b0, b1] = bufs;
        let ((iris_right, conf_r), (iris_left, conf_l)) = if paralelo {
            std::thread::scope(|s| {
                let h = s.spawn(|| Self::ia_un_ojo(r1, img, b1, 1, centros[1], umbral, reduccion));
                let a = Self::ia_un_ojo(r0, img, b0, 0, centros[0], umbral, reduccion);
                (a, h.join().unwrap_or((None, 1.0)))
            })
        } else {
            (
                Self::ia_un_ojo(r0, img, b0, 0, centros[0], umbral, reduccion),
                Self::ia_un_ojo(r1, img, b1, 1, centros[1], umbral, reduccion),
            )
        };
        let conf = [conf_r, conf_l];
        if iris_right.is_none() && iris_left.is_none() {
            return (None, conf);
        }
        let caja = |i: Option<[f32; 3]>| {
            i.map(|[cx, cy, r]| [(cx - r).max(0.0) as u32, (cy - r).max(0.0) as u32, (cx + r) as u32, (cy + r) as u32])
        };
        (Some(ResultadoIa { eye_right: caja(iris_right), eye_left: caja(iris_left), iris_right, iris_left }), conf)
    }

    /// Un ojo de siev_ojo: mitad `lado` (0 = OD, 1 = OI espejada) reducida
    /// `d` veces (2 a 640 px, la escala del entrenamiento), recorte de 64x64
    /// alrededor de `centro` o mitad completa. Devuelve el iris [cx, cy, r] en
    /// px de la combinada si la confianza >= umbral.
    fn ia_un_ojo(
        red: &mut super::siev_ojo::SievOjo,
        img: &GrayImage,
        buf: &mut Vec<f32>,
        lado: usize,
        centro: Option<(f32, f32)>,
        umbral: f32,
        d: f32,
    ) -> (Option<[f32; 3]>, f32) {
        const ROI: usize = 64;
        let d = d.max(1.0);
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mitad = w / 2;
        let (hw, hh) = ((mitad as f32 / d) as usize, (h as f32 / d) as usize);
        if hw < 8 || hh < 8 {
            return (None, 0.0);
        }
        let (w16, h16) = (hw.div_ceil(16) * 16, hh.div_ceil(16) * 16);
        let raw = img.as_raw();
        // origen (x0, y0) y tamaño de la entrada de red, en px de la mitad reducida
        let (x0, y0, ew, eh) = match centro {
            Some((cx, cy)) if hw >= ROI && hh >= ROI => {
                let cxm = if lado == 0 { cx } else { w as f32 - cx } / d;
                let x0 = (cxm - ROI as f32 / 2.0).round().clamp(0.0, (hw - ROI) as f32) as usize;
                let y0 = (cy / d - ROI as f32 / 2.0).round().clamp(0.0, (hh - ROI) as f32) as usize;
                (x0, y0, ROI, ROI)
            }
            _ => (0, 0, w16, h16),
        };
        buf.clear();
        buf.resize(eh * ew, 0.0);
        // Promedio de cada bloque de d x d px (d puede no ser entero).
        let bloque = |i: usize, lim: usize| {
            let a = ((i as f32 * d) as usize).min(lim - 1);
            let b = (((i + 1) as f32 * d) as usize).clamp(a + 1, lim);
            (a, b)
        };
        for y in 0..eh {
            let (ya, yb) = bloque((y0 + y).min(hh - 1), h);
            for x in 0..ew {
                let (xa, xb) = bloque((x0 + x).min(hw - 1), mitad);
                let mut suma = 0u32;
                for sy in ya..yb {
                    for hx in xa..xb {
                        let ox = if lado == 0 { hx } else { w - 1 - hx };
                        suma += raw[sy * w + ox] as u32;
                    }
                }
                buf[y * ew + x] = suma as f32 / ((yb - ya) * (xb - xa)) as f32;
            }
        }
        let (conf, cx, cy, r) = red.inferir(buf, eh, ew).pico();
        let (cx, cy) = (cx + x0 as f32, cy + y0 as f32);
        if conf < umbral {
            return (None, conf);
        }
        let cx = cx * d;
        let cx = if lado == 0 { cx } else { w as f32 - cx };
        (Some([cx, cy * d, (r * d).max(2.0)]), conf)
    }

    /// Tamaño creible de pupila. Con el iris de la IA, relativo a el: la
    /// pupila mide 15-75 % del radio del iris (miosis a midriasis), sin
    /// depender de la luz ni de la resolucion. Sin IA, relativo a la ultima
    /// pupila confirmada, con margen amplio (la pupila cambia de tamaño).
    fn tamano_creible(radio: f32, pista: Option<[f32; 3]>, referencia: Option<f32>) -> bool {
        match (pista, referencia) {
            (Some([_, _, ri]), _) if ri > 0.0 => radio >= 0.15 * ri && radio <= 0.75 * ri,
            (_, Some(r)) => radio >= 0.5 * r && radio <= 2.0 * r,
            _ => true,
        }
    }

    /// Pupila encontrada fuera de la caja de la IA que se acepta igual:
    /// redonda (sin la tolerancia de la pista), del tamaño del iris y de la
    /// pupila reciente (las pestañas del ojo cerrado dan manchas chicas), y
    /// entera dentro de la zona (cortada en el borde el centro es falso).
    fn pupila_rescatable(
        p: &RustPupilResult,
        pista: Option<[f32; 3]>,
        referencia: Option<f32>,
        min_circularidad: f32,
        zona: [u32; 4],
    ) -> bool {
        let dentro = p.center_x - p.radius >= zona[0] as f32
            && p.center_x + p.radius <= zona[2] as f32
            && p.center_y - p.radius >= zona[1] as f32
            && p.center_y + p.radius <= zona[3] as f32;
        p.found
            && p.confidence >= min_circularidad.max(0.7)
            && Self::tamano_creible(p.radius, pista, referencia)
            && Self::tamano_creible(p.radius, None, referencia)
            && dentro
    }

    /// La IA como tutora del detector clasico: una pupila fuera del circulo
    /// del iris se descarta (perdida) en vez de aceptarse en otro lado.
    /// Mapa del recorrido: descarta una pupila lejos de todo lo recorrido (margen 1 radio),
    /// salvo continuidad con el cuadro anterior (2,5 radios, min. 20 px) o iris de la IA
    /// a la vista. Aprende solo de cuadros con IA y pupila de acuerdo.
    fn filtro_mapa(
        p: Option<RustPupilResult>,
        mapa: &mut Option<crate::vng::mapa::MapaRecorrido>,
        prev: &mut Option<(f32, f32)>,
        tam: (u32, u32),
        ia_ok: bool,
        radio_ref: Option<f32>,
        activo: bool,
    ) -> Option<RustPupilResult> {
        if !activo {
            return p;
        }
        let m = match mapa {
            Some(m) if m.tamano() == crate::vng::mapa::MapaRecorrido::new(tam.0, tam.1, 2.0).tamano() => m,
            _ => mapa.insert(crate::vng::mapa::MapaRecorrido::new(tam.0, tam.1, 2.0)),
        };
        // Registro para el video del mapa: "MAPA <cuadro> <x> <y> agrega|descarta|acepta".
        let log = std::env::var_os("SIEV_MAPA_LOG").is_some();
        let cuadro = m.llamadas;
        m.llamadas += 1;
        let salida = match p {
            Some(r) if r.found && m.activo() => {
                let rad = radio_ref.unwrap_or(r.radius).max(4.0);
                let continuo = prev.is_some_and(|(x, y)| ((r.center_x - x).powi(2) + (r.center_y - y).powi(2)).sqrt() <= (2.5 * rad).max(20.0));
                if ia_ok || continuo || m.dentro(r.center_x, r.center_y, rad) {
                    p
                } else {
                    if log {
                        eprintln!("MAPA {cuadro} {:.1} {:.1} descarta", r.center_x, r.center_y);
                    }
                    Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None })
                }
            }
            _ => p,
        };
        if let Some(r) = salida.filter(|r| r.found) {
            if ia_ok {
                m.agregar(r.center_x, r.center_y);
            }
            if log {
                eprintln!("MAPA {cuadro} {:.1} {:.1} {}", r.center_x, r.center_y, if ia_ok { "agrega" } else { "acepta" });
            }
            *prev = Some((r.center_x, r.center_y));
        } else {
            *prev = None;
        }
        salida
    }

    fn tutor_ia(p: Option<RustPupilResult>, pista: Option<[f32; 3]>) -> Option<RustPupilResult> {
        match (p, pista) {
            (Some(r), Some([cx, cy, ri])) if r.found && ((r.center_x - cx).powi(2) + (r.center_y - cy).powi(2)).sqrt() > ri => {
                motivo("tutor_ia");
                Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None })
            }
            (p, _) => p,
        }
    }

    /// Iris propuesto por la IA a mas de un radio de la ultima zona aceptada:
    /// solo vale si se repite en el mismo lugar IA_CONFIRMAR veces seguidas.
    /// Un ojo real no salta a la ceja; una sacada real se confirma enseguida.
    /// Ademas, con ancla: fuera de +-2 radios en horizontal o +-1 en vertical
    /// alrededor de ella se descarta siempre (el ojo no se mueve en la imagen).
    fn compuerta_salto(
        nuevo: Option<[f32; 3]>,
        zona: Option<[f32; 3]>,
        ancla: Option<[f32; 3]>,
        cand: &mut Option<([f32; 3], u32)>,
    ) -> Option<[f32; 3]> {
        const IA_CONFIRMAR: u32 = 3;
        let dist = |a: [f32; 3], b: [f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let n = nuevo?;
        if let Some(a) = ancla {
            if (n[0] - a[0]).abs() > 2.0 * a[2] || (n[1] - a[1]).abs() > a[2] {
                *cand = None;
                return None;
            }
        }
        let Some(z) = zona else {
            *cand = None;
            return Some(n);
        };
        if dist(n, z) <= z[2] {
            *cand = None;
            return Some(n);
        }
        let veces = match *cand {
            Some((c, k)) if dist(n, c) <= 0.5 * c[2].max(n[2]) => k + 1,
            _ => 1,
        };
        if veces >= IA_CONFIRMAR {
            *cand = None;
            Some(n)
        } else {
            *cand = Some((n, veces));
            None
        }
    }

    /// Fraccion de pixeles de la zona bajo la mitad de su mediana (la mitad de los pixeles).
    fn fraccion_oscura(img: &GrayImage, z: [u32; 4]) -> f32 {
        let (x2, y2) = (z[2].min(img.width()), z[3].min(img.height()));
        let mut hist = [0u32; 256];
        let mut n = 0u32;
        for y in (z[1]..y2).step_by(2) {
            let fila = &img.as_raw()[(y * img.width()) as usize..((y + 1) * img.width()) as usize];
            for x in (z[0]..x2).step_by(2) {
                hist[fila[x as usize] as usize] += 1;
                n += 1;
            }
        }
        if n == 0 {
            return 0.0;
        }
        let (mut acc, mut med) = (0u32, 0usize);
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if acc * 2 >= n {
                med = i;
                break;
            }
        }
        let corte = med / 2;
        hist[..corte].iter().sum::<u32>() as f32 / n as f32
    }

    /// Media del anillo (1,5-2,3 r) sobre la media interior (0,8 r) de la pupila.
    fn contraste_pupila(img: &GrayImage, p: &RustPupilResult) -> f32 {
        let (w, h) = (img.width() as i32, img.height() as i32);
        let r = p.radius.max(1.0);
        let m = (2.3 * r).ceil() as i32;
        let (cx, cy) = (p.center_x.round() as i32, p.center_y.round() as i32);
        let (mut si, mut ni, mut sa, mut na) = (0.0f32, 0u32, 0.0f32, 0u32);
        for y in (cy - m).max(0)..=(cy + m).min(h - 1) {
            for x in (cx - m).max(0)..=(cx + m).min(w - 1) {
                let d = (((x - cx).pow(2) + (y - cy).pow(2)) as f32).sqrt();
                let v = img.as_raw()[(y * w + x) as usize] as f32;
                if d <= 0.8 * r {
                    si += v;
                    ni += 1;
                } else if d > 1.5 * r && d < 2.3 * r {
                    sa += v;
                    na += 1;
                }
            }
        }
        if ni == 0 || na == 0 {
            return 99.0;
        }
        (sa / na as f32) / (si / ni as f32).max(1.0)
    }

    /// Filtros de falsos positivos de la zona fija (ver `ZonaFijaCfg::fp_*`): una
    /// pupila que no pasa se da por perdida.
    fn validar_fp(
        p: Option<RustPupilResult>,
        img: &GrayImage,
        cfg: &ZonaFijaCfg,
        z: &ZonaOjo,
        siguiendo: bool,
        t: f64,
    ) -> Option<RustPupilResult> {
        let Some(q) = p.filter(|q| q.found) else { return p };
        let mut malo = false;
        if !siguiendo {
            if cfg.fp_contraste_adq > 0.0 && Self::contraste_pupila(img, &q) < cfg.fp_contraste_adq {
                malo = true;
            }
            if cfg.fp_radio && z.radio_hist.is_some_and(|r| q.radius < 0.6 * r || q.radius > 1.6 * r) {
                malo = true;
            }
            if cfg.fp_salto {
                if let Some((x, y, t0)) = z.ult_pos {
                    let d = ((q.center_x - x).powi(2) + (q.center_y - y).powi(2)).sqrt();
                    if d as f64 > 80.0 + 600.0 * (t - t0).max(0.0) {
                        malo = true;
                    }
                }
            }
        }
        if cfg.fp_radio_siempre && z.radio_hist.is_some_and(|r| q.radius < cfg.fp_radio_min * r || q.radius > cfg.fp_radio_max * r) {
            malo = true;
        }
        if cfg.fp_contraste > 0.0 && Self::contraste_pupila(img, &q) < cfg.fp_contraste {
            malo = true;
        }
        if malo {
            Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None })
        } else {
            p
        }
    }

    /// Ubicacion estable del iris: las ultimas `k_estable` inferencias caen todas
    /// cerca de su mediana (centro y radio). Con el buffer lleno (4 x K) y sin
    /// llegar a coherencia se acepta la mediana igual: el ojo no se queda quieto.
    fn ubicacion_estable(buf: &[[f32; 3]], cfg: &ZonaFijaCfg) -> Option<[f32; 3]> {
        let k = cfg.k_estable.max(1);
        if buf.len() < k {
            return None;
        }
        let v = &buf[buf.len() - k..];
        let mediana = |f: &dyn Fn(&[f32; 3]) -> f32| {
            let mut x: Vec<f32> = v.iter().map(f).collect();
            x.sort_by(|a, b| a.total_cmp(b));
            x[x.len() / 2]
        };
        let m = [mediana(&|p| p[0]), mediana(&|p| p[1]), mediana(&|p| p[2])];
        let coherente = v.iter().all(|p| {
            ((p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2)).sqrt() <= cfg.tol_estable * m[2]
                && (p[2] - m[2]).abs() <= 0.2 * m[2]
        });
        (coherente || buf.len() >= 4 * k).then_some(m)
    }

    /// Zona fija: centro del iris +- (radio del iris + recorrido de la mirada).
    /// Recorrido = globo * sin(alcance) a la escala de la imagen (iris 11,7 mm).
    /// Recortada a la mitad de imagen del ojo.
    fn zona_fija_desde_iris(iris: [f32; 3], cfg: &ZonaFijaCfg, izq: f32, der: f32, alto: f32) -> [u32; 4] {
        let [cx, cy, r] = iris;
        let px_mm = 2.0 * r / cfg.iris_mm;
        let rh = r + cfg.globo_mm * cfg.alcance_h_deg.to_radians().sin() * px_mm;
        let rv = r + cfg.globo_mm * cfg.alcance_v_deg.to_radians().sin() * px_mm;
        [
            (cx - rh).clamp(izq, der) as u32,
            (cy - rv).clamp(0.0, alto) as u32,
            (cx + rh).clamp(izq, der) as u32,
            (cy + rv).clamp(0.0, alto) as u32,
        ]
    }

    /// Zona de busqueda alrededor de un iris [cx, cy, r]: iris + margen, sin
    /// cruzar a la mitad del otro ojo.
    fn caja_iris(p: [f32; 3], margen: f32, izq: f32, der: f32, alto: f32) -> Option<[u32; 4]> {
        let [cx, cy, r] = p;
        let m = r * (1.0 + 2.0 * margen);
        let b = [(cx - m).clamp(izq, der), (cy - m).clamp(0.0, alto), (cx + m).clamp(izq, der), (cy + m).clamp(0.0, alto)];
        (b[2] - b[0] >= 8.0 && b[3] - b[1] >= 8.0).then(|| b.map(|v| v as u32))
    }

    /// Suavizado adaptativo de la pista de la IA: los saltos chicos (temblor)
    /// se amortiguan; los grandes (sacada, fase rapida) pasan casi enteros.
    fn suavizar_iris(prev: &mut Option<[f32; 3]>, nuevo: Option<[f32; 3]>) -> Option<[f32; 3]> {
        let Some(n) = nuevo else {
            *prev = None;
            return None;
        };
        let s = match *prev {
            None => n,
            Some(p) => {
                let d = ((n[0] - p[0]).powi(2) + (n[1] - p[1]).powi(2)).sqrt();
                let a = (d / (0.5 * p[2].max(1.0))).clamp(0.15, 1.0);
                [p[0] + a * (n[0] - p[0]), p[1] + a * (n[1] - p[1]), p[2] + 0.1 * (n[2] - p[2])]
            }
        };
        *prev = Some(s);
        Some(s)
    }

    /// Detector de pupila. Con pupila previa busca primero en una ventana
    /// chica alrededor de la posicion predicha; si ahi no hay nada, busca en
    /// el mismo cuadro en toda la zona del ojo. Sin ese segundo intento, tras
    /// una sacada la pupila quedaba fuera de la ventana y se perdia hasta
    /// agotar la tolerancia de perdida (5-6 cuadros con la pupila nitida).
    #[allow(clippy::too_many_arguments)]
    fn detect_pupil_math_refined(
        img: &GrayImage,
        roi: [u32; 4],
        manual_threshold: u8,
        last_threshold: &mut u8,
        erode_iter: u8,
        smooth_sigma: f32,
        prev_pupil: Option<RustPupilResult>,
        velocity: (f32, f32),
        scratch_gray: &mut GrayImage,
        scratch_thresh: &mut GrayImage,
        min_circularity: f32,
        min_area_param: u32,
        max_area_ratio: f32,
        blink_detection: bool,
        blink_white_ratio: f32,
        velocity_margin_factor: f32,
        aspect_ratio_min: f32,
        aspect_ratio_max: f32,
        opciones: OpcionesDetector,
        pista: Option<[f32; 3]>,
    ) -> Option<RustPupilResult> {
        let umbral_previo = *last_threshold;
        let mut intento = |prev: Option<RustPupilResult>, vel: (f32, f32), umbral: &mut u8, histeresis: bool| {
            Self::detect_pupil_una_vez(
                img, roi, manual_threshold, umbral, histeresis, erode_iter, smooth_sigma, prev, vel, scratch_gray,
                scratch_thresh, min_circularity, min_area_param, max_area_ratio, blink_detection,
                blink_white_ratio, velocity_margin_factor, aspect_ratio_min, aspect_ratio_max, opciones, pista,
            )
        };
        let r = intento(prev_pupil, velocity, last_threshold, true);
        let perdida = r.is_some_and(|p| !p.found && p.confidence == 0.0);
        if perdida && prev_pupil.is_some_and(|p| p.found) {
            let m1 = motivo_leer();
            // Umbral fresco, sin arrastrar el anterior: si este quedo alto el
            // iris se pega a la pupila y ninguna forma pasa los filtros.
            let mut umbral = umbral_previo;
            let r2 = intento(None, (0.0, 0.0), &mut umbral, false);
            // Solo una pupila creible: redonda (sin la tolerancia de la pista
            // IA) y del tamaño de la anterior. Con el ojo entrecerrado la zona
            // completa ofrece pestañas y pliegues chicos que no lo son.
            let r_prev = prev_pupil.map(|p| p.radius);
            let creible = |p: &RustPupilResult| {
                let en_iris = pista.is_none_or(|[ix, iy, ir]| (p.center_x - ix).powi(2) + (p.center_y - iy).powi(2) <= ir * ir);
                p.found
                    && p.confidence >= min_circularity.max(0.7)
                    && Self::tamano_creible(p.radius, pista, r_prev)
                    && en_iris
            };
            if r2.as_ref().is_some_and(creible) {
                *last_threshold = umbral;
                return r2;
            }
            motivo(m1);
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn detect_pupil_una_vez(
        img: &GrayImage,
        roi: [u32; 4],
        manual_threshold: u8,
        last_threshold: &mut u8,
        histeresis: bool,
        erode_iter: u8,
        smooth_sigma: f32,
        prev_pupil: Option<RustPupilResult>,
        velocity: (f32, f32),
        scratch_gray: &mut GrayImage,
        scratch_thresh: &mut GrayImage,
        min_circularity: f32,
        min_area_param: u32,
        max_area_ratio: f32,
        blink_detection: bool,
        blink_white_ratio: f32,
        velocity_margin_factor: f32,
        aspect_ratio_min: f32,
        aspect_ratio_max: f32,
        opciones: OpcionesDetector,
        pista: Option<[f32; 3]>,
    ) -> Option<RustPupilResult> {
        // Diagnostico: el guardia suma el tiempo total al salir (incluye los
        // return tempranos) y `paso!` cronometra cada paso interno.
        let medir = DETALLE_DET.load(Ordering::Relaxed);
        motivo("");
        let _guardia = medir.then(|| GuardiaDetector(std::time::Instant::now()));
        let mut marca_paso = std::time::Instant::now();
        macro_rules! paso {
            ($i:expr) => {{
                if medir {
                    let ahora = std::time::Instant::now();
                    let d = ahora - marca_paso;
                    acum_det(|a| a.t_pasos[$i] += d);
                    marca_paso = ahora;
                }
            }};
        }
        let (x1, y1, x2, y2) = (roi[0], roi[1], roi[2], roi[3]);
        let full_rw = x2 - x1;
        let full_rh = y2 - y1;

        // --- B4: ROI DINÁMICO CON PREDICCIÓN DE VELOCIDAD (adaptativa) ---
        let (search_x, search_y, search_w, search_h, offset_x, offset_y) = if let Some(prev) = prev_pupil {
            if prev.found {
                let speed = (velocity.0 * velocity.0 + velocity.1 * velocity.1).sqrt();
                // Con el circulo inscrito la ventana es del tamaño de la pupila de
                // referencia: tras marcar un pedazo chico la pupila entera no cabia.
                let r_vent = match RADIO_ESPERADO.with(|c| c.get()) {
                    Some(r) if opciones.inscrito => prev.radius.max(r),
                    _ => prev.radius,
                };
                let base_margin = r_vent * 2.0 + speed * velocity_margin_factor;
                let margin = base_margin.max(r_vent * 2.5) as u32;
                // Predecir posición usando velocidad estimada
                let predicted_x = prev.center_x + velocity.0;
                let predicted_y = prev.center_y + velocity.1;
                let px = (predicted_x - x1 as f32) as i32;
                let py = (predicted_y - y1 as f32) as i32;

                let sx = (px - margin as i32).max(0) as u32;
                let sy = (py - margin as i32).max(0) as u32;
                let sw = (margin * 2).min(full_rw.saturating_sub(sx));
                let sh = (margin * 2).min(full_rh.saturating_sub(sy));

                if sw < 10 || sh < 10 {
                    (0, 0, full_rw, full_rh, 0, 0)
                } else {
                    (sx, sy, sw, sh, sx, sy)
                }
            } else {
                (0, 0, full_rw, full_rh, 0, 0)
            }
        } else {
            (0, 0, full_rw, full_rh, 0, 0)
        };
        let completa = search_w == full_rw && search_h == full_rh;
        acum_det(|a| {
            a.px += (search_w * search_h) as u64;
            a.zona_completa += completa as u64;
        });

        if scratch_gray.width() != search_w || scratch_gray.height() != search_h {
            *scratch_gray = GrayImage::new(search_w, search_h);
            *scratch_thresh = GrayImage::new(search_w, search_h);
        }

        // Extracción de ROI (más pequeña si hay tracking)
        let src_stride = img.width() as usize;
        let dst_stride = search_w as usize;
        let src_raw = img.as_raw();
        let dst_raw = scratch_gray.as_flat_samples_mut().samples;

        for y in 0..search_h {
            let src_start = ((y1 + search_y + y) as usize * src_stride) + (x1 + search_x) as usize;
            let src_end = src_start + search_w as usize;
            let dst_start = y as usize * dst_stride;
            let dst_end = dst_start + search_w as usize;

            if src_end <= src_raw.len() && dst_end <= dst_raw.len() {
                dst_raw[dst_start..dst_end].copy_from_slice(&src_raw[src_start..src_end]);
            }
        }
        paso!(0);

        let mascara_reflejos =
            if opciones.quitar_reflejos { mejoras::quitar_reflejos_con(scratch_gray, opciones.reflejo_oscuro) } else { None };
        paso!(1);

        // Igual a imageproc::filter::gaussian_blur_f32, mas rapido (ver rapido.rs).
        let blurred = super::rapido::suavizar_gauss(scratch_gray, smooth_sigma);
        paso!(2);

        // --- UMBRAL ESTABILIZADO (Histéresis) ---
        let valle = if manual_threshold == 0 {
            let v = if opciones.umbral_valle { mejoras::umbral_por_valle(&blurred) } else { None };
            v.or_else(|| if opciones.umbral_semilla { mejoras::umbral_por_semilla_meseta(&blurred, min_area_param, opciones.semilla_meseta) } else { None })
        } else {
            None
        };
        // Sin histeresis (reintento tras perder la pupila) vale el umbral del cuadro.
        let k_prev = if histeresis { 0.8 } else { 0.0 };
        let current_thresh_val = if let Some(raw_val) = valle {
            let final_val = ((*last_threshold as f32 * k_prev) + (raw_val as f32 * (1.0 - k_prev))) as u8;
            *last_threshold = final_val;
            final_val
        } else if manual_threshold == 0 {
            let mut hist = [0u32; 256];
            let skip = if search_w > 100 { 2 } else { 1 };
            for (i, p) in blurred.pixels().enumerate() {
                if i % skip == 0 { hist[p.0[0] as usize] += 1; }
            }

            let target = ((search_w * search_h) / (skip as u32 * skip as u32)) as f32 * 0.15;
            let mut acc = 0u32;
            let mut raw_val = 50u8;
            for (i, &count) in hist.iter().enumerate() {
                acc += count;
                if acc as f32 >= target {
                    raw_val = i as u8;
                    break;
                }
            }
            if opciones.piso_umbral > 0 {
                let minimo = hist.iter().position(|&c| c > 0).unwrap_or(0) as u16;
                raw_val = raw_val.max((minimo + opciones.piso_umbral as u16).min(254) as u8);
            }

            let smoothed = (*last_threshold as f32 * k_prev) + (raw_val as f32 * (1.0 - k_prev));
            let final_val = smoothed as u8;
            *last_threshold = final_val;
            final_val
        } else {
            manual_threshold
        };

        UMBRAL_DIAG.with(|c| c.set((valle.map_or(-1, |v| v as i16), current_thresh_val)));
        super::rapido::binarizar(&blurred, current_thresh_val, scratch_thresh);
        paso!(3);

        // B1: Detección de parpadeo (antes de morphology)
        if blink_detection {
            let total_pixels = (search_w * search_h) as f32;
            if total_pixels > 0.0 {
                let white_count = scratch_thresh.pixels().filter(|p| p.0[0] > 128).count() as f32;
                let white_ratio = white_count / total_pixels;
                if white_ratio > blink_white_ratio || white_ratio < 0.01 {
                    motivo(if white_ratio < 0.01 { "parpadeo_sin_oscuro" } else { "parpadeo_mucho_oscuro" });
                    return Some(RustPupilResult {
                        center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: -1.0, found: false, elipse: None, r_elipse: None
                    });
                }
            }
        }

        // Iguales a close_mut / erode_mut de imageproc con Norm::LInf (ver rapido.rs).
        super::rapido::cerrar(scratch_thresh, 2);
        for _ in 0..erode_iter {
            super::rapido::erosionar(scratch_thresh, 1);
        }
        paso!(4);

        let contours = find_contours::<i32>(scratch_thresh);
        paso!(5);
        let _ = marca_paso;
        acum_det(|a| a.contornos += contours.len() as u64);
        if contours.is_empty() { motivo("sin_contornos"); return Some(RustPupilResult { center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None }); }

        let max_area = (full_rw * full_rh) as f32 * max_area_ratio;
        let min_area = min_area_param as f32;
        let mut best_pupil: Option<RustPupilResult> = None;
        let mut max_score = 0.0;

        let mut best_idx: Option<usize> = None;
        // Diagnostico: por que se descarto el contorno mas grande (casi siempre la pupila).
        let mut motivo_mayor: (f32, &'static str) = (0.0, "sin_candidato");
        for (ci, contour) in contours.iter().enumerate() {
            let mut min_bcx = search_w as i32; let mut max_bcx = 0;
            let mut min_bcy = search_h as i32; let mut max_bcy = 0;
            for p in &contour.points {
                if p.x < min_bcx { min_bcx = p.x; }
                if p.x > max_bcx { max_bcx = p.x; }
                if p.y < min_bcy { min_bcy = p.y; }
                if p.y > max_bcy { max_bcy = p.y; }
            }

            // B3: Filtro de aspect ratio del bounding box
            let bb_w = (max_bcx - min_bcx + 1) as f32;
            let bb_h = (max_bcy - min_bcy + 1) as f32;
            macro_rules! rechazo {
                ($m:expr) => {{
                    if bb_w * bb_h > motivo_mayor.0 {
                        motivo_mayor = (bb_w * bb_h, $m);
                    }
                    continue;
                }};
            }
            if bb_h > 0.0 {
                let aspect = bb_w / bb_h;
                if aspect < aspect_ratio_min || aspect > aspect_ratio_max { rechazo!("aspecto") }
            }

            // Centroide ponderado (Weighted Moments) + B2: validación de intensidad
            let mut m00 = 0.0;
            let mut m10_w = 0.0;
            let mut m01_w = 0.0;
            let mut weight_sum = 0.0;
            let mut sum_raw_intensity = 0.0f32;

            for y in min_bcy.max(0)..=max_bcy.min(search_h as i32 - 1) {
                for x in min_bcx.max(0)..=max_bcx.min(search_w as i32 - 1) {
                    if scratch_thresh.get_pixel(x as u32, y as u32).0[0] > 128 {
                        m00 += 1.0;
                        let intensity = blurred.get_pixel(x as u32, y as u32).0[0] as f32;
                        sum_raw_intensity += intensity;
                        let weight = (255.0 - intensity).powi(2);
                        m10_w += x as f32 * weight;
                        m01_w += y as f32 * weight;
                        weight_sum += weight;
                    }
                }
            }

            let area = m00;
            if area < min_area { rechazo!("area_chica") }
            if area > max_area { rechazo!("area_grande") }

            // B2: Validación de intensidad media
            let mean_intensity = if m00 > 0.0 { sum_raw_intensity / m00 } else { 255.0 };
            if mean_intensity > current_thresh_val as f32 * 1.5 { rechazo!("intensidad") }
            let darkness_factor = 1.0 - (mean_intensity / 255.0);

            // B3: Filtro de extent (ratio área/bounding box)
            let extent = area / (bb_w * bb_h);
            if extent < 0.4 { rechazo!("extent") }

            let perimeter_val = perimeter(&contour.points);
            if perimeter_val == 0.0 { rechazo!("perimetro") }
            let circularity = (4.0 * std::f32::consts::PI * area) / (perimeter_val.powi(2) as f32);
            // Con pista de la IA se toleran formas menos redondas (pupila
            // ovalada al mirar a los lados, parpado encima), pero solo si el
            // candidato cae dentro del iris (se verifica abajo).
            let relajado = circularity < min_circularity;
            if relajado && (pista.is_none() || circularity < min_circularity * 0.6) { rechazo!("circularidad") }

            // Calcular centroide antes del score (necesario para proximidad)
            let center_x = if weight_sum > 0.0 { m10_w / weight_sum } else { 0.0 };
            let center_y = if weight_sum > 0.0 { m01_w / weight_sum } else { 0.0 };

            // Coordenadas absolutas del centroide
            let abs_cx = x1 as f32 + offset_x as f32 + center_x;
            let abs_cy = y1 as f32 + offset_y as f32 + center_y;

            // Exclusión de bordes del ROI completo (la pupila nunca estará pegada al borde)
            let edge_margin = 3.0_f32;
            if abs_cx - (x1 as f32) < edge_margin || (x2 as f32) - abs_cx < edge_margin ||
               abs_cy - (y1 as f32) < edge_margin || (y2 as f32) - abs_cy < edge_margin {
                rechazo!("borde_zona")
            }

            // Pista de la IA: el centro de la pupila esta cerca del centro del iris.
            let bonus_pista = if let Some([px, py, pr]) = pista {
                let d2 = (abs_cx - px).powi(2) + (abs_cy - py).powi(2);
                if relajado && d2 > pr * pr {
                    rechazo!("ovalada_fuera_iris")
                }
                let sigma = pr.max(6.0);
                0.4 + 0.6 * (-d2 / (2.0 * sigma * sigma)).exp()
            } else {
                if relajado {
                    rechazo!("ovalada_sin_ia")
                }
                1.0
            };

            // Bonus de proximidad: preferir candidatos cerca de la posición predicha
            let proximity_bonus = if let Some(prev) = prev_pupil {
                if prev.found {
                    let pred_x = prev.center_x + velocity.0;
                    let pred_y = prev.center_y + velocity.1;
                    let dx = abs_cx - pred_x;
                    let dy = abs_cy - pred_y;
                    let dist_sq = dx * dx + dy * dy;
                    let sigma = (prev.radius * 2.5).max(15.0);
                    (-dist_sq / (2.0 * sigma * sigma)).exp()
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let score = area * circularity * darkness_factor * (0.3 + 0.7 * proximity_bonus) * bonus_pista;

            if score > max_score {
                let radius = (area / std::f32::consts::PI).sqrt();

                max_score = score;
                best_pupil = Some(RustPupilResult {
                    center_x: abs_cx,
                    center_y: abs_cy,
                    radius,
                    confidence: circularity.min(1.0),
                    found: true,
                    elipse: None, r_elipse: None,
                });
                best_idx = Some(ci);
            }
        }

        // Circulo inscrito (`vng::inscrito`): la pupila pegada a la sombra del parpado
        // da una mancha que no es redonda. Sin candidato, o con uno poco redondo
        // (centroide corrido hacia el parpado), se busca el circulo del tamaño de
        // la pupila anterior dentro de la mancha.
        if opciones.inscrito || opciones.inscrito_centro {
            if let (Some(prev), Some(r_esp)) = (prev_pupil.filter(|p| p.found), RADIO_ESPERADO.with(|c| c.get())) {
                let (ox, oy) = ((x1 + offset_x) as f32, (y1 + offset_y) as f32);
                // Sin candidato, o solo un pedazo chico (pestaña o trozo de la pupila).
                let sin_candidato = opciones.inscrito && best_pupil.is_none_or(|b| b.radius < 0.6 * r_esp);
                let poco_redondo = opciones.inscrito_centro && best_pupil.is_some_and(|b| b.confidence < 0.8);
                if sin_candidato || poco_redondo {
                    let pred = (prev.center_x + velocity.0 - ox, prev.center_y + velocity.1 - oy);
                    let ins = super::inscrito::circulo_inscrito(scratch_thresh, pred, r_esp);
                    if let Some(dir) = std::env::var_os("SIEV_DUMP_INS").filter(|_| sin_candidato) {
                        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let n = N.fetch_add(1, Ordering::Relaxed);
                        if n % 97 == 0 && n < 97 * 16 {
                            let f = std::path::Path::new(&dir).join(format!("m{n}_p{:.0}_{:.0}_r{:.0}.png", pred.0, pred.1, r_esp));
                            let _ = scratch_thresh.save(&f);
                            let _ = blurred.save(std::path::Path::new(&dir).join(format!("g{n}.png")));
                        }
                    }
                    if sin_candidato {
                        INSCRITO_DIAG.with(|c| c.set(ins.map_or((-1.0, r_esp), |(_, _, r)| (r, r_esp))));
                    }
                    if let Some((lx, ly, r)) = ins {
                        let (ax, ay) = (lx + ox, ly + oy);
                        let tam_ok = (0.75 * r_esp..=1.3 * r_esp).contains(&r);
                        if tam_ok { match best_pupil.as_mut().filter(|_| !sin_candidato) {
                            Some(b) => {
                                if ((b.center_x - ax).powi(2) + (b.center_y - ay).powi(2)).sqrt() <= b.radius {
                                    b.center_x = ax;
                                    b.center_y = ay;
                                    b.radius = r;
                                }
                            }
                            None => {
                                best_pupil = Some(RustPupilResult {
                                    center_x: ax,
                                    center_y: ay,
                                    radius: r,
                                    // Bajo 0,7: con la IA viendo el ojo cerrado el juez no la acepta.
                                    confidence: 0.6,
                                    found: true,
                                    elipse: None,
                                    r_elipse: None,
                                });
                                best_idx = None;
                            }
                        } }
                    }
                }
            }
        }

        if best_pupil.is_none() {
            motivo(motivo_mayor.1);
        }

        // Elipse por el borde visible: RANSAC sobre los puntos del contorno que no
        // tocan la ventana. El centro pasa a ser el de la elipse (la pupila entera,
        // no solo la parte que deja ver el parpado).
        if opciones.elipse {
            if let (Some(best), Some(ci)) = (best_pupil.as_mut(), best_idx) {
                let (sw, sh) = (search_w as i32, search_h as i32);
                let pts: Vec<(f32, f32)> = contours[ci]
                    .points
                    .iter()
                    .filter(|p| p.x > 0 && p.y > 0 && p.x < sw - 1 && p.y < sh - 1)
                    .map(|p| (p.x as f32, p.y as f32))
                    .collect();
                // Del contorno del umbral al borde real (gradiente), y a coordenadas absolutas.
                let c = (best.center_x - (x1 + offset_x) as f32, best.center_y - (y1 + offset_y) as f32);
                // Contraste pupila-iris: anillo de 1,1-1,5 radios contra el centro (< 0,6 radios).
                let contraste = if opciones.elipse_contraste_min > 0.0 {
                    let (mut si, mut ni, mut so, mut no) = (0.0f32, 0u32, 0.0f32, 0u32);
                    let r = best.radius.max(2.0);
                    let (bw, bh) = (blurred.width() as i32, blurred.height() as i32);
                    let lim = (1.5 * r).ceil() as i32;
                    for yy in -lim..=lim {
                        for xx in -lim..=lim {
                            let (x, y) = (c.0.round() as i32 + xx, c.1.round() as i32 + yy);
                            if x < 0 || y < 0 || x >= bw || y >= bh { continue; }
                            let d = ((xx * xx + yy * yy) as f32).sqrt() / r;
                            let v = blurred.get_pixel(x as u32, y as u32).0[0] as f32;
                            if d < 0.6 { si += v; ni += 1; } else if (1.1..=1.5).contains(&d) { so += v; no += 1; }
                        }
                    }
                    if ni > 0 && no > 0 { so / no as f32 - si / ni as f32 } else { 0.0 }
                } else {
                    f32::INFINITY
                };
                // Borde por rayos desde el centro de la mancha (no depende del contorno del umbral),
                // o el contorno llevado al maximo del gradiente.
                let crudos = if opciones.elipse_rayos > 0 {
                    let r = best.radius.max(4.0);
                    crate::vng::elipse::borde_por_rayos(&blurred, c, 0.5 * r, 1.7 * r + 4.0, opciones.elipse_rayos as usize, 2.0)
                } else {
                    crate::vng::elipse::refinar_borde_con(&blurred, &pts, c, 7.0, 4.0, opciones.elipse_primer_borde)
                };
                let pts: Vec<(f32, f32)> = crudos
                    .into_iter()
                    // Sin puntos sobre el reflejo (mascara con halo, mas 1 px).
                    .filter(|p| {
                        let Some(m) = mascara_reflejos.as_ref().filter(|_| opciones.reflejo_oscuro) else { return true };
                        let (xi, yi) = (p.0.round() as i32, p.1.round() as i32);
                        !(yi - 1..=yi + 1).any(|y| {
                            (xi - 1..=xi + 1).any(|x| x >= 0 && y >= 0 && (x as u32) < m.width() && (y as u32) < m.height() && m.get_pixel(x as u32, y as u32).0[0] != 0)
                        })
                    })
                    .map(|p| (p.0 + (x1 + offset_x) as f32, p.1 + (y1 + offset_y) as f32))
                    .collect();
                let mem = prev_pupil.filter(|p| p.found).and_then(|p| p.r_elipse);
                best.r_elipse = mem;
                // Radio de referencia: el suavizado del cuadro anterior, o la media de las elipses.
                let r_ref = if opciones.elipse_ref_radio { prev_pupil.filter(|p| p.found).map(|p| p.radius) } else { mem.map(|m| m[0]) };
                let (mx, my) = (best.center_x, best.center_y);
                let mut aceptada = false;
                let ajuste = crate::vng::elipse::ransac_con(
                    &pts,
                    1.0,
                    best.radius,
                    if opciones.elipse_iter > 0 { opciones.elipse_iter as usize } else { 40 },
                    prev_pupil.filter(|p| p.found).and_then(|p| p.elipse).map(|e| (e[0], e[1])),
                    r_ref.filter(|_| opciones.elipse_tam_tol > 0.0).map(|r| (r, opciones.elipse_tam_tol)),
                    if opciones.elipse_ratio_min > 0.0 { opciones.elipse_ratio_min } else { crate::vng::elipse::RATIO_MIN },
                    opciones.elipse_cambio_max,
                );
                if let Some(aj) = ajuste {
                    let e = aj.elipse;
                    let d = ((e.cx - best.center_x).powi(2) + (e.cy - best.center_y).powi(2)).sqrt();
                    let radio_ok = opciones.elipse_radio_max <= 0.0 || (e.a * e.b).sqrt() <= opciones.elipse_radio_max * best.radius;
                    let contraste_ok = contraste >= opciones.elipse_contraste_min;
                    if aj.inliers >= 12 && aj.inliers as f32 >= 0.35 * aj.total as f32 && d <= ELIPSE_DESPLAZ_MAX * best.radius && aj.arco >= ELIPSE_ARCO_MIN && radio_ok && contraste_ok {
                        best.center_x = e.cx;
                        best.center_y = e.cy;
                        if !opciones.elipse_solo_centro {
                            best.radius = (e.a * e.b).sqrt();
                        }
                        best.elipse = Some([e.a, e.b, e.ang]);
                        let (r, dx, dy) = ((e.a * e.b).sqrt(), e.cx - mx, e.cy - my);
                        best.r_elipse = Some(match mem {
                            Some([q, qx, qy]) => [0.9 * q + 0.1 * r, 0.8 * qx + 0.2 * dx, 0.8 * qy + 0.2 * dy],
                            None => [r, dx, dy],
                        });
                        aceptada = true;
                    }
                }
                // Suave: el centro es siempre la mancha mas el desplazamiento suavizado
                // (actualizado arriba si hubo elipse), sin cambiar de modo entre cuadros.
                if opciones.elipse_suave {
                    if let Some([q, qx, qy]) = best.r_elipse {
                        best.center_x = mx + qx;
                        best.center_y = my + qy;
                        if !aceptada {
                            best.r_elipse = Some([q, 0.98 * qx, 0.98 * qy]);
                        }
                    } else {
                        best.center_x = mx;
                        best.center_y = my;
                    }
                } else if !aceptada && opciones.elipse_offset {
                    if let Some([q, qx, qy]) = mem {
                        best.center_x += qx;
                        best.center_y += qy;
                        best.r_elipse = Some([q, 0.95 * qx, 0.95 * qy]);
                    }
                }
            }
        }

        // Gate de distancia máxima: rechazar saltos físicamente imposibles
        if let (Some(ref best), Some(prev)) = (&best_pupil, prev_pupil) {
            if best.found && prev.found {
                let pred_x = prev.center_x + velocity.0;
                let pred_y = prev.center_y + velocity.1;
                let dx = best.center_x - pred_x;
                let dy = best.center_y - pred_y;
                let dist = (dx * dx + dy * dy).sqrt();
                let max_jump = (prev.radius * 5.0).max(40.0);
                if dist > max_jump {
                    motivo("salto");
                    return Some(RustPupilResult {
                        center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None
                    });
                }
            }
        }

        best_pupil.or(Some(RustPupilResult {
            center_x: 0.0, center_y: 0.0, radius: 0.0, confidence: 0.0, found: false, elipse: None, r_elipse: None
        }))
    }

    /// Dibuja un rectángulo en buffer RGB
    fn draw_box(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, roi: [u32; 4], color: [u8; 3]) {
        let (x1, y1, x2, y2) = (roi[0], roi[1], roi[2].saturating_sub(1), roi[3].saturating_sub(1));
        let (w, h) = (img.width(), img.height());

        for x in x1..=x2.min(w - 1) {
            if y1 < h { img.put_pixel(x, y1, Rgb(color)); }
            if y2 < h { img.put_pixel(x, y2, Rgb(color)); }
        }
        for y in y1..=y2.min(h - 1) {
            if x1 < w { img.put_pixel(x1, y, Rgb(color)); }
            if x2 < w { img.put_pixel(x2, y, Rgb(color)); }
        }
    }

    /// Circulo de 2 px de grosor en buffer RGB.
    fn draw_circle(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, cx: f32, cy: f32, r: f32, color: [u8; 3]) {
        let (w, h) = (img.width() as i32, img.height() as i32);
        let pasos = ((r * 8.0) as usize).max(32);
        for rr in [r, r + 1.0] {
            for i in 0..pasos {
                let a = i as f32 / pasos as f32 * std::f32::consts::TAU;
                let (px, py) = ((cx + rr * a.cos()) as i32, (cy + rr * a.sin()) as i32);
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, Rgb(color));
                }
            }
        }
    }

    /// Dibuja una cruz y círculo en buffer RGB
    fn draw_crosshair(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, cx: u32, cy: u32, radius: u32, color: [u8; 3]) {
        let (w, h) = (img.width() as i32, img.height() as i32);
        let cx = cx as i32;
        let cy = cy as i32;
        let r = radius as i32;

        let line_len = 5i32;
        for dx in -line_len..=line_len {
            let px = cx + dx;
            if px >= 0 && px < w && cy >= 0 && cy < h {
                img.put_pixel(px as u32, cy as u32, Rgb(color));
            }
        }
        for dy in -line_len..=line_len {
            let py = cy + dy;
            if cx >= 0 && cx < w && py >= 0 && py < h {
                img.put_pixel(cx as u32, py as u32, Rgb(color));
            }
        }

        let steps = 32;
        for i in 0..steps {
            let angle = (i as f32 / steps as f32) * 2.0 * std::f32::consts::PI;
            let px = cx + (r as f32 * angle.cos()) as i32;
            let py = cy + (r as f32 * angle.sin()) as i32;
            if px >= 0 && px < w && py >= 0 && py < h {
                img.put_pixel(px as u32, py as u32, Rgb(color));
            }
        }
    }

    /// Cruz de la posicion deducida (sin pupila visible): brazos largos con
    /// hueco central, gris claro con contorno negro (se ve sobre piel clara y sobre
    /// la pupila oscura) y circulo punteado; no se confunde con la cruz fina
    /// continua de color de la pupila medida.
    fn draw_cruz_fantasma(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, cx: u32, cy: u32, radius: u32) {
        let (w, h) = (img.width() as i32, img.height() as i32);
        let (cx, cy) = (cx as i32, cy as i32);
        let mut punto = |x: i32, y: i32, c: [u8; 3]| {
            if x >= 0 && x < w && y >= 0 && y < h {
                img.put_pixel(x as u32, y as u32, Rgb(c));
            }
        };
        // Brazos continuos con hueco central (cruz "abierta"): se distingue de
        // la cruz fina de color de la pupila medida.
        const LARGO: i32 = 10;
        for t in 3..=LARGO {
            for (dx, dy) in [(t, 0), (-t, 0), (0, t), (0, -t)] {
                // Contorno negro de 1 px alrededor del punto claro.
                for (ox, oy) in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] {
                    punto(cx + dx + ox, cy + dy + oy, [0, 0, 0]);
                }
            }
        }
        for t in 3..=LARGO {
            for (dx, dy) in [(t, 0), (-t, 0), (0, t), (0, -t)] {
                punto(cx + dx, cy + dy, [235, 235, 235]);
            }
        }
        let r = radius as f32;
        for i in 0..24 {
            if i % 2 == 1 {
                continue;
            }
            let a = (i as f32 / 24.0) * 2.0 * std::f32::consts::PI;
            punto(cx + (r * a.cos()) as i32, cy + (r * a.sin()) as i32, [235, 235, 235]);
        }
    }

    /// Dibuja una etiqueta simple en buffer RGB
    fn draw_label(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, x: u32, y: u32, _label: &str, color: [u8; 3]) {
        let (w, h) = (img.width(), img.height());
        for dy in 0..8 {
            for dx in 0..8 {
                let px = x + dx;
                let py = y + dy;
                if px < w && py < h {
                    if dx == 0 || dx == 7 || dy == 0 || dy == 7 {
                        img.put_pixel(px, py, Rgb(color));
                    }
                }
            }
        }
    }

    /// Superpone una máscara en buffer RGB
    fn overlay_mask(img: &mut ImageBuffer<Rgb<u8>, Vec<u8>>, mask: &GrayImage, roi: [u32; 4], color: [u8; 3], alpha: f32) {
        let (x1, y1, _x2, _y2) = (roi[0], roi[1], roi[2], roi[3]);
        let (img_w, img_h) = (img.width(), img.height());
        let (mask_w, mask_h) = (mask.width(), mask.height());

        for my in 0..mask_h {
            for mx in 0..mask_w {
                let mask_val = mask.get_pixel(mx, my).0[0];
                if mask_val > 0 {
                    let px = x1 + mx;
                    let py = y1 + my;
                    if px < img_w && py < img_h {
                        let orig = img.get_pixel(px, py);
                        let blend = |o: u8, c: u8| -> u8 {
                            ((o as f32 * (1.0 - alpha)) + (c as f32 * alpha)) as u8
                        };
                        img.put_pixel(px, py, Rgb([
                            blend(orig.0[0], color[0]),
                            blend(orig.0[1], color[1]),
                            blend(orig.0[2], color[2]),
                        ]));
                    }
                }
            }
        }
    }

    /// Quitar reflejos y umbral automatico por valle (ver `vng::mejoras`).
    pub fn set_detector_options(&self, opciones: OpcionesDetector) {
        if let Ok(mut o) = self.opciones_detector.lock() {
            if *o != opciones {
                println!(
                    "[DETECTOR] reflejos={} umbral_valle={} umbral_semilla={}",
                    opciones.quitar_reflejos, opciones.umbral_valle, opciones.umbral_semilla
                );
            }
            *o = opciones;
        }
    }

    /// Olvida el ancla de cada ojo (se reaprende en los proximos cuadros).
    /// Llamar al iniciar cada prueba: la mascara pudo moverse entre pruebas.
    pub fn reiniciar_ancla(&self) {
        self.reiniciar_ancla.store(true, Ordering::SeqCst);
    }

    /// Examen en curso (id; None = sin examen). Al cambiar, la ganancia de movimiento
    /// entre ojos aprendida (capa del reflejo) se olvida: es de otro paciente. Dentro del
    /// mismo examen pasa de una prueba a la siguiente.
    pub fn fijar_examen(&self, id: Option<i64>) {
        let mut e = self.examen_actual.lock().unwrap_or_else(|e| e.into_inner());
        if *e != id {
            *e = id;
            self.olvidar_ganancia.store(true, Ordering::SeqCst);
        }
    }

    pub fn stop_capture(&self) {
        self.running.store(false, Ordering::SeqCst);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn get_capture_dimensions(&self) -> (u32, u32) {
        let w = *self.capture_width.lock().unwrap();
        let h = *self.capture_height.lock().unwrap();
        (w, h)
    }

    pub fn get_combined_dimensions(&self) -> (u32, u32) {
        let w = self.combined_w.load(Ordering::Relaxed);
        let h = self.combined_h.load(Ordering::Relaxed);
        (w, h)
    }

    /// Aplica brillo y contraste optimizado para GrayImage usando LUT
    fn apply_brightness_contrast_luma(img: &mut GrayImage, brightness: i32, contrast: f32) {
        if brightness == 0 && (contrast - 1.0).abs() < 0.01 {
            return;
        }

        let mut lut = [0u8; 256];
        for i in 0..256 {
            let val = i as f32;
            let adjusted = ((val - 128.0) * contrast + 128.0) + brightness as f32;
            lut[i] = adjusted.clamp(0.0, 255.0) as u8;
        }

        for pixel in img.pixels_mut() {
            pixel.0[0] = lut[pixel.0[0] as usize];
        }
    }
}

fn perimeter(points: &[Point<i32>]) -> f64 {
    if points.len() < 2 { return 0.0; }
    let mut p = 0.0;
    for i in 0..points.len() {
        let p1 = points[i];
        let p2 = points[(i + 1) % points.len()];
        let dx = (p1.x - p2.x) as f64;
        let dy = (p1.y - p2.y) as f64;
        p += (dx * dx + dy * dy).sqrt();
    }
    p
}

/// Largo del JPEG que empieza en `b` (hasta su marcador EOI incluido),
/// recorriendo los segmentos y el dato entropico. `None` si no es un JPEG
/// completo: los buferes de la camara traen restos de cuadros anteriores
/// despues del EOI (incluidos otros EOI), asi que buscar FF D9 desde el
/// final no sirve.
pub fn largo_jpeg(b: &[u8]) -> Option<usize> {
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 {
        return None;
    }
    let mut i = 2;
    loop {
        // Marcador (admite FF de relleno).
        if *b.get(i)? != 0xFF {
            return None;
        }
        while *b.get(i + 1)? == 0xFF {
            i += 1;
        }
        let m = b[i + 1];
        match m {
            0xD9 => return Some(i + 2),
            0x01 | 0xD0..=0xD7 => {
                i += 2;
                continue;
            }
            _ => {}
        }
        let largo = u16::from_be_bytes([*b.get(i + 2)?, *b.get(i + 3)?]) as usize;
        i += 2 + largo;
        if m == 0xDA {
            // Dato entropico: FF 00 es un FF de datos y FF D0-D7 son reinicios.
            loop {
                i += b.get(i..)?.iter().position(|&x| x == 0xFF)?;
                match *b.get(i + 1)? {
                    0x00 | 0xD0..=0xD7 => i += 2,
                    _ => break,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests_largo_jpeg {
    use super::largo_jpeg;

    fn jpeg() -> Vec<u8> {
        let img = image::GrayImage::from_fn(64, 48, |x, y| image::Luma([((x * 7 + y * 13) % 256) as u8]));
        let mut v = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut v, 90).encode_image(&img).unwrap();
        v
    }

    #[test]
    fn recorta_restos_del_bufer() {
        let j = jpeg();
        assert_eq!(largo_jpeg(&j), Some(j.len()));
        // Bufer de camara: JPEG + restos de un cuadro viejo mas largo (con su EOI).
        let mut buf = j.clone();
        buf.extend_from_slice(&j[j.len() / 2..]);
        buf.resize(buf.len() + 1000, 0);
        assert_eq!(largo_jpeg(&buf), Some(j.len()));
        // Truncado o basura: no se recorta.
        assert_eq!(largo_jpeg(&j[..j.len() - 10]), None);
        assert_eq!(largo_jpeg(&[0u8; 100]), None);
    }

    #[test]
    fn clip_real_de_la_mascara() {
        // Clip MJPEG de la mascara (no versionado): cada cuadro termina en su EOI.
        let ruta = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../siev_vng_models/clip_equipo.mjpeg");
        let Ok(datos) = std::fs::read(&ruta) else { return };
        let mut i = 0;
        let mut n = 0;
        while i < datos.len() && n < 200 {
            let l = largo_jpeg(&datos[i..]).expect("cuadro del clip legible");
            assert_eq!(&datos[i + l - 2..i + l], &[0xFF, 0xD9]);
            i += l;
            n += 1;
        }
        assert!(n >= 100, "{n} cuadros");
    }
}

#[cfg(test)]
mod tests_formatos {
    use super::{es_camara_integrada, formatos_utiles, CameraFormatInfo};

    fn f(w: u32, h: u32, fps: u32, fmt: &str) -> CameraFormatInfo {
        CameraFormatInfo { width: w, height: h, fps, format: fmt.into() }
    }

    #[test]
    fn deja_mjpeg_de_60_o_mas_sin_redundantes() {
        let v = formatos_utiles(
            vec![
                f(960, 540, 120, "MJPEG"),
                f(960, 540, 60, "MJPEG"),
                f(960, 540, 120, "MJPEG"),
                f(640, 360, 210, "MJPEG"),
                f(640, 400, 210, "MJPEG"),
                f(320, 240, 210, "MJPEG"),
                f(1920, 1080, 30, "MJPEG"),
                f(640, 480, 30, "YUYV"),
                f(1280, 720, 120, "MJPEG"),
                f(320, 240, 120, "YUYV"),
            ],
            60,
        );
        let t: Vec<(u32, u32, u32)> = v.iter().map(|f| (f.width, f.height, f.fps)).collect();
        assert_eq!(t, vec![(640, 400, 210), (1280, 720, 120), (960, 540, 120)]);
    }

    #[test]
    fn camara_sin_mjpeg_conserva_sus_formatos_rapidos() {
        let v = formatos_utiles(vec![f(640, 480, 90, "YUYV"), f(640, 480, 30, "YUYV"), f(320, 240, 120, "YUYV")], 60);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].fps, 90);
    }

    #[test]
    fn webcam_de_30_fps_no_tiene_formatos_utiles() {
        assert!(formatos_utiles(vec![f(1280, 720, 30, "MJPEG"), f(640, 480, 30, "YUYV")], 60).is_empty());
        assert!(es_camara_integrada("Integrated Camera: Integrated C"));
        assert!(!es_camara_integrada("USB Camera: USB GS CAM"));
    }
}

#[cfg(test)]
mod tests_cajas_video {
    use super::cajas_video;

    #[test]
    fn ambos_ojos_con_el_alto_completo() {
        // OD con zona alta, OI con zona baja: los dos con todo el alto de la
        // imagen (lo que se ve en vivo), sin cortes ni franja negra.
        let (cr, cl, w, h) = cajas_video([10, 20, 110, 200], [330, 60, 430, 140], 320, 640, 360, 0.0);
        assert_eq!((cr[1], cr[3]), (0, 360));
        assert_eq!((cl[1], cl[3]), (0, 360));
        assert_eq!(h, 360);
        assert_eq!(w, 200);
    }
}

#[cfg(test)]
mod tests_zona_fija {
    use super::*;

    /// Examen del 03-12-2026: el OI aprendio 3,7 px (una manchita) con un iris
    /// de ~90 px y rechazo despues la pupila real (20-28 px) toda la sesion.
    #[test]
    fn radio_de_referencia_solo_con_pupilas_creibles() {
        assert!(!radio_pupila_creible(3.7, 90.0));
        assert!(radio_pupila_creible(24.0, 90.0));
        assert!(!radio_pupila_creible(85.0, 90.0));
    }

    #[test]
    fn olvidar_referencias_al_reubicar() {
        let mut z = ZonaOjo { radio_hist: Some(3.7), oscuro_ref: Some(0.1), ..Default::default() };
        z.olvidar_referencias();
        assert!(z.radio_hist.is_none() && z.oscuro_ref.is_none());
    }
}
