//! La red siev_ojo sola como detector de pupila: el maximo de su mapa es el centro.
//!
//!   ffmpeg -i crudo.mkv -f rawvideo -pix_fmt gray - | red_sola <modelo.bin> <ancho> <alto> <salida> <seq>
//!
//! Lee cuadros grises crudos de la entrada estandar. Por cada cuadro y ojo corre la red como
//! `ia_un_ojo` (mitad reducida por d = ancho / 2 / 160, OI espejado) en dos modos:
//!   red        mitad entera en cada cuadro;
//!   red_sigue  recorte de 64 x 64 (px reducidos) alrededor del centro del cuadro anterior si la red
//!              lo dio con confianza >= 0,5; si no, mitad entera (como el pipeline).
//! Escribe <salida>/{red,red_sigue}/<seq>_{od,oi}.csv con f,x,y,confianza,radio,ms (px del cuadro
//! completo; x = -1 si no hay pico), el formato de PuRe/PuReST que lee evaluar_mark1.py.
use siev_tracking::vng::siev_ojo::SievOjo;
use std::io::{Read, Write};
use std::time::Instant;

const ROI: usize = 64;

/// (conf, cx, cy, r) en px del cuadro completo.
fn inferir(red: &mut SievOjo, raw: &[u8], w: usize, h: usize, lado: usize, centro: Option<(f32, f32)>, buf: &mut Vec<f32>) -> (f32, f32, f32, f32) {
    let mitad = w / 2;
    let d = mitad as f32 / 160.0;
    let (hw, hh) = ((mitad as f32 / d) as usize, (h as f32 / d) as usize);
    let (w16, h16) = (hw.div_ceil(16) * 16, hh.div_ceil(16) * 16);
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
    let bloque = |i: usize, lim: usize| {
        let a = ((i as f32 * d) as usize).min(lim - 1);
        let b = (((i + 1) as f32 * d) as usize).clamp(a + 1, lim);
        (a, b)
    };
    for y in 0..eh {
        let (ya, yb) = bloque((y0 + y).min(hh - 1), h);
        for x in 0..ew {
            let (xa, xb) = bloque((x0 + x).min(hw - 1), mitad);
            let mut s = 0u32;
            for sy in ya..yb {
                for hx in xa..xb {
                    let ox = if lado == 0 { hx } else { w - 1 - hx };
                    s += raw[sy * w + ox] as u32;
                }
            }
            buf[y * ew + x] = s as f32 / ((yb - ya) * (xb - xa)) as f32;
        }
    }
    let (conf, cx, cy, r) = red.inferir(buf, eh, ew).pico();
    let cx = (cx + x0 as f32) * d;
    let cx = if lado == 0 { cx } else { w as f32 - cx };
    (conf, cx, (cy + y0 as f32) * d, r * d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("uso: red_sola <modelo.bin> <ancho> <alto> <salida> <seq>  (cuadros grises crudos por la entrada)");
        std::process::exit(2);
    }
    let mut red = SievOjo::cargar(std::path::Path::new(&a[1])).expect("modelo");
    let (w, h): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let sal = std::path::Path::new(&a[4]);
    let mut archivos = Vec::new();
    for modo in ["red", "red_sigue"] {
        std::fs::create_dir_all(sal.join(modo)).unwrap();
        for o in ["od", "oi"] {
            let mut f = std::io::BufWriter::new(std::fs::File::create(sal.join(modo).join(format!("{}_{o}.csv", a[5]))).unwrap());
            writeln!(f, "f,x,y,confianza,radio,ms").unwrap();
            archivos.push(f);
        }
    }
    let mut cuadro = vec![0u8; w * h];
    let mut buf = Vec::new();
    let mut previo: [Option<(f32, f32)>; 2] = [None, None];
    let mut entrada = std::io::stdin().lock();
    let mut n = 0usize;
    while entrada.read_exact(&mut cuadro).is_ok() {
        for lado in 0..2 {
            let t = Instant::now();
            let (c, x, y, r) = inferir(&mut red, &cuadro, w, h, lado, None, &mut buf);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            writeln!(archivos[lado], "{n},{x:.3},{y:.3},{c:.4},{r:.2},{ms:.3}").unwrap();
            let t = Instant::now();
            let (c, x, y, r) = inferir(&mut red, &cuadro, w, h, lado, previo[lado], &mut buf);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            previo[lado] = (c >= 0.5).then_some((x, y));
            writeln!(archivos[2 + lado], "{n},{x:.3},{y:.3},{c:.4},{r:.2},{ms:.3}").unwrap();
        }
        n += 1;
    }
    eprintln!("{}: {n} cuadros", a[5]);
}
