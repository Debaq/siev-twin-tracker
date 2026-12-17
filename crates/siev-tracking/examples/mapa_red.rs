//! Mapa de calor de siev_ojo sobre una mitad de un cuadro (para figuras).
//!
//!   cargo run --release -p siev-tracking --example mapa_red -- <modelo.bin> <cuadro.pgm> <lado 0=OD|1=OI> <salida.json>
//!
//! Igual que `ia_un_ojo` sin recorte previo: mitad reducida por d = 3 (promedio por bloque),
//! rellenada a multiplo de 16; el OI se espeja. Escribe el pico (conf, cx, cy, r en px del
//! cuadro completo) y el mapa de confianza (sigmoide del canal 0, alto/4 x ancho/4).
use siev_tracking::vng::siev_ojo::SievOjo;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 {
        eprintln!("uso: mapa_red <modelo.bin> <cuadro.pgm> <lado 0|1> <salida.json>");
        std::process::exit(2);
    }
    let mut red = SievOjo::cargar(std::path::Path::new(&a[1])).expect("modelo");
    let img = image::open(&a[2]).expect("cuadro").to_luma8();
    let lado: usize = a[3].parse().expect("lado");
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mitad = w / 2;
    let d = 3.0f32;
    let (hw, hh) = ((mitad as f32 / d) as usize, (h as f32 / d) as usize);
    let (ew, eh) = (hw.div_ceil(16) * 16, hh.div_ceil(16) * 16);
    let raw = img.as_raw();
    let bloque = |i: usize, lim: usize| {
        let a = ((i as f32 * d) as usize).min(lim - 1);
        let b = (((i + 1) as f32 * d) as usize).clamp(a + 1, lim);
        (a, b)
    };
    let mut buf = vec![0f32; eh * ew];
    for y in 0..eh {
        let (ya, yb) = bloque(y.min(hh - 1), h);
        for x in 0..ew {
            let (xa, xb) = bloque(x.min(hw - 1), mitad);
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
    let m = red.inferir(&buf, eh, ew);
    let (conf, cx, cy, r) = m.pico();
    let mut filas = Vec::with_capacity(m.alto);
    for y in 0..m.alto {
        let f: Vec<String> = (0..m.ancho).map(|x| format!("{:.4}", 1.0 / (1.0 + (-m.get(0, y, x)).exp()))).collect();
        filas.push(format!("[{}]", f.join(",")));
    }
    let cxf = cx * d;
    let cxf = if lado == 0 { cxf } else { w as f32 - cxf };
    let mut o = std::fs::File::create(&a[4]).expect("salida");
    write!(
        o,
        "{{\"conf\":{conf},\"cx\":{cxf},\"cy\":{},\"r\":{},\"d\":{d},\"lado\":{lado},\"mapa\":[{}]}}",
        cy * d,
        r * d,
        filas.join(",")
    )
    .unwrap();
    println!("conf {conf:.3}  centro ({cxf:.1}, {:.1})  r iris {:.1} px", cy * d, r * d);
}
