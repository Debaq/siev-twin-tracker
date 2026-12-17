# zune-jpeg 0.4.21 (copia SIEV)

Copia de [zune-jpeg](https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg)
0.4.21 (licencia MIT OR Apache-2.0 OR Zlib, autor Caleb Etemesi), usada por la
raiz del workspace mediante `[patch.crates-io]`.

## Cambio

La camara de la mascara es monocroma pero entrega MJPEG YCbCr 4:2:2, y la app
pide salida Luma. El original ya no hace la IDCT del color, pero decodifica
del todo sus bloques (Huffman, decuantizar, escribir coeficientes). Aqui los
bloques de un componente que no llega a la salida solo se leen para avanzar
el flujo de bits:

- `BitStream::skip_empty_block` (en linea): bloque vacio (DC sin cambio + fin
  de bloque, casi todo el color de la camara) leido como un solo patron de bits.
  Solo actua cuando las recargas del camino normal no harian nada, asi el
  lector queda exactamente igual.
- `BitStream::skip_mcu_block`: el resto de los bloques, mismos bits y mismas
  operaciones que `decode_mcu_block`, sin escribir nada.
- `HuffmanTable::cero`: codigo y largo del simbolo 0 de cada tabla.
- `mcu.rs`: usa lo anterior cuando `component.needed` es falso.

- `JpegDecoder::set_siev_zonas` (03-12-2026): solo se usaran dos zonas de la
  salida; los bloques de Y que no las tocan se leen con `skip_mcu_block::<_, true>`
  (que mantiene la prediccion DC), sin IDCT, y quedan en 0. Solo con salida
  Luma, secuencial y 4:4:4, 4:2:2 o gris. Dentro de las zonas, identico.

Salida identica byte a byte al original (clips de la mascara y JPEG de prueba
con color 4:2:0/4:2:2/4:4:4/4:4:0, reinicios, progresivos, varios scans).
Mediciones en `docs/bitacora-experimentos.md` (03-12-2026).
