# Generador sintetico de la mascara VNG (Blender)

Secuencias con verdad exacta: escena parametrica con `bpy` (Blender 5.3, Cycles
CPU), guion de movimiento en JSON, cadena de camara (ruido + MJPEG).

```bash
tools/sintetico/render.sh tools/sintetico/guiones/prueba.json            # -> fixtures/sint_prueba/
FRAMES=100:130 tools/sintetico/render.sh guiones/nistagmo.json /tmp/x    # solo un rango
SINT_GUARDAR_CRUDO=1 ...                                                 # conserva _crudo/ (PNG 16 bit)
SINT_SEMILLA=17 tools/sintetico/render.sh guiones/nistagmo.json /tmp/p17  # cara y camara al azar (aleatorio.py)
```

Salida en `fixtures/sint_<nombre>/` (gitignore `fixtures/*/`):
`pgm/%06d.pgm` (P5 gris 960x540, desde 000001), `verdad.jsonl`, `escena.json`
(parametros usados) y `verdad_extra.jsonl` (`od_visible`/`oi_visible`: fraccion de
pupila visible tras los parpados; no esta en `verdad.jsonl` para no alterar su formato).

## Archivos
- `escena.py`: escena y parametros (`PARAMS`; se sobreescriben con `"escena": {...}` en el guion).
- `animar.py`: guion -> estado por cuadro (sin bpy, probable con python3 normal).
- `render_blender.py`: bucle de cuadros: 2 renders de mascara (pupila completa y pupila visible) + render normal.
- `aleatorio.py`: cara y camara al azar por semilla (iris, pestanas, parpados, piel, forma, IPD, camara, LEDs, ruido);
  separar entrenamiento y prueba por semilla. Sin semilla, la cara fija de `PARAMS`.
- `postproceso.py`: curva de tono, ruido, JPEG con la tabla real, decodificacion `ffmpeg -pix_fmt gray`, `verdad.jsonl`.
- `render.sh`: todo de punta a punta. `guiones/`: ejemplos.

## Convenciones
Marco de la cabeza: x = derecha del paciente, y = hacia delante, z = arriba; 1 unidad = 1 mm.
El OD (x>0) sale a la IZQUIERDA de la imagen (la camara mira al paciente).
- `h` (grados): + = mirada a la derecha del paciente. `v`: + = arriba.
  `tor`: + = polo superior del ojo hacia la derecha del paciente (horario visto por el paciente).
  Rotacion tipo Fick: torsion, luego vertical, luego horizontal.
- `desliz_mm` = [x,y,z]: traslacion de camara+LEDs respecto de la cabeza, en el marco de la cabeza.
- `apertura` 0..1 (0 = cerrado, 1 = abierto normal). `diam_mm` = diametro real de pupila.
- `pupila` = elipse aparente en la imagen final: `cx,cy` en px con centro de pixel = indice entero
  (como OpenCV), `a>=b` semiejes, `ang` grados del eje mayor medido con atan2(dy,dx), y hacia abajo.
  Sale de un render de mascara (pupila emisiva, cornea refractiva intacta) y momentos de segundo orden.
- `abierto=false` y `pupila=null` cuando se ve menos de la mitad de la pupila (parpado).
  Con pupila parcialmente tapada pero >50 % visible se informa la elipse COMPLETA (sin parpado).

## Guion JSON
```json
{"nombre":"x","fps":120,"escena":{"render":{"muestras":8}},
 "segmentos":[{"fase":"nistagmo","dur":1.5,
   "ojos":{"h":<spec>,"v":<spec>,"tor":<spec>,"apertura":<spec>,"pupila_mm":<spec>},
   "od":{...}, "oi":{...},                       // sobreescriben "ojos" por ojo
   "parpadeos":[{"t":0.3,"dur_ms":200}],         // t relativo al segmento, ambos ojos
   "desliz":{"x":<spec>,"y":<spec>,"z":<spec>}}]}
```
`<spec>`: numero | lista (suma) | `{"tipo":"const","valor":}` | `{"tipo":"keys","k":[[t,v],..],"suave":true}`
| `{"tipo":"nistagmo","freq_hz","vel_dps"(con signo, fase lenta),"rapida_ms","base"}` (diente de sierra centrado)
| `{"tipo":"sacada","t","dur_ms","desde","hasta"}` | `{"tipo":"seno","amp","freq_hz","fase","base"}`.
El tiempo es local al segmento.

## Escena (valores actuales, ver `escena.py`)
Ojo: globo r=12, cornea casquete r=7,8 con vidrio n=1,376 (la luz de sombra la atraviesa), iris r=6,1 con
textura radial procedural y pupila variable, parpados como abertura procedural en la piel (zu/zl por ojo).
Camara central a 62 mm de la cara (y), 22 mm bajo los ojos, apuntando hacia arriba, lente
fisheye equisolido f=720 px; 2 LEDs esfericos (r=3,5 mm, invisibles a camara pero visibles en la
cornea) a +-24 mm y 22 mm delante de la camara; borde negro de la mascara. IPD 63 mm (~735 px entre pupilas).
Muestras: 8 spp + OIDN (albedo+normal) para la imagen, 12 spp para mascaras; obturador 1/240 s.

## Limitaciones conocidas
- Piel y parpados minimos: sin pestanas, sin pliegues, el borde del parpado es un corte sin grosor; los
  "bultos" alrededor de los ojos son la cupula de parpado, no una cara real.
- Iluminacion mucho mas plana que la real; se compensa con una curva de tono heuristica
  (`TONO_*` en `postproceso.py`). Brillo medio igualado, no la forma del gradiente.
- Tabla de cuantizacion JPEG y ruido por nivel medidos en los cuadros reales; el ruido se anade
  blanco (el real tiene algo de correlacion espacial). JPEG codificado con PIL + decodificado con ffmpeg
  (no se codifico con el encoder mjpeg de ffmpeg).
- El motion blur de Cycles solo cubre los ojos y la camara (no los parpados ni el tamano de pupila).
- Camara/LED/escala salen de comparacion visual con un solo cuadro (pupilas a ~(150,165) y (885,169) vs
  real (160,160) y (895,170)); afinar con distancia/angulo reales de la camara, posicion de LEDs y
  tamano de iris medidos.

## Render en GPU
`SINT_GPU=1` activa OPTIX/CUDA en `render_blender.py`. `SINT_SIN_MASCARAS=1` y `"diag":{"ocultar":[prefijos]}` en `"escena"` son solo para depurar.
