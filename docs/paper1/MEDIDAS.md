# Paper 1 — medidas fijadas antes de medir

Escrito el 10-12-2026, antes de la medida final. Lo que está aquí no se cambia después de ver los resultados sellados; si se cambia, se anota la fecha y el motivo en este archivo.

## Configuración que se mide

- Red: una sola, elegida con datos de desarrollo (hoy la candidata es r06a; si una tanda 3 da otra mejor en desarrollo, se cambia antes de abrir lo sellado).
- Pipeline: la configuración de la app (`siev-vng/src/config.rs`) al momento de medir, con la red en cada cuadro y `semilla_meseta` 0,9. Se anota el commit.
- **Congelado el 11-12-2026, antes de abrir lo sellado:** red r06a (la tanda 3 no mejoró). Detector en el commit `cf69757` (repo en `4198ec9`). Mark1: el banco, igual que en desarrollo (`nistagmo_pgm` con `SIEV_GEOM_APP=1 SIEV_MEJORAS=reflejos,semilla SIEV_SEM_MESETA=0.9 SIEV_IA_CADA=1`, umbral de la red 0,5); "sin red" es lo mismo sin `SIEV_IA`. PuRe y PuReST: código del autor sin modificar, cada mitad de 480×540, marca = confianza > 0,66. Todo lo corre `tools/comparacion/correr_final_mark1.sh` y lo mide `tools/comparacion/evaluar_mark1.py`.
- Umbral de la red 0,5. Veto de la red (`veto_ia`) apagado.

## Datos y qué papel tiene cada uno

| Dato | Papel | Se puede mirar cuadro a cuadro |
|---|---|---|
| LPW personas 1–11 (33 videos, 65 998 cuadros) | desarrollo | sí |
| LPW personas 12–22 (33 videos) | medida final, una sola vez | no, solo agregados |
| Mark1 960, 960b, dilatada2 (1 persona, verdad SAM 2) | desarrollo | sí |
| Mark1 personas nuevas: 8 (E01–E08, grabadas el 11-12; verdad SAM 2 hecha sin el detector, ver `GRABACIONES.md`) | medida final | no hasta medir |
| Gemelo: caras con semilla no usada para entrenar | medida en grados y °/s | sí (es sintético) |

## Medidas

**1. Ubicación de la pupila (ancla con la literatura), LPW 12–22.**
- Tasa de detección a 1, 2, …, 15 px de la imagen original de LPW (curva completa); el número de referencia es a 5 px.
- Se cuentan todos los cuadros con verdad; cuadro sin marca = fallo.
- Se informa además: cobertura, error mediano y percentil 95 de las marcas entregadas, y el resultado por persona.
- Mismas cifras para: pipeline sin red, y PuRe y ElSe corridos por nosotros sobre los mismos videos (pendiente de montar).
- También se informa el número de las personas 1–11, marcado como desarrollo.

**2. Mark1 (la tarea real).**
- Cobertura con ojo abierto: cuadros con marca / cuadros con ojo abierto según la verdad.
- **Regla de ojo abierto, cambiada el 11-12-2026 antes de abrir lo sellado.** Abierto = la verdad tiene pupila (conf ≥ 0,5) **y apertura ≥ 0,5**. Cerrado = sin pupila y apertura < 0,1 (sin cambio). El resto es dudoso y no cuenta en cobertura, error ni cerrados. Antes bastaba con tener pupila. Motivo: al revisar la verdad de las 8 grabaciones (sin detector) se vio que con el ojo cerrado o a medio cerrar SAM 2 a veces marca una pupila sobre la línea de pestañas en un ojo y no en el otro (371 cuadros-ojo con pupila en un solo ojo, sin que nadie guiñara); esos cuadros contaban como "abiertos". El corte 0,5 es el que ya usaba la medida de velocidad. Las tres grabaciones de desarrollo se recalculan con esta regla y se informan con las dos. Con la regla nueva hay 72 106 cuadros-ojo abiertos, 2 027 cerrados y 4 619 dudosos en las 8.
- Marcas con ojo cerrado: cuadros cerrados (apertura < 0,1) con marca / cuadros cerrados.
- Error del centro en px de 960×540 y en grados (OD 0,47 °/px, OI 0,40 °/px): mediana y percentil 95.
- Saltos mayores de 6 px entre cuadros seguidos.
- Tiempo por cuadro (ms), con el equipo indicado.
- Con red y sin red.

**3. Gemelo (verdad exacta).**
- Error de posición en grados, horizontal y vertical: mediana y percentil 95.
- Error de velocidad en °/s en seguimiento lento y nistagmo simulado.
- Sacadas: detectadas / presentes, y error de amplitud.
- Lado de la fase rápida del nistagmo: aciertos / total.
- Ojo cerrado: marcas con ojo cerrado / cuadros cerrados.

**4. Efecto del gemelo (ablación).**
- Misma red entrenada con tanda 1, tanda 2 y 1 + 2, medida en LPW 12–22 y Mark1, con el mismo pipeline.

## Reglas

- Los umbrales y opciones se eligen solo con datos de desarrollo.
- Lo sellado se corre una vez, con la configuración ya anotada aquí. No se repite con otra configuración.
- No se quitan videos ni personas después de ver el resultado. Los casos sin solución por imagen (pupila tapada por el marco del anteojo, como LPW 5_6) se cuentan igual y se comentan.
- Se informa lo que salga, también si baja respecto de desarrollo.

## Pendiente de decidir (usuario)

- r03, r04m y r05 fuera del paper 1 (propuesta sin confirmar).
- ~~Grabaciones Mark1 de personas nuevas.~~ Hechas el 11-12 (8 personas).

## Segunda medida: detector con borde por elipse, personas nuevas

**Congelado el 15-12-2026, antes de abrir E09–E16.** Motivo: la medida del 11-12 mostró un corrimiento del centro; se mejoró el detector usando E01–E08 (abiertas desde ese día) y la mejora se mide con personas que el detector no ha visto.

- **Conjunto de medida:** Mark1 E09–E16, ocho personas, grabadas el 14 y 15-12-2026 (`GRABACIONES.md`, "Segunda tanda"). Entran las ocho (E16 agregada el 15-12-2026, antes de abrir ninguna; en ella un ojo queda pegado al borde de la imagen porque la máscara no calza en su cara, y se mide igual); la toma descartada de E12 (máscara mal puesta, anotada por quien grabó antes de ver nada) no se mide. Si se graba una persona más antes de abrir, se agrega aquí con fecha; después de abrir no se agrega ni se quita ninguna.
- **Detector:** código del detector en `20de6af`; todo congelado (código, config, regla y herramientas) en el commit `59d0a4e` antes de correr. Opción por defecto de la app desde la revisión 2 (`OpcionesDetector::con_borde_elipse`): borde por rayos (180 rayos, 300 iteraciones, b/a mínimo 0,5, cambio máximo de semiejes 0,04), `elipse_offset`, `reflejo_oscuro` y `elipse_solo_centro`.
- **Banco:** `nistagmo_pgm` con `SIEV_GEOM_APP=1 SIEV_MEJORAS=reflejos,semilla,elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04 SIEV_SEM_MESETA=0.9 SIEV_IA_CADA=1`, umbral de la red 0,5. Lo corre `tools/comparacion/correr_final_mark1.sh` con `MEJORAS=reflejos,semilla,elipse,eloff,refosc,elcentro` y las cuatro `SIEV_EL_*` en el entorno. "Sin red" es lo mismo sin `SIEV_IA`.
- **Red:** r06a, sin cambio.
- **PuRe y PuReST:** igual que en la primera medida (código del autor sin modificar, cada mitad de 480×540, marca = confianza > 0,66).
- **Verdad:** SAM 2 hecha sin el detector, mismo procedimiento que E01–E08 (`tools/sam2/prompts_sellado.py`, `reparar_sellado.py`, `revisar_sellado.py`).
- **Medidas:** las de la sección "2. Mark1", más velocidad falsa y error de velocidad como en `RESULTADOS.md`. Evaluador: `tools/comparacion/evaluar_mark1.py --regla relativa`.
- **Regla de ojo abierto, cambiada el 15-12-2026 antes de abrir E09–E16** (decisión del usuario). Abierto = la verdad tiene pupila (conf ≥ 0,5) y **apertura ≥ 0,6 × la mediana de la apertura de ese ojo en esa grabación** (antes: apertura ≥ 0,5 fijo). El mismo corte se usa para la velocidad. Cerrado sin cambio (sin pupila y apertura < 0,1).
  - Motivo: el corte 0,5 se fijó mirando E01–E08 (mediana de apertura 0,67 a 0,86). Al revisar la verdad de E09–E16, sin el detector, varias personas tienen el ojo abierto más angosto o el iris peor marcado por SAM 2 (mediana 0,36 a 0,55 en E09, E11, E12, E13 y E16), y con 0,5 quedaban fuera la mayoría de sus cuadros (E09 ojo derecho de la imagen: 314 de 4922).
  - Se probó primero "0,5 × percentil 95 del ojo" y se descartó, mirando solo la verdad: en E16 el ojo pegado al borde de la imagen tiene iris mal marcado (apertura hasta 1,2), el p95 se infla y el corte sube a 0,60, más estricto que antes.
  - En E01–E08 (ya abiertas, medida del 11-12) la regla nueva casi no cambia el resultado: 72 105 → 73 010 cuadros-ojo abiertos; SIEV error mediano 1,91 → 1,92 px, acierto a 5 px 87,0 → 86,4 %; PuReST 0,65 → 0,65 px, 96,3 → 95,9 %.
  - Con la regla nueva, cuadros-ojo abiertos en E09–E16 (de 4922 por ojo): E09 4023 / 3852, E10 4630 / 4624, E11 4315 / 4327, E12 3965 / 4237, E13 3997 / 4161, E14 4596 / 4604, E15 4548 / 4471, E16 3705 / 3725.
  - Se informan las dos tablas: regla relativa (principal) y regla del 11-12 (`--regla nueva`).
- **Límite de la verdad que se informa:** en E12, ojo derecho de la imagen, el iris de SAM 2 queda sobre el párpado en parte de los cuadros y la apertura no es fiable ahí; afecta qué cuadros cuentan, no el centro de la pupila.
- **Comparación por persona:** SIEV contra PuReST, pareada por persona, en error mediano del centro, acierto a 5 px, velocidad falsa y marcas con ojo cerrado. Prueba de rangos con signo de Wilcoxon, dos colas. Con ocho personas el valor p mínimo posible es 0,008.
- **Se corre una vez.** Se informa lo que salga, por persona y en total, junto con la tabla del 11-12 (E01–E08, detector anterior).
- **LPW:** 12–22 ya se abrió el 11-12, así que en esta segunda medida LPW es dato de desarrollo y se informa como tal. Pendiente: correrlo con esta misma configuración (la corrida del 11-12 no tenía `elcentro`).
