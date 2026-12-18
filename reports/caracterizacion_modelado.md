# M5 — Caracterización de la matriz de modelado LaLiga xG

**Estado actualizado 16/11/2026:** M5 cerrado **técnicamente** con 15/15 pruebas locales correctas. D5 se aceptó técnicamente con limitaciones; se cotejaron 1.904 valores añadidos de 238 partidos de 2025/26 con ScorePredict. No consta revisión por otro integrante ni confirmación de todas las licencias. El cierre técnico y la decisión sobre variables están incorporados al final de este informe.
**Dependencias técnicas:** M4 y D5.
**No se han entrenado modelos ni analizado etiquetas de 2025/26 para seleccionar nada.**
El generador de M1–M4 sí procesa las estadísticas de partidos test **anteriores** como
historial secuencial para encuentros posteriores (no exporta etiquetas); la disponibilidad
real de estadísticas avanzadas a tiempo para cada encuentro sigue pendiente de D5.

## 1. Qué se ha caracterizado

- **Conjunto A:** 21 atributos: 18 históricos básicos (9 por equipo) y cuotas B365H/D/A.
- **Conjunto B:** 33 atributos: añade 12 históricos avanzados (xG, deep, PPDA y xPTS para ambos equipos).
- Ambos conjuntos se generan a partir de partidos anteriores (con ponderación exponencial `exp(-0,0018 × días)`) 
  y las cuotas prepartido; se mantienen historiales entre temporadas.
- Para **G** el objetivo son `y_G_local, y_G_visitante` (goles del partido); para **X** 
  `y_X_local, y_X_visitante` (xG publicados del partido). **Las entradas y las filas son idénticas** 
  dentro de cada conjunto A/B. No existe una matriz X diferente para G y X.
- **Test:** solo se han caracterizado columnas, fechas, identificación y completitud de X;
  no se calculan sus distribuciones de goles/xG o clases 1/X/2 antes de E2.

## 2. Tamaños, ausencias y exclusiones

| Temporada | Partición | Partidos brutos | Filas utilizables | Excluidos por historial |
|---|---|---:|---:|---:|
| 2021-22 | train | 380 | 370 | 10 |
| 2022-23 | train | 380 | 377 | 3 |
| 2023-24 | train | 380 | 379 | 1 |
| 2024-25 | valid | 380 | 379 | 1 |
| 2025-26 | test | 380 | 379 | 1 |

**Totales:** 1.126 entrenamiento, 379 validación, 379 test (1.884 filas de 1.900 partidos).
Las **16 exclusiones** son únicamente por inexistencia de historial para al menos un equipo;
esos encuentros sí alimentan los historiales siguientes. No hay imputaciones.
Las matrices A/B de train/valid y las X del test tienen **0 nulos y 0 infinitos**.
Los cuatro objetivos están completos y son no negativos en entrenamiento/validación.

## 3. Resultado real, goles y xG: SOLO entrenamiento y validación

| Temporada | 1 (local) | X (empate) | 2 (visitante) | Goles local media | Goles visitante media | xG local media | xG visitante media |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021-22 | 162 (43,78 %) | 106 (28,65 %) | 102 (27,57 %) | 1,43 | 1,08 | 1,47 | 1,16 |
| 2022-23 | 181 (48,01 %) | 89 (23,61 %) | 107 (28,38 %) | 1,46 | 1,05 | 1,64 | 1,14 |
| 2023-24 | 167 (44,06 %) | 106 (27,97 %) | 106 (27,97 %) | 1,49 | 1,16 | 1,68 | 1,20 |
| 2024-25 | 169 (44,59 %) | 96 (25,33 %) | 114 (30,08 %) | 1,45 | 1,17 | 1,61 | 1,24 |
| **Train agregado** | **510 (45,29 %)** | **301 (26,73 %)** | **315 (27,98 %)** | **1,46** | **1,10** | **1,60** | **1,16** |
| **Validación** | **169 (44,59 %)** | **96 (25,33 %)** | **114 (30,08 %)** | **1,45** | **1,17** | **1,61** | **1,24** |

**Distribuciones completas de objetivos:** `results/perfil_objetivos.csv` 
(goles en categorías 0, 1, 2, 3, 4+ y xG en intervalos 0–0,5; 0,5–1; 1–2; 2–3; 3+).
No se han caracterizado etiquetas de 2025/26.

## 4. Calidad de variables y desplazamiento entre temporadas

`results/perfil_variables.csv` contiene para cada variable en train/valid y por temporada:
nulos, media, desviación, mínimo, mediana, percentiles 1/99 y máximo, además de un contador
exploratorio de extremos fuera de `Q1-3×IQR` a `Q3+3×IQR`.
**Los extremos estadísticos no se eliminan automáticamente**: deben revisarse frente a la fuente.

**Variables con mayor diferencia entre train y validación**

| Variable | Media train | Media valid | Diferencia estandarizada | % valid fuera del rango train |
|---|---:|---:|---:|---:|
| `visitante_partidos_previos` | 51,30 | 113,80 | 1,96 | 70,18 % |
| `local_partidos_previos` | 51,40 | 113,49 | 1,95 | 69,92 % |
| `local_ppda_propio` | 11,23 | 11,97 | 0,32 | 0,00 % |
| `visitante_ppda_propio` | 11,22 | 11,98 | 0,31 | 0,00 % |
| `visitante_xg_contra` | 1,32 | 1,40 | 0,27 | 0,00 % |
| `local_xg_contra` | 1,34 | 1,41 | 0,24 | 0,00 % |
| `visitante_rojas_recibidas` | 0,14 | 0,12 | -0,22 | 0,00 % |
| `local_rojas_recibidas` | 0,14 | 0,12 | -0,21 | 0,00 % |
| `local_xg_favor` | 1,33 | 1,39 | 0,19 | 1,85 % |
| `visitante_xg_favor` | 1,34 | 1,40 | 0,16 | 0,00 % |

**Hallazgo temporal (decisión resuelta en cierre M5):** `local_partidos_previos` y `visitante_partidos_previos`
tienen cambios grandes por construcción. Como no reiniciamos el historial, el número de partidos
crece cada año y funciona indirectamente como indicador de temporada. Esto puede crear un
**desplazamiento de distribución** y dificultar la generalización de Random Forest a la temporada
test, donde algunos valores serán mayores que los vistos al entrenar.
La diferencia estandarizada es **descriptiva**, no una prueba de significación estadística.
**Prueba efectuada sin test:** comparación de las versiones con y sin estas dos variables en validación; véase la ablación del apartado 7.
No se han cambiado variables ni tomado decisiones utilizando resultados del test.

## 5. Diccionario de variables predictoras

| Origen (histórico salvo cuotas) | Atributos creados por equipo | Unidad / significado |
|---|---|---|
| Goles | `goles_favor`, `goles_contra` | Goles medios ponderados por partido |
| Goles (3/1/0) | `puntos` | Puntos medios ponderados por partido |
| `home_shots`, `away_shots` | `tiros_favor`, `tiros_contra` | Tiros medios ponderados por partido |
| `home_sot`, `away_sot` | `sot_favor`, `sot_contra` | Tiros a puerta medios ponderados por partido |
| `HR`, `AR` | `rojas_recibidas` | Tarjetas rojas medias ponderadas por partido |
| Historial anterior | `partidos_previos` | Número entero de partidos anteriores (sin ponderar) |
| `home_xg`, `away_xg` | `xg_favor`, `xg_contra` | Goles esperados medios ponderados por partido |
| `home_deep`, `away_deep` | `deep_favor`, `deep_contra` | Acciones profundas medias ponderadas por partido; definición fuente pendiente |
| `home_ppda`, `away_ppda` | `ppda_propio` | PPDA medio ponderado; cociente sin unidad, definición pendiente |
| `home_xpts`, `away_xpts` | `xpts_propios` | Puntos esperados medios ponderados por partido; definición pendiente |
| `B365H`, `B365D`, `B365A` del mismo encuentro | Tres cuotas prepartido | Cuotas decimales (únicos valores del propio encuentro) |

Las medias se calculan separadamente para equipo local/visitante, usando resultados
previos del club independientemente de su condición de local/visitante.
Todas las estadísticas de un partido histórico solo se incorporan **después** de
su inicio/disputa. Las cuotas tienen la clasificación *pre-closing* del proveedor, pero no una hora de captura por partido en estos CSV; se mantiene esta incertidumbre como limitación del escenario de predicción, no como verificación horaria exacta.

## 6. Comprobaciones de alineación y reproducibilidad

- **Mismas filas:** A/B comparten los mismos `match_id`, fechas, equipos, temporada y partición,
  en el mismo orden; no hay duplicados. Train y validación están separados cronológicamente.
- **Mismas X para G/X:** no existen dos matrices independientes. El vector de entrada se toma
  de las mismas columnas de una única matriz; solo cambia la selección de los dos objetivos.
- **Subconjunto común:** los 21 atributos A coinciden exactamente con esos mismos 21 atributos
  dentro de B, tanto en train/valid como en X del test.
- **Test sellado:** sus archivos contienen únicamente cinco metadatos y 21/33 entradas;
  no incluyen `split`, `y_G_*`, `y_X_*` ni objetivos del propio encuentro.
- **Reproducibilidad:** `features_manifest.json` fija `xi`, temporadas y SHA-256 de los cinco
  CSV usados. El script de M5 reproduce los perfiles a partir de las matrices generadas.
- **Pruebas M1–M4:** ocho casos automatizados, incluido cambio de resultado actual/futuro sin
  alterar X actual/anterior y bloqueo de encuentros con igual hora.

## 7. Cierre técnico de M5 y selección de predictores (16/11/2026)

**Dependencias técnicas:** D5, M1–M4.

### Evidencias de cierre

- Ejecución local comunicada: `python -m unittest discover -s tests -v`, **15/15 pruebas correctas** (8 de features y 7 de perfil M5).
- Perfil ejecutado con `python scripts/perfilar_modelado.py --input-dir data/processed --results-dir results --report-file reports/caracterizacion_modelado.md`. Matrices de **1.126 train, 379 validación y 379 test solo con entradas X**.
- Matrices originales A/B con **21/33 predictores**, mismas filas y entradas para G/X en cada conjunto, **0 nulos e infinitos**. Los CSV de test no exportan objetivos.
- **16 exclusiones por historial** (10/3/1/1/1), sin descartar los partidos excluidos de los historiales futuros. Evidencia adicional: `results/perfil_particiones.csv`, `results/perfil_variables.csv`, `results/perfil_objetivos.csv`, `results/perfil_deriva.csv`.

### Ablación de `local_partidos_previos` y `visitante_partidos_previos`

Se comparó en **validación 2024/25** la inclusión/exclusión de los dos recuentos, con RF multisalida exploratorios de **100 árboles**, semillas **42, 123, 2026**, mismo entrenamiento, validación y conversión Poisson. Métrica: **log-loss multiclase** (menor es mejor).

| Modelo | Con recuentos | Sin recuentos | Mejora (con − sin) |
|---|---:|---:|---:|
| A–G | 0,983680 | 0,969479 | 0,014201 |
| A–X | 0,987095 | 0,973921 | 0,013174 |
| B–G | 0,983080 | 0,974947 | 0,008133 |
| B–X | 0,988776 | 0,977249 | 0,011527 |

Son **medias de tres semillas**. La variante sin recuentos mejora **12 de 12 comparaciones** (4 configuraciones × 3 semillas). **No constituye prueba de significación estadística:** las semillas no son observaciones temporales independientes; tampoco son resultados formales de la fase B ni del test.

**Evidencia auditable:** `results/ablacion_seed42.csv`, `results/ablacion_seed123.csv`, `results/ablacion_seed2026.csv` y `scripts/comparar_partidos_previos.py`.

### Decisión adoptada

- Excluir **solo como entradas de los RF** `local_partidos_previos` y `visitante_partidos_previos` tanto en G como en X: **A=19, B=31**.
- **No** eliminar los contadores del historial ni regenerar los archivos por este motivo; los CSV generados mantienen **21/33** columnas originales. La selección 19/31 se hará explícitamente al entrenar.
- El conjunto A frente a B **no tiene todavía ganador**; la elección utilizará solo validación con un criterio común.
- **No se examinaron etiquetas de test** para decidir las variables y no se cambiará la decisión después de verlas.

### Limitaciones y comprobaciones todavía pendientes

- Auditoría de origen: **60 discrepancias de tiros/tiros a puerta sin corroboración independiente**; no inventar correcciones.
- Procedencia/licencias y definiciones de algunas estadísticas avanzadas (incluidos PPDA/deep/xPTS) sin confirmar por completo; tampoco se dispone de hora exacta de captura de cuotas B365H/D/A en cada CSV. **No presentar estas limitaciones como resueltas** ni publicar datos de terceros sin comprobar derechos.
- Los **1.904 valores avanzados** de **238 encuentros de 2025/26** se cotejaron con ScorePredict, pero una coincidencia entre copias no demuestra independencia de fuentes.
- **Revisión en otro equipo y versiones precisas del entorno:** pendientes. Los 15 tests son evidencia **local**; no atribuir una revisión que nadie hizo.
- **D5 y M5 están cerrados técnicamente con salvedades**, sin afirmar que están resueltas las cuestiones documentales anteriores. B2–B5 están integrados y S3 está diseñada/probada con fitness ficticio; **O1–O5 y E1–E5 siguen pendientes**.

### Entregables y criterio de terminado

**Hecho en comprobación técnica local:** perfilar las matrices y objetivos sin test, verificar alineación, tamaños, 0 nulos, pruebas antifuga, y documentar la decisión de ablación. El código M1–M5 y los cuatro perfiles figuran en GitHub (sincronización de código en commit `4311118`). No implica reproducción independiente.

**Siguiente dependencia:** B2–B5, entrenamiento y comparación RF-G/X en validación; sin baseline B1 independiente por ajuste posterior de alcance.

**Nota de mantenimiento:** `scripts/perfilar_modelado.py` genera automáticamente este archivo. Para conservar este apartado integrado de cierre, al repetir el perfil utilizar una ruta de salida distinta (opción `--report-file`) y revisar el nuevo informe antes de sustituir el presente. No se ha alterado el script.
