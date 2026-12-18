# Protocolo experimental — LaLiga xG (S1)

> **Nota posterior a la ejecución (24/11/2026):** este documento conserva las **decisiones metodológicas y reglas previstas antes de evaluar el test**. Las menciones a «test sellado», «pendiente» o «se compararán» describen el estado de planificación de S1 y **no deben interpretarse como estado actual del proyecto**. O1–O5 y E1–E5 ya se ejecutaron localmente; las configuraciones se congelaron en E1 y el test se abrió en E2. Para el estado y resultados actuales consultar [`ESTADO_PROYECTO.md`](../ESTADO_PROYECTO.md), [`notebooks/optimizacion.ipynb`](../notebooks/optimizacion.ipynb) y [`notebooks/evaluacion.ipynb`](../notebooks/evaluacion.ipynb). Esta aclaración no altera retrospectivamente el protocolo original.

> **Estado (24/11/2026): S1 cerrada metodológicamente.** Conjunto A principal, B ampliación secundaria; escenario de predicción prepartido y método de incertidumbre definidos. La procedencia/definiciones avanzadas mantienen limitaciones D5; la hora individual de cuotas resulta irrecuperable en esta fuente y se documenta como limitación aceptada bajo el escenario *pre-closing*, no como comprobación demostrada. S3 diseñado y probado con fitness ficticio; test sellado.


**Proyecto:** Extensiones de Machine Learning · LaLiga · Random Forest G frente a X  
**Versión vigente:** revisión 24/11/2026 (decisiones originales de 09/11).  
**Estado:** S1 cerrada en cuanto a decisiones metodológicas el 24/11/2026; controles técnicos de calidad pendientes se registran por separado. El progreso está en [`ESTADO_PROYECTO.md`](../ESTADO_PROYECTO.md); este protocolo no certifica por sí solo pruebas o entregas.
**Referencias docentes:** Guía operativa v3 y **Tema 8**. Se conservan códigos de fases; B1 se ha excluido del alcance obligatorio.

## 1. Pregunta de investigación y alcance

¿Mejora la predicción probabilística de los resultados reales de futuros partidos de LaLiga un `RandomForestRegressor` multisalida entrenado sobre xG publicados (**X**) frente a otro entrenado sobre goles reales (**G**)?

- **Modelo G:** con una matriz de entradas `X_features`, aprende `y_G = [home_goals, away_goals]`.
- **Modelo X:** con **la misma** `X_features` y **los mismos partidos**, aprende `y_X = [home_xg, away_xg]` (xG publicados, no construidos por nosotros).
- Ambos son `RandomForestRegressor` multisalida. La única diferencia conceptual principal es el objetivo de entrenamiento; se comparan bajo el mismo protocolo.
- Cada uno genera dos predicciones no negativas, que se convierten mediante **el mismo procedimiento Poisson** en tres probabilidades: **1** (victoria local), **X** (empate), **2** (victoria visitante).
- Los dos se evalúan frente al **resultado real del partido**, no frente al equipo con mayor xG. La incertidumbre de la comparación se estudia de forma emparejada.
- **No se construirá xG propio** en el alcance obligatorio. Solo se reconsiderará si se termina el núcleo del proyecto y se autoriza expresamente; no hay datos de disparos individuales descargados y auditados.

## 2. Datos, procedencia y criterio de aceptación

1. CSV corregidos de las temporadas **2021/22 a 2024/25**: 380 partidos por temporada, reconstruidos siguiendo la política de discrepancias aprobada (`docs/politica_discrepancias.md`). Los xG avanzados proceden del histórico publicado en Kaggle, cuyo autor atribuye la información a Understat; cuotas y tarjetas rojas proceden de los CSV SP de Football-Data.
2. CSV **2025/26 utilizado para las entradas X de test:** copia local `data/raw/laliga_2025-26_completo.csv` (380 partidos, 30 columnas). Las 1.904 celdas avanzadas antes ausentes (238 × 8) se rellenaron y cotejaron con ScorePredict. Persisten salvedades de fuentes/licencias y definiciones. No consultar etiquetas de test hasta E2.
3. **Actualización de estado (16/11/2026):** el cotejo automático de los 238 encuentros (1.904 celdas avanzadas) frente a ScorePredict fue declarado completo en D5; la ausencia de nulos y la coincidencia entre réplicas no prueban independencia de origen ni licencia de redistribución. Antes de utilizar las estadísticas avanzadas como entradas, D5 debe confirmar correspondencia, unidades, definiciones (especialmente PPDA) y estabilidad de procedencia entre temporadas. No se sustituirán discrepancias por valores arbitrarios.
4. Los datos originales y el CSV antiguo de 2025/26 se conservan localmente como respaldo, sin sobrescritura. La publicación de CSV de terceros en GitHub depende de verificar sus permisos de redistribución.
5. Para evitar fuga, durante la preparación de este protocolo **no se analizan resultados ni goles de la temporada de test para elegir variables, reglas o modelos**. Es lícito verificar fechas, equipos, claves, cobertura y esquema del test.

Fuentes: [Kaggle histórico](https://www.kaggle.com/datasets/madferit/la-liga-matches-20142025-final-dataset), [ScorePredict](https://github.com/Mohamed-Ali-SOBHI/ScorePredict), [Football-Data](https://www.football-data.co.uk/).

## 3. Particiones cronológicas (ACORDADO)

| Uso | Temporada(s) | Partidos originales | Función permitida |
|---|---|---:|---|
| Entrenamiento | 2021/22, 2022/23, 2023/24 | 1.140 | Ajustar pesos y árboles del RF a partir de entradas anteriores al encuentro y objetivos observados. |
| Validación | 2024/25 | 380 | Elegir configuraciones, comprobar los factores de ponderación, comparar conjuntos de variables y ejecutar la optimización. |
| **Test sellado** | **2025/26** | **380** | Evaluación final **una sola vez** tras congelar todas las decisiones (E1→E2). |

- **No usar particiones aleatorias** de partidos de distintas fechas: podrían colocar datos futuros en entrenamiento.
- **No reiniciar el historial al cambiar la temporada.** Se permiten datos de partidos anteriores de otras temporadas, siempre que sean estrictamente anteriores al encuentro predicho.
- **Punto inicial del historial:** los cinco CSV desde 2021/22. No usar 2020/21 en la versión acordada; incluirla requeriría nueva justificación y aprobación.
- **Equipos nuevos:** si alguno de los dos equipos no tiene ningún partido anterior en los archivos, **no se genera fila predictiva para ese encuentro**, pero se conservan sus estadísticas observadas para construir los historiales siguientes. En M5 se verificaron 10/3/1/1/1 exclusiones por historial, quedando **1.126 entrenamiento, 379 validación y 379 test solo X**.
- Para equipos que regresan a Primera tras no disputar alguna temporada, conservar los partidos anteriores que existan en nuestra base y registrar la **antigüedad y número del historial**. No inventar temporadas ni estadísticas ausentes.
- **Actualización secuencial:** en validación y test se pueden construir las entradas de un partido a partir de encuentros **ya disputados** en esas mismas temporadas. No se permite usar el propio encuentro ni uno posterior. Durante test se hará mediante el proceso secuencial previamente fijado, sin utilizar sus resultados para seleccionar/alterar el modelo.
- **Empates en hora de inicio:** solo entran partidos con `fecha_hora_previa < fecha_hora_objetivo`; ninguno con el mismo inicio ni posterior. Normalizar zona horaria y resolver la precisión temporal en D5.

## 4. Variables de entrada y transformación temporal (acordado; D5 técnico con salvedades)

### 4.1. Estadísticas históricas básicas de cada equipo

Las columnas del CSV **no se entregan directamente del partido a predecir**. Se transforman en atributos *previos* al partido, desde la perspectiva del equipo, juegue como local o visitante.

| Columna(s) de origen | Atributo(s) histórico(s) por equipo | Significado |
|---|---|---|
| `home_goals`, `away_goals` | `goles_favor`, `goles_contra` | Goles marcados y recibidos anteriormente. |
| `home_goals`, `away_goals` | `puntos` | Puntos anteriores, calculados 3/1/0 para victoria/empate/derrota. **No existe una columna de puntos en el CSV**. |
| `home_shots`, `away_shots` | `tiros_favor`, `tiros_contra` | Tiros propios y concedidos. |
| `home_sot`, `away_sot` | `sot_favor`, `sot_contra` | Tiros a puerta propios y recibidos. |
| `HR`, `AR` | `rojas_recibidas` | Tarjetas rojas propias de encuentros anteriores. |
| Historial por equipo y fecha | `partidos_previos` | Número de observaciones anteriores disponibles; también sirve para detectar historiales muy cortos. |

**Conjunto A (básico):** 18 históricos y tres cuotas = **21 columnas generadas; 19 entradas al RF** tras excluir los dos recuentos `partidos_previos`. Diccionario en [`docs/features.md`](features.md).

### 4.2. Estadísticas avanzadas candidatas

| Columna(s) de origen | Atributo(s) histórico(s) por equipo | Significado / precaución |
|---|---|---|
| `home_xg`, `away_xg` | `xg_favor`, `xg_contra` | xG propios y concedidos en encuentros anteriores; **jamás el xG del partido actual**. |
| `home_deep`, `away_deep` | `deep_favor`, `deep_contra` | Acciones profundas propias y concedidas; verificar definición y unidad. |
| `home_ppda`, `away_ppda` | `ppda_propio` | Estadística de presión del propio equipo; verificar la fórmula y comparabilidad entre proveedores. |
| `home_xpts`, `away_xpts` | `xpts_propios` | Puntos esperados de encuentros anteriores; verificar unidad y procedencia. |

**Conjunto B (extendido):** 21 columnas de A y 12 avanzadas = **33 generadas; 31 entradas al RF** tras excluir los dos recuentos. Es un conjunto candidato, condicionado a calidad de fuentes y validación; no se asume superior a A.

- Ambos modelos reciben **exactamente el mismo conjunto A o B** dentro de cada experimento; los mismos partidos y orden de columnas.
- **Decisión S1 (24/11): A=19 es el conjunto principal** para RF-G, RF-X y la optimización AG/PSO/Random Search. El criterio es anterior a E2: mayor sencillez y menor dependencia de definiciones y procedencias avanzadas aún no completamente acreditadas. No equivale a demostrar que A sea estadísticamente mejor. **B=31 queda como ampliación/análisis secundario**, sin sustituir el conjunto principal por resultados favorables de un solo modelo o semilla. Esta decisión reduce el alcance de optimización sobre B y debe explicarse como tal.
- Los resultados B2–B5 ya medidos para A/B se conservan como evidencia de validación, no de test. La comparación confirmatoria de G/X se hará en el mismo A y los mismos partidos. Cualquier reevaluación de B exigirá calidad de fuentes, justificación documentada y decisión anterior a E1; nunca decisiones basadas en etiquetas del test.

### 4.3. Cuotas del propio encuentro (ACORDADO)

`B365H`, `B365D`, `B365A`: cuota de victoria local, empate y victoria visitante, respectivamente. Son las únicas columnas del **propio encuentro** que entran directamente. La [documentación de Football-Data](https://www.football-data.co.uk/notes.txt) las clasifica como *pre-closing*, distintas de `B365CH/CD/CA` (*closing*). **Escenario declarado (24/11): predicción antes del inicio del partido, una vez disponibles esas cuotas**; no se promete una antelación horaria fija (24 h, 1 h, etc.). **Decisión de tratamiento (24/11):** los CSV no incluyen marcas horarias individuales de captura; no es posible reconstruirlas con esta fuente. Dado que el proveedor define esas cuotas como *pre-closing*, se conserva su uso bajo el escenario de instantánea prepartido del proveedor, **sin afirmar una hora concreta ni verificación individual del 100 %**. La incertidumbre temporal se acepta y documenta como **limitación**, en lugar de mantener una búsqueda de horas que el dataset no aporta. No se descarta categóricamente una fuga en observaciones excepcionales. Si alguna cuota resulta posterior al inicio, **detener su uso y revisar el protocolo antes de nuevos entrenamientos o E2**. Mantener la opción `con_cuotas=False` como control técnico, sin sustituir automáticamente el experimento ni seleccionar sobre test. Se excluyen `MaxH/D/A` y `AvgH/D/A` para no duplicar información.

**Tarjetas rojas:** `HR`/`AR` del propio encuentro **nunca entran**; solo su historial. No se reducen arbitrariamente los pesos de encuentros previos por una expulsión, pues falta el minuto y el contexto de la roja.

**Descanso:** no forma parte de la primera versión, dado que los CSV no incluyen todos los encuentros de otras competiciones para medirlo correctamente.

### 4.4. Medias históricas ponderadas (ACORDADO)

Para cada estadística y equipo, sobre **todos** los partidos anteriores disponibles (sin reiniciar por temporada):

\[
\overline{z}_{t}=\frac{\sum_{j:\,fecha_j<fecha_t}e^{-\xi d_{tj}}\,z_j}{\sum_{j:\,fecha_j<fecha_t}e^{-\xi d_{tj}}},\qquad \xi=0{,}0018\ \mathrm{días}^{-1}
\]

- `d_tj`: días transcurridos entre el encuentro previo `j` y el que queremos predecir `t`.
- **Factor fijado para el núcleo (16/11/2026):** `xi = 0.0018 por día`, inspirado en decaimiento exponencial empleado en literatura de fútbol; **no está demostrado óptimo** para nuestros datos ni RF. Mantenerlo común en G/X.
- **Sensibilidad prevista en borrador anterior (no ejecutada):** comparar `xi ∈ {0.001, 0.0018, 0.003}` exclusivamente en validación. La decisión actual es **mantener `0.0018` para el núcleo**, sin cambiarlo durante el desarrollo salvo acuerdo explícito sobre esa prueba opcional. No ajustar con resultados de test.
- Calcular primero las medias usando exclusivamente información anterior y **después** actualizar el historial con el encuentro recién disputado. No utilizar medias de final de temporada ni cálculos globales con futuro.
- Registrar `partidos_previos` y revisar rangos/extremos en M5.

## 5. Modelos y probabilidades 1/X/2 (ACORDADO)

1. RF-G y RF-X: `RandomForestRegressor` multisalida, misma matriz X, mismas particiones y esquema de hiperparámetros; objetivos distintos.
2. Las dos predicciones por encuentro se limitan a **tasas no negativas** (`max(0, predicción)`) si fuese necesario. La coherencia con la distribución Poisson y los casos extremos se comprueban en B4.
3. Para cada RF se asumen dos variables de goles Poisson **independientes**, con medias `lambda_local` y `lambda_visitante` iguales a las dos salidas del modelo correspondiente. Sumando probabilidades de marcadores (o utilizando `scipy.stats.skellam` con tratamiento de casos límite) se obtienen `P(1)`, `P(X)` y `P(2)`.
4. Pruebas obligatorias: probabilidades finitas, entre 0 y 1, suma ≈ 1; casos de tasas simétricas, cero y límites de truncamiento si se suman marcadores. **Misma función para G y X**.
5. Limitación a declarar: Poisson independiente no representa toda la dependencia entre goles ni garantiza calibración; la calidad probabilística se medirá, no se supondrá.

## 6. Métricas, validación y referencias (ACORDADO)

> **Alcance 16/11/2026:** se elimina B1 como implementación independiente; B2–B5 se centran en RF-G/X, conversión Poisson y validación. No cambia la métrica principal ni la reserva del test.


- **Métrica principal:** `log-loss` multiclase con clases en orden fijo `[1, X, 2]`, a minimizar. Evalúa la calidad de la probabilidad asignada al resultado real y penaliza predicciones excesivamente confiadas que fallan.
- **Métricas secundarias:** `accuracy` por clase más probable y `F1-macro` (atención a los empates y al desequilibrio de clases).
- Describir también distribuciones de probabilidades y comprobar **calibración** mediante herramientas descriptivas adecuadas; no añadir una etapa extra de calibración de probabilidades sin definir su procedimiento y validarlo antes del test.
- **Referencia externa opcional:** si se aprueba comparar con mercado, normalizar cuotas Bet365 `q_k=(1/O_k)/sum_i(1/O_i)` y evaluar en los mismos partidos. El mercado también es entrada de G/X; no interpretarlo como independiente.
- **Selección:** entrenar en 2021/22–2023/24 y elegir configuraciones con los resultados de **2024/25**. Registrar criterio, semillas, tiempo, versiones y comparaciones. No mirar test.
- **Decisión S1 (16/11/2026):** tras elegir características, hiperparámetros y reglas mediante entrenamiento 2021/22–2023/24 y validación 2024/25, **reentrenar cada modelo final sobre train+validación (1.505 partidos)** con configuraciones congeladas, sin usar etiquetas de test en la selección. Aplicar la misma regla a G/X, RF base y variantes optimizadas.

## 7. Optimización justa (S3/O1–O5; principios fijados en S1)

Se compararán para **cada objetivo** (G y X): RF base, búsqueda aleatoria, AG y PSO. Todos usarán el **mismo espacio**, función fitness (log-loss multiclase tras Poisson), particiones y restricciones. **S3 definida y documentada en [`docs/optimizacion.md`](optimizacion.md): 48 evaluaciones reales distintas por método/objetivo/semilla de búsqueda, semillas 42/123/2026, RF interno con semilla fija 42**, y rangos comunes. Se cachearán soluciones repetidas sin consumir presupuesto. Registrar semillas, tiempos, versiones y evolución. El diseño está probado sobre fitness ficticio; **los algoritmos de O aún no se han ejecutado**.

## 8. Test reservado, incertidumbre y límites (Tema 8)

- **E1 antes de E2:** congelar CSV/versiones usados, transformaciones, conjunto de variables, factor temporal, hiperparámetros, semilla, Poisson, reglas de exclusión y métricas.
- **E2:** ejecutar una única evaluación cronológica de 2025/26; se pueden utilizar resultados de encuentros del test **anteriores al encuentro objetivo como historial**, pero solo dentro del pipeline secuencial congelado. No consultar sus resultados para elegir ni retocar modelos.
- Reportar log-loss, accuracy, F1-macro y matriz de confusión para G, X y las técnicas, siempre con los **mismos partidos**. Referencias solo si se han aprobado.
- **E4 (método fijado en S1, 24/11):** medir en los mismos partidos las diferencias emparejadas `l_G(t) - l_X(t)` (positivo favorece a X), y su media. Estimar un **IC orientativo del 95 % mediante bootstrap de bloques móviles** de **4 semanas naturales consecutivas y 2.000 remuestreos**, agrupando los partidos por semana cronológica a partir de `date`; el conjunto no dispone de una columna explícita de jornada, por lo que se usan semanas verificables y **no se finge disponer de jornadas**. Remuestrear bloques de semanas consecutivas con reemplazo hasta cubrir la longitud del período, conservar todos los encuentros de cada semana seleccionada y calcular la media ponderada por partido. Comprobar sensibilidad con bloques de **2 y 6 semanas** y documentar semillas, número de semanas y estabilidad. Si el intervalo es inestable, informar la limitación sin forzar significación. Contrastes formales solo con supuestos defendibles; no equiparar diferencia numérica, significación y relevancia práctica. Ejecutar únicamente tras E1/E2, sin adaptar modelos al test.
- Comprobar tras abrir test: cobertura de clases, errores por empates, posibles cambios entre temporadas y limitaciones de xG publicados, datos de cuotas y Poisson. No cambiar el experimento tras observar los resultados finales.

## 9. Caracterización obligatoria antes del entrenamiento

### D5 — Fuentes y CSV brutos/corregidos

**D5 está caracterizado técnicamente en la auditoría/Word local, con salvedades; esos dos archivos concretos de perfil no constan publicados en GitHub.** Para la revisión científica exigir: fuentes, versiones, licencia/uso, cobertura, fechas, equipos, número de partidos por temporada, diccionario de variables/unidades, nulos, duplicados, extremos, inconsistencias, distribuciones de goles/xG y clases **en train/validación**, cambios entre temporadas, política de discrepancias y exclusiones. Comprobar contra ScorePredict los nuevos campos avanzados de los 238 encuentros; registrar discrepancias y decisiones. No caracterizar resultados del test para escoger modelos. Revisión independiente y ejecución reproducible.

### M1–M5 — Matriz predictiva

Generar una fila por encuentro elegible, actualizar historiales temporalmente y comprobar que **G y X reciben exactamente las mismas filas, columnas, orden y entradas**. `tests/test_features.py` debe probar que modificar un partido futuro no altera las entradas de uno anterior y que el propio partido no entra en su historial. `reports/caracterizacion_modelado.md` y `results/perfil_particiones.csv` deben contener tamaños, rangos, ausencias y cambios temporales de la matriz para train/validación, sin utilizar las etiquetas del test hasta E2.

**Puerta de calidad:** D5 y M5 cuentan con **cierre técnico local**; hay que utilizar matrices coincidentes con esa caracterización y respetar las salvedades de procedencia y disponibilidad. Si se detecta fuga temporal o variables injustificadas, detenerse y verificar antes de entrenar. La reproducción independiente sigue pendiente.

## 10. Cierre metodológico S1 (24/11/2026)

**Estado: cerrado metodológicamente.** Las reglas de evaluación y las decisiones de alcance están definidas antes de la optimización y sin consultar las etiquetas del test.

| Aspecto | Regla vigente |
|---|---|
| Datos y modelos | Partición temporal 2021/22–2023/24 train, 2024/25 validación, 2025/26 test sellado; G/X con las mismas entradas y partidos. |
| Historial | Variables estrictamente anteriores al partido, sin reinicio por temporada; `xi=0.0018/día`. |
| Características | **A=19 principal** para comparar y optimizar G/X; **B=31 secundario**, condicionado a calidad de variables avanzadas. |
| Cuotas | Escenario *pre-closing* declarado por Football-Data. Mantener `B365H/D/A` con incertidumbre temporal **aceptada y explicitada**: hora individual no recuperable con estos CSV; no se simulan predicciones a una antelación fija. Ante evidencia de precio posterior al inicio, suspender uso. |
| Probabilidades y métricas | Poisson común; log-loss principal, accuracy y F1-macro secundarias. |
| Evaluación final | Tras congelar E1, reentrenamiento sobre train+validación (1.505 partidos) y evaluación única en E2. |
| Incertidumbre | Diferencias de log-loss emparejadas; IC orientativo bootstrap por bloques de 4 semanas/2.000 réplicas, sensibilidad 2 y 6 semanas. |

**Limitaciones de calidad:** procedencia/licencias y definición/equivalencia de métricas avanzadas siguen sin comprobarse completamente. La ausencia de hora individual de B365 queda **resuelta como limitación no recuperable de fuente**, no como dato confirmado: *pre-closing* apoya la disponibilidad antes del cierre, pero no permite certificar cada partido; si surge evidencia de precio posterior al comienzo, detener el uso y revisar antes de nuevas ejecuciones. **S3 está definido y probado de forma ficticia; O y E no se consideran ejecutados.**

## 11. Tareas, evidencias y próximos pasos

El tablero de progreso se mantiene únicamente en [`ESTADO_PROYECTO.md`](../ESTADO_PROYECTO.md). El cierre técnico de M5, incluido el experimento de ablación, está integrado en [`reports/caracterizacion_modelado.md`](../reports/caracterizacion_modelado.md). La política de fuentes es [`docs/politica_discrepancias.md`](politica_discrepancias.md).

La integración técnica de B2–B5 está registrada en el tablero. La definición de S1/S3 no implica la ejecución de O1–O5 ni E1–E5. **Test 2025/26 sellado hasta E1→E2.**
