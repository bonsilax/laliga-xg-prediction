# S3 — Diseño de optimización reproducible

**Estado actualizado (24/11/2026):** el diseño S3 se mantuvo y **O1–O5 fueron ejecutadas localmente** en [`notebooks/optimizacion.ipynb`](../notebooks/optimizacion.ipynb): AG, PSO y Random Search con tres semillas, objetivos G/X y 48 evaluaciones por ejecución (864 en total). Las configuraciones seleccionadas antes del test constan en [`results/e1_congelacion.json`](../results/e1_congelacion.json). El test se evaluó después, en E2, y no intervino en esta búsqueda. **Referencias:** guía operativa v3 (S3, O1–O5), Tema 8, `docs/protocolo.md` y prácticas de AG real y PSO continuo.

## Objetivo y comparación

Minimizar el **log-loss multiclase en validación 2024/25** para cada `RandomForestRegressor` multisalida: **G** (goles reales) y **X** (xG publicados). Se usa `src.modelo_rf.fitness_logloss(config, objetivo, conjunto="A", semilla=42, con_cuotas=True)`. Ambos enfoques reciben exactamente los mismos **1.126 partidos train**, **379 validación** y las mismas **19 entradas A**. La transformación Skellam/Poisson, las clases 1/X/2 y la métrica son comunes. **Durante la búsqueda y selección de configuraciones no se consultaron las etiquetas del test 2025/26**; se abrieron posteriormente en E2. El conjunto B (31 entradas) queda secundario y fuera del presupuesto principal de optimización.

## Dominio de búsqueda único

| Parámetro RF | Rango | Tipo |
|---|---:|---|
| `n_estimators` | 60–220 | entero |
| `max_depth` | 3–16 | entero |
| `min_samples_leaf` | 1–12 | entero |
| `max_features` | 0.30–1.00 | real, precisión de 0.01 |

**Interpretación tras la evaluación (no parte del diseño previo):** AG obtuvo el menor log-loss medio de validación, pero sus diferencias frente a PSO y Random Search fueron pequeñas. Con tres semillas y 48 evaluaciones por ejecución no se demuestra superioridad de ningún optimizador. Cuatro de las seis configuraciones congeladas tienen profundidad máxima 3, el borde inferior del espacio; no se ha comprobado si profundidades inferiores serían mejores. El RF base tiene profundidad no limitada (fuera del espacio buscado), por lo que la reducción del log-loss no se puede atribuir exclusivamente a AG/PSO: la regularización podría explicar buena parte de ella. Para la comparación G/X de E4 se utilizó AG por su menor media en validación, pero el protocolo S1 no fijó expresamente este representante. La congelación E1 y E2 se publicaron en el mismo commit: el orden de ejecución está documentado en los notebooks, sin sello temporal independiente en Git. No se amplía la búsqueda ni se elige un nuevo ganador según test.

AG, PSO y Random Search trabajan con un **vector normalizado [0,1]^4** y llaman al mismo decodificador `src/espacio_busqueda.py` para obtener parámetros. Recortar a límites, discretizar los enteros, redondear el real a dos decimales y usar una clave canónica para caché. No se optimiza el factor temporal `xi` ni las entradas ni el umbral de empates.

## Presupuesto y semillas (fijados antes de ejecutar)

- **48 configuraciones distintas evaluadas de verdad** por método, objetivo y semilla de búsqueda. Las repeticiones se recuperan de caché **sin consumir** el presupuesto; se continúa generando nuevas configuraciones hasta llegar a 48, registrando propuestas repetidas y evaluaciones reales. Ante imposibilidad de alcanzar el presupuesto, detener y no declarar igualdad de esfuerzo.
- **Semillas de búsqueda:** 42, 123 y 2026 para cada uno de AG, PSO y Random Search. **Semilla interna del RF fija en 42** durante todas las búsquedas: el fitness de una configuración es comparable entre métodos. Mantener ejecuciones secuenciales para no mezclar paralelismo de búsquedas; registrar wall-time y versiones.
- Total programado: **3 métodos × 2 objetivos × 3 semillas × 48 = 864 ajustes RF**; no incluye pilotos, RF base ni reentrenamiento final. Todos los métodos reciben exactamente 48 evaluaciones reales por ejecución.
- **RF base:** `n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`, `max_features=1.0`, `random_state=42`, sin búsqueda, en los mismos partidos. Se compara contra los algoritmos, pero no consume sus presupuestos.

## Algoritmos previstos para O3/O4/O5

| Método | Configuración fijada |
|---|---|
| **AG real** | Población 8, selección por ranking lineal (presión 1.7), cruce uniforme con probabilidad 0.8, mutación gaussiana por gen con probabilidad 0.2 y desviación 0.1 en escala normalizada, elitismo 1; detenerse al alcanzar 48 evaluaciones distintas |
| **PSO global** | 8 partículas, `w=0.7`, `c1=c2=1.5`, velocidad limitada a ±0.2 por dimensión, posición acotada a [0,1] y evaluación tras discretizar; detenerse al alcanzar 48 evaluaciones distintas |
| **Random Search** | 48 configuraciones distintas del mismo dominio; muestreo uniforme en espacio normalizado, mismo decodificador y presupuesto |

Los operadores proceden de la lógica de las prácticas de clase; estos valores son **decisiones de diseño**, no óptimos medidos. No se compararán AG y PSO por número de generaciones, sino por número de configuraciones RF realmente evaluadas.

## Salidas y criterio de terminado

**Prueba S3:** `python -m unittest discover -s tests -v`; `tests/test_s3_diseno.py` usa *fitness ficticio*, comprueba rangos/tipos, semillas, caché y contabilidad, sin CSV ni test. **Cierre de S3 = documento, codificación reutilizable y prueba ficticia correctos**; no equivale a haber ejecutado AG/PSO sobre el proyecto.

**O1 — adaptador integrado:** `src/fitness.py` define `EvaluadorO1(objetivo, presupuesto=48)`, que reutiliza `src.modelo_rf.fitness_logloss()`, el decodificador S3 y la caché/contabilidad. Cada instancia fija `objetivo`, `conjunto="A"`, `semilla_RF=42`, `con_cuotas=True`; así su caché de parámetros queda aislada por objetivo y ejecución, sin consultar test. `tests/test_fitness.py` contiene **cinco pruebas aisladas con fitness ficticio** de argumentos, presupuesto, caché y separación G/X, superadas en entorno de revisión; no prueban un entrenamiento RF real.

**Reproducción opcional de la comprobación O1 ya realizada localmente:** con los datos de entrenamiento/validación A disponibles, ejecutar desde la raíz del repositorio:

```powershell
python -c "from src.fitness import EvaluadorO1; e=EvaluadorO1('G', presupuesto=2); v=(.5,.5,.5,.5); print('fitness=',e.evaluar(v)); print('repetido=',e.evaluar(v)); print('evaluaciones=',e.evaluaciones,'repetidas=',e.repetidas)"
```

Criterio de la comprobación O1: dos valores finitos e iguales (la segunda consulta procede de caché), **evaluaciones=1, repetidas=1**, sin leer test. Se registró la comprobación para G/X en el notebook; **no consta reproducción independiente integral**.

**Notebook de experimentación O1–O5:** [`notebooks/optimizacion.ipynb`](../notebooks/optimizacion.ipynb) contiene pruebas integradas y resultados medidos. En O1/O2 se verificaron 1.126 train, 379 validación, A=19, caché y repetibilidad del fitness. **O3:** AG por ranking, cruce, mutación y elitismo; **O4:** PSO; **O5:** Random Search y comparación con RF base. Se realizaron tres semillas por método y objetivo, con presupuesto igualado. En validación, el menor log-loss medio fue el de AG para G/X, pero las diferencias entre optimizadores fueron pequeñas. Se congelaron las mejores configuraciones individuales en [`results/e1_congelacion.json`](../results/e1_congelacion.json) antes de abrir test. La evaluación de test y sus métricas están en [`notebooks/evaluacion.ipynb`](../notebooks/evaluacion.ipynb) y `results/e2_metricas_test.csv`. Las pruebas locales **no equivalen a una reproducción independiente**.

## Cuotas B365: resolución de procedencia temporal

Football-Data clasifica `B365H/D/A` como **pre-closing** y distingue explícitamente los campos `B365CH/CD/CA` de cierre: [diccionario oficial](https://www.football-data.co.uk/notes.txt), [explicación](https://www.football-data.co.uk/data.php). El escenario de este análisis es **predicción prepartido una vez disponibles las cuotas pre-closing de la fuente**, no una predicción a una hora fija. Los CSV históricos **no contienen marca horaria individual de captura**: esa hora **no se puede verificar ni recuperar con los archivos disponibles**. Se decide **conservar B365 en A bajo la definición de fuente**, con esta limitación permanente y sin afirmar haber demostrado disponibilidad a una hora exacta; no queda una investigación de marcas horarias pendientes sobre estos CSV. Si aparece evidencia de un precio posterior al inicio, detener el experimento y corregir el diseño antes de test. La variante `con_cuotas=False` existe como comprobación de sensibilidad, **no** sustituye el experimento principal ni es el análisis exploratorio «solo cuotas» descartado.
