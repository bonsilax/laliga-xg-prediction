# LaLiga + xG: predicción de resultados y optimización bioinspirada

Proyecto de la asignatura **Extensiones de Machine Learning** (Grado en Ciencia e Ingeniería de Datos, Universidad Politécnica de Cartagena, curso 2026/27).

**Autores:** Jorge Meca Miñarro, Iván Bazar Herrera y David Jávega Luis.

## Objetivo

Comparamos dos modelos `RandomForestRegressor` multisalida que reciben las mismas variables de entrada y predicen dos valores, uno para el equipo local y otro para el visitante:

- **G:** aprende los goles reales.
- **X:** aprende los goles esperados (xG) publicados, sin recalibrarlos.

Los dos convierten sus predicciones en probabilidades de victoria local, empate y victoria visitante (1/X/2) con el mismo modelo de Poisson independiente (distribución de Skellam). Además comparamos tres métodos para optimizar los hiperparámetros: algoritmo genético (AG), PSO y Random Search. La métrica principal es la log-loss multiclase (menor es mejor); como secundarias usamos accuracy y F1-macro.

## Datos

Cinco temporadas de LaLiga (2021/22 a 2025/26), 1.900 partidos. Para modelar usamos 1.884, porque excluimos 16 partidos sin historial suficiente (esos sí cuentan en el historial de los partidos posteriores).

Fuentes:
- **Understat** (histórico): goles, xG, tiros, deep, PPDA y xPTS.
- **Football-Data** (football-data.co.uk): calendario, marcadores, tiros, tarjetas rojas y cuotas de apuestas (B365).
- **ScorePredict**: para completar los datos avanzados que faltaban de 238 partidos de 2025/26.

Los CSV son de terceros y **no se incluyen en este repositorio** (la carpeta `data/` está en el `.gitignore`), porque no deben redistribuirse sin confirmar los permisos. Para repetir el proyecto hay que descargarlos de esas fuentes. El procedimiento para generar las variables está en [docs/features.md](docs/features.md).

| Conjunto | Temporadas | Partidos |
|---|---|---:|
| Entrenamiento | 2021/22–2023/24 | 1.126 |
| Validación | 2024/25 | 379 |
| Test | 2025/26 | 379 |

## Metodología

Las variables históricas se calculan solo con partidos anteriores al que queremos predecir (medias ponderadas exponencialmente), para no usar información del futuro. Probamos dos conjuntos de entradas: A (19 variables) y B (31 variables). Elegimos A para la optimización porque tuvo menor pérdida en validación y es más sencillo. Incluye estadísticas históricas de los dos equipos y las tres cuotas B365 previas al partido (no tenemos la hora exacta en que se captó cada cuota).

Los tres métodos de búsqueda usan el mismo espacio de hiperparámetros, los mismos datos, la misma función de fitness y 48 evaluaciones por ejecución, con tres semillas de búsqueda (42, 123 y 2026) y la semilla del Random Forest fija en 42. En total son 864 evaluaciones de fitness para los tres métodos y los dos objetivos.

Los hiperparámetros se eligen en validación. Después se congelan y se reentrenan los ocho modelos con los 1.505 partidos de entrenamiento y validación. El test no se usa para cambiar modelos ni hiperparámetros.

## Resultados

Log-loss en test (379 partidos; menor es mejor):

| Método | G (goles) | X (xG) |
|---|---:|---:|
| RF base | 0.9815 | 0.9764 |
| AG | 0.9614 | 0.9674 |
| PSO | **0.9602** | **0.9641** |
| Random Search | 0.9606 | 0.9644 |

AG obtuvo la menor log-loss media en validación. PSO obtuvo la menor pérdida en test para ambos objetivos, con una accuracy del 55,1 % y un F1-macro de unos 0,390 en los dos modelos. Random Search quedó muy cerca de PSO.

![Log-loss de los ocho modelos en test](reports/figuras/05_logloss_test.png)

### G frente a X

Comparamos G y X optimizados con AG, que fue el que mejor media tuvo en validación. Calculamos la diferencia de log-loss por partido y estimamos su incertidumbre con bootstrap temporal (2.000 remuestreos por tamaño de bloque):

- Diferencia media G − X: **−0.006044**.
- Intervalo de confianza al 95 % (bloques de cuatro semanas): **[−0.013571, 0.000820]**.
- Con bloques de dos y seis semanas el intervalo también incluye el cero.

Por tanto no hay evidencia suficiente para decir que G sea mejor que X. Eso tampoco demuestra que sean equivalentes.

![Intervalo de confianza de la diferencia G − X](reports/figuras/07_intervalo_confianza_G_X.png)

## Conclusiones y limitaciones

- Los tres métodos de optimización mejoran en test a su Random Forest base. No hemos demostrado que AG o PSO sean mejores que Random Search.
- Cuatro de las seis configuraciones elegidas tienen profundidad máxima 3. Limitar la complejidad podría explicar parte de la mejora, pero no hemos comprobado esa causa.
- Ninguno de los ocho modelos elige el empate como resultado más probable: de los 93 empates reales del test, no aciertan ninguno, aunque todos le dan probabilidad positiva.
- Las conclusiones se limitan a una temporada de test, tres semillas, un presupuesto de 48 evaluaciones, el supuesto de independencia de Poisson y los xG publicados sin recalibrar.
- Quedan dudas sobre la procedencia y licencias de los datos, la equivalencia de algunas estadísticas avanzadas y la hora de captura de las cuotas.

Como trabajo futuro: mejorar la predicción de empates, usar más temporadas, estudiar la calibración de los xG y ampliar el espacio y el presupuesto de búsqueda. Cualquier selección nueva necesitaría un test que no se haya usado ya.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| [`notebooks/random_forest.ipynb`](notebooks/random_forest.ipynb) | Modelos G/X y comparación de entradas A/B en validación. |
| [`notebooks/optimizacion.ipynb`](notebooks/optimizacion.ipynb) | Optimización con AG, PSO y Random Search. |
| [`notebooks/evaluacion.ipynb`](notebooks/evaluacion.ipynb) | Evaluación final, bootstrap temporal y análisis de errores. |
| [`notebooks/graficas_informe.ipynb`](notebooks/graficas_informe.ipynb) | Figuras del informe. |
| `src/` | Variables históricas, modelos, espacio de búsqueda y fitness. |
| `scripts/` | Scripts auxiliares de caracterización y ablación. |
| `tests/` | Pruebas unitarias. |
| `results/` | Configuraciones congeladas, métricas y predicciones de test. |
| `docs/` | Protocolo experimental, optimización y variables. |
| `reports/` | Informe, presentación, caracterización de los datos y figuras. |

Los notebooks `exploracion_empates` y `exploracion_x_puro` son experimentos extra y no forman parte de los resultados oficiales.

## Cómo ejecutarlo

1. Usar Python 3.12 y crear un entorno virtual en la carpeta del proyecto:

   ```bash
   python -m venv .venv
   ```

2. Instalar las dependencias. En Windows:

   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   En Linux o macOS: `.venv/bin/python -m pip install -r requirements.txt`

3. Descargar los CSV (ver apartado de datos) y dejarlos en `data/raw/` y `data/processed/`.
4. Ejecutar los notebooks de arriba abajo, en este orden: `random_forest`, `optimizacion` y `evaluacion`.
5. Para pasar las pruebas: `python -m unittest discover -s tests -v`

La evaluación lee las configuraciones finales de `results/e1_congelacion.json`. Las versiones de `requirements.txt` son las del entorno con el que lo revisamos; al volver a ejecutar, algunos resultados intermedios de validación y los tiempos pueden variar un poco, pero las configuraciones y los resultados finales de test coinciden.

## Documentación

- [Informe del proyecto](reports/informe_LaLiga_xG.docx)
- [Presentación](reports/LaLiga_xG_presentacion.pptx)
- [Caracterización de los datos](reports/caracterizacion_modelado.md)
- [Protocolo experimental](docs/protocolo.md)
- [Optimización](docs/optimizacion.md)
- [Variables](docs/features.md)