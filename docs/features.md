# M1–M4 · Variables históricas de LaLiga

**Estado (24/11/2026):** generador sincronizado y **M5 cerrado técnicamente con salvedades**; ver [caracterización, pruebas y ablación](../reports/caracterizacion_modelado.md). **S1 cerrada metodológicamente** y **B2–B5 integrados**. Las limitaciones de calidad de fuentes y cuotas siguen registradas.

## Qué hace

`src/features.py` procesa cronológicamente los cinco CSV de 2021/22 a 2025/26. Para cada partido calcula, **antes del inicio**, una única fila X de los dos equipos. A partir de partidos anteriores, usando todos los historiales entre temporadas, aplica pesos `exp(-0.0018 × días)`, normalizados para cada estadística.

- **A:** por equipo, medias de goles a favor/en contra, puntos, tiros propios/recibidos, tiros a puerta propios/recibidos y rojas propias; más número de partidos anteriores y tres cuotas Bet365 del encuentro (21 entradas).
- **B:** añade, para **ambos** equipos, xG a favor/en contra, deep propio/recibido, PPDA propio y xPTS propio (33 entradas). Es **ampliación secundaria**: A=19 es el conjunto principal, y B depende de la calidad de las estadísticas avanzadas.
- No aparece una fila predictiva hasta que **ambos equipos** tengan al menos un partido anterior. Los partidos omitidos **sí actualizan los historiales**.
- No hay reinicio entre temporadas. Los partidos con hora de inicio idéntica se calculan antes de actualizar ninguno de sus historiales.
- `B365H`, `B365D`, `B365A` son las únicas estadísticas del **partido objetivo** permitidas directamente y requieren haber sido disponibles **antes** del inicio.

## Instalación y ejecución (VS Code, terminal desde la raíz del repositorio)

Requiere Python 3.10+ y bibliotecas `pandas`, `numpy`:

```powershell
python -m pip install pandas numpy
python -m unittest discover -s tests -v
```

Colocar localmente, sin subir a GitHub por ahora:

```text
data/raw/laliga_2021-22.csv
data/raw/laliga_2022-23.csv
data/raw/laliga_2023-24.csv
data/raw/laliga_2024-25.csv
data/raw/laliga_2025-26_completo.csv
```

**Atención:** el último es el CSV nuevo **completo** aportado por el equipo. No sustituir ni sobrescribir la copia antigua incompleta. El parámetro `--test-file` obliga a elegir expresamente la versión usada.

```powershell
python -m src.features --input-dir data/raw --test-file data/raw/laliga_2025-26_completo.csv --output-dir data/processed --xi 0.0018
```

## Salidas en `data/processed/` (ignoradas por `.gitignore`)

- `features_trainval_A.csv`: datos X básicos, y_G y y_X **solo** de entrenamiento/validación, con columna `split`.
- `features_trainval_B.csv`: lo mismo con 33 variables extendidas.
- `features_test_A.csv` y `features_test_B.csv`: **solo** identificadores, fecha, equipos y X. No incluyen ni generan archivo de goles, xG o resultados del test.
- `features_manifest.json`: hashes SHA-256 de entradas, columnas utilizadas, tamaños y conteos de exclusión por historial; **no muestra resultados del test**.

Ambos RF deben extraer **las mismas columnas X** y filas de `features_trainval_*.csv`. Para entrenar G usar `y_G_local`, `y_G_visitante`; para X, `y_X_local`, `y_X_visitante`. El algoritmo de RF aún NO se incluye ni ejecuta.

**Importante:** actualizar variables históricas durante el test con partidos previos ya disputados es válido en evaluación secuencial, pero solo **tras congelar las reglas y modelos**. Nunca escoger variables, hiperparámetros o ponderaciones mirando etiquetas de test.

## Qué comprueban las pruebas

1. Primer partido solo alimenta historial; segundo ya utiliza esa información.
2. Perspectivas local/visitante, goles, puntos y rojas correctas.
3. Historial continuo entre temporadas y ponderación exponencial comprobada a mano.
4. Cambiar goles/xG/tiros/rojas del partido actual **no cambia su propia X**, ni ninguna X anterior.
5. Partidos con mismo inicio no se informan entre sí.
6. Las matrices A/B mantienen los mismos partidos, los test no exportan objetivos ni goles del propio partido.

## Limitaciones y controles que siguen pendientes

- **D5**: origen/definiciones/unidades, especialmente PPDA y xPTS históricos y el cotejo de ScorePredict para los valores nuevos de 2025/26; auditar también fechas y si `date` es UTC en todas las fuentes.
- **M5 (actualización 16/11/2026)**: caracterización técnica completada en `reports/caracterizacion_modelado.md` y cuatro perfiles `results/perfil_*.csv`. Se excluyen **solo al entrenar** los dos recuentos `local_partidos_previos` y `visitante_partidos_previos`: **A=19**, **B=31** predictores; los CSV siguen con 21/33 y los históricos no se modifican. Reproducción independiente y versiones exactas pendientes. Test: solo X/esquema.
- Las fechas de entrada se interpretan como **UTC sin sufijo** según los CSV reconstruidos. Si su origen temporal es diferente, corregirlo de forma documentada.
- Las cuotas `B365H/D/A` están clasificadas como *pre-closing* por Football-Data; no existen marcas horarias individuales de captura en los CSV. Se adopta un escenario de instantánea prepartido del proveedor, **con incertidumbre temporal aceptada como limitación y sin afirmar predicción con horas fijas de antelación** (decisión y fuentes en `docs/protocolo.md`). No hay imputación automática: ante valores faltantes, el script falla.
- `xi=0.0018` es elección inicial, **no factor óptimo demostrado**. Si se cambia, elegir solo en validación y volver a generar X A/B con el mismo xi para ambos RF.
- No se crean estimaciones de xG propios ni se entrenan modelos. No publicar los CSV por permisos todavía pendientes.

**Estado de pruebas:** 8 tests anti-fuga de M1–M4 y 7 de M5 se superaron localmente (15/15); **no consta ejecución en otro ordenador**. D5/M5 cuentan con cierre técnico y salvedades; B2–B5 es la siguiente fase, sin B1 independiente. No se considera realizada por editar la documentación.
