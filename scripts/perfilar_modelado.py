"""M5: caracteriza matrices prepartido, sin abrir etiquetas del test.

Uso desde la raíz del repositorio:
  python scripts/perfilar_modelado.py --input-dir data/processed \
      --results-dir results --report-file reports/caracterizacion_modelado.md

No entrena modelos ni lee los CSV crudos: el test se inspecciona SOLO como X.
Requiere pandas y numpy (ya necesarios para src/features.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

META = ["match_id", "date", "season_mapped", "home_team", "away_team"]
TARGETS = ["y_G_local", "y_G_visitante", "y_X_local", "y_X_visitante"]
EXPECTED = {"2021-22": ("train", 370), "2022-23": ("train", 377),
            "2023-24": ("train", 379), "2024-25": ("valid", 379),
            "2025-26": ("test", 379)}


class MatrizNoValida(ValueError):
    """El M5 no puede certificarse: falla una comprobación de integridad."""


def check(condition: bool, message: str) -> None:
    if not condition:
        raise MatrizNoValida(message)


def cargar_y_validar(input_dir: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Lee únicamente las matrices X y los objetivos TRAIN/VALID publicados por M1–M4.

    Por diseño NUNCA lee etiquetas de test: no están en features_test_*.csv.
    """
    paths = {f"{part}_{code}": input_dir / f"features_{part}_{code}.csv"
             for part in ("trainval", "test") for code in ("A", "B")}
    for key, path in paths.items():
        check(path.is_file(), f"Falta matriz {key}: {path}")
    manifest_file = input_dir / "features_manifest.json"
    check(manifest_file.is_file(), "Falta features_manifest.json: regenerar M1–M4")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    matrices = {key: pd.read_csv(path, dtype={"season_mapped": str, "match_id": str})
                for key, path in paths.items()}

    cols_A = manifest.get("feature_columns_A", [])
    cols_B = manifest.get("feature_columns_B", [])
    check(len(cols_A) == 21 and len(cols_B) == 33,
          "M5 esperaba 21 variables A y 33 variables B según S1: revisar código y manifiesto")
    check(len(cols_A) == len(set(cols_A)) and len(cols_B) == len(set(cols_B)),
          "El manifiesto tiene variables duplicadas")
    check(set(cols_A).issubset(cols_B), "A no es subconjunto de B")
    check(manifest.get("test_labels_exported") is False,
          "Manifiesto no garantiza protección de etiquetas del test")
    check(manifest.get("season_split") == {"train": sorted(EXPECTED.keys())[:3],
                                             "valid": "2024-25", "test": "2025-26"},
          "Particiones del manifiesto distintas del S1 aprobado")
    check(float(manifest.get("xi_per_day", -1)) == 0.0018,
          "El factor temporal difiere del valor inicial S1 (xi=0.0018)")

    for code, names in (("A", cols_A), ("B", cols_B)):
        tr = matrices[f"trainval_{code}"]
        te = matrices[f"test_{code}"]
        check(list(tr.columns) == META + names + TARGETS + ["split"],
              f"trainval_{code}: columnas u orden inesperados")
        check(list(te.columns) == META + names,
              f"test_{code}: columnas inesperadas o etiquetas expuestas")
        check(not tr.columns.duplicated().any() and not te.columns.duplicated().any(),
              f"{code}: columnas duplicadas")
        check(len(tr) == 1505 and len(te) == 379,
              f"{code}: tamaños inesperados trainval/test")
        check(not tr["match_id"].isna().any() and not te["match_id"].isna().any(),
              f"{code}: match_id nulo")
        check(not tr["match_id"].duplicated().any() and not te["match_id"].duplicated().any(),
              f"{code}: match_id duplicado")
        check(set(tr["match_id"]).isdisjoint(te["match_id"]),
              f"{code}: partidos de entrenamiento/validación aparecen en test")
        check(tr["season_mapped"].isin(["2021-22", "2022-23", "2023-24", "2024-25"]).all(),
              f"{code}: temporadas incorrectas en trainval")
        check(te["season_mapped"].eq("2025-26").all(), f"{code}: temporada test incorrecta")
        split = tr["season_mapped"].map(lambda x: EXPECTED[x][0])
        check(tr["split"].equals(split), f"{code}: split mal asignado")
        for season, (_, n) in EXPECTED.items():
            nactual = int((te if season == "2025-26" else tr)["season_mapped"].eq(season).sum())
            check(nactual == n, f"{code}: {season} esperaba {n} partidos, hay {nactual}")
        check(tr[META].notna().all().all() and te[META].notna().all().all(),
              f"{code}: metadatos incompletos")
        for part, df in (("trainval", tr), ("test", te)):
            try:
                dates = pd.to_datetime(df["date"], utc=True, errors="raise")
            except (ValueError, TypeError) as e:
                raise MatrizNoValida(f"{part}_{code}: fechas incorrectas: {e}") from e
            check(dates.is_monotonic_increasing, f"{part}_{code}: orden cronológico incorrecto")
            x = df[names].to_numpy(dtype=float)
            check(np.isfinite(x).all(), f"{part}_{code}: X contiene nulos o infinitos")
            check((df["local_partidos_previos"] >= 1).all()
                  and (df["visitante_partidos_previos"] >= 1).all(),
                  f"{part}_{code}: hay equipos sin historial")
            check((df[["B365H", "B365D", "B365A"]] > 1).all().all(),
                  f"{part}_{code}: cuotas <= 1")
        y = tr[TARGETS].to_numpy(dtype=float)
        check(np.isfinite(y).all() and (y >= 0).all(), f"trainval_{code}: objetivos no válidos")
        check(np.allclose(y[:, :2], np.rint(y[:, :2]), atol=1e-9),
              f"trainval_{code}: goles no enteros")

    # A y B deben corresponder a los mismos partidos, exactamente en el mismo orden.
    for part in ("trainval", "test"):
        a, b = matrices[f"{part}_A"], matrices[f"{part}_B"]
        same_cols = META + cols_A + (TARGETS + ["split"] if part == "trainval" else [])
        try:
            pd.testing.assert_frame_equal(a[same_cols], b[same_cols], check_exact=True)
        except AssertionError as exc:
            raise MatrizNoValida(f"{part}: A y B no tienen exactamente los mismos partidos, columnas comunes o etiquetas") from exc
    # Verificar también consistencia de IDs antes de comparar ambos modelos.
    tr, te = matrices["trainval_B"], matrices["test_B"]
    check(pd.to_datetime(tr["date"], utc=True).max() < pd.to_datetime(te["date"], utc=True).min(),
          "Test no es estrictamente posterior a entrenamiento/validación")
    tr_time = pd.to_datetime(tr["date"], utc=True)
    check(tr_time[tr["split"] == "train"].max() < tr_time[tr["split"] == "valid"].min(),
          "Validación no es estrictamente posterior a entrenamiento")

    check(int(sum(manifest.get("excluded_no_history_counts", {}).values())) == 16,
          "Revisar las 16 exclusiones por falta de historial")
    return matrices, manifest


def clasificar_goles(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([df.y_G_local > df.y_G_visitante,
                                df.y_G_local == df.y_G_visitante],
                               ["1", "X"], default="2"), index=df.index)


def resumir_particiones(matrices: dict, manifest: dict) -> pd.DataFrame:
    tv = matrices["trainval_B"]
    test = matrices["test_B"]
    part = []
    for code in ("A", "B"):
        names = manifest[f"feature_columns_{code}"]
        for season, (split, total) in EXPECTED.items():
            df = (test if split == "test" else tv).loc[lambda d: d.season_mapped.eq(season)]
            x = df[names]
            rec = {"modelo_features": code, "temporada": season, "particion": split,
                   "filas_originales": 380, "filas_X": len(df), "excluidos_sin_historial": 380 - len(df),
                   "num_variables_X": len(names), "nulos_X": int(x.isna().sum().sum()),
                   "fecha_min": df.date.min(), "fecha_max": df.date.max(),
                   "etiquetas_test_consultadas": "NO"}
            if split != "test":
                classes = clasificar_goles(df).value_counts()
                rec.update({"n_resultado_1": int(classes.get("1", 0)),
                            "n_resultado_X": int(classes.get("X", 0)),
                            "n_resultado_2": int(classes.get("2", 0)),
                            "pct_resultado_1": 100 * classes.get("1", 0) / len(df),
                            "pct_resultado_X": 100 * classes.get("X", 0) / len(df),
                            "pct_resultado_2": 100 * classes.get("2", 0) / len(df),
                            "media_goles_local": float(df.y_G_local.mean()),
                            "media_goles_visitante": float(df.y_G_visitante.mean()),
                            "media_xg_local": float(df.y_X_local.mean()),
                            "media_xg_visitante": float(df.y_X_visitante.mean()),
                            "nulos_objetivos": int(df[TARGETS].isna().sum().sum())})
            else:
                # DELIBERADAMENTE vacíos. Ni cálculo ni lectura de y_test.
                rec.update({k: None for k in ("n_resultado_1", "n_resultado_X", "n_resultado_2",
                    "pct_resultado_1", "pct_resultado_X", "pct_resultado_2", "media_goles_local",
                    "media_goles_visitante", "media_xg_local", "media_xg_visitante", "nulos_objetivos")})
            part.append(rec)
    return pd.DataFrame(part)


def resumir_variables(matrices: dict, manifest: dict) -> pd.DataFrame:
    tv = matrices["trainval_B"]
    a = set(manifest["feature_columns_A"])
    rows = []
    segments = [("train_total", tv[tv.split.eq("train")]),
                ("valid_total", tv[tv.split.eq("valid")])]
    segments += [(season, tv[tv.season_mapped.eq(season)]) for season in EXPECTED if season != "2025-26"]
    for segment, df in segments:
        for name in manifest["feature_columns_B"]:
            s = df[name].astype(float)
            q1, q3 = s.quantile([0.25, 0.75]).tolist()
            iqr = q3 - q1
            extreme = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            rows.append({"segmento": segment, "variable": name, "esta_en_A": name in a,
                         "esta_en_B": True, "n": len(s), "nulos": int(s.isna().sum()),
                         "media": float(s.mean()), "desviacion_tipica": float(s.std(ddof=1)),
                         "min": float(s.min()), "p01": float(s.quantile(0.01)),
                         "mediana": float(s.median()), "p99": float(s.quantile(0.99)),
                         "max": float(s.max()), "valores_extremos_IQR_3x": extreme})
    return pd.DataFrame(rows)


def resumir_objetivos(matrices: dict) -> pd.DataFrame:
    tv = matrices["trainval_B"]
    segments = [("train_total", tv[tv.split.eq("train")]),
                ("valid_total", tv[tv.split.eq("valid")])]
    segments += [(season, tv[tv.season_mapped.eq(season)]) for season in EXPECTED if season != "2025-26"]
    rows = []
    for part, df in segments:
        for target in TARGETS:
            vals = df[target].to_numpy(float)
            if target.startswith("y_G_"):
                labels = ["0", "1", "2", "3", "4+"]
                binned = ["4+" if val >= 4 else str(int(val)) for val in vals]
            else:
                labels = ["0-0.5", "0.5-1", "1-2", "2-3", "3+"]
                binned = pd.cut(vals, bins=[-1e-9, 0.5, 1, 2, 3, float("inf")],
                                labels=labels, right=False).astype(str)
            counts = pd.Series(binned).value_counts()
            for label in labels:
                n = int(counts.get(label, 0))
                rows.append({"segmento": part, "objetivo": target, "intervalo": label,
                             "n": n, "porcentaje": 100 * n / len(df)})
    return pd.DataFrame(rows)


def resumir_deriva(matrices: dict, manifest: dict) -> pd.DataFrame:
    tv = matrices["trainval_B"]
    a, b = tv[tv.split.eq("train")], tv[tv.split.eq("valid")]
    base = set(manifest["feature_columns_A"])
    vals = []
    for name in manifest["feature_columns_B"]:
        tr, va = a[name].astype(float), b[name].astype(float)
        sd = tr.std(ddof=1)
        smd = float((va.mean() - tr.mean()) / sd) if sd > 1e-12 else None
        vals.append({"variable": name, "esta_en_A": name in base,
                     "media_train": float(tr.mean()), "media_valid": float(va.mean()),
                     "std_train": float(sd), "diferencia_estandarizada": smd,
                     "abs_diferencia_estandarizada": abs(smd) if smd is not None else None,
                     "senal_desplazamiento_0_5": bool(smd is not None and abs(smd) >= 0.5),
                     "val_fuera_rango_train_pct": 100 * float(((va < tr.min()) | (va > tr.max())).mean())})
    return pd.DataFrame(vals).sort_values("abs_diferencia_estandarizada", ascending=False)


def human(n: float) -> str:
    return f"{n:.2f}".replace(".", ",")


def redactar_informe(particiones: pd.DataFrame, variables: pd.DataFrame,
                      objetivos: pd.DataFrame, deriva: pd.DataFrame,
                      matrices: dict, manifest: dict) -> str:
    d = matrices["trainval_B"]
    tr, va = d[d.split == "train"], d[d.split == "valid"]
    report = [
        "# M5 — Caracterización de la matriz de modelado LaLiga xG",
        "",
        "**Estado:** ANÁLISIS TÉCNICO EJECUTADO; **M5 PENDIENTE DE APROBACIÓN** mientras D5 no esté cerrado,",
        "la fuente de 2025/26 no esté cotejada exhaustivamente y falte revisión por otro integrante.",
        "**Responsable (guía v3):** B; revisan A y C. **Dependencias:** M4 y D5.",
        "**No se han entrenado modelos ni analizado etiquetas de 2025/26 para seleccionar nada.**",
        "El generador de M1–M4 sí procesa las estadísticas de partidos test **anteriores** como",
        "historial secuencial para encuentros posteriores (no exporta etiquetas); la disponibilidad",
        "real de estadísticas avanzadas a tiempo para cada encuentro sigue pendiente de D5.",
        "",
        "## 1. Qué se ha caracterizado",
        "",
        "- **Conjunto A:** 21 atributos: 18 históricos básicos (9 por equipo) y cuotas B365H/D/A.",
        "- **Conjunto B:** 33 atributos: añade 12 históricos avanzados (xG, deep, PPDA y xPTS para ambos equipos).",
        "- Ambos conjuntos se generan a partir de partidos anteriores (con ponderación exponencial `exp(-0,0018 × días)`) ",
        "  y las cuotas prepartido; se mantienen historiales entre temporadas.",
        "- Para **G** el objetivo son `y_G_local, y_G_visitante` (goles del partido); para **X** ",
        "  `y_X_local, y_X_visitante` (xG publicados del partido). **Las entradas y las filas son idénticas** ",
        "  dentro de cada conjunto A/B. No existe una matriz X diferente para G y X.",
        "- **Test:** solo se han caracterizado columnas, fechas, identificación y completitud de X;",
        "  no se calculan sus distribuciones de goles/xG o clases 1/X/2 antes de E2.",
        "",
        "## 2. Tamaños, ausencias y exclusiones",
        "",
        "| Temporada | Partición | Partidos brutos | Filas utilizables | Excluidos por historial |",
        "|---|---|---:|---:|---:|",
    ]
    for season, (part, _) in EXPECTED.items():
        r = particiones[(particiones.modelo_features == "B") & (particiones.temporada == season)].iloc[0]
        report.append(f"| {season} | {part} | {int(r.filas_originales)} | {int(r.filas_X)} | {int(r.excluidos_sin_historial)} |")
    report += ["", "**Totales:** 1.126 entrenamiento, 379 validación, 379 test (1.884 filas de 1.900 partidos).",
               "Las **16 exclusiones** son únicamente por inexistencia de historial para al menos un equipo;",
               "esos encuentros sí alimentan los historiales siguientes. No hay imputaciones.",
               "Las matrices A/B de train/valid y las X del test tienen **0 nulos y 0 infinitos**.",
               "Los cuatro objetivos están completos y son no negativos en entrenamiento/validación.", "",
               "## 3. Resultado real, goles y xG: SOLO entrenamiento y validación", "",
               "| Temporada | 1 (local) | X (empate) | 2 (visitante) | Goles local media | Goles visitante media | xG local media | xG visitante media |",
               "|---|---:|---:|---:|---:|---:|---:|---:|",]
    for season in ("2021-22", "2022-23", "2023-24", "2024-25"):
        r=particiones[(particiones.modelo_features == "B") & (particiones.temporada == season)].iloc[0]
        report.append(f"| {season} | {int(r.n_resultado_1)} ({human(r.pct_resultado_1)} %) | "
                      f"{int(r.n_resultado_X)} ({human(r.pct_resultado_X)} %) | "
                      f"{int(r.n_resultado_2)} ({human(r.pct_resultado_2)} %) | "
                      f"{human(r.media_goles_local)} | {human(r.media_goles_visitante)} | "
                      f"{human(r.media_xg_local)} | {human(r.media_xg_visitante)} |")
    for label, df in (("Train agregado", tr), ("Validación", va)):
        c = clasificar_goles(df).value_counts()
        report.append(f"| **{label}** | **{c.get('1',0)} ({human(c.get('1',0)/len(df)*100)} %)** | "
                      f"**{c.get('X',0)} ({human(c.get('X',0)/len(df)*100)} %)** | "
                      f"**{c.get('2',0)} ({human(c.get('2',0)/len(df)*100)} %)** | "
                      f"**{human(df.y_G_local.mean())}** | **{human(df.y_G_visitante.mean())}** | "
                      f"**{human(df.y_X_local.mean())}** | **{human(df.y_X_visitante.mean())}** |")
    report += ["", "**Distribuciones completas de objetivos:** `results/perfil_objetivos.csv` ",
               "(goles en categorías 0, 1, 2, 3, 4+ y xG en intervalos 0–0,5; 0,5–1; 1–2; 2–3; 3+).",
               "No se han caracterizado etiquetas de 2025/26.", "",
               "## 4. Calidad de variables y desplazamiento entre temporadas", "",
               "`results/perfil_variables.csv` contiene para cada variable en train/valid y por temporada:",
               "nulos, media, desviación, mínimo, mediana, percentiles 1/99 y máximo, además de un contador",
               "exploratorio de extremos fuera de `Q1-3×IQR` a `Q3+3×IQR`.",
               "**Los extremos estadísticos no se eliminan automáticamente**: deben revisarse frente a la fuente.",
               "", "**Variables con mayor diferencia entre train y validación**",
               "", "| Variable | Media train | Media valid | Diferencia estandarizada | % valid fuera del rango train |",
               "|---|---:|---:|---:|---:|",]
    for _, r in deriva.head(10).iterrows():
        report.append(f"| `{r.variable}` | {human(r.media_train)} | {human(r.media_valid)} | "
                      f"{human(r.diferencia_estandarizada)} | {human(r.val_fuera_rango_train_pct)} % |")
    report += ["", "**Hallazgo que requiere decisión:** `local_partidos_previos` y `visitante_partidos_previos`",
               "tienen cambios grandes por construcción. Como no reiniciamos el historial, el número de partidos",
               "crece cada año y funciona indirectamente como indicador de temporada. Esto puede crear un",
               "**desplazamiento de distribución** y dificultar la generalización de Random Forest a la temporada",
               "test, donde algunos valores serán mayores que los vistos al entrenar.",
               "La diferencia estandarizada es **descriptiva**, no una prueba de significación estadística.",
               "**Propuesta de prueba sin test:** comparar en validación la versión con estas dos variables",
               "y otra sin ellas (o con un recuento acotado) **antes** de elegir la configuración final.",
               "No se han cambiado variables ni tomado decisiones utilizando resultados del test.",
               "", "## 5. Diccionario de variables predictoras", "",
               "| Origen (histórico salvo cuotas) | Atributos creados por equipo | Unidad / significado |",
               "|---|---|---|",
               "| Goles | `goles_favor`, `goles_contra` | Goles medios ponderados por partido |",
               "| Goles (3/1/0) | `puntos` | Puntos medios ponderados por partido |",
               "| `home_shots`, `away_shots` | `tiros_favor`, `tiros_contra` | Tiros medios ponderados por partido |",
               "| `home_sot`, `away_sot` | `sot_favor`, `sot_contra` | Tiros a puerta medios ponderados por partido |",
               "| `HR`, `AR` | `rojas_recibidas` | Tarjetas rojas medias ponderadas por partido |",
               "| Historial anterior | `partidos_previos` | Número entero de partidos anteriores (sin ponderar) |",
               "| `home_xg`, `away_xg` | `xg_favor`, `xg_contra` | Goles esperados medios ponderados por partido |",
               "| `home_deep`, `away_deep` | `deep_favor`, `deep_contra` | Acciones profundas medias ponderadas por partido; definición fuente pendiente |",
               "| `home_ppda`, `away_ppda` | `ppda_propio` | PPDA medio ponderado; cociente sin unidad, definición pendiente |",
               "| `home_xpts`, `away_xpts` | `xpts_propios` | Puntos esperados medios ponderados por partido; definición pendiente |",
               "| `B365H`, `B365D`, `B365A` del mismo encuentro | Tres cuotas prepartido | Cuotas decimales (únicos valores del propio encuentro) |",
               "", "Las medias se calculan separadamente para equipo local/visitante, usando resultados",
               "previos del club independientemente de su condición de local/visitante.",
               "Todas las estadísticas de un partido histórico solo se incorporan **después** de",
               "su inicio/disputa. Las cuotas requieren hora de disponibilidad prepartido verificable.",
               "", "## 6. Comprobaciones de alineación y reproducibilidad", "",
               "- **Mismas filas:** A/B comparten los mismos `match_id`, fechas, equipos, temporada y partición,",
               "  en el mismo orden; no hay duplicados. Train y validación están separados cronológicamente.",
               "- **Mismas X para G/X:** no existen dos matrices independientes. El vector de entrada se toma",
               "  de las mismas columnas de una única matriz; solo cambia la selección de los dos objetivos.",
               "- **Subconjunto común:** los 21 atributos A coinciden exactamente con esos mismos 21 atributos",
               "  dentro de B, tanto en train/valid como en X del test.",
               "- **Test sellado:** sus archivos contienen únicamente cinco metadatos y 21/33 entradas;",
               "  no incluyen `split`, `y_G_*`, `y_X_*` ni objetivos del propio encuentro.",
               "- **Reproducibilidad:** `features_manifest.json` fija `xi`, temporadas y SHA-256 de los cinco",
               "  CSV usados. El script de M5 reproduce los perfiles a partir de las matrices generadas.",
               "- **Pruebas M1–M4:** ocho casos automatizados, incluido cambio de resultado actual/futuro sin",
               "  alterar X actual/anterior y bloqueo de encuentros con igual hora.",
               "", "## 7. Decisiones pendientes y criterio de terminado", "",
               "1. **D5**: terminar caracterización de fuentes y validar origen/unidades del CSV 2025/26 frente a",
               "   ScorePredict (238 encuentros); revisar discrepancias remanentes y UTC de las fechas.",
               "2. **S1**: revisión y aprobación final del protocolo por los tres integrantes, incluido el uso",
               "   de B frente a A y el reentrenamiento antes del test.",
               "3. **Hallazgo de M5**: decidir tras revisión si mantener o limitar `partidos_previos` y",
               "   documentar la prueba, exclusivamente en validación. No cambiar el diseño automáticamente.",
               "4. **Revisión cruzada**: otro compañero reproduce M1–M5 en su ordenador y firma la",
               "   caracterización antes de dar M5 por **Hecho**.",
               "5. **Test:** no ver ni perfilar etiquetas de 2025/26 hasta configuración congelada y E2.",
               "", "**Veredicto actual:** la matriz está **caracterizada técnicamente** y las comprobaciones",
               "de estructura/alineación han pasado, pero **M5 continúa EN REVISIÓN**, no autoriza entrenar.",
               "Archivos generados: `reports/caracterizacion_modelado.md`, `results/perfil_particiones.csv`,",
               "`results/perfil_variables.csv`, `results/perfil_objetivos.csv`, `results/perfil_deriva.csv`.", ""]
    return "\n".join(report)


def main() -> None:
    p=argparse.ArgumentParser(description="Perfil M5, sin consultar etiquetas del test")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--report-file", type=Path, default=Path("reports/caracterizacion_modelado.md"))
    args = p.parse_args()
    matrices, manifest = cargar_y_validar(args.input_dir)
    df_parts = resumir_particiones(matrices, manifest)
    df_vars = resumir_variables(matrices, manifest)
    df_obj = resumir_objetivos(matrices)
    df_drift = resumir_deriva(matrices, manifest)
    args.results_dir.mkdir(exist_ok=True, parents=True)
    args.report_file.parent.mkdir(exist_ok=True, parents=True)
    df_parts.to_csv(args.results_dir / "perfil_particiones.csv", index=False, float_format="%.8g")
    df_vars.to_csv(args.results_dir / "perfil_variables.csv", index=False, float_format="%.8g")
    df_obj.to_csv(args.results_dir / "perfil_objetivos.csv", index=False, float_format="%.8g")
    df_drift.to_csv(args.results_dir / "perfil_deriva.csv", index=False, float_format="%.8g")
    args.report_file.write_text(redactar_informe(df_parts, df_vars, df_obj, df_drift,
                                                  matrices, manifest), encoding="utf-8")
    print("M5: comprobaciones internas superadas; 1126 train, 379 valid, 379 test (solo X).")
    print("Perfiles CSV:", args.results_dir)
    print("Informe:", args.report_file)
    print("Estado: EN REVISIÓN hasta cerrar D5, validar ScorePredict y revisión cruzada.")


if __name__ == "__main__":
    main()
