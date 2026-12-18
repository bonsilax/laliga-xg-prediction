"""Calcula las variables históricas de cada equipo antes de cada partido.

Desde la carpeta del proyecto, ejecutar:
python -m src.features --input-dir data/raw --test-file data/raw/laliga_2025-26_completo.csv --output-dir data/processed --xi 0.0018"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26")
TRAIN = frozenset(SEASONS[:3])
VALID = SEASONS[3]
TEST = SEASONS[4]

# Actualizamos el historial con estos datos después de calcular las entradas.
BASIC_SOURCE = (
    "home_goals", "away_goals", "home_shots", "away_shots",
    "home_sot", "away_sot", "HR", "AR",
)
ADVANCED_SOURCE = (
    "home_xg", "away_xg", "home_deep", "away_deep",
    "home_ppda", "away_ppda", "home_xpts", "away_xpts",
)
ODDS = ("B365H", "B365D", "B365A")
IDENTITY = ("match_id", "date", "home_team", "away_team", "season_mapped")
REQUIRED = IDENTITY + BASIC_SOURCE + ADVANCED_SOURCE + ODDS

BASIC_METRICS = (
    "goles_favor", "goles_contra", "puntos", "tiros_favor",
    "tiros_contra", "sot_favor", "sot_contra", "rojas_recibidas",
)
ADVANCED_METRICS = (
    "xg_favor", "xg_contra", "deep_favor", "deep_contra",
    "ppda_propio", "xpts_propios",
)


class DataQualityError(ValueError):
    """Error al encontrar datos ausentes o incoherentes."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_inputs(input_dir: Path, test_file: Path) -> tuple[pd.DataFrame, dict]:
    """Lee los cinco CSV y comprueba que tengan las columnas y partidos necesarios."""
    frames: list[pd.DataFrame] = []
    sources: dict[str, dict] = {}
    for season in SEASONS:
        path = (test_file if season == TEST else input_dir / f"laliga_{season}.csv")
        if not path.is_file():
            raise FileNotFoundError(f"Falta CSV de {season}: {path}")
        df = pd.read_csv(path)
        missing_cols = sorted(set(REQUIRED) - set(df.columns))
        if missing_cols:
            raise DataQualityError(f"{path.name}: faltan columnas {missing_cols}")
        if df.empty:
            raise DataQualityError(f"{path.name}: el CSV está vacío")
        if not df["season_mapped"].astype(str).eq(season).all():
            raise DataQualityError(f"{path.name}: season_mapped no coincide con {season}")
        if len(df) != 380:
            raise DataQualityError(f"{path.name}: se esperaban 380 partidos, hay {len(df)}")
        frames.append(df.loc[:, REQUIRED].copy())
        sources[season] = {"path": str(path), "sha256": sha256(path), "rows": int(len(df))}

    all_matches = pd.concat(frames, ignore_index=True)
    # Interpretamos las fechas de los CSV como UTC, sin volver a convertirlas.
    try:
        all_matches["date"] = pd.to_datetime(
            all_matches["date"], format="%Y-%m-%d %H:%M:%S", utc=True, errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise DataQualityError(f"Fecha/hora no válida o en formato inesperado: {exc}") from exc

    for col in ("home_team", "away_team"):
        if all_matches[col].isna().any() or all_matches[col].astype(str).str.strip().eq("").any():
            raise DataQualityError(f"{col}: equipos vacíos")
    if all_matches["home_team"].eq(all_matches["away_team"]).any():
        raise DataQualityError("Partido con mismo equipo local y visitante")
    if all_matches["match_id"].isna().any() or all_matches["match_id"].duplicated().any():
        raise DataQualityError("match_id vacío o duplicado entre temporadas")
    if all_matches.duplicated(["season_mapped", "home_team", "away_team"]).any():
        raise DataQualityError("Enfrentamiento local/visitante duplicado en la temporada")
    # Comprobamos que ningún equipo juegue dos partidos a la misma hora.
    home = all_matches.loc[:, ["date", "home_team"]].rename(columns={"home_team": "team"})
    away = all_matches.loc[:, ["date", "away_team"]].rename(columns={"away_team": "team"})
    if pd.concat([home, away]).duplicated(["date", "team"]).any():
        raise DataQualityError("Un equipo aparece en dos partidos con misma hora de inicio")

    numeric = BASIC_SOURCE + ADVANCED_SOURCE + ODDS
    for col in numeric:
        all_matches[col] = pd.to_numeric(all_matches[col], errors="coerce")
        values = all_matches[col].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise DataQualityError(f"{col}: ausencias o valores no finitos; no se imputan datos")
        if (values < 0).any():
            raise DataQualityError(f"{col}: valores negativos")
    if (all_matches.loc[:, ODDS] <= 1).any().any():
        raise DataQualityError("Cuotas B365 <= 1: revisar las fuentes")
    for s, sh in (("home_sot", "home_shots"), ("away_sot", "away_shots")):
        if (all_matches[s] > all_matches[sh]).any():
            raise DataQualityError(f"{s} > {sh}: revisar los tiros")

    all_matches.sort_values(["date", "match_id"], kind="stable", inplace=True)
    all_matches.reset_index(drop=True, inplace=True)
    # Comprobamos el orden de las temporadas.
    if any(
        all_matches.loc[all_matches.season_mapped.eq(a), "date"].max()
        >= all_matches.loc[all_matches.season_mapped.eq(b), "date"].min()
        for a, b in zip(SEASONS[:-1], SEASONS[1:])
    ):
        raise DataQualityError("Las fechas de las temporadas se solapan o están desordenadas")
    return all_matches, sources


def perspective(row: pd.Series, side: str) -> dict[str, float]:
    """Obtiene las estadísticas de un partido desde el punto de vista de un equipo."""
    other = "away" if side == "home" else "home"
    goals_for, goals_against = float(row[f"{side}_goals"]), float(row[f"{other}_goals"])
    points = 3.0 if goals_for > goals_against else (1.0 if goals_for == goals_against else 0.0)
    return {
        "goles_favor": goals_for,
        "goles_contra": goals_against,
        "puntos": points,
        "tiros_favor": float(row[f"{side}_shots"]),
        "tiros_contra": float(row[f"{other}_shots"]),
        "sot_favor": float(row[f"{side}_sot"]),
        "sot_contra": float(row[f"{other}_sot"]),
        "rojas_recibidas": float(row["HR" if side == "home" else "AR"]),
        "xg_favor": float(row[f"{side}_xg"]),
        "xg_contra": float(row[f"{other}_xg"]),
        "deep_favor": float(row[f"{side}_deep"]),
        "deep_contra": float(row[f"{other}_deep"]),
        "ppda_propio": float(row[f"{side}_ppda"]),
        "xpts_propios": float(row[f"{side}_xpts"]),
    }


def feature_names(extended: bool) -> list[str]:
    metrics = BASIC_METRICS + (ADVANCED_METRICS if extended else ())
    return [
        f"{prefix}_{metric}"
        for prefix in ("local", "visitante")
        for metric in (*metrics, "partidos_previos")
    ] + list(ODDS)


def summarize(history: list[tuple[pd.Timestamp, dict]], asof: pd.Timestamp,
              xi: float, extended: bool, prefix: str) -> dict[str, float]:
    """Calcula las medias ponderadas de los partidos anteriores."""
    if not history:
        raise DataQualityError("Historial vacío; el partido debería excluirse")
    past_dates = [ts for ts, _ in history]
    if not all(ts < asof for ts in past_dates):
        raise DataQualityError("FUGA TEMPORAL: historial con fecha >= inicio del partido")
    days = np.asarray([(asof - ts).total_seconds() / 86400.0 for ts in past_dates], dtype=float)
    # Restamos el mayor exponente para evitar problemas numéricos.
    logw = -xi * days
    w = np.exp(logw - logw.max())
    w /= w.sum()
    metrics = BASIC_METRICS + (ADVANCED_METRICS if extended else ())
    result = {f"{prefix}_{m}": float(np.dot(w, [values[m] for _, values in history])) for m in metrics}
    result[f"{prefix}_partidos_previos"] = int(len(history))
    return result


def build_features(all_matches: pd.DataFrame, *, xi: float = 0.0018,
                   extended: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Genera las mismas entradas para los modelos G y X.
    Los resultados de test solo se usan para actualizar los historiales de partidos posteriores."""
    if not np.isfinite(xi) or xi < 0:
        raise ValueError("xi debe ser no negativo y finito")
    hist: dict[str, list[tuple[pd.Timestamp, dict]]] = defaultdict(list)
    trainval_rows, test_rows, excluded = [], [], []
    # Actualizamos los historiales después de procesar los partidos de la misma hora.
    for kickoff, group in all_matches.groupby("date", sort=True):
        to_update: list[pd.Series] = []
        for _, row in group.iterrows():
            ht, at = str(row.home_team), str(row.away_team)
            if not hist[ht] or not hist[at]:
                excluded.append({
                    "season": str(row.season_mapped),
                    "match_id": str(row.match_id),
                    "reason": "sin_historial_local" if not hist[ht]
                    else "sin_historial_visitante",
                })
            else:
                values = {
                    "match_id": row.match_id,
                    "date": kickoff.isoformat(),
                    "season_mapped": row.season_mapped,
                    "home_team": ht,
                    "away_team": at,
                }
                values.update(summarize(hist[ht], kickoff, xi, extended, "local"))
                values.update(summarize(hist[at], kickoff, xi, extended, "visitante"))
                for odd in ODDS:
                    values[odd] = float(row[odd])
                if row.season_mapped == TEST:
                    # El CSV de test solo contiene las entradas, no los resultados que queremos predecir.
                    test_rows.append(values)
                else:
                    values.update({
                        "y_G_local": float(row.home_goals),
                        "y_G_visitante": float(row.away_goals),
                        "y_X_local": float(row.home_xg),
                        "y_X_visitante": float(row.away_xg),
                        "split": "train" if row.season_mapped in TRAIN else "valid",
                    })
                    trainval_rows.append(values)
            to_update.append(row)
        for row in to_update:
            hist[str(row.home_team)].append((kickoff, perspective(row, "home")))
            hist[str(row.away_team)].append((kickoff, perspective(row, "away")))

    common = ["match_id", "date", "season_mapped", "home_team", "away_team"]
    feature_cols = feature_names(extended)
    ycols = ["y_G_local", "y_G_visitante", "y_X_local", "y_X_visitante"]
    trainval = pd.DataFrame(trainval_rows, columns=common + feature_cols + ycols + ["split"])
    test = pd.DataFrame(test_rows, columns=common + feature_cols)
    if trainval.loc[:, feature_cols].isna().any().any() or test.loc[:, feature_cols].isna().any().any():
        raise DataQualityError("Se han generado entradas predictivas ausentes")
    # Comprobamos que el test no contenga etiquetas ni columnas repetidas.
    if not test.columns.is_unique or any(c in test.columns for c in ycols):
        raise AssertionError("El fichero test contiene etiquetas o columnas duplicadas")
    return trainval, test, excluded


def main() -> None:
    p = argparse.ArgumentParser(description="Generar features históricas ANTES de cada partido")
    p.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--test-file", type=Path, required=True,
                   help="Ruta explícita al CSV completo 2025/26 (sin sobrescribir el viejo)")
    p.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--xi", type=float, default=0.0018,
                   help="Decaimiento exponencial por día (solo ajuste con VALIDACIÓN)")
    args = p.parse_args()
    if args.xi < 0 or not np.isfinite(args.xi):
        p.error("--xi debe ser >= 0 y finito")
    df, source_manifest = read_inputs(args.input_dir, args.test_file)

    outputs = {}
    first_exclusions = None
    for extended, code in ((False, "A"), (True, "B")):
        trainval, test, excluded = build_features(df, xi=args.xi, extended=extended)
        if first_exclusions is not None and first_exclusions != excluded:
            raise AssertionError("Las exclusiones A y B deben ser idénticas")
        first_exclusions = excluded
        outputs[code] = {"trainval": trainval, "test": test}

    # Guardamos los datos después de las comprobaciones.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for code, sets in outputs.items():
        for split_name, result in sets.items():
            path = args.output_dir / f"features_{split_name}_{code}.csv"
            result.to_csv(path, index=False, float_format="%.12g")
            summary[f"{split_name}_{code}"] = {"file": str(path), "rows": len(result)}

    # Guardamos un resumen de los archivos y de los partidos excluidos.
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "historial_ponderado_exponencial_estrictamente_prepartido",
        "xi_per_day": args.xi,
        "time_assumption": "CSV date = UTC sin sufijo, no se reconvierte",
        "season_split": {"train": sorted(TRAIN), "valid": VALID, "test": TEST},
        "input_files": source_manifest,
        "feature_columns_A": feature_names(False),
        "feature_columns_B": feature_names(True),
        "outputs": summary,
        "excluded_no_history_counts": {
            s: sum(x["season"] == s for x in first_exclusions or []) for s in SEASONS
        },
        "test_labels_exported": False,
        "warning": "Las comprobaciones de integridad no acreditan el origen de los datos",
    }
    (args.output_dir / "features_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Features generadas (sin entrenar modelos):")
    for k, x in summary.items():
        print(f"  {k}: {x['rows']} filas -> {x['file']}")
    print("Exclusiones por historial:", manifest["excluded_no_history_counts"])
    print("Test: solo metadatos y entradas X; etiquetas no exportadas.")
    print("Comprobaciones de generación completadas.")


if __name__ == "__main__":
    main()
