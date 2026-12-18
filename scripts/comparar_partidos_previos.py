r"""Ablación pretest de 'partidos_previos' en dos RF multisalida de LaLiga.

No modifica variables ni lee los CSV de 2025/26. Usa solo las matrices
preparadas de entrenamiento (2021/22-2023/24) y validación (2024/25).

Colocar en scripts/comparar_partidos_previos.py y ejecutar desde la raíz:
    .\.venv\Scripts\python.exe scripts\comparar_partidos_previos.py

Salida: results/ablacion_partidos_previos_validacion.csv
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skellam
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed"
OUTPUT = ROOT / "results" / "ablacion_partidos_previos_validacion.csv"
META = ["match_id", "date", "season_mapped", "home_team", "away_team", "split"]
TARGETS = ["y_G_local", "y_G_visitante", "y_X_local", "y_X_visitante"]
COUNTS = ["local_partidos_previos", "visitante_partidos_previos"]
SEED = 42
# Configuración de prueba (NO es la configuración optimizada ni definitiva).
RF_PARAMS = dict(n_estimators=100, random_state=SEED, n_jobs=-1)


def get_data(name: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    path = INPUT / f"features_trainval_{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Falta {path}. Ejecuta antes M1-M4.")
    df = pd.read_csv(path)
    if df.columns.duplicated().any() or not set(META + TARGETS + COUNTS).issubset(df.columns):
        raise ValueError(f"Falta alguna columna obligatoria o hay duplicados: {path}")
    if not df["split"].isin(["train", "valid"]).all():
        raise ValueError("Particiones no permitidas: solo train y valid")
    train = df.loc[df.split.eq("train")].copy()
    valid = df.loc[df.split.eq("valid")].copy()
    if len(train) != 1126 or len(valid) != 379:
        raise ValueError(f"Tamaños inesperados: train={len(train)}, valid={len(valid)}")
    if not train.season_mapped.isin(["2021-22", "2022-23", "2023-24"]).all():
        raise ValueError("Temporadas incorrectas de entrenamiento")
    if not valid.season_mapped.eq("2024-25").all():
        raise ValueError("Temporada incorrecta de validación")
    cols = [c for c in df.columns if c not in META + TARGETS]
    expected = 21 if name == "A" else 33
    if len(cols) != expected:
        raise ValueError(f"Esperadas {expected} entradas en {name}, hay {len(cols)}")
    if df[cols + TARGETS].isna().any().any() or not np.isfinite(df[cols + TARGETS].to_numpy(dtype=float)).all():
        raise ValueError("Hay valores ausentes o no finitos en entradas u objetivos")
    if (df[TARGETS] < 0).any().any():
        raise ValueError("Objetivos de goles o xG negativos")
    return train, valid, cols


def result_classes(frame: pd.DataFrame) -> np.ndarray:
    a = frame["y_G_local"].to_numpy(dtype=float)
    b = frame["y_G_visitante"].to_numpy(dtype=float)
    # Orden fijo: 0=local, 1=empate, 2=visitante.
    return np.where(a > b, 0, np.where(a == b, 1, 2))


def poisson_1x2(pred: np.ndarray) -> np.ndarray:
    """Probabilidades 1/X/2 mediante dos Poisson independientes."""
    rates = np.maximum(np.asarray(pred, dtype=float), 1e-6)
    if rates.ndim != 2 or rates.shape[1] != 2 or not np.isfinite(rates).all():
        raise ValueError("Predicciones inválidas de goles/xG")
    local, away = rates[:, 0], rates[:, 1]
    p1 = 1.0 - skellam.cdf(0, local, away)
    px = skellam.pmf(0, local, away)
    p2 = skellam.cdf(-1, local, away)
    probs = np.column_stack([p1, px, p2])
    if not np.isfinite(probs).all() or (probs < -1e-8).any():
        raise ValueError("Poisson produjo probabilidades inválidas")
    probs = np.clip(probs, 0, 1)
    probs /= probs.sum(axis=1, keepdims=True)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError("Probabilidades no normalizadas")
    return probs


def run() -> None:
    datasets = {name: get_data(name) for name in ("A", "B")}
    for part in (0, 1):
        left = datasets["A"][part][META + TARGETS].reset_index(drop=True)
        right = datasets["B"][part][META + TARGETS].reset_index(drop=True)
        if not left.equals(right):
            raise ValueError("A y B no tienen exactamente los mismos partidos, etiquetas u orden")

    records = []
    for name, (train, valid, cols) in datasets.items():
        truth = result_classes(valid)
        for goal, targets in (("G", TARGETS[:2]), ("X", TARGETS[2:])):
            for version, used_cols in (
                ("completa", cols),
                ("sin_partidos_previos", [c for c in cols if c not in COUNTS]),
            ):
                if len(cols) - len(used_cols) not in (0, 2):
                    raise AssertionError("Se debe excluir exactamente un recuento por equipo")
                model = RandomForestRegressor(**RF_PARAMS)
                model.fit(train[used_cols], train[targets])
                probs = poisson_1x2(model.predict(valid[used_cols]))
                choices = probs.argmax(axis=1)
                records.append({
                    "conjunto": name,
                    "modelo": goal,
                    "version": version,
                    "n_entradas": len(used_cols),
                    "n_train": len(train),
                    "n_valid": len(valid),
                    "log_loss": float(log_loss(truth, probs, labels=[0, 1, 2])),
                    "accuracy": float(accuracy_score(truth, choices)),
                    "f1_macro": float(f1_score(truth, choices, labels=[0, 1, 2], average="macro", zero_division=0)),
                    "semilla": SEED,
                    "n_estimators": RF_PARAMS["n_estimators"],
                })
                print(f"{name} - {goal} - {version}: log-loss={records[-1]['log_loss']:.5f}")

    out = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False, float_format="%.8g")
    print(f"\nResultados guardados en {OUTPUT.relative_to(ROOT)}")
    print("Delta = log-loss(sin recuentos) - log-loss(completa): NEGATIVO favorece quitarlos")
    for name in ("A", "B"):
        for goal in ("G", "X"):
            subset = out[(out.conjunto == name) & (out.modelo == goal)]
            full = float(subset.loc[subset.version.eq("completa"), "log_loss"].iloc[0])
            lean = float(subset.loc[subset.version.eq("sin_partidos_previos"), "log_loss"].iloc[0])
            print(f"  {name}-{goal}: {lean - full:+.5f}")
    print("\nSolo validación. Ningún modelo se ha seleccionado o evaluado con el test.")


if __name__ == "__main__":
    run()