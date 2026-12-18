"""Entrena los Random Forest G y X y calcula las probabilidades y métricas de validación."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skellam
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
OBJETIVOS = {"G": ["y_G_local", "y_G_visitante"], "X": ["y_X_local", "y_X_visitante"]}
NO_ENTRADAS = ["match_id", "date", "season_mapped", "home_team", "away_team", "split",
               "local_partidos_previos", "visitante_partidos_previos"] + OBJETIVOS["G"] + OBJETIVOS["X"]
CUOTAS = ["B365H", "B365D", "B365A"]


@lru_cache(maxsize=None)
def cargar_datos(conjunto, con_cuotas=True):
    """Carga entrenamiento, validación y las columnas que usaremos como entradas."""
    df = pd.read_csv(DATA_DIR / f"features_trainval_{conjunto}.csv")
    fuera = NO_ENTRADAS + ([] if con_cuotas else CUOTAS)
    columnas = [c for c in df.columns if c not in fuera]
    return df[df.split == "train"], df[df.split == "valid"], columnas


def resultado_real(frame):
    """0 = gana local, 1 = empate, 2 = gana visitante."""
    return np.sign(frame.y_G_visitante - frame.y_G_local).to_numpy() + 1


def poisson_1x2(pred):
    """Calcula P(1), P(X) y P(2) con la distribución Skellam, a partir de las dos medias."""
    pred = np.maximum(np.asarray(pred, dtype=float), 1e-6)   # Skellam requiere medias positivas
    local, visitante = pred[:, 0], pred[:, 1]
    probs = np.column_stack([skellam.sf(0, local, visitante),     # resta > 0
                             skellam.pmf(0, local, visitante),    # resta = 0
                             skellam.cdf(-1, local, visitante)])  # resta < 0
    return probs / probs.sum(axis=1, keepdims=True)


def predecir(hiperparametros, objetivo, conjunto, semilla=42, con_cuotas=True):
    """Entrena el modelo y devuelve las predicciones, las probabilidades y los resultados reales de validación."""
    train, valid, columnas = cargar_datos(conjunto, con_cuotas)
    rf = RandomForestRegressor(**hiperparametros, random_state=semilla, n_jobs=-1)
    rf.fit(train[columnas], train[OBJETIVOS[objetivo]])
    goles = rf.predict(valid[columnas])
    return goles, poisson_1x2(goles), resultado_real(valid)


def metricas(real, probs):
    elegido = probs.argmax(axis=1)
    return {"log_loss": log_loss(real, probs, labels=[0, 1, 2]),
            "accuracy": accuracy_score(real, elegido),
            "f1_macro": f1_score(real, elegido, labels=[0, 1, 2], average="macro")}


def fitness_logloss(hiperparametros, objetivo, conjunto, semilla=42, con_cuotas=True):
    """Devuelve el log-loss que minimizan AG, PSO y Random Search."""
    _, probs, real = predecir(hiperparametros, objetivo, conjunto, semilla, con_cuotas)
    return log_loss(real, probs, labels=[0, 1, 2])
