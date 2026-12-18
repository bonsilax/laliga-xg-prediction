"""Pruebas sintéticas de la puerta M5; no requieren CSV privados.

Ejecutar desde la raíz:
  python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.perfilar_modelado import (
    EXPECTED, META, TARGETS, MatrizNoValida, cargar_y_validar,
    clasificar_goles, resumir_particiones,
)


class PerfilM5Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.a = ["local_partidos_previos", "visitante_partidos_previos", "B365H", "B365D", "B365A"] + [f"basic_{i}" for i in range(16)]
        self.b = self.a + [f"advanced_{i}" for i in range(12)]
        self.frames = {}
        per_season = {}
        for season, (split, n) in EXPECTED.items():
            start = f"{season[:4]}-08-01"
            datetimes = pd.date_range(start, periods=n, freq="6h", tz="UTC")
            frame = pd.DataFrame({
                "match_id": [f"{season}-{i}" for i in range(n)],
                "date": [dt.isoformat() for dt in datetimes],
                "season_mapped": [season] * n,
                "home_team": ["ClubA"] * n,
                "away_team": ["ClubB"] * n,
            })
            for col in self.b:
                frame[col] = 1.0
            frame["B365H"] = 2.0
            frame["B365D"] = 3.0
            frame["B365A"] = 4.0
            frame["local_partidos_previos"] = np.arange(1, n+1)
            frame["visitante_partidos_previos"] = np.arange(1, n+1)
            if split != "test":
                frame["y_G_local"] = 1.0
                frame["y_G_visitante"] = 0.0
                frame["y_X_local"] = 1.25
                frame["y_X_visitante"] = 0.75
                frame["split"] = split
            per_season[season] = frame
        for c, cols in (("A", self.a), ("B", self.b)):
            for part, seasons in (("trainval", list(EXPECTED)[:4]), ("test", ["2025-26"])):
                suff = TARGETS + ["split"] if part == "trainval" else []
                df = pd.concat([per_season[s] for s in seasons], ignore_index=True)
                self.frames[f"{part}_{c}"] = df[META + cols + suff]
        manifest = {"feature_columns_A": self.a, "feature_columns_B": self.b,
                    "test_labels_exported": False, "xi_per_day": 0.0018,
                    "season_split": {"train": ["2021-22", "2022-23", "2023-24"],
                                     "valid": "2024-25", "test": "2025-26"},
                    "excluded_no_history_counts": {"2021-22":10, "2022-23":3,
                        "2023-24":1,"2024-25":1,"2025-26":1}}
        (self.d / "features_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.save()

    def save(self):
        for k, df in self.frames.items():
            df.to_csv(self.d / f"features_{k}.csv", index=False)

    def test_matrices_alineadas(self):
        matrices, manifest = cargar_y_validar(self.d)
        self.assertEqual(len(matrices["trainval_A"]), 1505)
        p = resumir_particiones(matrices, manifest)
        self.assertEqual(int(p[(p.modelo_features == "B") & (p.particion == "test")].iloc[0].filas_X), 379)

    def test_rechaza_etiquetas_test(self):
        self.frames["test_B"]["y_G_local"] = 2.0
        self.save()
        with self.assertRaises(MatrizNoValida):
            cargar_y_validar(self.d)

    def test_rechaza_nulos_X(self):
        self.frames["trainval_A"].loc[4, "B365H"] = np.nan
        self.save()
        with self.assertRaises(MatrizNoValida):
            cargar_y_validar(self.d)

    def test_rechaza_partidos_desalineados_A_B(self):
        df = self.frames["trainval_B"]
        self.frames["trainval_B"] = pd.concat([df.iloc[1:2], df.iloc[0:1], df.iloc[2:]], ignore_index=True)
        self.save()
        with self.assertRaises((AssertionError, MatrizNoValida)):
            cargar_y_validar(self.d)

    def test_rechaza_particion_incorrecta(self):
        self.frames["trainval_B"].loc[4,"split"] = "valid"
        self.save()
        with self.assertRaises(MatrizNoValida):
            cargar_y_validar(self.d)

    def test_rechaza_objetivos_corruptos(self):
        self.frames["trainval_B"].loc[0,"y_G_local"] = -1
        self.save()
        with self.assertRaises(MatrizNoValida):
            cargar_y_validar(self.d)

    def test_clases_1_x_2(self):
        df = pd.DataFrame({"y_G_local": [2,0,1],"y_G_visitante":[0,0,3]})
        self.assertEqual(clasificar_goles(df).tolist(), ["1", "X", "2"])


if __name__ == "__main__":
    unittest.main()
