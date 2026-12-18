"""Pruebas de M2-M4 (datos sintéticos, jamás etiquetas del test real)."""
import unittest

import numpy as np
import pandas as pd

from src.features import build_features, feature_names, summarize, perspective


def partido(mid, date, season, home, away, hg, ag, *, hshot=10, ashot=6,
            hsot=4, asot=2, hxg=1.4, axg=0.8, hr=0, ar=0):
    return dict(
        match_id=mid, date=pd.Timestamp(date, tz="UTC"), season_mapped=season,
        home_team=home, away_team=away, home_goals=hg, away_goals=ag,
        home_shots=hshot, away_shots=ashot, home_sot=hsot, away_sot=asot,
        home_xg=hxg, away_xg=axg, home_deep=4, away_deep=2,
        home_ppda=9.0, away_ppda=12.0, home_xpts=2.0, away_xpts=0.8,
        HR=hr, AR=ar, B365H=2.0, B365D=3.0, B365A=4.0,
    )


class TestFeatures(unittest.TestCase):
    def setUp(self):
        # A y B debutan; C aparece más tarde; algunos partidos cruzan temporada.
        self.rows = pd.DataFrame([
            partido(1, "2021-08-01", "2021-22", "A", "B", 2, 0, hshot=12, ashot=5, hr=1),
            partido(2, "2021-08-08", "2021-22", "B", "A", 1, 1, hshot=10, ashot=8),
            partido(3, "2022-08-01", "2022-23", "A", "B", 0, 1, hshot=7, ashot=12),
            partido(4, "2024-09-01", "2024-25", "B", "C", 1, 2),
            partido(5, "2024-09-08", "2024-25", "A", "C", 3, 2),
            partido(6, "2025-08-01", "2025-26", "A", "B", 0, 0),
            partido(7, "2025-08-08", "2025-26", "A", "B", 1, 2),
        ])

    def test_first_match_only_feeds_history(self):
        tv, test, excluded = build_features(self.rows)
        self.assertEqual([int(v["match_id"]) for v in excluded], [1, 4])
        self.assertNotIn(1, tv.match_id.tolist())
        second = tv[tv.match_id.eq(2)].iloc[0]
        self.assertEqual(second["local_goles_favor"], 0)
        self.assertEqual(second["visitante_goles_favor"], 2)
        self.assertEqual(second["local_goles_contra"], 2)
        self.assertEqual(second["local_partidos_previos"], 1)
        self.assertEqual(second["local_rojas_recibidas"], 0)
        self.assertEqual(second["visitante_rojas_recibidas"], 1)

    def test_no_season_reset(self):
        tv, _, _ = build_features(self.rows)
        next_season = tv[tv.match_id.eq(3)].iloc[0]
        self.assertEqual(next_season.local_partidos_previos, 2)
        self.assertEqual(next_season.visitante_partidos_previos, 2)

    def test_weighted_mean_manual(self):
        d1 = pd.Timestamp("2021-01-01", tz="UTC")
        d2 = pd.Timestamp("2021-01-08", tz="UTC")
        target = pd.Timestamp("2021-01-15", tz="UTC")
        v1 = {k: 0.0 for k in ["goles_favor","goles_contra","puntos","tiros_favor","tiros_contra","sot_favor","sot_contra","rojas_recibidas","xg_favor","xg_contra","deep_favor","deep_contra","ppda_propio","xpts_propios"]}
        v2 = dict(v1)
        v1["goles_favor"] = 1.0
        v2["goles_favor"] = 3.0
        r = summarize([(d1, v1), (d2, v2)], target, 0.0018, True, "local")
        w1, w2 = np.exp(-0.0018 * 14), np.exp(-0.0018 * 7)
        self.assertAlmostEqual(r["local_goles_favor"], (w1+3*w2)/(w1+w2))

    def test_current_and_future_changes_do_not_affect_current_X(self):
        orig_tv, orig_test, _ = build_features(self.rows)
        edited = self.rows.copy()
        edited.loc[edited.match_id.eq(6), ["home_goals", "away_goals", "home_xg", "away_xg", "home_shots", "away_shots", "HR", "AR"]] = [8, 4, 5.8, 4.1, 30, 20, 3, 2]
        edited_tv, edited_test, _ = build_features(edited)
        self.assertTrue(orig_tv.equals(edited_tv))
        fcols = feature_names(True)
        self.assertTrue(orig_test.loc[orig_test.match_id.eq(6), fcols].reset_index(drop=True).equals(
            edited_test.loc[edited_test.match_id.eq(6), fcols].reset_index(drop=True)
        ))
        # Es correcto que el siguiente encuentro SÍ cambie: ya tiene información nueva.
        self.assertFalse(orig_test.loc[orig_test.match_id.eq(7), fcols].reset_index(drop=True).equals(
            edited_test.loc[edited_test.match_id.eq(7), fcols].reset_index(drop=True)
        ))

    def test_same_kickoff_does_not_leak(self):
        # Un equipo no puede jugar dos encuentros al mismo instante en read_inputs;
        # para probar el algoritmo, ambos equipos del partido previo ya tienen historial.
        extra = pd.DataFrame([
            partido(11, "2021-08-01", "2021-22", "C", "D", 1, 0),
            partido(12, "2021-08-08", "2021-22", "A", "C", 4, 0),
            partido(13, "2021-08-08", "2021-22", "B", "D", 2, 0),
        ])
        source = pd.concat([self.rows.loc[self.rows.match_id.eq(1)], extra], ignore_index=True)
        tv1, _, _ = build_features(source)
        edited = source.copy()
        edited.loc[edited.match_id.eq(12), "home_goals"] = 40
        tv2, _, _ = build_features(edited)
        fcols = feature_names(True)
        row1 = tv1.loc[tv1.match_id.eq(13), fcols].reset_index(drop=True)
        row2 = tv2.loc[tv2.match_id.eq(13), fcols].reset_index(drop=True)
        pd.testing.assert_frame_equal(row1, row2)

    def test_test_has_no_labels(self):
        tv, test, _ = build_features(self.rows)
        self.assertTrue({"y_G_local", "y_G_visitante", "y_X_local", "y_X_visitante"}.issubset(tv.columns))
        self.assertFalse({"y_G_local", "y_G_visitante", "y_X_local", "y_X_visitante", "home_goals", "away_goals", "home_xg", "away_xg"} & set(test.columns))
        self.assertEqual(feature_names(True), [c for c in tv.columns if c in feature_names(True)])
        self.assertEqual(feature_names(True), [c for c in test.columns if c in feature_names(True)])

    def test_basic_and_advanced_have_same_rows(self):
        a, at, ae = build_features(self.rows, extended=False)
        b, bt, be = build_features(self.rows, extended=True)
        self.assertEqual(a.match_id.tolist(), b.match_id.tolist())
        self.assertEqual(at.match_id.tolist(), bt.match_id.tolist())
        self.assertEqual(ae, be)
        self.assertEqual(len(feature_names(False)), 21)
        self.assertEqual(len(feature_names(True)), 33)

    def test_orientation_points_from_home_and_away(self):
        row = pd.Series(partido(50, "2024-01-01", "2023-24", "A", "B", 0, 2, hr=0, ar=1))
        local, away = perspective(row, "home"), perspective(row, "away")
        self.assertEqual(local["puntos"], 0)
        self.assertEqual(away["puntos"], 3)
        self.assertEqual(away["goles_favor"], 2)
        self.assertEqual(away["rojas_recibidas"], 1)


if __name__ == "__main__":
    unittest.main()
