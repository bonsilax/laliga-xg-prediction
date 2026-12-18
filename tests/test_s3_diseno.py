"""S3: pruebas con una función fitness ficticia; no entrenan RF ni leen test."""
import random
import unittest

from src.espacio_busqueda import (
    PARAMETROS, POBLACION, PRESUPUESTO_FITNESS, SEMILLA_RF,
    SEMILLAS_BUSQUEDA, PresupuestoEvaluaciones, clave_config, decodificar,
)


class S3DisenoTests(unittest.TestCase):
    def test_extremos_y_tipos(self):
        self.assertEqual(decodificar((0, 0, 0, 0)), dict(zip(PARAMETROS, (60, 3, 1, 0.3))))
        self.assertEqual(decodificar((1, 1, 1, 1)), dict(zip(PARAMETROS, (220, 16, 12, 1.0))))

    def test_limites_y_decodificacion_determinista(self):
        r = random.Random(42)
        for _ in range(500):
            x = [r.random() for _ in range(4)]
            p = decodificar(x)
            self.assertEqual(p, decodificar(x))
            self.assertTrue(60 <= p['n_estimators'] <= 220)
            self.assertTrue(3 <= p['max_depth'] <= 16)
            self.assertTrue(1 <= p['min_samples_leaf'] <= 12)
            self.assertTrue(0.3 <= p['max_features'] <= 1.0)
            self.assertIsInstance(p['n_estimators'], int)
            self.assertIsInstance(p['max_depth'], int)
            self.assertIsInstance(p['min_samples_leaf'], int)

    def test_rechaza_vectores_invalidos(self):
        for x in [(0, 0, 0), (-0.01, 0, 0, 0), (0, 0, 0, 1.01), (0, float('nan'), 0, 0)]:
            with self.assertRaises(ValueError):
                decodificar(x)

    def test_cache_no_gasta_y_limite_se_aplica(self):
        llamadas = []
        def falso_fitness(p):
            llamadas.append(clave_config(p))
            return abs(p['n_estimators'] - 120) + 0.01 * p['max_depth']
        b = PresupuestoEvaluaciones(falso_fitness, presupuesto=2)
        uno = decodificar((0.2, 0.4, 0.6, 0.8))
        dos = decodificar((0.3, 0.4, 0.6, 0.8))
        self.assertEqual(b.evaluar(uno), b.evaluar(uno))
        self.assertEqual(b.evaluaciones, 1)
        self.assertEqual(b.repetidas, 1)
        b.evaluar(dos)
        self.assertEqual(len(llamadas), 2)
        with self.assertRaises(RuntimeError):
            b.evaluar(decodificar((0.5, 0.4, 0.6, 0.8)))

    def test_presupuesto_y_semillas_fijos(self):
        self.assertEqual(PRESUPUESTO_FITNESS, 48)
        self.assertEqual(POBLACION, 8)
        self.assertEqual(SEMILLAS_BUSQUEDA, (42, 123, 2026))
        self.assertEqual(SEMILLA_RF, 42)
        self.assertEqual(3 * 2 * 3 * PRESUPUESTO_FITNESS, 864)


if __name__ == '__main__':
    unittest.main()
