"""Pruebas B4 de la conversión Poisson común; no requieren CSV privados.

Ejecutar desde la raíz:
  python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
from scipy.stats import poisson

from src.modelo_rf import poisson_1x2


class PoissonB4Tests(unittest.TestCase):
    def test_probabilidades_validas(self):
        tasas = np.random.default_rng(0).uniform(0, 5, size=(500, 2))
        p = poisson_1x2(tasas)
        self.assertEqual(p.shape, (500, 3))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)

    def test_tasas_simetricas_y_ordenadas(self):
        p = poisson_1x2([[1.3, 1.3], [2.5, 0.8]])
        self.assertAlmostEqual(p[0, 0], p[0, 2], places=12)   # mismas tasas: P(1) = P(2)
        self.assertGreater(p[1, 0], p[1, 2])                    # local más fuerte: P(1) > P(2)

    def test_tasas_cero_y_negativas(self):
        p = poisson_1x2([[0.0, 0.0], [-0.2, 1.5], [1.5, 0.0]])
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(p[0, 1], 1.0, places=5)          # 0-0 seguro: empate
        self.assertAlmostEqual(p[1, 0], 0.0, places=5)          # local sin goles no puede ganar
        self.assertAlmostEqual(p[2, 2], 0.0, places=5)          # visitante sin goles no puede ganar

    def test_coincide_con_suma_de_marcadores(self):
        tasas = np.array([[1.45, 1.10], [0.6, 2.9], [3.8, 0.4]])
        goles = np.arange(40)
        for (a, b), fila in zip(tasas, poisson_1x2(tasas)):
            m = np.outer(poisson.pmf(goles, a), poisson.pmf(goles, b))
            esperado = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]
            np.testing.assert_allclose(fila, esperado, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
