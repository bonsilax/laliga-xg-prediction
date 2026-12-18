"""O1: pruebas del adaptador con fitness simulado, sin usar los CSV ni test."""
import unittest

from src.fitness import EvaluadorO1


class EvaluadorO1Tests(unittest.TestCase):
    def test_solo_g_y_x(self):
        with self.assertRaises(ValueError):
            EvaluadorO1("TEST", funcion_fitness=lambda *a, **kw: 0.5)

    def test_contexto_fijo_de_validacion(self):
        recibidas = []

        def falso(config, **kw):
            recibidas.append((config, kw))
            return 0.93

        e = EvaluadorO1("G", funcion_fitness=falso)
        self.assertAlmostEqual(e.evaluar([0.5, 0.5, 0.5, 0.5]), 0.93)
        self.assertEqual(len(recibidas), 1)
        config, kw = recibidas[0]
        self.assertEqual(kw, dict(objetivo="G", conjunto="A", semilla=42, con_cuotas=True))
        self.assertEqual(config, dict(n_estimators=140, max_depth=10,
                                      min_samples_leaf=7, max_features=0.65))

    def test_cache_y_presupuesto(self):
        llamadas = []

        def falso(config, **kw):
            llamadas.append(config)
            return 0.99

        e = EvaluadorO1("X", presupuesto=1, funcion_fitness=falso)
        v = [0.25, 0.5, 0.75, 0.25]
        self.assertEqual(e.evaluar(v), e.evaluar(v))
        self.assertEqual(e.evaluaciones, 1)
        self.assertEqual(e.repetidas, 1)
        self.assertEqual(len(llamadas), 1)
        with self.assertRaises(RuntimeError):
            e.evaluar([0.8, 0.5, 0.75, 0.25])

    def test_configuracion_compartida_g_x_sin_mezclar_cache(self):
        recibidas = []

        def falso(config, **kw):
            recibidas.append((config.copy(), kw["objetivo"]))
            return 1.0 if kw["objetivo"] == "G" else 2.0

        g = EvaluadorO1("G", funcion_fitness=falso)
        x = EvaluadorO1("X", funcion_fitness=falso)
        v = (0.2, 0.3, 0.4, 0.5)
        self.assertEqual(g.evaluar(v), 1.0)
        self.assertEqual(x.evaluar(v), 2.0)
        self.assertEqual(recibidas[0][0], recibidas[1][0])
        self.assertEqual((g.evaluaciones, x.evaluaciones), (1, 1))

    def test_rechaza_vector_invalido_o_fitness_no_finito(self):
        e = EvaluadorO1("G", funcion_fitness=lambda *a, **kw: float("nan"))
        with self.assertRaises(ValueError):
            e.evaluar((1.1, 0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            e.evaluar((0.1, 0.5, 0.5, 0.5))
        self.assertEqual(e.evaluaciones, 0)


if __name__ == "__main__":
    unittest.main()
