"""Función de fitness común para los tres métodos de búsqueda, usando solo validación."""
from src.espacio_busqueda import (
    PRESUPUESTO_FITNESS, SEMILLA_RF, PresupuestoEvaluaciones, decodificar,
)
from src.modelo_rf import fitness_logloss


class EvaluadorO1:
    """Evalúa un objetivo (G o X) por ejecución y guarda los fitness ya calculados."""

    def __init__(self, objetivo, presupuesto=PRESUPUESTO_FITNESS, funcion_fitness=None):
        if objetivo not in ("G", "X"):
            raise ValueError("El objetivo debe ser 'G' o 'X'")
        self.objetivo = objetivo
        if funcion_fitness is None:
            funcion_fitness = fitness_logloss

        def evaluar_rf(config):
            return funcion_fitness(config, objetivo=objetivo, conjunto="A",
                                   semilla=SEMILLA_RF, con_cuotas=True)

        self._contador = PresupuestoEvaluaciones(evaluar_rf, presupuesto=presupuesto)

    def evaluar(self, vector):
        """Convierte el vector en hiperparámetros y devuelve su log-loss en validación."""
        return self._contador.evaluar(decodificar(vector))
    
    @property
    def evaluaciones(self):
        return self._contador.evaluaciones

    @property
    def repetidas(self):
        return self._contador.repetidas
