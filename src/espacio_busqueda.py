"""Parámetros comunes de AG, PSO y Random Search y control de las evaluaciones."""
from math import floor, isfinite

PARAMETROS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
PRESUPUESTO_FITNESS = 48  # configuraciones RF distintas evaluadas por método, objetivo y ejecución
SEMILLAS_BUSQUEDA = (42, 123, 2026)
SEMILLA_RF = 42  # constante para dar el mismo fitness a una configuración en todos los métodos
POBLACION = 8
RF_BASE = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0}


def decodificar(x):
    """Convierte cuatro valores entre 0 y 1 en hiperparámetros del Random Forest.
    Los enteros se obtienen por intervalos y max_features se redondea a dos decimales."""
    if len(x) != 4 or any(not isfinite(float(v)) or not 0 <= float(v) <= 1 for v in x):
        raise ValueError("Se requiere un vector finito de 4 valores entre 0 y 1")
    a, b, c, d = (float(v) for v in x)
    return {
        "n_estimators": min(220, 60 + floor(a * 161)),
        "max_depth": min(16, 3 + floor(b * 14)),
        "min_samples_leaf": min(12, 1 + floor(c * 12)),
        "max_features": round(0.3 + d * 0.7, 2),
    }


def clave_config(config):
    """Devuelve los parámetros como una tupla para identificar configuraciones repetidas."""
    return tuple(config[p] for p in PARAMETROS)


class PresupuestoEvaluaciones:
    """Cuenta solo las configuraciones nuevas. Si una ya se ha probado, reutiliza su fitness."""
    def __init__(self, funcion_fitness, presupuesto=PRESUPUESTO_FITNESS):
        if presupuesto < 1:
            raise ValueError("El presupuesto debe ser positivo")
        self.funcion_fitness = funcion_fitness
        self.presupuesto = presupuesto
        self.cache = {}
        self.repetidas = 0

    @property
    def evaluaciones(self):
        return len(self.cache)

    def evaluar(self, config):
        clave = clave_config(config)
        if clave in self.cache:
            self.repetidas += 1
            return self.cache[clave]
        if self.evaluaciones >= self.presupuesto:
            raise RuntimeError("Presupuesto de evaluaciones agotado")
        valor = float(self.funcion_fitness(config))
        if not isfinite(valor):
            raise ValueError("La función fitness devolvió un valor no finito")
        self.cache[clave] = valor
        return valor
