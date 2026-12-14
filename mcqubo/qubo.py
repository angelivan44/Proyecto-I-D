"""Módulo 2a. Formulación: instancia de despacho y su QUBO comprimido por momentos."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ingesta import Momentos


@dataclass(frozen=True)
class Instancia:
    """Despacho de G generadores con K bits por potencia (n = G*K variables binarias)."""

    p_max: np.ndarray     # MW, por generador
    costo: np.ndarray     # $/MWh, por generador
    k: int                # bits por generador
    demanda: float        # MW
    penalizacion: float   # lambda, $/MW^2

    @property
    def g(self) -> int:
        return int(self.p_max.size)

    @property
    def n(self) -> int:
        return self.g * self.k

    def pesos(self) -> np.ndarray:
        """w[i]: MW que aporta el bit i. Codificación binaria: P_g = p_max * sum(2^k x)/(2^K-1)."""
        base = 2.0 ** np.arange(self.k) / (2 ** self.k - 1)
        return np.outer(self.p_max, base).ravel()

    def costo_por_bit(self) -> np.ndarray:
        return np.repeat(self.costo, self.k) * self.pesos()

    def potencias(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) * self.pesos()).reshape(self.g, self.k).sum(axis=1)


def caso_pa1() -> Instancia:
    """Caso de 6 qubits de los productos 1 a 3. Óptimo conocido: (60, 20, 0) MW, 2300 $/h."""
    return Instancia(p_max=np.array([60.0, 60.0, 30.0]), costo=np.array([20.0, 35.0, 60.0]),
                     k=2, demanda=100.0, penalizacion=2.0)


def instancia_aleatoria(g: int, k: int, semilla: int) -> Instancia:
    """Instancia sintética reproducible. p_max es múltiplo de (2^K - 1) para que los niveles sean MW enteros."""
    rng = np.random.default_rng(semilla)
    niveles = 2 ** k - 1
    p_max = niveles * rng.integers(2, 9, size=g).astype(float)
    costo = np.round(rng.uniform(15.0, 70.0, size=g), 1)
    demanda = float(np.round(0.6 * p_max.sum()))
    return Instancia(p_max=p_max, costo=costo, k=k, demanda=demanda, penalizacion=2.0)


def construir(inst: Instancia, mom: Momentos) -> tuple[np.ndarray, float]:
    """Devuelve (Q, constante) con f(x) = x^T Q x + constante. Q es n x n y no depende de S.

    f(x) = a.x + lambda * (m2 - 2 (D - mu) w.x + (w.x)^2), usando x_i^2 = x_i en la diagonal.
    """
    w = inst.pesos()
    lam = inst.penalizacion
    q = lam * np.outer(w, w)
    np.fill_diagonal(q, inst.costo_por_bit() + lam * (w * w - 2.0 * (inst.demanda - mom.media) * w))
    return q, lam * mom.segundo


def energia(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """x^T Q x para un estado (n,) o un lote (m, n)."""
    x = np.asarray(x, dtype=float)
    return np.einsum("...i,ij,...j->...", x, q, x)


def costo_directo(inst: Instancia, r: np.ndarray, pi: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Costo esperado calculado escenario por escenario, sin usar Q. Referencia para verificar."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    total = x @ inst.pesos()
    generacion = x @ inst.costo_por_bit()
    desbalance = (inst.demanda - r[None, :] - total[:, None]) ** 2
    return generacion + inst.penalizacion * (desbalance @ pi)


def qubits_forma_extensiva(n: int, s: int, k_r: int = 4) -> int:
    """Qubits de una formulación con una variable de recurso de k_r bits por escenario."""
    return n + s * k_r
