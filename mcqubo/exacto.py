"""Módulo 2b. Referencias exactas: fuerza bruta y programación dinámica."""
from __future__ import annotations

import numpy as np

from .ingesta import Momentos
from .qubo import Instancia


def todos_los_estados(n: int) -> np.ndarray:
    """Matriz (2^n, n) con todos los estados; el bit i de la fila r es (r >> i) & 1."""
    if n > 24:
        raise ValueError("la enumeración se limita a n <= 24 (memoria)")
    indices = np.arange(2 ** n, dtype=np.uint32)
    return ((indices[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)


def energias(q: np.ndarray) -> np.ndarray:
    """Energía x^T Q x de los 2^n estados, por bloques para no agotar la memoria."""
    n = q.shape[0]
    if n > 24:
        raise ValueError("la enumeración se limita a n <= 24 (memoria)")
    salida = np.empty(2 ** n)
    bloque = 1 << 18
    desplazamientos = np.arange(n, dtype=np.uint32)
    for inicio in range(0, 2 ** n, bloque):
        idx = np.arange(inicio, min(inicio + bloque, 2 ** n), dtype=np.uint32)
        x = ((idx[:, None] >> desplazamientos) & 1).astype(np.float64)
        salida[inicio:inicio + idx.size] = np.einsum("ri,ij,rj->r", x, q, x)
    return salida


def fuerza_bruta(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Óptimo exacto por enumeración: O(n^2 2^n) en tiempo, O(2^n) en memoria."""
    e = energias(q)
    mejor = int(np.argmin(e))
    n = q.shape[0]
    x = ((mejor >> np.arange(n)) & 1).astype(np.int8)
    return x, float(e[mejor])


def programacion_dinamica(inst: Instancia, mom: Momentos) -> tuple[np.ndarray, float]:
    """Óptimo exacto en tiempo pseudo-polinomial O(G * 2^K * P_total).

    Vale porque, sin red, el desbalance depende solo de la generación total: para cada total T
    basta el despacho más barato que suma T (mochila), y luego se elige el mejor T.
    Requiere niveles de potencia enteros (p_max múltiplo de 2^K - 1).
    """
    niveles = 2 ** inst.k - 1
    paso = inst.p_max / niveles
    if not np.allclose(paso, np.round(paso)):
        raise ValueError("la programación dinámica necesita niveles de potencia enteros")
    paso = np.round(paso).astype(int)
    total_max = int(paso.sum() * niveles)
    inf = float("inf")
    mejor = np.full(total_max + 1, inf)
    mejor[0] = 0.0
    eleccion = np.zeros((inst.g, total_max + 1), dtype=np.int32)
    for g in range(inst.g):
        nuevo = np.full(total_max + 1, inf)
        for nivel in range(niveles + 1):
            mw = nivel * paso[g]
            candidato = np.full(total_max + 1, inf)
            candidato[mw:] = mejor[:total_max + 1 - mw] + inst.costo[g] * mw
            mejora = candidato < nuevo
            nuevo[mejora] = candidato[mejora]
            eleccion[g, mejora] = nivel
        mejor = nuevo
    totales = np.arange(total_max + 1, dtype=float)
    d = inst.demanda - mom.media
    objetivo = mejor + inst.penalizacion * (totales * totales - 2.0 * d * totales)
    t = int(np.argmin(objetivo))
    valor = float(objetivo[t])
    x = np.zeros(inst.n, dtype=np.int8)
    for g in range(inst.g - 1, -1, -1):
        nivel = int(eleccion[g, t])
        for bit in range(inst.k):
            x[g * inst.k + bit] = (nivel >> bit) & 1
        t -= nivel * paso[g]
    return x, valor
