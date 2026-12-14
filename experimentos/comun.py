"""Utilidades compartidas por los experimentos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcqubo import ingesta, qubo  # noqa: E402

CONFIG = json.loads((Path(__file__).resolve().parent.parent / "config" / "experimentos.json").read_text())


def caso(g: int, k: int, semilla: int, s: int | None = None):
    """Instancia, escenarios, momentos, Q y constante para (g, k, semilla). (3, 2) con semilla 0 es el caso del PA1."""
    inst = qubo.caso_pa1() if (g, k, semilla) == (3, 2, 0) else qubo.instancia_aleatoria(g, k, semilla)
    r, pi = ingesta.escenarios_sinteticos(s or CONFIG["escenarios"], 0.2 * inst.demanda, semilla)
    mom = ingesta.reducir(r, pi, inst.demanda)
    q, constante = qubo.construir(inst, mom)
    return inst, r, pi, mom, q, constante


def resumen(valores) -> dict:
    v = np.asarray(valores, dtype=float)
    finitos = v[np.isfinite(v)]
    return {"media": float(finitos.mean()) if finitos.size else float("inf"),
            "desv": float(finitos.std(ddof=1)) if finitos.size > 1 else 0.0,
            "mediana": float(np.median(v)), "n": int(v.size), "infinitos": int(v.size - finitos.size)}
