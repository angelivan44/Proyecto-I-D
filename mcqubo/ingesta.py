"""Módulo 1. Ingesta y preprocesamiento: escenarios de generación solar y sus momentos."""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Momentos:
    """Lo único que el modelo necesita de los S escenarios."""

    media: float          # mu = E[R]
    segundo: float        # m2 = E[(D - R)^2]
    escenarios: int       # S, solo informativo


def escenarios_sinteticos(s: int, r_max: float, semilla: int) -> tuple[np.ndarray, np.ndarray]:
    """S escenarios equiprobables R_s = r_max * Beta(2, 3). No son datos medidos."""
    rng = np.random.default_rng(semilla)
    r = r_max * rng.beta(2.0, 3.0, size=s)
    pi = np.full(s, 1.0 / s)
    return r, pi


def leer_csv(ruta: str) -> tuple[np.ndarray, np.ndarray]:
    """Lee escenarios de un CSV con columnas `mw` y, opcional, `probabilidad`."""
    mw, prob = [], []
    with open(ruta, newline="", encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            mw.append(float(fila["mw"]))
            prob.append(float(fila.get("probabilidad") or 1.0))
    r = np.asarray(mw)
    pi = np.asarray(prob)
    if r.size == 0:
        raise ValueError("el archivo no tiene escenarios")
    if np.any(r < 0) or np.any(pi <= 0):
        raise ValueError("los MW no pueden ser negativos y las probabilidades deben ser positivas")
    return r, pi / pi.sum()


def reducir(r: np.ndarray, pi: np.ndarray, demanda: float) -> Momentos:
    """Reduce S escenarios a dos momentos en O(S). Es una suma: se puede paralelizar."""
    if r.shape != pi.shape or r.size == 0:
        raise ValueError("escenarios y probabilidades deben tener el mismo tamaño y no estar vacíos")
    if not np.isclose(pi.sum(), 1.0, atol=1e-9):
        raise ValueError("las probabilidades deben sumar 1")
    media = float(np.dot(pi, r))
    segundo = float(np.dot(pi, (demanda - r) ** 2))
    return Momentos(media=media, segundo=segundo, escenarios=int(r.size))
