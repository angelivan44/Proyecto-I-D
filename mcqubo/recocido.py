"""Módulo 2c. Recocido: secuencial en CPU (línea base) y paralelo con intercambio de réplicas en GPU."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .qubo import energia


def dispositivo(preferido: str = "auto") -> torch.device:
    """GPU si existe (CUDA o Metal/MPS); si no, CPU."""
    if preferido != "auto":
        return torch.device(preferido)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def escala_termica(q: np.ndarray, semilla: int = 0, muestras: int = 256) -> tuple[float, float]:
    """(T_max, T_min) a partir del tamaño típico de un cambio de energía al invertir un bit."""
    rng = np.random.default_rng(semilla)
    n = q.shape[0]
    x = rng.integers(0, 2, size=(muestras, n)).astype(float)
    fuera = q - np.diag(np.diag(q))
    delta = (1.0 - 2.0 * x) * (np.diag(q)[None, :] + 2.0 * x @ fuera)
    t_max = float(np.std(delta))
    return t_max, t_max / 500.0


@dataclass
class ResultadoRecocido:
    x: np.ndarray               # mejor estado de cada cadena, (cadenas, n)
    energia: np.ndarray         # su energía exacta en float64, (cadenas,)
    historia: np.ndarray        # mejor energía exacta por cadena tras cada barrido, (barridos, cadenas)
    segundos: float
    inversiones: int            # intentos de invertir un bit, sumando todas las réplicas

    def mejor(self) -> tuple[np.ndarray, float]:
        i = int(np.argmin(self.energia))
        return self.x[i], float(self.energia[i])


def secuencial_cpu(q: np.ndarray, barridos: int, cadenas: int, semilla: int) -> ResultadoRecocido:
    """Recocido simulado clásico: una configuración a la vez, enfriamiento geométrico.

    Las `cadenas` son reinicios independientes ejecutados uno tras otro.
    Cada inversión cuesta O(n) por la actualización incremental del campo local.
    """
    import time

    rng = np.random.default_rng(semilla)
    n = q.shape[0]
    diag = np.diag(q).copy()
    fuera = q - np.diag(diag)
    t_max, t_min = escala_termica(q, semilla)
    temperaturas = t_max * (t_min / t_max) ** (np.arange(barridos) / max(barridos - 1, 1))
    mejores_x = np.zeros((cadenas, n), dtype=np.int8)
    historia = np.empty((barridos, cadenas))
    inicio = time.perf_counter()
    for c in range(cadenas):
        x = rng.integers(0, 2, size=n).astype(float)
        campo = fuera @ x
        e = float(x @ diag + x @ campo)
        mejor_e, mejor_x = e, x.copy()
        for b in range(barridos):
            t = temperaturas[b]
            sitios = rng.integers(0, n, size=n)
            azar = rng.random(n)
            for i, u in zip(sitios, azar):
                signo = 1.0 - 2.0 * x[i]
                delta = signo * (diag[i] + 2.0 * campo[i])
                if delta <= 0.0 or u < np.exp(-delta / t):
                    x[i] += signo
                    campo += signo * fuera[i]
                    e += delta
                    if e < mejor_e:
                        mejor_e, mejor_x = e, x.copy()
            historia[b, c] = energia(q, mejor_x)
        mejores_x[c] = mejor_x
    segundos = time.perf_counter() - inicio
    return ResultadoRecocido(x=mejores_x, energia=energia(q, mejores_x), historia=historia,
                             segundos=segundos, inversiones=cadenas * barridos * n)


def paralelo_gpu(q: np.ndarray, barridos: int, cadenas: int, temperaturas: int, semilla: int,
                 dev: torch.device | None = None) -> ResultadoRecocido:
    """Recocido paralelo con intercambio de réplicas (parallel tempering).

    Hay `cadenas` escaleras independientes, cada una con `temperaturas` réplicas: todas las
    réplicas avanzan a la vez en el dispositivo. Tras cada barrido, las réplicas vecinas de una
    escalera intercambian su estado con la regla de Metropolis.
    """
    import time

    dev = dev or dispositivo()
    gen = torch.Generator(device="cpu").manual_seed(semilla)
    n = q.shape[0]
    real = torch.float32
    diag = torch.tensor(np.diag(q), dtype=real, device=dev)
    fuera = torch.tensor(q - np.diag(np.diag(q)), dtype=real, device=dev)
    t_max, t_min = escala_termica(q, semilla)
    escalera = t_max * (t_min / t_max) ** (np.arange(temperaturas) / max(temperaturas - 1, 1))
    beta = torch.tensor(1.0 / escalera[::-1].copy(), dtype=real, device=dev)   # índice 0 = más fría
    beta_r = beta.repeat(cadenas)                                              # (R,)
    r = cadenas * temperaturas
    filas = torch.arange(r, device=dev)

    x = torch.randint(0, 2, (r, n), generator=gen).to(real).to(dev)
    mejor_x = x.clone()
    mejor_e = torch.full((r,), float("inf"), dtype=real, device=dev)
    historia = np.empty((barridos, cadenas))
    q64 = q
    inicio = time.perf_counter()
    for b in range(barridos):
        campo = x @ fuera                      # se recalcula en cada barrido: sin deriva numérica
        e = (x * diag).sum(1) + (x * campo).sum(1)
        sitios = torch.randint(0, n, (n, r), generator=gen).to(dev)
        azar = torch.rand((n, r), generator=gen).to(dev)
        for paso in range(n):
            i = sitios[paso]
            xi = x[filas, i]
            signo = 1.0 - 2.0 * xi
            delta = signo * (diag[i] + 2.0 * campo[filas, i])
            acepta = (delta <= 0) | (azar[paso] < torch.exp(-beta_r * delta))
            cambio = torch.where(acepta, signo, torch.zeros_like(signo))
            x[filas, i] = xi + cambio
            campo += cambio[:, None] * fuera[i]
            e = e + torch.where(acepta, delta, torch.zeros_like(delta))
        mejora = e < mejor_e
        mejor_e = torch.where(mejora, e, mejor_e)
        mejor_x = torch.where(mejora[:, None], x, mejor_x)

        # Intercambio entre réplicas vecinas; pares (0,1),(2,3).. en barridos pares y (1,2),(3,4).. en impares.
        ev = e.view(cadenas, temperaturas)
        xv = x.view(cadenas, temperaturas, n)
        izq = torch.arange(b % 2, temperaturas - 1, 2, device=dev)
        if izq.numel() > 0:
            der = izq + 1
            log_p = (beta[izq] - beta[der])[None, :] * (ev[:, izq] - ev[:, der])
            u = torch.rand((cadenas, izq.numel()), generator=gen).to(dev)
            cambia = torch.log(u) < log_p
            a, c = xv[:, izq].clone(), xv[:, der].clone()
            xv[:, izq] = torch.where(cambia[:, :, None], c, a)
            xv[:, der] = torch.where(cambia[:, :, None], a, c)

        # Mejor estado de cada escalera, con energía exacta en float64 (CPU).
        candidatos = mejor_x.view(cadenas, temperaturas, n).cpu().numpy().astype(np.float64)
        exactas = np.einsum("cti,ij,ctj->ct", candidatos, q64, candidatos)
        historia[b] = exactas.min(axis=1)
    if dev.type == "mps":
        torch.mps.synchronize()
    segundos = time.perf_counter() - inicio
    candidatos = mejor_x.view(cadenas, temperaturas, n).cpu().numpy().astype(np.float64)
    exactas = np.einsum("cti,ij,ctj->ct", candidatos, q64, candidatos)
    elegido = exactas.argmin(axis=1)
    mejores = candidatos[np.arange(cadenas), elegido].astype(np.int8)
    return ResultadoRecocido(x=mejores, energia=exactas.min(axis=1), historia=historia,
                             segundos=segundos, inversiones=r * barridos * n)


def tts(historia: np.ndarray, optimo: float, segundos: float, en_paralelo: int = 1,
        confianza: float = 0.99, tolerancia: float = 1e-9) -> dict:
    """Tiempo hasta la solución (TTS) con la confianza dada.

    p(b): fracción de cadenas que ya encontró el óptimo tras b barridos.
    Un lote ejecuta `en_paralelo` cadenas a la vez y tarda t(b); acierta con
    P(b) = 1 - (1 - p(b))^en_paralelo. Entonces
        TTS(b) = t(b) * max(1, ln(1 - confianza) / ln(1 - P(b)))
    y se reporta el mínimo sobre b. `segundos` es el tiempo de un lote completo.
    """
    barridos = historia.shape[0]
    acierto = historia <= optimo + tolerancia * max(1.0, abs(optimo))
    p = acierto.mean(axis=1)
    p_lote = 1.0 - (1.0 - p) ** en_paralelo
    tiempo = segundos * (np.arange(1, barridos + 1) / barridos)
    with np.errstate(divide="ignore", invalid="ignore"):
        repeticiones = np.log(1.0 - confianza) / np.log(1.0 - p_lote)
    repeticiones = np.where(p_lote >= 1.0, 1.0, np.where(p_lote <= 0.0, np.inf, np.maximum(repeticiones, 1.0)))
    curva = tiempo * repeticiones
    mejor = int(np.argmin(curva))
    return {"tts_s": float(curva[mejor]), "barridos": mejor + 1, "p_cadena_final": float(p[-1]),
            "p_cadena_en_tts": float(p[mejor]), "p_lote_final": float(p_lote[-1])}
