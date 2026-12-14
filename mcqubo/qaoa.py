"""Módulo 2d. QAOA simulado con vector de estado: arranque en frío y en caliente (WS-QAOA)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize


def angulos_iniciales(x_candidato: np.ndarray | None, n: int, epsilon: float) -> np.ndarray:
    """theta_i del estado inicial producto.

    En frío: theta = pi/2 (superposición uniforme). En caliente (Egger et al., 2021):
    theta_i = 2 arcsin sqrt(eps + (1 - 2 eps) x_i), que sesga cada qubit hacia el candidato.
    """
    if x_candidato is None:
        return np.full(n, np.pi / 2)
    c = epsilon + (1.0 - 2.0 * epsilon) * np.asarray(x_candidato, dtype=float)
    return 2.0 * np.arcsin(np.sqrt(c))


@dataclass
class ResultadoQAOA:
    probabilidades: np.ndarray   # distribución final sobre los 2^n estados
    parametros: np.ndarray       # (gamma_1..p, beta_1..p)
    valor_esperado: float        # <E> normalizada al final
    evaluaciones: int            # evaluaciones del circuito usadas por el optimizador
    segundos: float


class Simulador:
    """Vector de estado exacto. Memoria O(2^n); cada capa cuesta O(n 2^n)."""

    def __init__(self, energias: np.ndarray, dev: torch.device | None = None):
        self.n = int(np.log2(energias.size))
        if 2 ** self.n != energias.size:
            raise ValueError("se esperan 2^n energías")
        self.dev = dev or torch.device("cpu")
        self.real = torch.float32 if self.dev.type == "mps" else torch.float64
        self.complejo = torch.complex64 if self.dev.type == "mps" else torch.complex128
        # La media y la desviación de una forma cuadrática sobre bits uniformes se pueden obtener
        # de Q en forma cerrada: normalizar con ellas no usa conocimiento del óptimo.
        self.media = float(energias.mean())
        self.escala = float(energias.std()) or 1.0
        self.e_norm = torch.tensor((energias - self.media) / self.escala, dtype=self.real, device=self.dev)

    def _estado_inicial(self, theta: np.ndarray) -> torch.Tensor:
        psi = torch.ones(1, dtype=self.complejo, device=self.dev)
        for t in theta:                     # el qubit i es el bit i del índice
            psi = torch.cat([np.cos(t / 2) * psi, np.sin(t / 2) * psi])
        return psi

    def _mezclador(self, psi: torch.Tensor, theta: np.ndarray, beta: float) -> torch.Tensor:
        """U_i = Ry(theta_i) Rz(-2 beta) Ry(-theta_i). Con theta = pi/2 equivale al mezclador X."""
        for i, t in enumerate(theta):
            c, s = np.cos(t / 2), np.sin(t / 2)
            ry = np.array([[c, -s], [s, c]])
            u = ry @ np.diag([np.exp(1j * beta), np.exp(-1j * beta)]) @ ry.T
            v = psi.view(-1, 2, 2 ** i)
            a, b = v[:, 0, :], v[:, 1, :]
            psi = torch.stack([complex(u[0, 0]) * a + complex(u[0, 1]) * b,
                               complex(u[1, 0]) * a + complex(u[1, 1]) * b], dim=1).reshape(-1)
        return psi

    def distribucion(self, parametros: np.ndarray, theta: np.ndarray) -> torch.Tensor:
        p = len(parametros) // 2
        psi = self._estado_inicial(theta)
        for capa in range(p):
            gamma, beta = float(parametros[capa]), float(parametros[p + capa])
            psi = psi * torch.exp(-1j * gamma * self.e_norm.to(self.complejo))
            psi = self._mezclador(psi, theta, beta)
        return (psi.real ** 2 + psi.imag ** 2)

    def valor(self, parametros: np.ndarray, theta: np.ndarray) -> float:
        return float((self.distribucion(parametros, theta) * self.e_norm).sum().item())


def optimizar(sim: Simulador, profundidad: int, presupuesto: int, semilla: int,
              x_candidato: np.ndarray | None = None, epsilon: float = 0.25,
              arranques: int = 3) -> ResultadoQAOA:
    """Ajusta (gamma, beta) con COBYLA repartiendo el presupuesto de evaluaciones entre arranques."""
    import time

    rng = np.random.default_rng(semilla)
    theta = angulos_iniciales(x_candidato, sim.n, epsilon)
    usadas = 0
    mejor_valor, mejor_param = np.inf, None
    inicio = time.perf_counter()
    por_arranque = max(presupuesto // arranques, 2 * profundidad + 2)
    for _ in range(arranques):
        inicial = np.concatenate([rng.uniform(0.0, 0.6, profundidad), rng.uniform(0.0, 0.6, profundidad)])
        res = minimize(lambda v: sim.valor(v, theta), inicial, method="COBYLA",
                       options={"maxiter": por_arranque, "rhobeg": 0.3})
        usadas += int(res.nfev)
        if res.fun < mejor_valor:
            mejor_valor, mejor_param = float(res.fun), res.x
    prob = sim.distribucion(mejor_param, theta).cpu().numpy().astype(np.float64)
    prob = np.clip(prob, 0.0, None)
    prob /= prob.sum()
    return ResultadoQAOA(probabilidades=prob, parametros=mejor_param, valor_esperado=mejor_valor,
                         evaluaciones=usadas, segundos=time.perf_counter() - inicio)


def con_ruido(prob: np.ndarray, n: int, profundidad: int, e1: float, e2: float) -> np.ndarray:
    """Ruido despolarizante global: p' = F p + (1 - F)/2^n.

    F = (1 - e1)^(n (p + 1)) (1 - e2)^(p n (n - 1)): n rotaciones por capa más la preparación,
    y dos CNOT por cada par de qubits (el QUBO es denso). Es una aproximación de primer orden.
    """
    fidelidad = (1.0 - e1) ** (n * (profundidad + 1)) * (1.0 - e2) ** (profundidad * n * (n - 1))
    return fidelidad * prob + (1.0 - fidelidad) / prob.size


def muestrear(prob: np.ndarray, disparos: int, semilla: int) -> np.ndarray:
    """Índices de los estados medidos en `disparos` mediciones."""
    rng = np.random.default_rng(semilla)
    return rng.choice(prob.size, size=disparos, p=prob)
