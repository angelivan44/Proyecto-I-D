"""Pipeline completo: escenarios -> momentos -> Q -> recocido paralelo (GPU) -> WS-QAOA -> selección."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import exacto, ingesta, qaoa, qubo, recocido, telemetria


@dataclass
class Configuracion:
    barridos: int = 20
    cadenas: int = 8
    temperaturas: int = 8
    profundidad: int = 2
    presupuesto: int = 150          # evaluaciones del circuito
    epsilon: float = 0.25
    disparos: int = 1024
    usar_gpu: bool = True           # componente A
    usar_qaoa: bool = True          # componente B
    arranque_caliente: bool = True  # si es falso, QAOA en frío
    dispositivo: str = "auto"


@dataclass
class Resultado:
    x: np.ndarray
    valor: float                    # f(x) con la constante incluida
    valor_gpu: float | None
    valor_qaoa: float | None
    p_optimo_qaoa: float | None
    tiempos: dict = field(default_factory=dict)
    evaluaciones_objetivo: int = 0  # inversiones de bit + disparos
    origen: str = ""


def ejecutar(inst: qubo.Instancia, r: np.ndarray, pi: np.ndarray, cfg: Configuracion, semilla: int,
             energias: np.ndarray | None = None, optimo: float | None = None) -> Resultado:
    """Ejecuta el pipeline. `energias` (2^n) solo hace falta si se usa QAOA: es el simulador."""
    tiempos: dict = {}
    with telemetria.cronometro(tiempos, "momentos_s"):
        mom = ingesta.reducir(r, pi, inst.demanda)
    with telemetria.cronometro(tiempos, "construir_q_s"):
        q, constante = qubo.construir(inst, mom)

    candidato, valor_gpu, evaluaciones = None, None, 0
    if cfg.usar_gpu:
        dev = recocido.dispositivo(cfg.dispositivo)
        res = recocido.paralelo_gpu(q, cfg.barridos, cfg.cadenas, cfg.temperaturas, semilla, dev)
        tiempos["etapa1_gpu_s"] = res.segundos
        candidato, e = res.mejor()
        valor_gpu = e + constante
        evaluaciones += res.inversiones

    valor_qaoa, p_optimo, x_qaoa = None, None, None
    if cfg.usar_qaoa:
        if energias is None:
            energias = exacto.energias(q)
        sim = qaoa.Simulador(energias, torch.device("cpu"))
        semilla_caliente = candidato if (cfg.arranque_caliente and candidato is not None) else None
        res_q = qaoa.optimizar(sim, cfg.profundidad, cfg.presupuesto, semilla, semilla_caliente, cfg.epsilon)
        tiempos["etapa2_qaoa_sim_s"] = res_q.segundos
        indices = qaoa.muestrear(res_q.probabilidades, cfg.disparos, semilla)
        mejor = int(indices[np.argmin(energias[indices])])
        x_qaoa = ((mejor >> np.arange(inst.n)) & 1).astype(np.int8)
        valor_qaoa = float(energias[mejor]) + constante
        evaluaciones += cfg.disparos + res_q.evaluaciones * cfg.disparos
        if optimo is not None:
            p_optimo = float(res_q.probabilidades[np.isclose(energias + constante, optimo, atol=1e-6)].sum())

    # Selección: el resultado nunca es peor que la etapa 1.
    if valor_qaoa is not None and (valor_gpu is None or valor_qaoa < valor_gpu - 1e-9):
        x, valor, origen = x_qaoa, valor_qaoa, "QAOA"
    else:
        x, valor, origen = candidato, valor_gpu, "GPU"
    return Resultado(x=x, valor=valor, valor_gpu=valor_gpu, valor_qaoa=valor_qaoa, p_optimo_qaoa=p_optimo,
                     tiempos=tiempos, evaluaciones_objetivo=evaluaciones, origen=origen)
