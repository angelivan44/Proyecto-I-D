"""Módulo 4. Interfaz experimental: `python -m mcqubo --config config/despacho.json`."""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import exacto, ingesta, pipeline, qubo, telemetria


def principal() -> None:
    analizador = argparse.ArgumentParser(description="Despacho estocástico con MC-QUBO y pipeline GPU -> WS-QAOA")
    analizador.add_argument("--config", required=True, help="archivo JSON con la instancia y los parámetros")
    analizador.add_argument("--escenarios", help="CSV con columnas mw[,probabilidad]; si falta se generan sintéticos")
    analizador.add_argument("--semilla", type=int, default=None)
    args = analizador.parse_args()

    with open(args.config, encoding="utf-8") as archivo:
        cfg = json.load(archivo)
    semilla = args.semilla if args.semilla is not None else cfg.get("semilla", 0)
    i = cfg["instancia"]
    inst = qubo.Instancia(p_max=np.array(i["p_max"], dtype=float), costo=np.array(i["costo"], dtype=float),
                          k=i["k"], demanda=i["demanda"], penalizacion=i["penalizacion"])
    if args.escenarios:
        r, pi = ingesta.leer_csv(args.escenarios)
    elif "escenarios" in cfg and "mw" in cfg["escenarios"]:
        r = np.array(cfg["escenarios"]["mw"], dtype=float)
        pi = np.array(cfg["escenarios"]["probabilidad"], dtype=float)
    else:
        e = cfg["escenarios"]
        r, pi = ingesta.escenarios_sinteticos(e["cantidad"], e["r_max"], semilla)

    log = telemetria.bitacora("despacho")
    log.info("entorno: %s", json.dumps(telemetria.entorno(), ensure_ascii=False))
    log.info("instancia: G=%d, K=%d, n=%d qubits; S=%d escenarios; semilla=%d", inst.g, inst.k, inst.n, r.size, semilla)
    mom = ingesta.reducir(r, pi, inst.demanda)
    log.info("momentos: E[R]=%.4f MW, E[(D-R)^2]=%.4f MW^2", mom.media, mom.segundo)

    parametros = pipeline.Configuracion(**cfg.get("pipeline", {}))
    referencia = None
    try:
        _, e_ref = exacto.programacion_dinamica(inst, mom)
        referencia = e_ref + inst.penalizacion * mom.segundo
    except ValueError:
        pass
    res = pipeline.ejecutar(inst, r, pi, parametros, semilla, optimo=referencia)
    log.info("etapa 1 (GPU): %s $/h", "—" if res.valor_gpu is None else f"{res.valor_gpu:.2f}")
    log.info("etapa 2 (WS-QAOA): %s $/h; P(óptimo)=%s", "—" if res.valor_qaoa is None else f"{res.valor_qaoa:.2f}",
             "—" if res.p_optimo_qaoa is None else f"{res.p_optimo_qaoa:.4f}")
    log.info("despacho elegido (%s): %s MW, costo esperado %.2f $/h", res.origen,
             np.round(inst.potencias(res.x), 2).tolist(), res.valor)
    if referencia is not None:
        log.info("óptimo exacto (programación dinámica): %.2f $/h; brecha %.2e", referencia,
                 (res.valor - referencia) / abs(referencia))
    log.info("tiempos (s): %s", json.dumps({k: round(v, 5) for k, v in res.tiempos.items()}))
    log.info("memoria pico: %.0f MB (proceso), %.0f MB (GPU)", telemetria.memoria_pico_mb(), telemetria.memoria_gpu_mb())


if __name__ == "__main__":
    principal()
