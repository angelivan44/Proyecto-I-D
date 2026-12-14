"""H3. WS-QAOA frente a QAOA en frío y frente a la GPU sola con el mismo presupuesto."""
import numpy as np
import torch
from scipy.stats import wilcoxon

from comun import CONFIG, caso, resumen
from mcqubo import exacto, qaoa, recocido, telemetria

log = telemetria.bitacora("h3_qaoa")
cfg = CONFIG["h3"]
CPU = torch.device("cpu")


def medir(prob, energias, optimo, e_max, disparos, semilla):
    """Métricas de una distribución final: P(óptimo), razón de aproximación y mejor de los disparos."""
    es_optimo = energias <= optimo + 1e-9 * abs(optimo)
    indices = qaoa.muestrear(prob, disparos, semilla)
    mejor = float(energias[indices].min())
    return {"p_optimo": float(prob[es_optimo].sum()),
            "razon": float((e_max - float(prob @ energias)) / (e_max - optimo)),
            "mejor_disparo": mejor, "exito": bool(mejor <= optimo + 1e-9 * abs(optimo))}


def prueba_pareada(a, b):
    """Wilcoxon de rangos con signo sobre pares (a_i, b_i). Devuelve None si todos los pares empatan."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return None
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"estadistico": float(res.statistic), "p": float(res.pvalue), "n": int(np.sum(~np.isclose(d, 0)))}


tamanos, sensibilidad = [], []
for g, k in cfg["tamanos"]:
    corridas = []
    for semilla in CONFIG["semillas"]:
        inst, r, pi, mom, q, const = caso(g, k, semilla)
        n = inst.n
        energias = exacto.energias(q)
        optimo, e_max = float(energias.min()), float(energias.max())
        dev = torch.device("mps") if (n >= 18 and torch.backends.mps.is_available()) else CPU
        sim = qaoa.Simulador(energias, dev)

        e1 = cfg["etapa1"]
        etapa1 = recocido.paralelo_gpu(q, e1["barridos"], e1["cadenas"], e1["temperaturas"], semilla, CPU)
        candidato, e_cand = etapa1.mejor()
        cand_optimo = bool(e_cand <= optimo + 1e-9 * abs(optimo))

        frio = qaoa.optimizar(sim, cfg["profundidad"], cfg["presupuesto"], semilla, None)
        caliente = qaoa.optimizar(sim, cfg["profundidad"], cfg["presupuesto"], semilla, candidato, cfg["epsilon"])
        m_frio = medir(frio.probabilidades, energias, optimo, e_max, cfg["disparos"], semilla)
        m_cal = medir(caliente.probabilidades, energias, optimo, e_max, cfg["disparos"], semilla)
        pipeline = min(e_cand, m_cal["mejor_disparo"])

        # GPU sola con el mismo presupuesto de evaluaciones de la función objetivo que gastó WS-QAOA.
        presupuesto = etapa1.inversiones + (caliente.evaluaciones + 1) * cfg["disparos"]
        barridos = max(1, presupuesto // (8 * 8 * n))
        gpu = recocido.paralelo_gpu(q, barridos, 8, 8, semilla, CPU)

        fila = {"semilla": semilla, "n": n, "candidato_optimo": cand_optimo,
                "brecha_candidato": float((e_cand - optimo) / abs(optimo + const)),
                "azar_p_optimo": float(np.sum(energias <= optimo + 1e-9 * abs(optimo)) / energias.size),
                "frio": {**m_frio, "evaluaciones": frio.evaluaciones, "segundos_sim": frio.segundos},
                "caliente": {**m_cal, "evaluaciones": caliente.evaluaciones, "segundos_sim": caliente.segundos},
                "pipeline_exito": bool(pipeline <= optimo + 1e-9 * abs(optimo)),
                "pipeline_brecha": float((pipeline - optimo) / abs(optimo + const)),
                "presupuesto_evaluaciones": int(presupuesto), "gpu_barridos": int(barridos),
                "gpu_exito": bool(gpu.energia.min() <= optimo + 1e-9 * abs(optimo)),
                "gpu_brecha": float((gpu.energia.min() - optimo) / abs(optimo + const)),
                "gpu_segundos": gpu.segundos}
        corridas.append(fila)
        log.info("n=%-2d semilla=%-3d candidato %s | frío P*=%.4f r=%.3f | WS P*=%.4f r=%.3f | pipeline %s | GPU sola %s",
                 n, semilla, "óptimo" if cand_optimo else "subóptimo", m_frio["p_optimo"], m_frio["razon"],
                 m_cal["p_optimo"], m_cal["razon"], "ok" if fila["pipeline_exito"] else "falla",
                 "ok" if fila["gpu_exito"] else "falla")

        if (g, k) == (4, 3):                         # fase 4: sensibilidad a epsilon y ruido, con n = 12
            for eps in cfg["epsilons"]:
                res = qaoa.optimizar(sim, cfg["profundidad"], cfg["presupuesto"], semilla, candidato, eps)
                sensibilidad.append({"semilla": semilla, "epsilon": eps, "candidato_optimo": cand_optimo,
                                     **medir(res.probabilidades, energias, optimo, e_max, cfg["disparos"], semilla)})
            ruido = cfg["ruido"]
            for nombre, res in (("frio", frio), ("caliente", caliente)):
                p_ruido = qaoa.con_ruido(res.probabilidades, n, cfg["profundidad"], ruido["e1"], ruido["e2"])
                fila[nombre + "_ruido"] = medir(p_ruido, energias, optimo, e_max, cfg["disparos"], semilla)

    p_frio = [c["frio"]["p_optimo"] for c in corridas]
    p_cal = [c["caliente"]["p_optimo"] for c in corridas]
    sub = [c for c in corridas if not c["candidato_optimo"]]
    agregado = {"n": corridas[0]["n"], "g": g, "k": k, "corridas": corridas,
                "candidato_optimo": float(np.mean([c["candidato_optimo"] for c in corridas])),
                "azar_p_optimo": resumen([c["azar_p_optimo"] for c in corridas]),
                "frio_p_optimo": resumen(p_frio), "caliente_p_optimo": resumen(p_cal),
                "frio_razon": resumen([c["frio"]["razon"] for c in corridas]),
                "caliente_razon": resumen([c["caliente"]["razon"] for c in corridas]),
                "frio_exito": float(np.mean([c["frio"]["exito"] for c in corridas])),
                "caliente_exito": float(np.mean([c["caliente"]["exito"] for c in corridas])),
                "pipeline_exito": float(np.mean([c["pipeline_exito"] for c in corridas])),
                "gpu_exito": float(np.mean([c["gpu_exito"] for c in corridas])),
                "caliente_p_optimo_si_candidato_suboptimo": resumen([c["caliente"]["p_optimo"] for c in sub]) if sub else None,
                "frio_p_optimo_si_candidato_suboptimo": resumen([c["frio"]["p_optimo"] for c in sub]) if sub else None,
                "wilcoxon_p_optimo": prueba_pareada(p_cal, p_frio),
                "segundos_sim": resumen([c["caliente"]["segundos_sim"] for c in corridas])}
    tamanos.append(agregado)
    w = agregado["wilcoxon_p_optimo"]
    log.info("== n=%d: P* frío %.4f ± %.4f | WS %.4f ± %.4f | Wilcoxon p=%s | éxito pipeline %.0f %% | GPU sola %.0f %%",
             agregado["n"], agregado["frio_p_optimo"]["media"], agregado["frio_p_optimo"]["desv"],
             agregado["caliente_p_optimo"]["media"], agregado["caliente_p_optimo"]["desv"],
             "n/a" if w is None else f"{w['p']:.4f}", 100 * agregado["pipeline_exito"], 100 * agregado["gpu_exito"])

por_eps = {}
for eps in cfg["epsilons"]:
    filas = [s for s in sensibilidad if s["epsilon"] == eps]
    por_eps[str(eps)] = {"p_optimo": resumen([f["p_optimo"] for f in filas]),
                         "p_optimo_cand_optimo": resumen([f["p_optimo"] for f in filas if f["candidato_optimo"]]),
                         "p_optimo_cand_suboptimo": resumen([f["p_optimo"] for f in filas if not f["candidato_optimo"]]),
                         "exito": float(np.mean([f["exito"] for f in filas]))}
    log.info("epsilon=%.2f (n=12): P* = %.4f ± %.4f, éxito %.0f %%", eps, por_eps[str(eps)]["p_optimo"]["media"],
             por_eps[str(eps)]["p_optimo"]["desv"], 100 * por_eps[str(eps)]["exito"])
n12 = next(t for t in tamanos if t["n"] == 12)
ruido = {nombre: resumen([c[nombre + "_ruido"]["p_optimo"] for c in n12["corridas"]]) for nombre in ("frio", "caliente")}
ruido["fidelidad"] = float((1 - cfg["ruido"]["e1"]) ** (12 * (cfg["profundidad"] + 1))
                           * (1 - cfg["ruido"]["e2"]) ** (cfg["profundidad"] * 12 * 11))
log.info("ruido (n=12, F=%.3f): P* frío %.5f, WS %.5f", ruido["fidelidad"], ruido["frio"]["media"], ruido["caliente"]["media"])
telemetria.guardar("h3_qaoa", {"entorno": telemetria.entorno(), "config": cfg, "tamanos": tamanos,
                               "sensibilidad_epsilon": por_eps, "ruido_n12": ruido,
                               "memoria_pico_mb": telemetria.memoria_pico_mb()})
