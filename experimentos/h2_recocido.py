"""H2. Recocido paralelo en GPU frente al recocido secuencial en CPU y al óptimo exacto."""
import time

import numpy as np
import torch

from comun import CONFIG, caso, resumen
from mcqubo import exacto, recocido, telemetria

log = telemetria.bitacora("h2_recocido")
cfg = CONFIG["h2"]
dev = recocido.dispositivo()
log.info("dispositivo de la etapa 1: %s", dev)
recocido.paralelo_gpu(caso(3, 2, 0)[4], 2, 4, 4, 0, dev)       # calentamiento: compila los kernels
tamanos = []
for g, k in cfg["tamanos"]:
    corridas = []
    for semilla in CONFIG["semillas"]:
        inst, r, pi, mom, q, const = caso(g, k, semilla)
        t = time.perf_counter()
        x_pd, optimo = exacto.programacion_dinamica(inst, mom)
        t_pd = time.perf_counter() - t
        t_fb = None
        if inst.n <= 20:
            t = time.perf_counter()
            _, e_fb = exacto.fuerza_bruta(q)
            t_fb = time.perf_counter() - t
            assert abs(e_fb - optimo) <= 1e-9 * abs(optimo), "PD y fuerza bruta no coinciden"
        gpu = recocido.paralelo_gpu(q, cfg["barridos"], cfg["cadenas"], cfg["temperaturas"], semilla, dev)
        cpu_par = recocido.paralelo_gpu(q, cfg["barridos"], cfg["cadenas"], cfg["temperaturas"], semilla, torch.device("cpu"))
        sec = recocido.secuencial_cpu(q, cfg["barridos"], cfg["reinicios_secuencial"], semilla)
        t_gpu = recocido.tts(gpu.historia, optimo, gpu.segundos, en_paralelo=cfg["cadenas"])
        t_cpu = recocido.tts(cpu_par.historia, optimo, cpu_par.segundos, en_paralelo=cfg["cadenas"])
        t_sec = recocido.tts(sec.historia, optimo, sec.segundos / cfg["reinicios_secuencial"], en_paralelo=1)
        escala = abs(optimo + const)
        fila = {"semilla": semilla, "n": inst.n, "pd_ms": 1e3 * t_pd, "fb_ms": None if t_fb is None else 1e3 * t_fb,
                "gpu_s": gpu.segundos, "gpu_tts_s": t_gpu["tts_s"], "gpu_p_cadena": t_gpu["p_cadena_final"],
                "gpu_exito": bool(gpu.energia.min() <= optimo + 1e-9 * abs(optimo)),
                "gpu_brecha": float((gpu.energia.min() - optimo) / escala),
                "gpu_mflips_s": gpu.inversiones / gpu.segundos / 1e6,
                "cpu_par_s": cpu_par.segundos, "cpu_par_tts_s": t_cpu["tts_s"],
                "cpu_par_mflips_s": cpu_par.inversiones / cpu_par.segundos / 1e6,
                "sec_s_por_cadena": sec.segundos / cfg["reinicios_secuencial"], "sec_tts_s": t_sec["tts_s"],
                "sec_p_cadena": t_sec["p_cadena_final"],
                "sec_exito": bool(sec.energia.min() <= optimo + 1e-9 * abs(optimo)),
                "sec_brecha_mediana": float((np.median(sec.energia) - optimo) / escala),
                "sec_mflips_s": sec.inversiones / sec.segundos / 1e6}
        corridas.append(fila)
        log.info("n=%-3d semilla=%-3d PD=%.2f ms | GPU %.2fs p=%.3f TTS=%.3gs brecha=%.1e | CPU-par TTS=%.3gs | "
                 "SEC p=%.3f TTS=%.3gs", inst.n, semilla, fila["pd_ms"], gpu.segundos, fila["gpu_p_cadena"],
                 fila["gpu_tts_s"], fila["gpu_brecha"], fila["cpu_par_tts_s"], fila["sec_p_cadena"], fila["sec_tts_s"])
    n = corridas[0]["n"]
    agregado = {"n": n, "g": g, "k": k, "corridas": corridas,
                "gpu_exito": float(np.mean([c["gpu_exito"] for c in corridas])),
                "sec_exito": float(np.mean([c["sec_exito"] for c in corridas])),
                **{clave: resumen([c[clave] for c in corridas]) for clave in
                   ("pd_ms", "gpu_s", "gpu_tts_s", "gpu_p_cadena", "gpu_brecha", "gpu_mflips_s", "cpu_par_tts_s",
                    "cpu_par_mflips_s", "sec_tts_s", "sec_p_cadena", "sec_mflips_s")}}
    if n <= 20:
        agregado["fb_ms"] = resumen([c["fb_ms"] for c in corridas])
    tamanos.append(agregado)
    log.info("== n=%d: éxito GPU %.0f %%, TTS GPU mediana %.3g s, TTS secuencial mediana %.3g s, PD %.2f ms",
             n, 100 * agregado["gpu_exito"], agregado["gpu_tts_s"]["mediana"], agregado["sec_tts_s"]["mediana"],
             agregado["pd_ms"]["media"])
telemetria.guardar("h2_recocido", {"entorno": telemetria.entorno(), "dispositivo": str(dev), "config": cfg,
                                   "memoria_pico_mb": telemetria.memoria_pico_mb(),
                                   "memoria_gpu_mb": telemetria.memoria_gpu_mb(), "tamanos": tamanos})
