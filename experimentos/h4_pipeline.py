"""H4. Integración: estudio de ablación del pipeline y cumplimiento de las restricciones.

Cada configuración se ejecuta en un proceso aparte para medir su memoria pico sin mezclarla con las demás.
"""
import json
import subprocess
import sys
import time

import numpy as np

from comun import CONFIG, caso, resumen
from mcqubo import exacto, pipeline, recocido, telemetria

cfg = CONFIG["h4"]
CONFIGURACIONES = ["techo_pd", "techo_fuerza_bruta", "sota_recocido_secuencial", "solo_a_gpu", "solo_b_qaoa_frio", "completo"]
NOMBRES = {"techo_pd": "1a. Techo: programación dinámica exacta", "techo_fuerza_bruta": "1b. Techo: fuerza bruta",
           "sota_recocido_secuencial": "2. Línea base: recocido simulado secuencial (CPU)",
           "solo_a_gpu": "3. Ablación: solo A (recocido paralelo en GPU)",
           "solo_b_qaoa_frio": "4. Ablación: solo B (QAOA en frío)",
           "completo": "5. Prototipo completo (GPU -> WS-QAOA)"}


def trabajador(nombre: str) -> None:
    g, k = cfg["tamano"]
    filas = []
    for semilla in CONFIG["semillas"]:
        inst, r, pi, mom, q, const = caso(g, k, semilla)
        _, e_ref = exacto.programacion_dinamica(inst, mom)
        optimo = e_ref + const
        p_opt = None
        inicio = time.perf_counter()
        if nombre == "techo_pd":
            valor = exacto.programacion_dinamica(inst, mom)[1] + const
        elif nombre == "techo_fuerza_bruta":
            valor = exacto.fuerza_bruta(q)[1] + const
        elif nombre == "sota_recocido_secuencial":
            res = recocido.secuencial_cpu(q, cfg["barridos"], cfg["cadenas"] * cfg["temperaturas"], semilla)
            valor = float(res.energia.min()) + const
        else:
            c = pipeline.Configuracion(barridos=cfg["barridos"], cadenas=cfg["cadenas"], temperaturas=cfg["temperaturas"],
                                       profundidad=cfg["profundidad"], presupuesto=cfg["presupuesto"],
                                       epsilon=cfg["epsilon"], disparos=cfg["disparos"],
                                       usar_gpu=nombre != "solo_b_qaoa_frio", usar_qaoa=nombre != "solo_a_gpu",
                                       arranque_caliente=nombre == "completo")
            res = pipeline.ejecutar(inst, r, pi, c, semilla, optimo=optimo)
            valor, p_opt = res.valor, res.p_optimo_qaoa
        segundos = time.perf_counter() - inicio
        filas.append({"semilla": semilla, "valor": valor, "optimo": optimo, "brecha": (valor - optimo) / abs(optimo),
                      "exito": bool(valor <= optimo + 1e-9 * abs(optimo)), "p_optimo_qaoa": p_opt, "segundos": segundos})
    print(json.dumps({"filas": filas, "memoria_pico_mb": telemetria.memoria_pico_mb(),
                      "memoria_gpu_mb": telemetria.memoria_gpu_mb()}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        trabajador(sys.argv[1])
        sys.exit(0)
    log = telemetria.bitacora("h4_pipeline")
    g, k = cfg["tamano"]
    log.info("ablación con n = %d, %d semillas; M_max = %d MB, tau_max = %d s", g * k, len(CONFIG["semillas"]),
             cfg["m_max_mb"], cfg["tau_max_s"])
    salida = {}
    for nombre in CONFIGURACIONES:
        proceso = subprocess.run([sys.executable, __file__, nombre], capture_output=True, text=True, check=True)
        datos = json.loads(proceso.stdout.strip().splitlines()[-1])
        filas = datos["filas"]
        p_opt = [f["p_optimo_qaoa"] for f in filas if f["p_optimo_qaoa"] is not None]
        agregado = {"nombre": NOMBRES[nombre], "filas": filas,
                    "brecha": resumen([f["brecha"] for f in filas]), "exito": float(np.mean([f["exito"] for f in filas])),
                    "p_optimo_qaoa": resumen(p_opt) if p_opt else None,
                    "segundos": resumen([f["segundos"] for f in filas]), "memoria_pico_mb": datos["memoria_pico_mb"],
                    "memoria_gpu_mb": datos["memoria_gpu_mb"]}
        agregado["cumple"] = bool(agregado["memoria_pico_mb"] <= cfg["m_max_mb"]
                                  and agregado["segundos"]["media"] <= cfg["tau_max_s"])
        salida[nombre] = agregado
        log.info("%-52s brecha %.2e ± %.2e | éxito %3.0f %% | P* %s | %.3f ± %.3f s | pico %.0f MB | %s",
                 NOMBRES[nombre], agregado["brecha"]["media"], agregado["brecha"]["desv"], 100 * agregado["exito"],
                 "—" if not p_opt else f"{agregado['p_optimo_qaoa']['media']:.4f}", agregado["segundos"]["media"],
                 agregado["segundos"]["desv"], agregado["memoria_pico_mb"], "cumple" if agregado["cumple"] else "NO cumple")
    garantia = all(c["brecha"] <= a["brecha"] + 1e-12 for c, a in zip(salida["completo"]["filas"], salida["solo_a_gpu"]["filas"]))
    log.info("garantía f(x*) <= f(x_GPU) en las %d semillas: %s", len(CONFIG["semillas"]), "se cumple" if garantia else "NO se cumple")
    telemetria.guardar("h4_pipeline", {"entorno": telemetria.entorno(), "config": cfg, "configuraciones": salida,
                                       "garantia_nunca_peor": garantia})
