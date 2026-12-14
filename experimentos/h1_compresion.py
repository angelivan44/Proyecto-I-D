"""H1. La compresión por momentos es exacta y el tamaño del QUBO no depende de S."""
import time

import numpy as np

from comun import CONFIG
from mcqubo import exacto, ingesta, qubo, telemetria

log = telemetria.bitacora("h1_compresion")
cfg = CONFIG["h1"]
filas = []
for nombre, inst in (("PA1 (n = 6)", qubo.caso_pa1()), ("sintético (n = 12)", qubo.instancia_aleatoria(4, 3, 11))):
    estados = exacto.todos_los_estados(inst.n)
    if estados.shape[0] > 256:                        # 256 estados al azar bastan para comparar
        estados = estados[np.random.default_rng(1).choice(estados.shape[0], 256, replace=False)]
    for s in cfg["escenarios"]:
        if s == 3 and inst.n == 6:
            r, pi = np.array([0.0, 20.0, 40.0]), np.array([0.3, 0.5, 0.2])
        else:
            r, pi = ingesta.escenarios_sinteticos(s, 0.4 * inst.demanda, 11)
        tiempos = []
        for _ in range(cfg["repeticiones"]):
            t = time.perf_counter()
            mom = ingesta.reducir(r, pi, inst.demanda)
            q, const = qubo.construir(inst, mom)
            tiempos.append(time.perf_counter() - t)
        directo = np.concatenate([qubo.costo_directo(inst, r, pi, bloque) for bloque in np.array_split(estados, len(estados) if s >= 10 ** 6 else 16)])
        error = float(np.max(np.abs(qubo.energia(q, estados) + const - directo) / np.abs(directo)))
        extensiva = qubo.qubits_forma_extensiva(inst.n, s)
        fila = {"caso": nombre, "S": s, "qubits": int(q.shape[0]), "ms_mediana": 1e3 * float(np.median(tiempos)),
                "error_relativo_max": error, "qubits_extensiva": extensiva,
                "memoria_q_extensiva_bytes": 8 * extensiva ** 2, "cumple": error <= cfg["umbral_error"]}
        filas.append(fila)
        log.info("%-18s S=%-8d qubits=%d  construir=%.3f ms  error=%.2e  extensiva=%d qubits  %s", nombre, s,
                 fila["qubits"], fila["ms_mediana"], error, extensiva, "CUMPLE" if fila["cumple"] else "NO CUMPLE")

# Tiempo de construcción frente a S: pendiente en escala log-log (1 = lineal). Con S pequeño domina el costo fijo.
grandes = [f for f in filas if f["caso"].startswith("PA1") and f["S"] >= 100000]
pendiente = float(np.polyfit(np.log([f["S"] for f in grandes]), np.log([f["ms_mediana"] for f in grandes]), 1)[0])
log.info("pendiente log-log del tiempo frente a S (S >= 10^5): %.2f", pendiente)
valida = all(f["cumple"] for f in filas) and len({f["qubits"] for f in filas if f["caso"].startswith("PA1")}) == 1
log.info("H1 %s", "VALIDADA" if valida else "RECHAZADA")
telemetria.guardar("h1_compresion", {"entorno": telemetria.entorno(), "filas": filas, "pendiente_loglog": pendiente,
                                     "validada": valida})
