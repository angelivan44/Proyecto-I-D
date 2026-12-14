"""Genera las figuras del informe a partir de resultados/*.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent / "resultados"
F = Path(__file__).resolve().parent.parent / "figuras"
F.mkdir(exist_ok=True)
TEAL, AMBAR, ROJO, GRIS, NEGRO = "#0E7C7B", "#E8A317", "#C8452C", "#6B7785", "#14181F"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": NEGRO, "axes.labelcolor": NEGRO, "xtick.color": NEGRO, "ytick.color": NEGRO,
                     "axes.grid": True, "grid.color": "#E3E6EA", "grid.linewidth": 0.7, "legend.frameon": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def cargar(nombre):
    return json.loads((R / f"{nombre}.json").read_text())


# H1 -------------------------------------------------------------------------------------------
h1 = [f for f in cargar("h1_compresion")["filas"] if f["caso"].startswith("PA1")]
s = [f["S"] for f in h1]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.4))
a.loglog(s, [f["qubits_extensiva"] for f in h1], "o-", color=ROJO, label="Forma extensiva (n + 4S)")
a.loglog(s, [f["qubits"] for f in h1], "o-", color=TEAL, label="MC-QUBO (n = 6)")
a.set_xlabel("Escenarios S"); a.set_ylabel("Variables binarias (qubits)"); a.legend(loc="upper left")
a.set_title("Tamaño del problema", loc="left", fontweight="bold")
b.loglog(s, [f["ms_mediana"] for f in h1], "o-", color=TEAL)
b.set_xlabel("Escenarios S"); b.set_ylabel("Construcción de Q (ms, mediana de 5)")
b.set_title("Costo de procesar la incertidumbre", loc="left", fontweight="bold")
b2 = b.twinx(); b2.spines["right"].set_visible(True); b2.grid(False)
b2.semilogx(s, [max(f["error_relativo_max"], 1e-17) for f in h1], "s--", color=AMBAR)
b2.set_yscale("log"); b2.set_ylim(1e-17, 1e-10); b2.axhline(1e-12, color=GRIS, lw=0.8, ls=":")
b2.set_ylabel("Error relativo máximo", color=AMBAR); b2.text(s[0], 1.6e-12, r"umbral $10^{-12}$", color=GRIS, fontsize=8)
fig.tight_layout(); fig.savefig(F / "h1_compresion.png"); plt.close(fig)

# H2 -------------------------------------------------------------------------------------------
h2 = cargar("h2_recocido")["tamanos"]
n = [t["n"] for t in h2]


def mediana_finita(t, clave):
    v = np.array([c[clave] for c in t["corridas"]], dtype=float)
    return np.median(v) if np.isfinite(np.median(v)) else np.nan


fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
a.semilogy(n, [mediana_finita(t, "sec_tts_s") for t in h2], "o-", color=GRIS, label="Recocido secuencial (CPU)")
a.semilogy(n, [mediana_finita(t, "cpu_par_tts_s") for t in h2], "o-", color=AMBAR, label="Recocido paralelo (CPU)")
a.semilogy(n, [mediana_finita(t, "gpu_tts_s") for t in h2], "o-", color=TEAL, label="Recocido paralelo (GPU)")
a.semilogy(n, [t["pd_ms"]["media"] / 1e3 for t in h2], "s--", color=NEGRO, label="Programación dinámica (exacta)")
fb = [(t["n"], t["fb_ms"]["media"] / 1e3) for t in h2 if "fb_ms" in t]
a.semilogy([x for x, _ in fb], [y for _, y in fb], "^--", color=ROJO, label="Fuerza bruta (exacta)")
a.set_xlabel("Variables binarias n"); a.set_ylabel("Tiempo hasta la solución al 99 % (s)")
a.set_title("TTS al 99 % (mediana de 10 instancias)", loc="left", fontweight="bold"); a.legend(fontsize=8)
a.text(58, 2.5e-1, "n = 80: la mediana de las\nheurísticas no alcanza el óptimo", fontsize=8, color=GRIS)
ancho = 0.38
x = np.arange(len(n))
b.bar(x - ancho / 2, [100 * t["sec_exito"] for t in h2], ancho, color=GRIS, label="Secuencial (512 reinicios)")
b.bar(x + ancho / 2, [100 * t["gpu_exito"] for t in h2], ancho, color=TEAL, label="GPU (256 escaleras × 8 réplicas)")
b.set_xticks(x); b.set_xticklabels(n); b.set_xlabel("Variables binarias n"); b.set_ylabel("Instancias resueltas al óptimo (%)")
b.set_ylim(0, 135); b.set_yticks([0, 20, 40, 60, 80, 100]); b.legend(fontsize=8, loc="upper left"); b.set_title("Tasa de éxito con 300 barridos", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "h2_recocido.png"); plt.close(fig)

# H3 -------------------------------------------------------------------------------------------
h3 = cargar("h3_qaoa")
t3 = h3["tamanos"]
n3 = [t["n"] for t in t3]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
for clave, color, nombre in (("azar_p_optimo", GRIS, "Muestreo al azar"), ("frio_p_optimo", AMBAR, "QAOA en frío"),
                             ("caliente_p_optimo", TEAL, "WS-QAOA")):
    a.semilogy(n3, [t[clave]["media"] for t in t3], "o-", color=color, label=nombre)
a.set_xticks(n3); a.set_xlabel("Qubits n"); a.set_ylabel("P(medir el óptimo), media de 10 semillas")
a.set_title("Probabilidad del óptimo (p = 2, 150 evaluaciones)", loc="left", fontweight="bold"); a.legend(fontsize=8)
x = np.arange(len(n3)); ancho = 0.27
for i, (clave, color, nombre) in enumerate((("frio_exito", AMBAR, "QAOA en frío"), ("pipeline_exito", TEAL, "Etapa 1 limitada + WS-QAOA"),
                                            ("gpu_exito", NEGRO, "GPU sola, mismo presupuesto"))):
    b.bar(x + (i - 1) * ancho, [100 * t[clave] for t in t3], ancho, color=color, label=nombre)
b.set_xticks(x); b.set_xticklabels(n3); b.set_xlabel("Qubits n"); b.set_ylabel("Corridas que hallan el óptimo (%)")
b.set_ylim(0, 125); b.legend(fontsize=8, loc="upper right", ncol=1)
b.set_title("Éxito con el mismo presupuesto", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "h3_qaoa.png"); plt.close(fig)

# H3: sensibilidad a epsilon ------------------------------------------------------------------
eps = sorted(h3["sensibilidad_epsilon"], key=float)
fig, a = plt.subplots(figsize=(4.6, 3.2))
medias = [h3["sensibilidad_epsilon"][e]["p_optimo"]["media"] for e in eps]
desv = [h3["sensibilidad_epsilon"][e]["p_optimo"]["desv"] for e in eps]
a.errorbar([float(e) for e in eps], medias, yerr=desv, fmt="o-", color=TEAL, capsize=3, label="WS-QAOA")
n12 = next(t for t in t3 if t["n"] == 12)
a.axhline(n12["frio_p_optimo"]["media"], color=AMBAR, ls="--", label="QAOA en frío (ε = 0,5)")
a.axhline(n12["azar_p_optimo"]["media"], color=GRIS, ls=":", label="Azar")
a.set_xlabel("Regularización ε del arranque en caliente"); a.set_ylabel("P(medir el óptimo)")
a.set_title("Sensibilidad a ε (n = 12)", loc="left", fontweight="bold"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / "h3_epsilon.png"); plt.close(fig)

# H4 -------------------------------------------------------------------------------------------
h4 = cargar("h4_pipeline")["configuraciones"]
orden = ["techo_pd", "techo_fuerza_bruta", "sota_recocido_secuencial", "solo_a_gpu", "solo_b_qaoa_frio", "completo"]
etiquetas = ["PD exacta", "Fuerza bruta", "Recocido\nsecuencial", "Solo A\n(GPU)", "Solo B\n(QAOA)", "Completo\n(A + B)"]
colores = [NEGRO, ROJO, GRIS, TEAL, AMBAR, TEAL]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
a.bar(etiquetas, [100 * h4[k]["exito"] for k in orden], color=colores)
a.set_ylabel("Instancias resueltas al óptimo (%)"); a.set_ylim(0, 112)
a.set_title("Calidad (n = 16, 10 semillas)", loc="left", fontweight="bold")
for i, k in enumerate(orden):
    a.text(i, 100 * h4[k]["exito"] + 2, f"{100 * h4[k]['exito']:.0f} %", ha="center", fontsize=8)
b.bar(etiquetas, [h4[k]["segundos"]["media"] for k in orden], color=colores)
b.set_yscale("log"); b.set_ylabel("Tiempo por instancia (s)")
b.set_title("Latencia", loc="left", fontweight="bold")
for eje in (a, b):
    eje.tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig(F / "h4_ablacion.png"); plt.close(fig)
print("figuras:", sorted(p.name for p in F.glob("*.png")))
