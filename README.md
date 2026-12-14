# MC-QUBO: despacho estocástico comprimido por momentos y pipeline GPU → WS-QAOA

Prototipo experimental del Proyecto I+D. Escribe el despacho económico bajo incertidumbre solar
como un QUBO cuyo tamaño no depende del número de escenarios y lo resuelve con un pipeline de dos
etapas: recocido paralelo con intercambio de réplicas en GPU y QAOA con arranque en caliente
(simulado con vector de estado).

## Qué contiene

| Ruta | Módulo | Contenido |
|---|---|---|
| `mcqubo/ingesta.py` | 1. Ingesta y preprocesamiento | Escenarios (sintéticos o CSV) y reducción a dos momentos en O(S) |
| `mcqubo/qubo.py` | 2. Núcleo | Instancia, matriz Q y costo directo de referencia |
| `mcqubo/exacto.py` | 2. Núcleo | Fuerza bruta y programación dinámica exacta |
| `mcqubo/recocido.py` | 2. Núcleo | Recocido secuencial (CPU) y paralelo con intercambio de réplicas (GPU) |
| `mcqubo/qaoa.py` | 2. Núcleo | Simulador de QAOA en frío y con arranque en caliente; modelo de ruido |
| `mcqubo/pipeline.py` | 2. Núcleo | Pipeline completo y selección final |
| `mcqubo/telemetria.py` | 3. Instrumentación | Tiempo, memoria pico, registro y entorno |
| `mcqubo/__main__.py`, `config/` | 4. Interfaz experimental | Línea de comandos y archivos JSON con parámetros y semillas |
| `experimentos/` | | Un script por hipótesis (H1 a H4) y el generador de figuras |
| `resultados/`, `figuras/` | | Registros, datos en JSON y gráficos de las corridas reportadas |
| `tests/` | | 14 pruebas unitarias numéricas y de casos borde |

## Cómo reproducir

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=.

.venv/bin/python -m pytest tests                       # verificación interna
.venv/bin/python -m mcqubo --config config/despacho_pa1.json

.venv/bin/python experimentos/h1_compresion.py         # H1: exactitud y tamaño frente a S
.venv/bin/python experimentos/h2_recocido.py           # H2: GPU frente a CPU y al óptimo exacto
.venv/bin/python experimentos/h3_qaoa.py               # H3: WS-QAOA frente a QAOA en frío y GPU
.venv/bin/python experimentos/h4_pipeline.py           # H4: ablación y restricciones
.venv/bin/python experimentos/figuras.py
```

Las semillas y los parámetros están en `config/experimentos.json`. Los resultados de calidad son
reproducibles con las mismas semillas; los tiempos dependen del equipo.

## Resultados (Apple M4 Pro, 24 GB, GPU por Metal/MPS, PyTorch 2.15)

| Hipótesis | Resultado |
|---|---|
| H1. La compresión es exacta y el tamaño no depende de S | **Validada.** Error relativo ≤ 2,2 × 10⁻¹⁵ con S de 3 a 10⁷; siempre n qubits |
| H2. El recocido paralelo en GPU alcanza el óptimo y reduce el TTS | **Parcial.** Óptimo en el 100 % de las instancias hasta n = 40 y en el 50 % con n = 80; menor TTS que el secuencial solo desde n = 16 |
| H3. WS-QAOA supera a QAOA en frío y a la GPU sola | **Rechazada** en n ≤ 20: diferencia no significativa (Wilcoxon, p ≥ 0,13) y la GPU sola gana con el mismo presupuesto |
| H4. El pipeline nunca es peor que la GPU y cumple las restricciones | **Validada** (10 de 10 semillas; 0,9 s y 419 MB con n = 16) |

Hallazgo adicional: sin restricciones de red el costo depende solo de la generación total, y el
problema se resuelve de forma exacta con programación dinámica en milisegundos. Las heurísticas
solo se justifican si el modelo incorpora restricciones que rompan esa estructura.

## Límites

- Los escenarios son sintéticos (Beta(2,3)); no se usaron datos medidos del COES.
- QAOA se simula con vector de estado: no hay hardware cuántico y el tamaño máximo es n = 20.
- La «GPU» es la integrada del equipo (Metal), programada con PyTorch, no un kernel CUDA.
