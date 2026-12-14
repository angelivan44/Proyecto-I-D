"""Módulo 3. Instrumentación: tiempo, memoria y registro de ejecución."""
from __future__ import annotations

import json
import logging
import platform
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def memoria_pico_mb() -> float:
    """Memoria residente máxima del proceso. En macOS ru_maxrss viene en bytes; en Linux, en kB."""
    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return pico / (1024 ** 2) if sys.platform == "darwin" else pico / 1024


def memoria_gpu_mb() -> float:
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / (1024 ** 2)
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


@contextmanager
def cronometro(registro: dict, clave: str):
    inicio = time.perf_counter()
    try:
        yield
    finally:
        registro[clave] = time.perf_counter() - inicio


def entorno() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "sistema": f"{platform.system()} {platform.release()}", "maquina": platform.machine(),
            "procesador": platform.processor() or platform.machine(),
            "gpu_mps": bool(torch.backends.mps.is_available()), "cuda": bool(torch.cuda.is_available())}


def bitacora(nombre: str, carpeta: str = "resultados") -> logging.Logger:
    """Registro en consola y en resultados/<nombre>.log."""
    Path(carpeta).mkdir(exist_ok=True)
    log = logging.getLogger(nombre)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    formato = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for manejador in (logging.StreamHandler(sys.stdout), logging.FileHandler(Path(carpeta) / f"{nombre}.log", mode="w")):
        manejador.setFormatter(formato)
        log.addHandler(manejador)
    return log


def guardar(nombre: str, datos: dict, carpeta: str = "resultados") -> Path:
    Path(carpeta).mkdir(exist_ok=True)
    ruta = Path(carpeta) / f"{nombre}.json"
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return ruta
