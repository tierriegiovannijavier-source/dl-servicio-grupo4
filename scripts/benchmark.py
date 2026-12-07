"""Mide tamaño, latencia (p50/p95), throughput, arranque en frío y RAM de un modelo.

Uso:
    python scripts/benchmark.py model/modelo_grupo4_q.tflite --n 100      # LiteRT, sin TensorFlow
    python scripts/benchmark.py model/modelo_grupo4.keras --n 100         # requiere TensorFlow

Cada petición clasifica 1 radiografía real (tests/data) ya preprocesada a 150 x 150 x 1.
El resultado se imprime y se guarda en reports/benchmark_<modelo>.json.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from app.modelo import preparar_imagen  # noqa: E402

CALENTAMIENTO = 10
IMAGEN = next((RAIZ / "tests" / "data" / "PNEUMONIA").iterdir())


def cargar_predictor(ruta: Path):
    if ruta.suffix == ".tflite":
        from app.modelo import Predictor

        return Predictor(ruta).probabilidades

    import keras
    import tensorflow as tf

    modelo = keras.models.load_model(ruta)
    llamada = tf.function(lambda z: modelo(z, training=False))
    return lambda x: llamada(x).numpy()


def cpu():
    try:
        for linea in Path("/proc/cpuinfo").read_text().splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", type=Path)
    parser.add_argument("--n", type=int, default=100, help="cantidad de peticiones medidas")
    args = parser.parse_args()

    proceso = psutil.Process()
    x = preparar_imagen(IMAGEN.read_bytes())

    t0 = time.perf_counter()
    predecir = cargar_predictor(args.modelo)
    predecir(x)
    arranque_ms = (time.perf_counter() - t0) * 1000  # carga del runtime + modelo + 1.ª predicción

    for _ in range(CALENTAMIENTO):
        predecir(x)
    latencias = []
    for _ in range(args.n):
        t = time.perf_counter()
        predecir(x)
        latencias.append((time.perf_counter() - t) * 1000)
    lat = np.array(latencias)

    resultado = {
        "modelo": args.modelo.name,
        "tamano_mb": round(args.modelo.stat().st_size / 1024**2, 2),
        "peticiones": args.n,
        "latencia_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "latencia_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "throughput_peticiones_s": round(1000 / float(lat.mean()), 1),
        "arranque_en_frio_ms": round(arranque_ms, 1),
        "ram_proceso_mb": round(proceso.memory_info().rss / 1024**2),
        "hardware": f"{cpu()} · {os.cpu_count()} vCPU · {round(psutil.virtual_memory().total / 1024**3)} GB RAM · "
        f"{platform.system()}",
    }
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    salida = RAIZ / "reports" / f"benchmark_{args.modelo.stem}.json"
    salida.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
