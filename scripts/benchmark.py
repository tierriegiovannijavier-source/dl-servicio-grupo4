"""Mide tamaño, latencia (p50/p95), throughput y RAM de un modelo .keras o .tflite.

Uso:
    python scripts/benchmark.py model/modelo_grupo4.keras --n 100
    python scripts/benchmark.py model/modelo_grupo4_q.tflite --n 100

Cada petición procesa 1 imagen de 150 x 150 x 1 (escala de grises), igual que el servicio.
El resultado se imprime y se guarda en reports/benchmark_<nombre>.json.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import psutil

ENTRADA = (1, 150, 150, 1)
CALENTAMIENTO = 10


def cargar_predictor(ruta: Path):
    """Devuelve una función predecir(x) según el formato del artefacto."""
    import tensorflow as tf

    if ruta.suffix == ".tflite":
        interprete = tf.lite.Interpreter(model_path=str(ruta), num_threads=os.cpu_count())
        interprete.allocate_tensors()
        entrada = interprete.get_input_details()[0]["index"]
        salida = interprete.get_output_details()[0]["index"]

        def predecir(x):
            interprete.set_tensor(entrada, x)
            interprete.invoke()
            return interprete.get_tensor(salida)

        return predecir

    import keras

    modelo = keras.models.load_model(ruta)
    llamada = tf.function(lambda z: modelo(z, training=False))
    return lambda x: llamada(x).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", type=Path)
    parser.add_argument("--n", type=int, default=100, help="cantidad de peticiones medidas")
    args = parser.parse_args()

    proceso = psutil.Process()
    ram_inicial = proceso.memory_info().rss

    t0 = time.perf_counter()
    predecir = cargar_predictor(args.modelo)
    x = np.random.default_rng(42).uniform(0, 255, ENTRADA).astype("float32")
    predecir(x)
    arranque_ms = (time.perf_counter() - t0) * 1000  # carga + primera predicción (arranque en frío)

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
        "ram_incremento_mb": round((proceso.memory_info().rss - ram_inicial) / 1024**2),
        "hardware": f"{platform.processor() or platform.machine()} · {os.cpu_count()} vCPU · "
                    f"{round(psutil.virtual_memory().total / 1024**3)} GB RAM",
        "nota": "Latencia del modelo (sin HTTP). La latencia de la API se mide en el Hito 2.",
    }
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    salida = Path("reports") / f"benchmark_{args.modelo.stem}.json"
    salida.parent.mkdir(exist_ok=True)
    salida.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
