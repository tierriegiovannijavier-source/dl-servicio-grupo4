"""Prueba de carga simple contra la API en ejecución: N peticiones a /predict.

Uso (con el servicio levantado en Docker):
    python scripts/prueba_carga.py --url http://localhost:8000 --n 100
Mide la latencia de extremo a extremo (HTTP + preprocesamiento + inferencia) y la guarda en
reports/prueba_carga_api.json.
"""

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
IMAGENES = sorted((RAIZ / "tests" / "data").glob("*/*"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    latencias, errores = [], 0
    with httpx.Client(base_url=args.url, timeout=10) as cliente:
        cliente.get("/health").raise_for_status()
        inicio_total = time.perf_counter()
        for i in range(args.n):
            imagen = IMAGENES[i % len(IMAGENES)]
            t = time.perf_counter()
            r = cliente.post("/predict", files={"archivo": (imagen.name, imagen.read_bytes(), "image/jpeg")})
            latencias.append((time.perf_counter() - t) * 1000)
            errores += r.status_code != 200
        total_s = time.perf_counter() - inicio_total

    lat = np.array(latencias)
    resultado = {
        "url": args.url,
        "peticiones": args.n,
        "errores": errores,
        "latencia_p50_ms": round(float(np.percentile(lat, 50)), 1),
        "latencia_p95_ms": round(float(np.percentile(lat, 95)), 1),
        "latencia_max_ms": round(float(lat.max()), 1),
        "throughput_peticiones_s": round(args.n / total_s, 1),
        "cumple_300_ms": bool(np.percentile(lat, 95) < 300),
    }
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    (RAIZ / "reports" / "prueba_carga_api.json").write_text(json.dumps(resultado, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
