"""Evalúa un modelo (.keras o .tflite) sobre una carpeta con subcarpetas NORMAL y PNEUMONIA.

Uso:
    python scripts/evaluar.py model/modelo_grupo4_q.tflite datos/test
    python scripts/evaluar.py model/modelo_grupo4.keras datos/test      # requiere TensorFlow
Guarda el resultado en reports/evaluacion_<modelo>.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402

CARPETAS = {"NORMAL": 0, "PNEUMONIA": 1}
EXT = {".jpeg", ".jpg", ".png"}


def listar(carpeta: Path):
    rutas, etiquetas = [], []
    for nombre, etiqueta in CARPETAS.items():
        for ruta in sorted((carpeta / nombre).iterdir()):
            if ruta.suffix.lower() in EXT:
                rutas.append(ruta)
                etiquetas.append(etiqueta)
    return rutas, np.array(etiquetas)


def metricas(y, pred):
    def recall(c):
        return float(np.mean(pred[y == c] == c))

    def f1(c):
        tp = np.sum((pred == c) & (y == c))
        p = tp / max(np.sum(pred == c), 1)
        r = tp / max(np.sum(y == c), 1)
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)

    return {
        "imagenes": int(len(y)),
        "accuracy": round(float(np.mean(pred == y)), 4),
        "f1_macro": round((f1(0) + f1(1)) / 2, 4),
        "recall_neumonia": round(recall(1), 4),
        "recall_normal": round(recall(0), 4),
        "matriz_confusion": {
            "VN": int(np.sum((y == 0) & (pred == 0))),
            "FP": int(np.sum((y == 0) & (pred == 1))),
            "FN": int(np.sum((y == 1) & (pred == 0))),
            "VP": int(np.sum((y == 1) & (pred == 1))),
        },
    }


def predecir_tflite(ruta_modelo, rutas):
    from app.modelo import Predictor

    predictor = Predictor(ruta_modelo)
    return np.array([predictor.predecir(r.read_bytes())["clase"] == "NEUMONIA" for r in rutas], dtype=int)


def predecir_keras(ruta_modelo, rutas):
    """Mismo preprocesamiento que el notebook de entrenamiento (tf.io + tf.image.resize)."""
    import keras
    import tensorflow as tf

    modelo = keras.models.load_model(ruta_modelo)
    salida = []
    for r in rutas:
        img = tf.io.decode_image(tf.io.read_file(str(r)), channels=1, expand_animations=False)
        img = tf.image.resize(img, (150, 150))[None, ...]
        salida.append(int(np.argmax(modelo(img, training=False)[0])))
    return np.array(salida)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", type=Path)
    parser.add_argument("carpeta", type=Path)
    args = parser.parse_args()

    rutas, y = listar(args.carpeta)
    fn = predecir_tflite if args.modelo.suffix == ".tflite" else predecir_keras
    resultado = {"modelo": args.modelo.name, "carpeta": str(args.carpeta), **metricas(y, fn(args.modelo, rutas))}
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    salida = RAIZ / "reports" / f"evaluacion_{args.modelo.stem}.json"
    salida.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
