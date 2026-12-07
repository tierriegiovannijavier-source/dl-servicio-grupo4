"""Exporta el modelo baseline (.keras) a TensorFlow Lite con cuantización de rango dinámico.

Uso (requiere TensorFlow, ver requirements-ml.txt):
    python scripts/optimizar.py
Genera model/modelo_grupo4_q.tflite (pesos en 8 bits, activaciones en float).
"""

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import tensorflow as tf

RAIZ = Path(__file__).resolve().parent.parent
ORIGEN = RAIZ / "model" / "modelo_grupo4.keras"
DESTINO = RAIZ / "model" / "modelo_grupo4_q.tflite"


def main():
    modelo = keras.models.load_model(ORIGEN)
    conversor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    conversor.optimizations = [tf.lite.Optimize.DEFAULT]  # cuantización de rango dinámico
    DESTINO.write_bytes(conversor.convert())
    antes, despues = ORIGEN.stat().st_size / 1024**2, DESTINO.stat().st_size / 1024**2
    print(f"{ORIGEN.name}: {antes:.2f} MB  ->  {DESTINO.name}: {despues:.2f} MB ({(despues - antes) / antes:+.1%})")


if __name__ == "__main__":
    main()
