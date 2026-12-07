"""Carga del modelo TFLite y predicción de una radiografía.

El preprocesamiento replica el del entrenamiento (notebooks/01_baseline.ipynb):
imagen en escala de grises, redimensionada a 150 x 150 con interpolación bilineal
(misma fórmula que tf.image.resize) y valores 0-255. La normalización a [0, 1]
la hace la capa Rescaling que está dentro del modelo.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

try:  # Intérprete liviano (LiteRT), usado en Docker y en CI
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover - alternativa si solo está TensorFlow
    from tensorflow.lite import Interpreter  # type: ignore

CLASES = ("NORMAL", "NEUMONIA")
TAMANO = 150
RAIZ = Path(__file__).resolve().parent.parent
RUTA_MODELO = Path(os.getenv("RUTA_MODELO", RAIZ / "model" / "modelo_grupo4_q.tflite"))


def _redimensionar_bilineal(img: np.ndarray, alto: int, ancho: int) -> np.ndarray:
    """Interpolación bilineal con centros de píxel, igual a tf.image.resize(method='bilinear')."""
    h, w = img.shape

    def indices(n_in: int, n_out: int):
        escala = n_in / n_out
        pos = (np.arange(n_out) + 0.5) * escala - 0.5
        base = np.floor(pos)
        peso = (pos - base).astype(np.float32)
        bajo = np.clip(base, 0, n_in - 1).astype(int)
        alto_ = np.clip(base + 1, 0, n_in - 1).astype(int)
        return bajo, alto_, peso

    y0, y1, wy = indices(h, alto)
    x0, x1, wx = indices(w, ancho)
    img = img.astype(np.float32)
    arriba = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    abajo = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return arriba * (1 - wy)[:, None] + abajo * wy[:, None]


def preparar_imagen(datos: bytes) -> np.ndarray:
    """Convierte los bytes de una imagen en un tensor (1, 150, 150, 1) float32."""
    with Image.open(io.BytesIO(datos)) as img:
        gris = np.asarray(img.convert("L"))
    return _redimensionar_bilineal(gris, TAMANO, TAMANO)[None, :, :, None].astype(np.float32)


class Predictor:
    """Envuelve el intérprete TFLite para clasificar radiografías."""

    def __init__(self, ruta: Path | str = RUTA_MODELO, hilos: int | None = None):
        self.ruta = Path(ruta)
        self.interprete = Interpreter(model_path=str(self.ruta), num_threads=hilos or os.cpu_count())
        self.interprete.allocate_tensors()
        self._entrada = self.interprete.get_input_details()[0]["index"]
        self._salida = self.interprete.get_output_details()[0]["index"]

    def probabilidades(self, x: np.ndarray) -> np.ndarray:
        self.interprete.set_tensor(self._entrada, x)
        self.interprete.invoke()
        return self.interprete.get_tensor(self._salida)[0]

    def predecir(self, datos: bytes) -> dict:
        prob = self.probabilidades(preparar_imagen(datos))
        idx = int(np.argmax(prob))
        return {
            "clase": CLASES[idx],
            "confianza": round(float(prob[idx]), 4),
            "probabilidades": {c: round(float(p), 4) for c, p in zip(CLASES, prob)},
        }
