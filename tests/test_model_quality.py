"""Prueba de calidad del modelo: falla si la accuracy en el set de control cae bajo el umbral.

El set de control (tests/data) son 64 radiografías fijas del conjunto de prueba
(24 NORMAL y 40 NEUMONIA, misma proporción que el conjunto completo).
El umbral se define en el plan de acción y puede cambiarse con la variable UMBRAL_ACCURACY.
"""

import os
from pathlib import Path

import numpy as np

from app.modelo import Predictor

UMBRAL_ACCURACY = float(os.getenv("UMBRAL_ACCURACY", "0.80"))
UMBRAL_RECALL_NEUMONIA = float(os.getenv("UMBRAL_RECALL_NEUMONIA", "0.90"))
DATOS = Path(__file__).parent / "data"


def evaluar():
    predictor = Predictor()
    reales, predichas = [], []
    for etiqueta, carpeta in enumerate(["NORMAL", "PNEUMONIA"]):
        for ruta in sorted((DATOS / carpeta).iterdir()):
            reales.append(etiqueta)
            predichas.append(int(predictor.predecir(ruta.read_bytes())["clase"] == "NEUMONIA"))
    return np.array(reales), np.array(predichas)


def test_calidad_del_modelo():
    y, pred = evaluar()
    accuracy = float(np.mean(y == pred))
    recall_neumonia = float(np.mean(pred[y == 1] == 1))
    print(
        f"\naccuracy={accuracy:.3f} (umbral {UMBRAL_ACCURACY}) | "
        f"recall neumonía={recall_neumonia:.3f} (umbral {UMBRAL_RECALL_NEUMONIA})"
    )
    assert accuracy >= UMBRAL_ACCURACY, f"Accuracy {accuracy:.3f} bajo el umbral {UMBRAL_ACCURACY}"
    assert recall_neumonia >= UMBRAL_RECALL_NEUMONIA, (
        f"Recall de neumonía {recall_neumonia:.3f} bajo el umbral {UMBRAL_RECALL_NEUMONIA}"
    )
