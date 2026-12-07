"""Pruebas unitarias de la API (/health y /predict)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_BYTES, app

DATOS = Path(__file__).parent / "data"
IMAGEN_NEUMONIA = sorted((DATOS / "PNEUMONIA").iterdir())[0]
IMAGEN_NORMAL = sorted((DATOS / "NORMAL").iterdir())[0]


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:  # "with" ejecuta la carga del modelo
        yield c


def enviar(cliente, nombre, contenido, tipo="image/jpeg"):
    return cliente.post("/predict", files={"archivo": (nombre, contenido, tipo)})


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["estado"] == "ok"
    assert cuerpo["modelo"].endswith(".tflite")


def test_predict_devuelve_clase_probabilidades_y_tiempo(cliente):
    r = enviar(cliente, IMAGEN_NEUMONIA.name, IMAGEN_NEUMONIA.read_bytes())
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["clase"] in {"NORMAL", "NEUMONIA"}
    assert set(cuerpo["probabilidades"]) == {"NORMAL", "NEUMONIA"}
    assert abs(sum(cuerpo["probabilidades"].values()) - 1) < 1e-3
    assert cuerpo["tiempo_inferencia_ms"] < 300  # requisito del cliente
    assert "X-Tiempo-Respuesta-ms" in r.headers


def test_predict_acepta_png(cliente):
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.open(IMAGEN_NORMAL).save(buffer, format="PNG")
    r = enviar(cliente, "radiografia.png", buffer.getvalue(), "image/png")
    assert r.status_code == 200


def test_rechaza_tipo_no_permitido(cliente):
    r = enviar(cliente, "notas.txt", b"no soy una imagen", "text/plain")
    assert r.status_code == 415


def test_rechaza_imagen_corrupta(cliente):
    r = enviar(cliente, "falsa.jpg", b"\xff\xd8\xff" + b"0" * 100)
    assert r.status_code == 400


def test_rechaza_archivo_demasiado_grande(cliente):
    r = enviar(cliente, "grande.jpg", b"0" * (MAX_BYTES + 1))
    assert r.status_code == 413


def test_falta_archivo(cliente):
    r = cliente.post("/predict")
    assert r.status_code == 422
