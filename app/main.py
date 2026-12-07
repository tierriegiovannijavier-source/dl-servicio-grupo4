"""API de inferencia: clasifica radiografías de tórax como NORMAL o NEUMONIA.

Ejecutar:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Documentación interactiva: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image, UnidentifiedImageError

from app.modelo import RUTA_MODELO, Predictor

VERSION = "1.0.0"
MAX_MB = float(os.getenv("MAX_MB", "5"))
MAX_BYTES = int(MAX_MB * 1024 * 1024)
TIPOS_PERMITIDOS = {"image/jpeg", "image/png"}
Image.MAX_IMAGE_PIXELS = 50_000_000  # protege contra imágenes "bomba" de descompresión

# Registro de cada petición en consola y en logs/peticiones.log
CARPETA_LOGS = Path(os.getenv("CARPETA_LOGS", "logs"))
CARPETA_LOGS.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(CARPETA_LOGS / "peticiones.log", encoding="utf-8")],
)
log = logging.getLogger("servicio")


@asynccontextmanager
async def lifespan(app: FastAPI):
    inicio = time.perf_counter()
    app.state.predictor = Predictor(RUTA_MODELO)
    log.info("Modelo %s cargado en %.0f ms", RUTA_MODELO.name, (time.perf_counter() - inicio) * 1000)
    yield


app = FastAPI(
    title="Servicio de clasificación de radiografías de tórax",
    description="Grupo 4 · Machine Learning (TIEL26) · INACAP La Serena. "
    "Herramienta de apoyo: no reemplaza el diagnóstico médico.",
    version=VERSION,
    lifespan=lifespan,
)


@app.middleware("http")
async def registrar_peticion(request: Request, call_next):
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    ms = (time.perf_counter() - inicio) * 1000
    respuesta.headers["X-Tiempo-Respuesta-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %s | %.1f ms", request.method, request.url.path, respuesta.status_code, ms)
    return respuesta


@app.get("/", include_in_schema=False)
def inicio():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    """Estado del servicio y del modelo cargado."""
    return {
        "estado": "ok",
        "version": VERSION,
        "modelo": RUTA_MODELO.name,
        "tamano_modelo_mb": round(RUTA_MODELO.stat().st_size / 1024**2, 2),
    }


@app.post("/predict")
async def predict(request: Request, archivo: UploadFile = File(..., description="Radiografía JPG o PNG")):
    """Clasifica una radiografía de tórax y devuelve la clase, las probabilidades y el tiempo."""
    if archivo.content_type not in TIPOS_PERMITIDOS:
        raise HTTPException(415, f"Tipo de archivo no permitido ({archivo.content_type}). Use JPG o PNG.")
    datos = await archivo.read(MAX_BYTES + 1)
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, f"El archivo supera el máximo de {MAX_MB:g} MB.")
    if not datos:
        raise HTTPException(400, "El archivo está vacío.")

    inicio = time.perf_counter()
    try:
        resultado = request.app.state.predictor.predecir(datos)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise HTTPException(400, "El archivo no es una imagen válida.") from error
    tiempo_ms = round((time.perf_counter() - inicio) * 1000, 1)

    log.info(
        "predict | %s | %s (%.3f) | inferencia %.1f ms",
        archivo.filename,
        resultado["clase"],
        resultado["confianza"],
        tiempo_ms,
    )
    return {"archivo": archivo.filename, **resultado, "tiempo_inferencia_ms": tiempo_ms}
