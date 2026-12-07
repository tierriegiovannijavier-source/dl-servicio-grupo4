# dl-servicio-grupo4 · Clasificación de radiografías de tórax como servicio

**Machine Learning (TIEL26) · INACAP La Serena · Grupo 4: Tierrie Jara y Emilio Vergara**
Actividad *Del modelo al servicio* · Caso A – Visión

Servicio de inferencia que clasifica una radiografía de tórax como **NORMAL** o **NEUMONIA**, como apoyo a la
priorización de exámenes en un centro de salud de la Región de Coquimbo. Requisito del cliente: responder en
**menos de 300 ms** en CPU con **≤ 4 GB de RAM**. *Es una herramienta de apoyo y no reemplaza el diagnóstico médico.*

![CI](https://github.com/tierriegiovannijavier-source/dl-servicio-grupo4/actions/workflows/ci.yml/badge.svg)

## Resultados

| | Original (.keras) | Optimizado (.tflite cuantizado) |
|---|---:|---:|
| Accuracy / F1 macro (624 imágenes de prueba) | 83,2 % / 0,800 | 84,8 % / 0,824 |
| Recall neumonía | 98,5 % | 97,4 % |
| Tamaño | 9,22 MB | 2,43 MB |
| Latencia p50 / p95 (1 petición) | 16,1 / 21,8 ms | 4,2 / 5,2 ms |
| RAM en inferencia | 724 MB | 71 MB |

API completa (100 peticiones HTTP): **p95 = 28 ms**. Detalle en [`reports/tabla_metricas.md`](reports/tabla_metricas.md).

## Arquitectura

```
Datos (Chest X-Ray) → Modelo (MobileNetV2, Colab T4) → Artefacto (.keras → .tflite cuantizado)
→ API FastAPI (/health, /predict) → Contenedor Docker (python:3.12-slim + LiteRT) → Despliegue (local / EC2)
                                    ↑ GitHub Actions: lint → pruebas API + calidad del modelo → build Docker
```

## 1. Ejecutar con Docker (recomendado)

Requisito: Docker Desktop encendido (*Engine running*). Desde la carpeta del repositorio, en PowerShell:

```powershell
docker build -t dl-servicio-grupo4 .
docker run -d --name servicio -p 8000:8000 dl-servicio-grupo4
```

- Documentación interactiva para probar `/predict` subiendo una imagen: **http://localhost:8000/docs**
- Estado: http://localhost:8000/health

```powershell
curl.exe -F "archivo=@tests/data/PNEUMONIA/person100_bacteria_479.jpeg;type=image/jpeg" http://localhost:8000/predict
docker logs -f servicio     # registro de cada petición con su tiempo de respuesta
docker stats servicio       # CPU y RAM del contenedor
docker rm -f servicio       # detener y eliminar
```

Respuesta de ejemplo:

```json
{"archivo": "person100_bacteria_479.jpeg", "clase": "NEUMONIA", "confianza": 0.9997,
 "probabilidades": {"NORMAL": 0.0003, "NEUMONIA": 0.9997}, "tiempo_inferencia_ms": 15.8}
```

Cada respuesta incluye además el encabezado `X-Tiempo-Respuesta-ms`.

## 2. Ejecutar sin Docker (desarrollo)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload          # servicio en http://localhost:8000
pytest -v                              # pruebas de la API y de calidad del modelo
ruff check .                           # lint
python scripts/prueba_carga.py --n 100 # 100 peticiones contra el servicio en ejecución
python scripts/benchmark.py model/modelo_grupo4_q.tflite --n 100
```

Para reconvertir o evaluar el modelo `.keras` se necesita TensorFlow: `pip install -r requirements-ml.txt`, luego
`python scripts/optimizar.py` y `python scripts/evaluar.py <modelo> <carpeta con NORMAL/ y PNEUMONIA/>`.

## 3. Integración continua (GitHub Actions)

`.github/workflows/ci.yml` se ejecuta en cada push a `main`, en cada pull request y manualmente:

1. **Lint** con ruff.
2. **Pruebas de la API** (`tests/test_api.py`): `/health`, `/predict` con JPG y PNG, rechazo de archivos no permitidos,
   corruptos o mayores a 5 MB.
3. **Calidad del modelo** (`tests/test_model_quality.py`): evalúa 64 radiografías de control y **falla si la accuracy
   es menor a 0,80 o el recall de neumonía menor a 0,90** (umbrales del plan de acción).
4. **Build de la imagen Docker**, levantamiento del contenedor y prueba de `/health` y `/predict`.

Para demostrar que el pipeline detecta problemas, basta con subir el umbral en `ci.yml`
(`UMBRAL_ACCURACY: "0.95"`): el paso 3 falla y la imagen no se construye.

## 4. Despliegue en AWS Academy Learner Lab (menos de 10 minutos)

1. **Start Lab** y abrir la consola de AWS cuando el indicador esté en verde.
2. EC2 → **Launch instance**: Amazon Linux 2023, tipo `t3.small` o `t3.medium`, par de claves `vockey`.
3. Security Group: puerto **8000** (y 22) con origen **My IP**, no `0.0.0.0/0`.
4. En *Advanced details → User data*, pegar `scripts/ec2_user_data.sh`. Si el repositorio es privado, usar en
   `REPO_URL` un token de solo lectura (no subir ese cambio al repositorio).
5. Esperar 3–5 minutos y abrir `http://<IP pública>:8000/docs`.

Al terminar la sesión del Learner Lab la instancia se detiene; para volver a usarla basta con iniciarla
(el contenedor tiene `--restart unless-stopped`) o repetir estos pasos.

## Seguridad

- Solo se aceptan archivos `image/jpeg` o `image/png` de hasta 5 MB (`MAX_MB`); imágenes inválidas devuelven 400.
- Límite de 50 megapíxeles por imagen para evitar bombas de descompresión.
- El contenedor corre con un usuario sin privilegios; no hay credenciales en el repositorio (`.env` está en `.gitignore`).

## Estructura

```
dl-servicio-grupo4/
├── .github/workflows/ci.yml       # lint + pruebas + calidad del modelo + build Docker
├── app/main.py                    # API FastAPI: /health, /predict, log de peticiones
├── app/modelo.py                  # carga del modelo TFLite y preprocesamiento
├── model/                         # modelo_grupo4.keras (original) y modelo_grupo4_q.tflite (optimizado)
├── notebooks/01_baseline.ipynb    # entrenamiento y métricas del baseline (Colab, GPU T4)
├── scripts/                       # optimizar, evaluar, benchmark, prueba de carga, user data EC2
├── tests/                         # test_api.py, test_model_quality.py y 64 imágenes de control
├── reports/                       # métricas y resultados de las mediciones
├── Dockerfile
└── requirements*.txt              # servicio · desarrollo · ML
```

## Referencias

- Kermany, D., Zhang, K. & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
  Classification*. Mendeley Data. https://doi.org/10.17632/rscbjbr9sj.2
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*.
- Google AI Edge. *Post-training quantization (LiteRT)*. https://ai.google.dev/edge/litert/models/post_training_quantization
