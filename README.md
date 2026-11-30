# dl-servicio-grupo4 · Clasificación de radiografías de tórax como servicio

**Machine Learning (TIEL26) · INACAP La Serena · Grupo 4: Tierrie Jara y Emilio Vergara**
Actividad: *Del modelo al servicio* · Caso A – Visión

Prototipo de servicio de inferencia que clasifica una radiografía de tórax como **NORMAL** o **NEUMONÍA**,
pensado para apoyar la priorización de exámenes en un centro de salud de la Región de Coquimbo.
Requisito del cliente: responder en **menos de 300 ms** por petición en CPU con **≤ 4 GB de RAM**.

> El modelo es una herramienta de apoyo y no reemplaza el diagnóstico médico.

## Estado

| Hito | Contenido | Estado |
|---|---|---|
| Hito 1 · Avance (30 %) | Baseline entrenado, métricas y benchmark inicial | ✅ Este repositorio |
| Hito 2 · Entrega final (70 %) | Optimización TFLite, API FastAPI, Docker, GitHub Actions, despliegue | En desarrollo |

## Modelo baseline

- **Arquitectura:** MobileNetV2 preentrenada en ImageNet (capas congeladas) + capa softmax de 2 clases.
- **Datos:** Chest X-Ray Images (Pneumonia), Kermany et al. (2018) — 5.856 radiografías.
  División por paciente (semilla 42): 4.401 entrenamiento · 805 validación · 624 prueba.
- **Entrenamiento:** Google Colab con GPU T4, TensorFlow 2.21 — ver `notebooks/01_baseline.ipynb`.

| Métrica (conjunto de prueba, 624 imágenes) | Valor |
|---|---|
| Accuracy | 83,2 % |
| F1 macro | 0,800 |
| Recall neumonía | 98,5 % (6 falsos negativos) |
| Recall normal | 57,7 % |
| Accuracy en validación | 95,8 % |

| Benchmark del modelo (CPU, 100 peticiones de 1 imagen) | Valor |
|---|---|
| Tamaño del artefacto | 9,22 MB |
| Latencia p50 / p95 | 9,5 ms / 12,9 ms |
| Throughput | 101,6 peticiones/s |
| RAM del proceso | 824 MB |

Detalle en `reports/metricas_baseline.json` y `reports/benchmark_modelo_grupo4.json`.

## Reproducir

```bash
# 1. Entorno
python -m venv .venv
# Windows: .venv\Scripts\activate   ·   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 2. Benchmark del modelo baseline (100 peticiones)
python scripts/benchmark.py model/modelo_grupo4.keras --n 100
```

Para reentrenar: abrir `notebooks/01_baseline.ipynb` en Google Colab, activar GPU T4 y colocar
`Chest X-Ray Images (Pneumonia).zip` en la raíz de Mi unidad (Google Drive).

## Estructura

```
dl-servicio-grupo4/
├── model/modelo_grupo4.keras        # modelo baseline
├── notebooks/01_baseline.ipynb      # entrenamiento y métricas (ejecutado)
├── scripts/benchmark.py             # latencia p50/p95, throughput, RAM
├── reports/                         # métricas y resultados del benchmark
└── requirements.txt
```

En el Hito 2 se agregan `app/main.py`, `tests/`, `Dockerfile` y `.github/workflows/ci.yml`.

## Referencias

- Kermany, D., Zhang, K. & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data. https://doi.org/10.17632/rscbjbr9sj.2
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*.
