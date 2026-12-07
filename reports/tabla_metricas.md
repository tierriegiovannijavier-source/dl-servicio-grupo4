# Tabla de métricas: modelo original vs. optimizado

Optimización aplicada: exportación a TensorFlow Lite con **cuantización de rango dinámico** (pesos en 8 bits).
Calidad medida sobre las **624 radiografías de prueba** (`scripts/evaluar.py`); velocidad y RAM con
**100 peticiones de 1 imagen** cada una (`scripts/benchmark.py`), ambos modelos en el mismo hardware.

| Métrica | Modelo original (.keras) | Modelo optimizado (.tflite) | Variación |
|---|---:|---:|---:|
| Accuracy en prueba | 83,2 % | 84,8 % | +1,6 pp |
| F1 macro en prueba | 0,800 | 0,824 | +3,0 % |
| Recall neumonía (falsos negativos) | 98,5 % (6) | 97,4 % (10) | −1,0 pp |
| Recall normal (falsos positivos) | 57,7 % (99) | 63,7 % (85) | +6,0 pp |
| Tamaño del artefacto | 9,22 MB | 2,43 MB | −73,6 % |
| Latencia p50 – 1 petición | 16,1 ms | 4,2 ms | −73,6 % |
| Latencia p95 – 1 petición | 21,8 ms | 5,2 ms | −76,3 % |
| Throughput | 59,1 pet./s | 228,2 pet./s | +286 % |
| RAM en inferencia (proceso) | 724 MB | 71 MB | −90,2 % |
| Arranque en frío (runtime + modelo) | 6.915 ms | 9,6 ms | −99,9 % |
| Runtime | TensorFlow 2.21 | LiteRT 2.4.1 (sin TensorFlow) | — |
| Hardware de prueba | Intel Xeon 2,1 GHz · 2 vCPU · 8 GB · Linux | Mismo | — |

**Servicio completo (API FastAPI, 100 peticiones HTTP a /predict, `scripts/prueba_carga.py`):**
p50 12,7 ms · p95 28,0 ms · máx. 36,9 ms · 66,9 pet./s · 0 errores · proceso del servicio ≈ 138 MB de RAM.
**Cumple el requisito del cliente (< 300 ms) con amplio margen.**

Nota: la latencia varía entre ejecuciones (±30 %) según la carga del equipo; las conclusiones no cambian.
