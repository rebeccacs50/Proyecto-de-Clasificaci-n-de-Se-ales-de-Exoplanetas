# Clasificación de señales de exoplanetas (Kepler) con redes neuronales

Proyecto final de Deep Learning (Licenciatura en IA). Clasificamos *Threshold Crossing Events* (TCEs) de Kepler como
**planeta candidato (PC)** frente a **falso positivo (AFP + NTP)** con las vistas *global* (2001 puntos) y *local* (201) del conjunto AstroNet DR24.

## Modelos (los tres se entrenan desde cero; no hay preentrenados ni fine-tuning)
| Modelo | Descripción | Parámetros (totales = entrenables) |
|---|---|---|
| 1 | CNN de dos ramas (global + local) | 10,546,401 |
| 2 | CNN + BiLSTM + atención aditiva | 197,569 |
| 3 | Transformer pequeño sobre *patches* | 154,369 |

Dos particiones: **A** (oficial de AstroNet, comparte estrellas entre conjuntos) y **B** (agrupada por estrella, sin fuga). 3 semillas (20, 21, 22) por modelo y partición.
Métrica principal: **PR-AUC** (línea base ≈ 0.23 por el desbalance 3.4:1), además de ROC-AUC, F1, precisión y recall.

## Contenido
| Carpeta | Qué hay |
|---|---|
| `notebooks/` | `00` exploración · `01–03` los tres modelos · `04` comparación final · `05` barrido de hiperparámetros y curvas de aprendizaje · `06` vistas, ablaciones y MLP · `07` profundidad como entrada · `09` parámetros e inferencia · `10` evaluación final (`08`, más particiones B, no se hizo) |
| `results/` | CSV de resultados, probabilidades de predicción e historiales de entrenamiento |
| `figs/` | Figuras del informe y de la presentación |
| `report/` | `informe_final.md` (informe final) |
| `presentation/` | Presentación final y código QR de este repositorio |
| `data/` | Cómo obtener los datos (enlace) |

## Resultados principales (prueba B, ensamble de 3 semillas)
| Modelo | PR-AUC [IC 95 %] | ROC-AUC | F1 | MCC | Entrenamiento (min/corrida) |
|---|---|---|---|---|---|
| 1 · CNN | 0.936 [0.908, 0.959] | 0.980 | 0.899 | 0.867 | 11.3 |
| 2 · CNN + BiLSTM + atención | 0.941 [0.917, 0.962] | 0.980 | 0.905 | 0.875 | 6.9 |
| 3 · Transformer | 0.929 [0.903, 0.954] | 0.977 | 0.879 | 0.841 | 3.2 |

Los modelos son estadísticamente indistinguibles en B; las ablaciones no hallan aporte medible de la BiLSTM ni de la atención. Detalle en `report/informe_final.md`.

## Cómo reproducir (Google Colab con GPU)
1. Descarga los datos (ver `data/README.md`) y colócalos en `MyDrive/proyecto_exoplanetas/astronet_tfrecords/`.
2. En Colab: *Entorno de ejecución → Cambiar tipo → T4 GPU*. Abre cada notebook y ejecútalo **en orden** (`00` → `05`…). Cada notebook monta Drive y guarda sus salidas ahí.
3. Tiempos aproximados en T4 por corrida: Modelo 1 ≈ 11 min, Modelo 2 ≈ 7 min, Modelo 3 ≈ 3 min. Los notebooks de barrido (05 en adelante) guardan cada corrida y se pueden reanudar si Colab se desconecta.
4. `requirements.txt` lista las versiones usadas. La GPU no es determinista: al repetir, las cifras pueden variar ligeramente.

## Autoría
Rebecca (`rebeccacs50`). Curso de Deep Learning, 2026.
