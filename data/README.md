# Datos

Conjunto **AstroNet pre-computed training set** (Shallue & Vanderburg, 2018): TCEs DR24 de Kepler en TFRecord
(8 archivos `train`, 1 `val`, 1 `test`, ~13.8 MB cada uno). Son 15,737 ejemplos, cada uno con `global_view` (2001 valores) y `local_view` (201).

- Descarga original: https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE
- Copia usada en este proyecto + checkpoints y predicciones: https://drive.google.com/drive/folders/1yQyJkhYpea-Pz8e9KNaEJ-W9cJvUEiUQ?usp=sharing

Los datos y los checkpoints **no están en GitHub** (límite de 100 MB por archivo).

Estructura esperada en Google Drive:

```
MyDrive/proyecto_exoplanetas/
├── astronet_tfrecords/      ← los 10 archivos train-*, val-*, test-*
├── modelo1/ modelo2/ modelo3/   ← los crea cada notebook (CSV, ckpt/, preds/, figs/)
├── comparacion_final/
└── ajuste_curvas/
```
El notebook 01 convierte los TFRecords a `astronet_arrays.npz` + `meta.csv` la primera vez.
