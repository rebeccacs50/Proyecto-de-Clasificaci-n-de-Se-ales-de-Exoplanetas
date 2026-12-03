# Clasificación de señales de exoplanetas en curvas de luz de Kepler: CNN, CNN + BiLSTM + atención y Transformer
## Informe final · Proyecto final de Deep Learning (proyecto individual)

**Autora:** Rebecca (GitHub: `rebeccacs50`) · **Curso:** Deep Learning, Licenciatura en Inteligencia Artificial · **Profesor/a:** ⟦COMPLETAR⟧ · **Fecha:** 3 de diciembre de 2026
**Repositorio:** https://github.com/rebeccacs50/Proyecto-de-Clasificaci-n-de-Se-ales-de-Exoplanetas
**Datos y resultados pesados (Drive, público):** https://drive.google.com/drive/folders/1yQyJkhYpea-Pz8e9KNaEJ-W9cJvUEiUQ?usp=sharing

> **Antes de entregar (borra esta nota).** Busca los marcadores `⟦…⟧` (profesor/a y verificaciones de referencias). Las figuras están en `figs/` del repositorio con los nombres que usa este texto. Las cifras de comparación salen de los notebooks `04` y `10`; las de ablaciones, de `06` y `07`; las del barrido de hiperparámetros, de `05`; los tiempos de inferencia y parámetros por capa, de `09`.

---

## 0. Resumen

**¿Qué se hizo?** Se entrenaron y compararon tres redes para decidir si una señal de Kepler es un **planeta candidato (`PC`)** o una **falsa alarma (`AFP` o `NTP`)** con las vistas global (2001 valores) y local (201) de la curva de luz: (1) CNN de dos ramas inspirada en AstroNet, (2) CNN + BiLSTM + atención aditiva y (3) Transformer pequeño sobre parches. Los tres comparten particiones, semillas, pesos de clase, aumento de datos y criterio de parada. Se evaluó en la partición **oficial (A)**, que comparte estrellas entre entrenamiento y prueba, y en una **agrupada por estrella (B)**, que no. Después se hicieron ablaciones (vistas por separado, quitar BiLSTM y atención, capas densas pequeñas), una línea base MLP y una prueba con la profundidad del tránsito como entrada.

**Resultados principales (prueba, ensamble de 3 semillas, PR-AUC; piso por azar ≈ 0.23–0.24):**

| | PR-AUC A | PR-AUC B [IC 95 %] | ROC-AUC B | F1 B | MCC B | Parámetros | Entrenamiento (min/corrida, T4) |
|---|---|---|---|---|---|---|---|
| Modelo 1 · CNN de dos ramas | **0.954** | 0.936 [0.908, 0.959] | 0.980 | 0.899 | 0.867 | 10,546,401 | 11.3 |
| Modelo 2 · CNN + BiLSTM + atención | 0.945 | **0.941** [0.917, 0.962] | 0.980 | 0.905 | 0.875 | 197,569 | 6.9 |
| Modelo 3 · Transformer | 0.931 | 0.929 [0.903, 0.954] | 0.977 | 0.879 | 0.841 | 154,369 | 3.2 |

1. **Ninguna arquitectura compleja supera claramente a la CNN simple.** En B los intervalos se traslapan casi por completo; en A solo Modelo 3 contra Modelo 1 es significativa tras corregir comparaciones múltiples.
2. **Las ablaciones no encuentran valor medible en la BiLSTM, la atención ni las capas densas de 512:** quitar BiLSTM y atención al Modelo 2 deja la PR-AUC igual (0.931 contra 0.933) con 4.4 veces menos parámetros (44,737 contra 197,569); reducir las densas del Modelo 1 de 512 a 64 cuesta 0.004, dentro del ruido, con 5.8 veces menos parámetros.
3. **Las dos vistas hacen falta.** La vista local sola cae 0.04 de PR-AUC; la global sola, entre 0.006 y 0.026 según el modelo.
4. **La profundidad del tránsito como entrada no ayuda** (−0.001 a −0.003). Sola, con regresión logística, da PR-AUC 0.320.
5. **Un MLP sobre las vistas aplanadas es claramente peor e inestable** (PR-AUC 0.847 ± 0.092 entre semillas), así que la estructura de secuencia sí aporta.
6. **Los falsos positivos son seguros de sí mismos** (probabilidad mediana 0.86–0.97) y casi todos son `AFP`; los planetas perdidos son dudosos (mediana 0.36–0.44 en B). Mover el umbral no arregla los falsos positivos.

---

## 1. Problema y datos

**Problema.** Kepler mide el brillo de miles de estrellas. Cuando un planeta pasa frente a su estrella el brillo baja un poco y de forma periódica (un *tránsito*). Un programa detecta señales candidatas (*TCE*) y expertos las etiquetan. No toda caída es un planeta: la producen también binarias eclipsantes (`AFP`) y ruido instrumental o variabilidad estelar (`NTP`). Se quiere un clasificador automático.

**Tarea.** Clasificación binaria supervisada: `PC` (1) contra `AFP` o `NTP` (0). Entrada: dos vectores (global de 2001 valores y local de 201); salida: probabilidad de `PC`.

**Datos.** Conjunto preprocesado de **AstroNet** (Kepler DR24): 15,737 TCEs; 3,600 `PC` (22.9 %), 9,596 `AFP` y 2,541 `NTP` (desbalance 3.37 a 1). No hay NaN, infinitos, curvas planas ni duplicados exactos. En las dos vistas el mínimo de cada curva es −1 y la mediana ≈ 0, de modo que **la profundidad absoluta del tránsito no está en las vistas** (solo en los metadatos, como `tce_depth`).

**Particiones.**

| Partición | Descripción | Entrenamiento / validación / prueba | Estrellas compartidas (ent.∩val., ent.∩prueba, val.∩prueba) |
|---|---|---|---|
| **A** (oficial) | 80/10/10 por TCE | 12,589 / 1,574 / 1,574 | 849, 851, 151 |
| **B** (propia) | `StratifiedGroupKFold` por `kepid`, `split_seed` = 20 | 12,578 / 1,588 / 1,571 | 0, 0, 0 |

Las proporciones de `PC` en prueba son 22.9 % (A) y 23.9 % (B): los conjuntos de prueba de A y B **no son idénticos**. Los índices de B se guardaron (`split_B_seed20.npz`).

**Consecuencias de diseño.** Pesos de clase $w_c = N/(2N_c)$ (≈ 2.18 para `PC` y ≈ 0.65 para no planeta, razón 3.36); métricas robustas al desbalance (la exactitud engaña: "siempre no planeta" da 77 %); y **no se usa `av_pred_class`** como entrada, porque es la salida de otro clasificador (fuga).

---

## 2. Arquitecturas

Los tres modelos se **entrenan desde cero**: no hay modelos preentrenados ni *fine-tuning*. En todos los modelos todos los parámetros son entrenables (0 no entrenables; verificado en el notebook 09).

| | Modelo 1 | Modelo 2 | Modelo 3 |
|---|---|---|---|
| Idea | Las convoluciones detectan la forma del tránsito | CNN → BiLSTM → atención aditiva | Parches + `[CLS]` + posiciones aprendidas + autoatención |
| Rama global | 5 bloques (2 × Conv1D k=5 + MaxPool), filtros 16→256 | Convoluciones; la BiLSTM ve 251 posiciones | 87 parches de 23 valores |
| Rama local | 2 bloques | La BiLSTM ve 51 posiciones | 67 parches de 3 valores |
| Cabeza | 4 × 512 densas | Capas densas de 128 | Concatena los dos `[CLS]` + capa densa |
| **Parámetros totales = entrenables** | **10,546,401** | **197,569** | **154,369** |
| Tamaño teórico (float32) / checkpoint | 42.2 MB / 126.7 MB | 0.79 MB / 2.5 MB | 0.62 MB / 2.1 MB |
| Capas | 31 | 20 | 56 |

**Dónde están los parámetros** (notebook 09). Modelo 1: la primera capa densa tiene 9,093,632 (86 % del total) y las 4 densas, más del 90 %; las convoluciones pesan poco. Modelo 2: las dos BiLSTM suman 115,712 (59 %), las dos atenciones 16,640 (8 %). Modelo 3: cada capa de autoatención tiene 16,640 y hay 4 (una por capa y rama).

**Qué hace cada pieza.** Una convolución 1D detecta una forma aunque se desplace un poco. La BiLSTM lee las características en orden y en los dos sentidos. La atención aditiva da un peso a cada posición (suman 1) y resume la curva. La autoatención del Transformer compara cada parche con todos los demás; los parches caben exactos (2001 = 3 × 23 × 29; 201 = 3 × 67). El Transformer es pequeño a propósito (2 capas por rama, `d_model` = 64, 4 cabezas): con ≈ 12,600 ejemplos uno grande sobreajustaría.

> **Fidelidad al artículo.** El Modelo 1 es una CNN **inspirada en** AstroNet, no una réplica verificada: longitudes de vista, optimizador, paso de aprendizaje, lote y ausencia de dropout vienen del artículo; el número de bloques, filtros, kernel y densas los tomé de memoria de la Figura 7 y del repositorio. ⟦Verifica contra la Figura 7 de Shallue y Vanderburg (2018).⟧ Del artículo de Thomas et al. (2025) solo se usó la idea (CNN, BiLSTM y atención).

---

## 3. Protocolo y experimentación

### 3.1 Protocolo común

| Elemento | Valor |
|---|---|
| Semillas | 20, 21, 22 (la partición B usa `split_seed` = 20) |
| Lote | 64 |
| Pérdida | Entropía cruzada binaria con pesos de clase |
| Aumento | Reflexión horizontal aleatoria (misma para las dos vistas), solo en entrenamiento |
| Parada | PR-AUC de validación, paciencia 15, máximo 100 épocas, restaurando los mejores pesos |
| Optimizador | Adam |
| Corridas | A y B × 3 semillas = 6 por modelo, **18 en total** |
| Umbral | Maximiza F1 **en validación**; se aplica una sola vez en prueba |
| Configuración | Congelada antes de mirar la prueba (`config_congelada*.json`) |
| Entorno | Google Colab (T4); Python 3.13, NumPy 2.4.6, pandas 2.2.3, TensorFlow 2.21.0 |

Configuración congelada por modelo:

| | Paso de aprendizaje | Dropout | Recorte de gradiente | Lote |
|---|---|---|---|---|
| Modelo 1 | 1e-5 (AstroNet) | 0 | no | 64 |
| Modelo 2 | 1e-3 | 0 | 1.0 | 64 |
| Modelo 3 | 1e-3 | 0.1 | 1.0 | 64 |

### 3.2 Justificación de los hiperparámetros

- **Paso de aprendizaje, Modelos 2 y 3:** elegido en una búsqueda de 4 combinaciones (paso × dropout) en B, solo con validación (semilla 20). Modelo 2: 0.952 con 1e-3 y dropout 0 frente a 0.933 con 1e-4; el Modelo 3: 0.935 frente a 0.928. El paso importó más que el dropout.
- **Paso del Modelo 1:** 1e-5, el de AstroNet. Se revisó después con el barrido del notebook 05 (sección 3.3).
- **Lote 64:** valor intermedio, fijo para comparar con justicia. Su efecto se midió después (sección 3.3).
- **Recorte de gradiente 1.0** en los modelos 2 y 3 por la inestabilidad típica de LSTM y Transformer con paso 1e-3.
- **Pesos de clase y PR-AUC en la parada:** el desbalance 3.4:1 haría que sin pesos la red favoreciera la clase mayoritaria; la parada por PR-AUC de validación evita elegir la época por una métrica que el desbalance infla.
- **Paciencia 15 y restaurar mejores pesos:** las curvas de validación son ruidosas (sobre todo en el Modelo 2); una paciencia corta cortaría mesetas.

### 3.3 Curvas de aprendizaje, sobreajuste y efecto del paso de aprendizaje y del lote (notebook 05)

Se corrieron **20 entrenamientos** (partición B, semilla 20): 3 pasos de aprendizaje y 4 tamaños de lote por modelo (el punto lr y lote 64 se comparte). **Es una sola semilla**; las diferencias menores de ≈ 0.01 no se distinguen del ruido (la desviación entre semillas en PR-AUC es ≈ 0.002–0.005).

![Figura 1. Curvas de aprendizaje de los tres modelos (pérdida y PR-AUC, entrenamiento y validación)](figs/curvas_aprendizaje.png)

![Figura 2. Efecto del paso de aprendizaje y del tamaño de lote en la curva de validación](figs/efecto_lr_y_lote.png)

**Sobreajuste y subajuste.** En la mejor época, la brecha de PR-AUC entre entrenamiento y validación es pequeña: 0.011 (Modelo 1), 0.001 (Modelo 2) y 0.003 (Modelo 3). Después de la mejor época la pérdida de validación sube (Modelo 1: 0.139 → 0.151; Modelo 2: 0.132 → 0.162; Modelo 3: 0.143 → 0.195), es decir, **hay sobreajuste leve si se deja entrenar**, que la parada anticipada con restauración de pesos controla. El Modelo 3 es el que más sube. No hay subajuste claro en las configuraciones elegidas; solo un paso de 1e-5 en el Modelo 2 deja la red lejos de converger (PR-AUC de validación 0.841). El criterio automático del notebook clasificó las 20 corridas del barrido así: sobreajuste 3 / 5 / 5, subajuste 0 / 0 / 1, mixto 1 / 1 / 0, sin señal clara 4 / 0 / 0 (Modelos 1 / 2 / 3). Es un criterio orientativo.

**Paso de aprendizaje (PR-AUC de validación):**

| Paso | Modelo 1 | Modelo 2 | Modelo 3 |
|---|---|---|---|
| 1e-5 | 0.934 | 0.841 | 0.917 |
| 1e-4 | **0.940** | 0.938 | 0.931 |
| 1e-3 | 0.884 | **0.950** | **0.938** |

El paso es el hiperparámetro que más pesa y **el óptimo depende de la arquitectura**: el Modelo 1 (10.5 M de parámetros) se desestabiliza con 1e-3 (cae 0.056), el Modelo 2 casi no aprende con 1e-5 y el Modelo 3 mejora al subir el paso. El paso congelado del Modelo 1 (1e-5) queda 0.006 por debajo de su mejor del barrido (1e-4), diferencia que con una semilla no se distingue del ruido.

**Tamaño de lote (PR-AUC de validación):**

| Lote | Modelo 1 (lr 1e-4) | Modelo 2 (lr 1e-3) | Modelo 3 (lr 1e-3) |
|---|---|---|---|
| 32 | 0.943 | 0.944 | 0.939 |
| 64 | 0.940 | 0.950 | 0.938 |
| 128 | 0.936 | 0.940 | 0.938 |
| 256 | 0.937 | 0.944 | 0.929 |

El lote casi no cambia la PR-AUC (rango de 0.007 a 0.010 por modelo) y sí el costo por época: en el Modelo 2, de 15.7 s con lote 32 a 4.2 s con lote 256. Con lote 256 el Modelo 3 se detiene antes (29 épocas) y queda 0.009 por debajo del lote 64. Los tiempos por época del Modelo 1 son ruidosos (la GPU de Colab no estaba en condiciones iguales) y el del Modelo 3 con paso 1e-5 (13,473 s) corresponde a una corrida con problemas de sesión; **no se usan para concluir sobre tiempo**.

### 3.4 Prueba de cordura

¿Memoriza cada modelo 100–200 ejemplos sin aumento, pesos ni dropout (criterio ≥ 95 %)? Modelo 1: **93 % (no pasa)**, sin causa investigada; Modelo 2: 97.5 %; Modelo 3: 100 %. Como el Modelo 1 aprende la tarea real, se descarta un error grave de datos, pero queda como limitación.

---

## 4. Evaluación

### 4.1 Métricas (qué mide cada una)

- **PR-AUC (principal):** área bajo la curva precisión–recall. No depende del umbral y su piso por azar es la proporción de planetas (≈ 0.23); es la más sensible a lo que importa con una clase minoritaria.
- **ROC-AUC:** probabilidad de que un planeta reciba mayor puntaje que un no planeta; poco sensible al desbalance (el piso es 0.5), por eso es secundaria.
- **Precisión:** de lo que digo que es planeta, cuánto lo es. **Recall:** de los planetas reales, cuántos encuentro. **Especificidad:** de los no planetas, cuántos descarto.
- **F1:** media armónica de precisión y recall. **Exactitud balanceada:** promedio de recall y especificidad. **MCC:** correlación entre predicción y realidad con las cuatro casillas de la matriz; es de las más robustas al desbalance.
- Se descarta la exactitud simple como criterio.

### 4.2 Tabla comparativa (ensamble de 3 semillas, umbral elegido en validación)

**Partición B** (sin estrellas compartidas; la evaluación más honesta):

| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Precisión | Recall | Especificidad | F1 | Exact. balanceada | MCC | Parámetros | Entren. (min/corrida) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.936 [0.908, 0.959] | 0.980 | 0.882 | 0.917 | 0.962 | 0.899 | 0.939 | 0.867 | 10,546,401 | 11.3 |
| 2 | 0.941 [0.917, 0.962] | 0.980 | 0.911 | 0.899 | 0.972 | 0.905 | 0.936 | 0.875 | 197,569 | 6.9 |
| 3 | 0.929 [0.903, 0.954] | 0.977 | 0.878 | 0.880 | 0.962 | 0.879 | 0.921 | 0.841 | 154,369 | 3.2 |

**Partición A** (oficial; comparte estrellas):

| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Precisión | Recall | Especificidad | F1 | Exact. balanceada | MCC |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.954 [0.929, 0.975] | 0.990 | 0.916 | 0.936 | 0.974 | 0.926 | 0.955 | 0.904 |
| 2 | 0.945 [0.913, 0.970] | 0.987 | 0.927 | 0.878 | 0.979 | 0.902 | 0.929 | 0.874 |
| 3 | 0.931 [0.895, 0.962] | 0.985 | 0.904 | 0.892 | 0.972 | 0.898 | 0.932 | 0.868 |

Media ± desviación entre las 3 semillas individuales (B): PR-AUC 0.933 ± 0.002 / 0.933 ± 0.005 / 0.924 ± 0.001; F1 0.891 ± 0.002 / 0.890 ± 0.016 / 0.874 ± 0.007; MCC 0.857 ± 0.002 / 0.856 ± 0.019 / 0.833 ± 0.010 (Modelos 1 / 2 / 3).

![Figura 3. Tabla comparativa](figs/tabla_comparativa.png)

![Figura 4. Los tres modelos en prueba: PR-AUC, ROC-AUC y F1 (media ± desviación, 3 semillas)](figs/cmp_fig1_metricas.png)

![Figura 5. Curvas precisión–recall de los ensambles](figs/cmp_fig2_curvas_pr.png)

**Lectura.** Con un piso de 0.23 los tres aprenden con holgura. **Precisión y recall son inestables** entre semillas porque el umbral que maximiza F1 en validación varía mucho (en el Modelo 1, de 0.404 a 0.901); por eso PR-AUC y ROC-AUC son las métricas principales. Los intervalos bootstrap de los tres modelos se traslapan casi por completo.

### 4.3 Matrices de confusión (prueba, ensamble, umbral de validación)

| Partición | Modelo | VN | FP | FN | VP | Falsos positivos / no planetas | Planetas perdidos / planetas |
|---|---|---|---|---|---|---|---|
| B | 1 | 1,150 | 46 | 31 | 344 | 3.8 % | 8.3 % |
| B | 2 | 1,163 | 33 | 38 | 337 | 2.8 % | 10.1 % |
| B | 3 | 1,150 | 46 | 45 | 330 | 3.8 % | 12.0 % |
| A | 1 | 1,183 | 31 | 23 | 337 | 2.6 % | 6.4 % |
| A | 2 | 1,189 | 25 | 44 | 316 | 2.1 % | 12.2 % |
| A | 3 | 1,180 | 34 | 39 | 321 | 2.8 % | 10.8 % |

![Figura 6. Matrices de confusión (A y B, tres modelos)](figs/matrices_confusion.png)

### 4.4 Tiempos de entrenamiento e inferencia

| | Modelo 1 | Modelo 2 | Modelo 3 |
|---|---|---|---|
| Entrenamiento por corrida (T4, media de las 6 corridas) | 11.3 min | 6.9 min | 3.2 min |
| Tiempo frente al Modelo 1 | — | −39 % | −72 % |
| Inferencia en CPU, lote 1 (mediana; p95) | 65 ms (91) | **2,492 ms** (3,398) | 110 ms (180) |
| Inferencia en CPU, lote 256 (ms por ejemplo) | 6.6 | 3.6 | 2.6 |
| Ejemplos por segundo, lote 256 (CPU) | 152 | 280 | 391 |

![Figura 7. Costo (parámetros, escala log) contra PR-AUC](figs/cmp_fig3_costo_rendimiento.png)

> **Salvedades de tiempo.** El entrenamiento de cada modelo corrió en una sesión de Colab distinta, así que los tiempos son referencia aproximada y no una medición controlada. **La inferencia se midió solo en CPU** (el notebook 09 no se corrió con GPU). Con lote 1 el Modelo 2 es 38 veces más lento que el 1 porque la BiLSTM es secuencial y no se puede paralelizar; con lote grande ese costo se reparte y pasa a ser más rápido que el Modelo 1. Los tiempos de las variantes del notebook 06 corrieron en otra GPU y **no son comparables** con los de los ciclos.

---

## 5. Comparación estadística entre modelos

*(Notebook 04; no entrena nada.)*

**Bootstrap pareado** (ensamble; 5,000 remuestreos de los mismos ejemplos de prueba; Holm sobre las 3 parejas por partición y métrica):

| Partición | Métrica | Pareja | Diferencia | IC 95 % | p (Holm) | ¿Significativa? |
|---|---|---|---|---|---|---|
| A | PR-AUC | M2 − M1 | −0.009 | [−0.026, +0.004] | 0.445 | no |
| A | PR-AUC | **M3 − M1** | **−0.024** | **[−0.040, −0.006]** | **0.018** | **sí** |
| A | PR-AUC | M3 − M2 | −0.015 | [−0.036, +0.007] | 0.445 | no |
| A | ROC-AUC | **M3 − M1** | **−0.005** | **[−0.007, −0.002]** | **0.0006** | **sí** |
| B | PR-AUC | M2 − M1 | +0.005 | [−0.006, +0.018] | 0.770 | no |
| B | PR-AUC | M3 − M1 | −0.007 | [−0.024, +0.010] | 0.770 | no |
| B | PR-AUC | M3 − M2 | −0.012 | [−0.028, +0.001] | 0.198 | no |

(Las demás filas de ROC-AUC, en el notebook 04, tampoco son significativas.) **McNemar** sobre los errores con el umbral de cada modelo: en A, M2 y M3 pierden contra M1 (p Holm 0.033 y 0.013); en B solo M3 − M2 es significativa (0.009).

**Caída de A a B** (PR-AUC): Modelo 1 0.021, Modelo 2 0.010, Modelo 3 0.006. Es **consistente** con fuga por estrella (el modelo grande cae más), pero **no concluyente**: A y B tienen conjuntos de prueba distintos, los modelos que caen menos son en parte los que rinden menos en A, y solo hay una partición B.

![Figura 8. Caída de PR-AUC de A a B por modelo](figs/cmp_fig4_caida_A_B.png)

> **Qué no cubre.** El bootstrap solo mide la variación del conjunto de prueba dentro de la misma partición, no elegir otra partición B ni otras semillas. Holm corrige por familia de 3 parejas, no globalmente.

---

## 6. Ablaciones, línea base y metadatos (notebooks 06 y 07)

Para responder si cada pieza hace falta, se entrenaron **11 variantes del notebook 06 y 3 del 07, cada una con 3 semillas, en la partición B** y con el mismo protocolo (misma parada, pesos y aumento; los hiperparámetros de su modelo base). Δ es la diferencia de la PR-AUC media contra el modelo completo del ciclo (prueba B):

| Variante | PR-AUC (media ± desv., 3 semillas) | Δ | Parámetros |
|---|---|---|---|
| **Modelo 1 completo** | 0.933 ± 0.002 | — | 10,546,401 |
| M1 · capas densas de 64 (no 512) | 0.929 ± 0.006 | −0.004 | 1,813,537 |
| M1 · solo vista global | 0.921 ± 0.003 | −0.012 | 9,701,681 |
| M1 · solo vista local | 0.894 ± 0.002 | −0.039 | 1,633,713 |
| **Modelo 2 completo** | 0.933 ± 0.005 | — | 197,569 |
| M2 · sin atención (promedio) | 0.932 ± 0.008 | −0.001 | 180,929 |
| M2 · sin BiLSTM (atención sobre convoluciones) | 0.930 ± 0.006 | −0.003 | 51,137 |
| M2 · sin BiLSTM ni atención (CNN + promedio) | 0.931 ± 0.001 | −0.001 | 44,737 |
| M2 · solo vista global | 0.927 ± 0.005 | −0.006 | 120,513 |
| M2 · solo vista local | 0.893 ± 0.005 | −0.039 | 93,825 |
| **Modelo 3 completo** | 0.924 ± 0.001 | — | 154,369 |
| M3 · solo vista global | 0.899 ± 0.010 | −0.026 | 78,529 |
| M3 · solo vista local | 0.883 ± 0.002 | −0.041 | 75,969 |
| **Línea base MLP** (dos vistas aplanadas, capas [256, 128]) | 0.847 ± 0.092 | −0.086 contra M1/M2 | 596,993 |
| Modelo 1 + profundidad | 0.932 ± 0.006 | −0.001 | 10,546,913 |
| Modelo 2 + profundidad | 0.932 ± 0.005 | −0.001 | 197,697 |
| Modelo 3 + profundidad | 0.921 ± 0.009 | −0.003 | 154,433 |

![Figura 9. Resumen de las ablaciones (PR-AUC en B, media ± desviación, 3 semillas)](figs/ablaciones_resumen.png)

**Qué se concluye.**

1. **La vista local y la global se necesitan, y la local sola es la peor** (−0.04 en los tres modelos). La global sola pierde poco en el Modelo 2 (−0.006) y más en el 3 (−0.026): no todas las arquitecturas explotan igual el contexto global. Se entrenó también con las vistas por separado porque un canal único no es válido: tienen longitudes distintas (2001 y 201) y no están alineadas físicamente.
2. **La BiLSTM y la atención no muestran aporte medible.** El Modelo 2 sin ninguna de las dos (una CNN con promedio, 44,737 parámetros) iguala al completo (0.931 contra 0.933). Esta es la respuesta directa a la observación de que BiLSTM y atención "se pelean": en estos datos no se ayudan ni se estorban, simplemente no cambian el resultado.
3. **Gran parte del tamaño del Modelo 1 sobra.** Con densas de 64 (83 % menos parámetros) pierde 0.004, dentro de la desviación entre semillas.
4. **La línea base MLP es mucho peor y muy inestable** (0.847 ± 0.092; el ensamble de sus 3 semillas llega a 0.908, aún por debajo de los tres modelos). Ignorar el orden de la curva sí cuesta, y justifica usar convoluciones o secuencias.
5. **La profundidad (`log10(tce_depth)`, estandarizada solo con entrenamiento) no mejora nada** (−0.001 a −0.003, dentro del ruido). Sola, con regresión logística, da PR-AUC 0.320 (ROC-AUC 0.707), apenas sobre el piso 0.239: la profundidad en sí informa poco. Probablemente la forma ya contiene la información útil; no se probó otra explicación.

> **Alcance.** Las ablaciones usan 3 semillas y solo la partición B; las diferencias menores de ≈ 0.005 no se distinguen del ruido. Los hiperparámetros de cada variante son los del modelo base (no se re-optimizaron). Los tiempos de este bloque vienen de otra GPU.

---

## 7. Análisis por clase y de errores

### 7.1 Resultados por clase

Tasa de error por clase real y probabilidad mediana de `PC` (ensamble, partición B):

| Modelo | Clase real | Ejemplos | Errores | Tasa de error | Prob. mediana (aciertos) | Prob. mediana (errores) |
|---|---|---|---|---|---|---|
| 1 | `PC` | 375 | 31 | 8.3 % | 0.984 | **0.356** |
| 1 | `AFP` | 953 | 41 | 4.3 % | 0.000 | **0.928** |
| 1 | `NTP` | 243 | 5 | 2.1 % | 0.001 | 0.954 |
| 2 | `PC` | 375 | 38 | 10.1 % | 0.979 | **0.437** |
| 2 | `AFP` | 953 | 28 | 2.9 % | 0.001 | **0.958** |
| 2 | `NTP` | 243 | 5 | 2.1 % | 0.001 | 0.967 |
| 3 | `PC` | 375 | 45 | 12.0 % | 0.977 | **0.361** |
| 3 | `AFP` | 953 | 40 | 4.2 % | 0.002 | **0.878** |
| 3 | `NTP` | 243 | 6 | 2.5 % | 0.001 | 0.863 |

En A el patrón es el mismo (Modelo 1: `PC` 6.4 %, `AFP` 3.1 %, `NTP` 0.4 %; los Modelos 2 y 3 no cometen errores en `NTP`). La clase más difícil es `PC` (más recall perdido); entre los no planetas, `AFP` pesa mucho más que `NTP`: las señales instrumentales o de ruido son fáciles de descartar y las binarias eclipsantes no.

### 7.2 Distribución de probabilidades de aciertos y errores por clase

![Figura 10. Distribución de probabilidades por clase real, aciertos contra errores (partición B)](figs/distribucion_probabilidades_B.png)

![Figura 11. Lo mismo en la partición A](figs/distribucion_probabilidades_A.png)

**Se ve que:**

- Los **aciertos** están pegados a los extremos (mediana ≈ 0.98 para `PC` y ≈ 0.00 para `AFP` y `NTP`): los modelos están bien separados y muy confiados.
- Los **falsos positivos** son confiados (mediana 0.86–0.97): el modelo cree con firmeza que un `AFP` es un planeta. Mover el umbral no los elimina sin perder muchos planetas, porque están lejos de la frontera.
- Los **planetas perdidos** son dudosos (mediana 0.36–0.44 en B), cerca del umbral: ahí sí ayudaría un umbral más bajo, a costa de más falsos positivos. En un uso real se pueden marcar los casos con probabilidad intermedia para revisión humana.

### 7.3 ¿Se equivocan en los mismos ejemplos?

| Ejemplos de prueba | Partición A (1,574) | Partición B (1,571) |
|---|---|---|
| Los 3 aciertan | 1,475 | 1,455 |
| Falla solo 1 modelo | 39 | 45 |
| Fallan 2 | 23 | 19 |
| **Fallan los 3** | **37** | **52** |

![Figura 12. ¿Quién falla? Ejemplos en que falla solo un modelo, dos o los tres](figs/cmp_fig5_acuerdo.png)

Gran parte del error es **compartido** (≈ 68–69 % de los errores del Modelo 1 también los comete otro modelo). Los falsos positivos son sobre todo `AFP`: en A, 89 de 90; en B, 109 de 125 entre los tres modelos. Que arquitecturas tan distintas fallen igual sugiere ejemplos ambiguos o de etiqueta dudosa (`PC` es "candidato"); **no está comprobado** y no se revisaron a mano las curvas de esos 37 y 52 casos (las listas están en el notebook 04).

**Por relación señal-ruido** (A, ensamble): no hay evidencia consistente de que BiLSTM o Transformer ayuden con poca señal. Con el ensamble, el Modelo 1 tiene el mayor recall en el cuartil 8.6–12.3 (0.857 contra 0.694 y 0.816), lo que **invierte** lo que parecía con una sola corrida; con 6 y 49 planetas en los cuartiles bajos, además, las cifras son frágiles. **Por periodo:** los periodos de 2 días o menos son difíciles para los tres (con 28 y 33 planetas, A y B).

---

## 8. Interpretabilidad (compacta)

*Un TP y un FP por modelo, corrida de referencia (A, semilla 20). No se generaliza.* La oclusión del Modelo 1 muestra que se apoya sobre todo en la **vista local** (caída de probabilidad ≈ 0.25–0.5 al tapar el tránsito local contra ≈ 0.06–0.08 en la global). En los Modelos 2 y 3 la atención concentra más peso en el centro cuando predicen "planeta" (TP y FP) que en los TN, pero **TP y FP se parecen**: la atención no distingue un planeta de una binaria. La correlación de Spearman entre atención y oclusión es −0.72 (Modelo 2, TP) y 0.55 (Modelo 3, TP). Conclusión prudente: **la atención no es una explicación fiable por sí sola**, y los modelos miran dónde hay un "dip", no si es un planeta. Esto coincide con la ablación: si la atención no cambia la PR-AUC, tampoco debería esperarse que explique la decisión.

---

## 9. Discusión

**¿Por qué gana o empata la CNN simple?** No lo sé; hay hipótesis, **ninguna probada**: (1) sesgo inductivo de las convoluciones (invariancia a pequeños desplazamientos) con ≈ 12,600 ejemplos; (2) la señal ya está en la forma local, y las ablaciones sustentan esto (la local sola explica la mayor parte, y quitar BiLSTM y atención no cambia nada); (3) techo impuesto por ejemplos ambiguos: gran parte de los errores es común a los tres modelos.

**¿Es justa la comparación?** Es más justa que en el avance anterior: los tres tienen el mismo protocolo y ahora el Modelo 1 también tuvo barrido de paso y lote (notebook 05, una semilla). Aun así, **los ciclos de 18 corridas no se repitieron con el mejor paso del Modelo 1** (1e-4, +0.006 en validación con una semilla): es poco probable que cambie el orden, pero no está verificado.

**Recomendación (para estas configuraciones):**

- **Máximo rendimiento en A:** Modelo 1.
- **Mejor equilibrio:** el Modelo 2 empata con el 1 en B con 53 veces menos parámetros; y las ablaciones sugieren que su versión sin BiLSTM ni atención (44,737 parámetros) rinde igual.
- **Mínimo costo y mejor velocidad en CPU:** Modelo 3 (68 veces menos parámetros, 72 % menos entrenamiento, 391 ejemplos/s), a cambio de 0.007–0.024 de PR-AUC.
- **Latencia con un solo ejemplo en CPU:** evitar el Modelo 2 (2.5 s).

**Respuesta a las observaciones del avance:**

| Observación | Qué se hizo |
|---|---|
| BiLSTM y atención "se pelean" | Ablación en 3 semillas (sección 6): ni ayudan ni estorban |
| Comparar de forma justa entradas e hiperparámetros | Mismo protocolo; barrido de paso y lote para los tres modelos (3.3) |
| Vistas por separado | Solo global y solo local en los 3 modelos (sección 6) |
| Ablación del mejor modelo | Densas de 64 en el Modelo 1; ablaciones completas en el 2 |
| Línea base MLP / entrada 1-D | MLP sobre las vistas aplanadas (sección 6) |
| Profundidad como entrada | Los 3 modelos con `log10(tce_depth)` (sección 6) |
| Vistas como canales | **No se hizo, a propósito:** longitudes distintas (2001 y 201) y sin alineación física |
| Análisis de errores | Sección 7: por clase, distribución de probabilidades, errores compartidos |
| Tamaño del modelo | Sección 2 y 4.4: parámetros por capa, MB, tiempos |
| Más particiones B y semillas | **No se hizo** (notebook 08 pendiente); ver limitaciones |

---

## 10. Limitaciones

1. **Una sola configuración por arquitectura:** las conclusiones valen para **este** Transformer pequeño y **esta** CNN + BiLSTM, no para las familias.
2. **Barrido de hiperparámetros de una sola semilla** (notebook 05); las diferencias menores de ≈ 0.01 no son distinguibles. Los ciclos no se repitieron con el mejor paso del Modelo 1.
3. **Ablaciones y metadatos en 3 semillas y solo en la partición B**, con los hiperparámetros del modelo base.
4. **Una sola partición B.** No se hizo el notebook 08 (más `split_seed`), así que la fuga por estrella no está demostrada ni descartada.
5. **El bootstrap cubre solo el conjunto de prueba**; se hicieron muchas comparaciones y Holm es por familia.
6. **Umbral inestable entre semillas** (0.404 a 0.901 en el Modelo 1): precisión y recall son poco fiables.
7. **No determinismo de la GPU:** una corrida de referencia no reproduce exactamente la del ciclo.
8. **Prueba de memorización no superada por el Modelo 1** (93 %), sin investigar.
9. **Tiempos de sesiones y máquinas distintas; inferencia solo en CPU** (sin tiempos de GPU).
10. **Interpretabilidad con un TP y un FP por modelo.**
11. **Etiquetas con ruido** (`PC` son candidatos) y errores compartidos no revisados a mano.
12. **Arquitectura del Modelo 1 no verificada** contra la Figura 7 de AstroNet. ⟦Verificar⟧
13. **DR24, no DR25:** las cifras de Thomas et al. no son una meta comparable.

---

## 11. Conclusiones

1. Se construyó una tubería reproducible (mismas particiones, semillas, pesos, aumento y parada; configuración congelada antes de mirar la prueba) con **18 corridas** de ciclo, **20** de barrido de hiperparámetros y **42** de ablaciones y metadatos.
2. **La CNN de dos ramas es la mejor o está empatada** (PR-AUC 0.954 en A y 0.936 en B). La BiLSTM con atención y el Transformer pequeño no la superan de forma clara, y las ablaciones no encuentran aporte medible de la BiLSTM ni de la atención.
3. **Fortalezas.** Modelo 1: mejor rendimiento en A y mayor recall. Modelo 2: mejor PR-AUC y precisión en B con 53 veces menos parámetros. Modelo 3: el más barato y rápido en CPU con lotes.
4. **Debilidades.** Modelo 1: 10.5 M de parámetros, de los que sobra la mayoría, y es el que más cae de A a B. Modelo 2: latencia de 2.5 s por ejemplo en CPU y curva de validación ruidosa. Modelo 3: el menor rendimiento y la mayor subida de pérdida de validación tras la mejor época.
5. **Las dos vistas son necesarias**; la profundidad del tránsito no aporta y un MLP sin estructura de curva es claramente peor.
6. **El cuello de botella parecen ser los `AFP`:** falsos positivos confiados y compartidos por los tres modelos.
7. **El paso de aprendizaje es el hiperparámetro decisivo** y su óptimo depende de la arquitectura; el tamaño de lote casi no importa para la PR-AUC.

**¿Qué sigue?** Varias particiones B con distintos `split_seed` (notebook 08) para medir la fuga por estrella; repetir los ciclos del Modelo 1 con paso 1e-4; revisar a mano los ejemplos que fallan los tres modelos; medir la inferencia en GPU.

---

## 12. Repositorio y reproducción

Repositorio público con `README`, notebooks `00`–`07`, `09` y `10` (con sus salidas), datos por enlace, `requirements.txt`, este informe, la presentación y el código QR. Reproducción en Colab (T4): ver el `README` del repositorio.

| Notebook | Contenido |
|---|---|
| `00` | Exploración de datos |
| `01`–`03` | Los tres modelos (18 corridas de ciclo) |
| `04` | Comparación final y estadística |
| `05` | Barrido de paso y lote, curvas de aprendizaje |
| `06` | Vistas, ablaciones y MLP |
| `07` | Profundidad como entrada |
| `09` | Parámetros por capa e inferencia |
| `10` | Evaluación final (tablas, matrices, probabilidades) |

## Referencias

- Shallue, C. J. y Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90*. The Astronomical Journal, 155(2), 94.
- Thomas, B., et al. (2025). *Identifying Exoplanets with Deep Learning: A CNN and RNN Classifier for Kepler DR25 and Candidate Vetting*. arXiv:2509.04793. ⟦Verificar autores y cifras antes de citarlos.⟧
- Repositorio `exoplanet-ml` (carpeta `astronet`), Google. Conjunto preprocesado: https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE
- Hochreiter, S. y Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8). ⟦Verificar⟧
- Bahdanau, D., Cho, K. y Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR*. ⟦Verificar⟧
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*. ⟦Verificar⟧
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words. *ICLR*. ⟦Verificar⟧
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2). ⟦Verificar⟧
