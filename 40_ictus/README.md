# 40 · Un modelo que acierta el 95 %… y no detecta ictus

> **Vídeo:** «Vamos a construir una IA que detecta ictus» · [@backpropagando](https://www.instagram.com/backpropagando/)

Entreno un Random Forest con **5.110 pacientes reales**. Saca un **95 % de acierto**. Y de los **50 ictus** que hay en el test, **solo pilla 2**.

<p align="center">
  <img src="assets/matriz_confusion.png" alt="Matriz de confusión: 969 sanos bien, 3 falsos ictus, 48 ictus que se escapan, 2 ictus detectados" width="420">
</p>

## Ejecútalo

```bash
cd 40_ictus
uv sync
uv run modelo_ictus.py
```

La primera vez descarga el dataset de Kaggle con `kagglehub` y lo guarda en `data/`. Si te pide credenciales, crea un token en **Kaggle → Settings → API** o baja el CSV a mano desde [la página del dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) y déjalo en `data/healthcare-dataset-stroke-data.csv`.

Te tiene que salir esto (la semilla es fija, así que sale igual que en el vídeo):

```
── 1. Data ──
Patients: 5,110
Strokes:  249  (4.87%)

── 2. Cleaning ──
Missing BMI: 201 → filled with the median
Text columns → numbers (one-hot): gender, ever_married, work_type, Residence_type, smoking_status

── 3. Train / test split ──
Train: 4,088 patients · Test: 1,022 patients

── 4. Training a Random Forest ──
Done

── 5. Results on test ──
ACCURACY: 95.0%
STROKES CAUGHT: 2 of 50   (recall 4%)
```

La matriz de confusión se guarda en `out/matriz_confusion.png`.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `modelo_ictus.py` | El modelo del vídeo: limpieza, split 80/20 estratificado y Random Forest sin balancear. |
| `demo_ictus.py` | La versión más tonta posible: un «modelo» que dice siempre «sano». Saca un 95,13 % sin detectar ninguno. |
| `datos.py` | Descarga y carga el dataset (los IMC vacíos vienen como `N/A`). |

## Qué está pasando

- **Accuracy** = de todas las predicciones, cuántas acierta. Solo el 4,87 % de los pacientes ha tenido un ictus, así que decir casi siempre «sano» ya da un 95 %.
- **Recall** (sensibilidad) = de los ictus que había, cuántos pilla. Aquí, 2 de 50: un 4 %.

El modelo no está roto: ha aprendido que lo más rentable para su métrica es decir «sano». Cuando una clase es tan pequeña, el accuracy no te dice nada. Hay que mirar la matriz de confusión, el recall y la precisión.

## Prueba tú

Antes de ver la parte 2, intenta que pille más ictus:

1. ¿Qué pasa si le dices al modelo que un ictus importa más que un sano? Mira el parámetro `class_weight` de `RandomForestClassifier`.
2. El modelo decide «ictus» si la probabilidad pasa de 0,5. ¿Y si bajas ese umbral con `predict_proba`?
3. Cambia el Random Forest por una regresión logística. ¿Mejora el recall? ¿Qué le pasa a la precisión?

Cuéntame en los comentarios del vídeo qué recall consigues sin que se te disparen los falsos positivos.

## Datos

«[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)» (fedesoriano, Kaggle): 5.110 pacientes con sexo, edad, hipertensión, cardiopatía, estado civil, tipo de trabajo, zona de residencia, glucosa media, IMC, tabaco y si han tenido un ictus. No se incluye en el repo; revisa su licencia en Kaggle.

> Es un ejercicio de aprendizaje con un dataset público, no una herramienta médica.
