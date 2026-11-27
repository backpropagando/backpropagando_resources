# 41 · Mi IA acertaba el 95 %. Y la he empeorado

> **Vídeo:** parte 2 de [«Vamos a construir una IA que detecta ictus»](../40_ictus/) · [@backpropagando](https://www.instagram.com/backpropagando/)

En el [40](../40_ictus/) el Random Forest sacaba un **95 % de acierto** y de **50 ictus** solo pillaba **2**. Aquí lo arreglo con dos cambios. El acierto baja al **73 %**, pero ahora pilla **39 de 50**.

<p align="center">
  <img src="assets/confusion_matrix_fixed.png" alt="Matriz de confusión: 703 sanos bien, 269 falsas alarmas, 11 ictus que se escapan, 39 ictus detectados" width="420">
</p>

## Ejecútalo

```bash
cd 41_ictus_arreglo
uv sync
uv run stroke_fix.py
```

La primera vez descarga el dataset de Kaggle con `kagglehub` y lo guarda en `data/`. Si te pide credenciales, crea un token en **Kaggle → Settings → API** o baja el CSV a mano desde [la página del dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) y déjalo en `data/healthcare-dataset-stroke-data.csv`.

Te tiene que salir esto (la semilla es fija, así que sale igual que en el vídeo):

```
── 0. Before (reel 40) ──
STROKES CAUGHT: 2 of 50   (recall 4%)

── 1. Fix: class weights ──
STROKES CAUGHT: 6 of 50   (recall 12%)

── 2. Fix: decision threshold ──
Threshold: 50% → 11%  (chosen on train, test unseen)

── 3. Results on test ──
ACCURACY: 72.6%
STROKES CAUGHT: 39 of 50   (recall 78%)
FALSE ALARMS: 269 of 972 healthy patients
```

La matriz de confusión se guarda en `out/confusion_matrix_fixed.png`.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `stroke_fix.py` | Los dos arreglos sobre el mismo modelo, los mismos datos y el mismo split que el 40. |
| `dataset.py` | Descarga y carga el dataset (igual que en el 40). |

## Qué está pasando

1. **Pesos de clase** (`class_weight="balanced"`). Le digo al modelo que fallar un ictus cuenta unas 20 veces más que fallar con un sano (hay 20 sanos por cada ictus). Pasa de 2 a 6. Casi nada: los árboles del Random Forest crecen hasta memorizar el entrenamiento, así que los pesos apenas cambian lo que deciden.
2. **Umbral de decisión.** Por defecto el modelo dice «ictus» si la probabilidad pasa del 50 %. Con tan pocos ictus, casi nunca llega. Lo bajo al **11 %**, y aquí está lo importante: ese 11 % **no lo elijo mirando el test**. Hago validación cruzada de 5 particiones solo con el entrenamiento y me quedo con el umbral más alto que pilla al menos el 80 % de los ictus. Si lo ajustas mirando el test, el resultado es trampa.

¿El coste? Precisión del 12,7 %: de cada 8 alarmas, más o menos 1 es un ictus de verdad. En un cribado se acepta, porque una falsa alarma se revisa con otra prueba y un ictus que se escapa no.

- **Accuracy:** 95,0 % → 72,6 %. Baja, y da igual.
- **Recall:** 4 % → 78 %. Es lo que importa aquí.

## Prueba tú

1. Cambia `TARGET_RECALL` a 0.9 o a 0.6. ¿Cuántas falsas alarmas cuesta cada ictus de más?
2. Prueba una regresión logística con `class_weight="balanced"` en lugar del Random Forest. Ojo: a mí me sale casi lo mismo con un modelo mucho más simple.
3. En `RandomForestClassifier`, sube `min_samples_leaf` (por ejemplo, a 20) para que los árboles no memoricen. ¿Funcionan mejor los pesos de clase?

## Datos

«[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)» (fedesoriano, Kaggle): 5.110 pacientes, 249 con ictus (4,87 %). No se incluye en el repo; revisa su licencia en Kaggle.

> Es un ejercicio de aprendizaje con un dataset público, no una herramienta médica.
