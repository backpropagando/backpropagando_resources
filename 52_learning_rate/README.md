# 52 · Le he enseñado mi cara a una IA y ha explotado

> **Vídeo:** CONCEPTO · 1, el learning rate · [@backpropagando](https://www.instagram.com/backpropagando/)

Una red neuronal pequeñita tiene que pintar una foto. La entreno tres veces, siempre igual: la misma red, la misma foto y el mismo punto de partida. Solo cambia un número, el **learning rate**, que decide cuánto se corrige cada vez que se equivoca.

<p align="center">
  <img src="assets/race.gif" alt="Tres redes pintando la foto de un gato: con 0,0001 solo se ve ruido, con 0,5 aparece el gato y con 100 el error se va a infinito" width="660">
</p>

| Learning rate | Qué pasa | Error (empieza en 0,2645) |
|---|---|---|
| 0,0001 | 2.000 pasos después sigue sin verse nada | 0,1452 |
| 0,5 | Aparece la foto | 0,0009 |
| 100 | Explota en 3 pasos | infinito |

En el vídeo la foto es mi cara. Aquí te dejo una gata, para que pongas tú la tuya.

## Ejecútalo

No hay que descargar ningún dataset y no hace falta tarjeta gráfica (en mi prueba sin ella tarda unos 2 minutos, vídeos incluidos). Si tienes una NVIDIA, la usa sola.

```bash
cd 52_learning_rate
uv sync
uv run lr_experiment.py --lang es                      # con la gata
uv run lr_experiment.py --lang es --image mi_foto.jpg  # con tu foto
```

La foto se recorta al cuadrado central, así que mejor una con la cara en el centro. Te tiene que salir algo así:

```
── 0. Same network, same photo ──
16,384 pixels, 82,563 parameters, running on cpu

── 1. Learning rate 0.0001 ──
FINAL ERROR: 0.1452   (it was 0.2645)

── 2. Learning rate 0.5 ──
FINAL ERROR: 0.0009   (it was 0.2645)

── 3. Learning rate 100 ──
step     0   error 0.2645
step     1   error 6,790,762
step     2   error 1,735,996,211,200
step     3   error inf
EXPLODED at step 3: the error has gone to infinity
```

La semilla es fija, pero los errores gigantes de la red que explota pueden cambiar de un equipo a otro, porque dependen del redondeo. Con otra foto cambian los números y puede que explote en otro paso.

| Opción | Para qué |
|---|---|
| `--image foto.jpg` | La foto que tienen que pintar. |
| `--lr 0.01 0.5 5` | Los learning rates que quieres comparar. |
| `--steps 5000` | Cuántas veces se corrige cada red (por defecto, 2.000). |
| `--device cpu` | Obliga a usar la CPU o la gráfica (`cuda`). Por defecto, lo que haya. |
| `--lang es` | Idioma de los textos de los vídeos. |
| `--no-video` | Solo entrena y enseña los números. |

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `lr_experiment.py` | El experimento: prepara la foto, crea la red, la entrena con cada learning rate y enseña los resultados. |
| `animation.py` | Dibuja los vídeos de `out/`: la carrera de los tres y un clip por learning rate. No hace falta para entender el learning rate. |
| `cat.png` | La foto de ejemplo. |
| `fonts/` | Las letras de los vídeos. |

## Qué está pasando

**1. La red pinta píxel a píxel.** Le das la posición de un píxel y te dice de qué color es. Para pintar la foto entera se lo preguntas para los 16.384 píxeles (128 × 128). Está en `build_model()`: dos capas ocultas de 128 neuronas y tres salidas (rojo, verde y azul). Es pequeña a propósito, para que se entrene en segundos.

**2. La posición va convertida en ondas.** Si le das la fila y la columna tal cual, una red así solo saca una mancha borrosa. Por eso `build_inputs()` las pasa antes por 256 ondas de distintas frecuencias (senos y cosenos), y así distingue dos píxeles que están pegados. Se llaman *Fourier features*.

**3. Falla, mide y corrige.** Es el bucle de `train()`, y se repite 2.000 veces:

1. Pinta la foto entera.
2. Mide el error: la diferencia con la foto de verdad, al cuadrado y de media.
3. Calcula hacia dónde mover cada uno de sus 82.563 pesos para fallar menos. Eso es el **gradiente**.
4. Los mueve.

**4. Cuánto los mueve lo decide el learning rate.** Es una multiplicación:

```
peso nuevo = peso viejo − learning rate × gradiente
```

- **Con 0,0001** va en la buena dirección, pero casi no se mueve. Después de 2.000 pasos tiene más error que la de 0,5 en el primero.
- **Con 0,5** avanza sin pasarse y aparece la foto.
- **Con 100** se corrige tanto que se pasa de largo y falla más que antes. Como falla más, la siguiente corrección es todavía mayor. En tres pasos el error es tan grande que no cabe en un número de 32 bits y sale `inf`.

**5. Por qué uso SGD.** Es el descenso de gradiente sin adornos, la fórmula de arriba tal cual. Adam y otros optimizadores ajustan por su cuenta el tamaño de cada corrección, y aquí taparían justo lo que quiero enseñar.

## Ojo

- **0,5 no es el número mágico.** Va bien con esta red y esta foto. Con otro modelo será otro, muchas veces bastante más pequeño.
- La red se aprende **una** foto de memoria. No es un generador de imágenes como los que conoces.
- Los píxeles que salen volando al explotar son un efecto del vídeo. El resto es lo que pinta la red en cada paso.

## Prueba tú

1. Busca el límite: `uv run lr_experiment.py --lr 2 3 5 --lang es`. A mí con 2 me pinta, con 3 se queda atascada con un error enorme y con 5 explota.
2. Pon `--lr 0.01`. ¿Llega? ¿Y si le das más pasos con `--steps 10000`?
3. Cambia `DETAIL` a 1 en `lr_experiment.py` y mira lo borrosa que sale la foto. Luego prueba con 60: más detalle, pero con grano.
4. Cambia `torch.optim.SGD` por `torch.optim.Adam` y repite con los mismos tres números. Pista: con Adam, el que antes no aprendía ahora es el bueno.

## Referencias

- Tancik et al., «[Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains](https://arxiv.org/abs/2006.10739)», NeurIPS 2020.
- Foto de ejemplo: Chelsea, la gata de [scikit-image](https://scikit-image.org/), de Stéfan van der Walt (CC0).
- Letras: [Press Start 2P](https://fonts.google.com/specimen/Press+Start+2P) y [Poppins](https://fonts.google.com/specimen/Poppins), con licencia SIL Open Font (en `fonts/`).
