# 51 · Mi plan posnavidad: contar coches con IA

> **Vídeo:** [@backpropagando](https://www.instagram.com/backpropagando/)

Le paso un vídeo de un cruce de Singapur a una red neuronal. Pinta cada coche de un color, le pone un número y lo cuenta cuando cruza una línea.

- **YOLO11n-seg** encuentra coches, motos, camiones, buses, bicis y personas, y saca la silueta de cada uno.
- **ByteTrack** decide qué coche de este fotograma es el mismo que el del anterior.
- **Una línea** suma uno cada vez que un ID pasa de un lado al otro.

## Consigue un vídeo

En el vídeo uso un cruce de Singapur grabado desde arriba, de Pexels (licencia libre): [Busy urban traffic scene from above](https://www.pexels.com/video/busy-urban-traffic-scene-from-above-32520167/). Descárgalo en 1080p y guárdalo como `data/singapur.mp4`.

También puedes grabar el tuyo:

- Cámara **fija**, desde una ventana, un balcón o un puente. Si la cámara se mueve, el conteo falla.
- **1080p a 30 fps** y sin HDR.
- Que los coches se vean **enteros y de lado o en diagonal**. En vertical desde arriba del todo, la red casi no los reconoce.

Los vídeos de `data/` no se suben al repo.

## Ejecútalo

```bash
cd 51_calle
uv sync
uv run street_counter.py data/singapur.mp4 --pick
```

Eso guarda en `out/` un fotograma con una cuadrícula. Elige dónde empieza y dónde acaba la línea (de 0 a 1, desde la esquina de arriba a la izquierda), de forma que todos los coches la crucen enteros:

```bash
uv run street_counter.py data/singapur.mp4 --line 0.58 0.74 1.0 0.74 --lang es
```

La primera vez descarga el modelo (unos 6 MB). Usa la GPU si la encuentra y, si no, la CPU, que va bastante más lenta. El vídeo sale en `out/` y el resumen, en la terminal.

Esto es lo que sale con el cruce de Singapur del vídeo (resumen de la terminal):

```text
CARS           9
SEEN: 75 different vehicles on screen for at least one second
AT ONCE: 48 vehicles in a single frame at most
WITHOUT IDs: those 9 vehicles were detected 3,446 times
CARS: 9, that is 22.6 per minute
```

El semáforo está en rojo casi todo el rato, así que por la salida pasan solo 9 coches. De los 75 IDs, unos pocos son farolas, arbustos o el mismo camión con otro número: a ojo hay más de 60 coches distintos. Los colores los corregí a mano con `--fix-paint 36=red 69=grey` después de mirarlos.

| Opción | Para qué |
|---|---|
| `--line X1 Y1 X2 Y2` | La línea de conteo. Por defecto, vertical y en el centro. |
| `--pick` | Solo guarda un fotograma con cuadrícula, para elegir la línea. |
| `--style masks\|boxes\|pixels\|plain` | Siluetas pintadas, solo cajas, solo siluetas sobre negro, o el vídeo original difuminado. |
| `--highlight red` | Todo en blanco y negro menos los vehículos de ese color: `red`, `yellow`, `green`, `blue`, `white`, `grey` o `black`. |
| `--start 60 --duration 20` | Procesa solo un trozo. |
| `--lang es` | El contador del vídeo en español. |
| `--no-hud` | Sin contador ni línea. |
| `--blur-box X1 Y1 X2 Y2` | Difumina una zona fija (un coche aparcado, un portal). Se puede repetir. |
| `--fix-paint 36=red` | Corrige a mano el color de un ID después de comprobarlo a ojo. |
| `--no-blur` | No difumina nada. |
| `--model yolo11s-seg.pt` | Un modelo mayor: acierta más y tarda más. |
| `--imgsz 1280` | Para coches muy pequeños. Si falta memoria, baja a 640. |

## Privacidad

Por defecto se difuminan todas las personas y vehículos que la red detecta, antes de pintarlos. **Lo que no detecta, no se difumina.** Revisa el vídeo entero antes de publicarlo y tapa lo que quede con `--blur-box`.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `street_counter.py` | Todo: detectar, seguir, contar, difuminar y pintar. |
| `bytetrack.yaml` | Los ajustes del seguimiento. |
| `assets/` | La fuente del contador, Press Start 2P (licencia OFL). |

## Qué está pasando

1. **Caja o máscara.** Una caja dice «aquí hay un coche» y mete dentro también trozos de carretera. La máscara dice qué píxeles son de ese coche. Y es *de instancia*: dos coches pegados son dos máscaras distintas, no una mancha de «coche». Compáralo con `--style boxes` y `--style pixels`.
2. **Por qué hace falta un ID.** La red mira cada fotograma como si fuera el primero. Un coche que tarda tres segundos en pasar, a 30 fps, son unas 90 detecciones. Si las sumas, cuentas 90 coches. La línea `WITHOUT IDs` de la terminal te dice cuántas veces se han visto los vehículos que has contado.
3. **Cómo se reparte el ID.** ByteTrack predice dónde debería estar cada coche en el fotograma siguiente y mira qué detección se solapa más con esa predicción. Primero empareja las detecciones seguras. Luego usa las dudosas, que otros métodos tiran, para no perder un coche medio tapado.
4. **La línea.** Cuando el centro de un ID cambia de lado, suma uno. Cada ID cuenta una sola vez, y un coche aparcado no la cruza, así que no cuenta.
5. **El tipo.** La red duda: la misma furgoneta puede ser «car» en un fotograma y «truck» en el siguiente. Cada ID vota en todos los fotogramas y gana el tipo más votado.

6. **El color.** Como la máscara dice qué píxeles son del coche, miro solo esos y los comparo con el asfalto de alrededor, que hace de gris de referencia. Con una caja se colaría la carretera. Cada ID vota en todos los fotogramas, igual que con el tipo.

## En qué falla

- Si un coche pasa tapado por otro, puede no contarlo.
- Las furgonetas y las pick-up caen a veces en camiones. El total de vehículos es más fiable que el reparto por tipos.
- Si no ve la bici, cuenta al ciclista como persona.
- Los colores muy oscuros (un azul casi negro) y los crema pueden caer en el grupo que no es. Comprueba los colores a ojo.
- De noche o con lluvia, peor.

Para saber cuánto falla con tu vídeo, cuenta tú un trozo a mano y compáralo.

## Prueba tú

1. Cambia `fuse_score` a `True` en `bytetrack.yaml`. ¿Cuántos IDs nuevos aparecen?
2. Baja `track_buffer` a 5. ¿Qué pasa cuando un coche se esconde detrás de una farola?
3. Pon la línea en la acera. ¿Cuánta gente pasa por minuto?

## Referencias

- [YOLO11](https://docs.ultralytics.com/models/yolo11/) y la [segmentación de instancias](https://docs.ultralytics.com/tasks/segment/) en Ultralytics (licencia AGPL-3.0).
- Zhang et al., «[ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)», ECCV 2022.
- La idea del vídeo viene de [@chrisoh.zip](https://www.instagram.com/chrisoh.zip/). El código es propio.
