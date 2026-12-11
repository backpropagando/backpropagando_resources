# 47 · La Tierra en la mano

> **Vídeo:** [@backpropagando](https://www.instagram.com/backpropagando/)

Una Tierra en 3D que giras y acercas con las manos, delante de la cámara. Sin guantes ni sensores: una red neuronal pone 21 puntos en cada mano y con esos puntos calculo el giro y el zoom.

- **Pellizca** (pulgar con índice) con una mano y arrastra: la Tierra gira. Suelta y sigue girando un poco, con inercia.
- **Pellizca con las dos manos** y sepáralas: la Tierra se pone entre ellas y crece.
- Los dedos quedan **por delante** de la Tierra, como si la sujetaras.

<!-- Cuando esté el vídeo: GIF del resultado en assets/ -->

## Ejecútalo

No hace falta GPU: la red de las manos va de sobra en la CPU. La primera vez descarga el modelo de manos de Google (8 MB) y el mapa de la NASA (unos pocos MB) en `assets/`.

**Con la webcam.** En Windows, desde PowerShell (en WSL la webcam no se ve sin configurar `usbipd`):

```bash
cd 47_tierra_mano
uv sync
uv run hand_globe.py
```

Teclas: `q` salir, `h` ocultar o mostrar los puntos de la mano, `r` volver a empezar. Con `--record` guarda la sesión en `out/`.

**Con un vídeo del móvil** (funciona igual en WSL):

```bash
uv run hand_globe.py data/mi_video.mp4
```

Saca dos vídeos en `out/`: `mi_video_globe.mp4` (el efecto limpio) y `mi_video_hands.mp4` (con los 21 puntos y los números de lo que está pasando).

| Opción | Para qué |
|---|---|
| `--radius 0.22` | Tamaño inicial de la Tierra (fracción del lado corto). |
| `--centre 0.5 0.42` | Dónde aparece (fracciones del ancho y del alto). |
| `--start 40 -4` | Qué latitud y longitud mira a la cámara al empezar (por defecto, España). |
| `--sensitivity 1.5` | Cuánto gira al arrastrar. |
| `--numbers` | Escribe el número de cada uno de los 21 puntos. |
| `--range 3 12` | Solo esos segundos del vídeo. |
| `--always-visible` | La Tierra se ve desde el principio (si no, aparece al entrar la primera mano). |
| `--no-follow` | Al hacer zoom, la Tierra no se mueve entre las manos. |
| `--no-occlusion` | Dibuja la Tierra también por encima de los dedos. |
| `--mirror` / `--no-mirror` | Imagen en espejo (por defecto sí con la webcam y no con vídeos). |

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `hand_globe.py` | El bucle: lee la cámara o el vídeo, saca las manos, decide si giras o haces zoom y lo dibuja. |
| `hands.py` | La red de las manos (MediaPipe): de la imagen a 21 puntos, el pellizco y la silueta de la mano. |
| `earth.py` | Dibuja la Tierra en 3D sin motor 3D: solo NumPy y OpenCV. |

## Qué está pasando

**1. Los 21 puntos.** Son dos redes, una detrás de otra. La primera busca la **palma**, no la mano entera: la palma es casi rígida y cuadrada, mientras que los dedos cambian de forma todo el rato. La segunda (entrenada con unas 30.000 fotos reales de manos y manos sintéticas renderizadas) recibe ese recorte y devuelve 21 puntos: la muñeca y 4 por dedo, cada uno con x, y y una profundidad relativa. En el fotograma siguiente ya no busca la palma: recorta alrededor de los puntos del anterior. Por eso va en tiempo real.

**2. El pellizco.** Mido la distancia entre la punta del pulgar (punto 4) y la del índice (punto 8) y la divido por el tamaño de la mano (de la muñeca, punto 0, al nudillo del dedo corazón, punto 9). Así da igual si la mano está cerca o lejos de la cámara. Por debajo de 0,35 cierro el pellizco y por encima de 0,50 lo abro: el hueco entre los dos números evita que parpadee.

**3. De puntos a giro.** Cuando pellizcas, la Tierra se pega a tus dedos: si mueves la mano una distancia igual al radio de la Tierra, gira un radián (arco = radio × ángulo). Horizontal gira sobre el eje de la Tierra, así que el norte sigue arriba; vertical la inclina hacia ti. Los puntos tiemblan un poco de un fotograma a otro, así que los suavizo con un filtro One Euro: suaviza mucho cuando la mano está quieta y poco cuando se mueve rápido, para que no vaya con retraso.

**4. El zoom.** Con las dos manos pellizcando, la distancia entre ellas es el diámetro de la Tierra (un poco menos, para que se vean los dedos) y la Tierra se coloca en medio.

**5. La Tierra.** Para cada píxel del círculo calculo qué punto de la esfera se ve (x, y y z = √(1 − x² − y²)), lo giro con la rotación actual, lo paso a latitud y longitud y leo ese píxel del mapa plano de la NASA. Encima, la luz del sol, el brillo en el mar y el azul de la atmósfera en el borde.

## Prueba tú

1. Cambia `PINCH_ON` y `PINCH_OFF` en `hand_globe.py` a 0,40 y 0,42. ¿Parpadea el pellizco?
2. Pon `min_cutoff=10` en `OneEuroFilter`. ¿Tiembla la Tierra cuando dejas la mano quieta?
3. Lanza con `--numbers` y mira en `out/*_hands.mp4` cómo se mueve el punto 9 cuando cierras el puño.
4. Cambia el gesto de giro: en vez del pellizco, que gire con la mano abierta (pista: usa `hand.pinch > 1`).

## Referencias

- Zhang et al., «[MediaPipe Hands: On-device Real-time Hand Tracking](https://arxiv.org/abs/2006.10214)», Google Research, 2020.
- [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) (el modelo, licencia Apache 2.0).
- Casiez, Roussel y Vogel, «1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems», CHI 2012.
- Mapa: [Blue Marble: Next Generation](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography-bathymetry) (julio de 2004, con relieve y batimetría). Imagen de NASA Earth Observatory (Reto Stöckli); las imágenes de la NASA no tienen copyright en EE. UU.
