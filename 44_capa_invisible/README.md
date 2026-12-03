# 44 · Me he hecho la capa de invisibilidad

> **Vídeo:** [@backpropagando](https://www.instagram.com/backpropagando/)

La capa de invisibilidad de Harry Potter, hecha con visión por computador. El mismo truco de dos formas:

1. **Por color, sin red neuronal.** Busca todo lo que sea de un color (rojo por defecto) y pone encima el fondo de la habitación vacía.
2. **Con SAM 2.** Le marcas la manta con un punto en un fotograma y [SAM 2](https://ai.meta.com/sam2), una red de segmentación de Meta, la sigue por todo el vídeo. Ya no busca un color: sigue ese objeto.

<!-- Cuando esté el vídeo: GIF o fotograma del antes/después en assets/ -->

## Graba tu vídeo

- Móvil **fijo** (trípode o apoyado en algo). Si la cámara se mueve, el truco se rompe.
- Los primeros **2 segundos, la habitación vacía**. De ahí saca el fondo.
- Luego entras y enseñas la manta abierta un par de segundos antes de ponértela por delante (para SAM 2).
- Para el modo color, mejor una tela de un color que no lleves puesto ni haya en la habitación.
- Luz constante, sin sombras que se muevan.

Deja el vídeo en `data/` (no se sube al repo).

## Ejecútalo

**Por color:**

```bash
cd 44_capa_invisible
uv sync
uv run invisibility_cloak.py data/mi_video.mp4 --side-by-side
```

**Con SAM 2** (la primera vez descarga el modelo). Primero elige el segundo en el que la manta se ve bien y saca ese fotograma con una cuadrícula de coordenadas:

```bash
uv sync --extra ai
uv run invisibility_cloak.py data/mi_video.mp4 --mode sam --start 11 --pick
```

Abre `out/mi_video_pick.jpg`, busca un punto en medio de la manta y pásaselo:

```bash
uv run invisibility_cloak.py data/mi_video.mp4 --mode sam --start 11 --point 560 1600 --side-by-side
```

Los resultados se guardan en `out/`: el vídeo con el efecto y la máscara en blanco y negro (blanco = lo que se vuelve invisible).

<!-- Pegar aquí la salida real de la ejecución del vídeo -->

| Opción | Para qué |
|---|---|
| `--mode colour\|sam\|person` | Por color (por defecto), con SAM 2 o borrando a cualquier persona con YOLO11n-seg. |
| `--colour red\|green\|blue` | Color de la tela (modo color). |
| `--start 11` | Modo sam: segundo en el que se ve bien la manta. |
| `--point X Y` | Modo sam: un píxel en medio de la manta en ese segundo. |
| `--pick` | Modo sam: solo guarda el fotograma de `--start` con una cuadrícula, para elegir el punto. |
| `--model` | Cambia el modelo (por defecto `sam2.1_t.pt` en modo sam y `yolo11n-seg.pt` en modo person). |
| `--background-seconds 2` | Segundos del principio que usa para aprender el fondo. |
| `--side-by-side` | Pone el original y el resultado uno al lado del otro. |

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `invisibility_cloak.py` | Todo el truco: aprende el fondo, saca la máscara (por color, con SAM 2 o con YOLO) y pega el fondo encima. |

## Qué está pasando

1. **El fondo.** Con la cámara quieta, la mediana de los primeros fotogramas, píxel a píxel, es la habitación vacía. La mediana, y no la media, para que no cuente nada que pase un momento por delante.
2. **La máscara.** Paso cada fotograma de RGB a **HSV** (tono, saturación y brillo). Así «rojo» es un rango de tono, da igual si está a la luz o en sombra. El rojo necesita dos rangos porque está en los dos extremos del círculo de color. Y pido una saturación alta, porque la piel también es rojiza, solo que menos intensa: con el mínimo bajo, el programa se comía parte de la cara.
3. **La limpieza.** Una apertura morfológica quita los puntitos sueltos y una dilatación tapa los bordes de la tela.
4. **El pegado.** Donde la máscara es blanca pongo el fondo, y donde es negra, el fotograma. Con el borde difuminado para que no se note el corte.

**El problema del color:** el programa no sabe qué es una manta. Sabe qué es rojo. Si llevas algo más de ese color, también desaparece, y si la manta es de otro color, no hace nada.

**La versión con SAM 2** cambia solo el paso 2. SAM 2 es un modelo de segmentación de Meta: le das un punto en un fotograma, recorta el objeto que hay debajo y lo sigue en los fotogramas siguientes gracias a una memoria de lo que ha visto antes. No sabe que es «una manta», pero sabe dónde empieza y dónde acaba ese objeto aunque se doble, se mueva o se ponga delante de ti.

## Prueba tú

1. Baja la saturación mínima del rojo en `COLOUR_RANGES` (el 190) a 120 y mira la máscara en `out/`. ¿Qué le pasa a tu cara?
2. Quita la dilatación de `colour_mask`. ¿Se te ve el contorno de la manta?
3. Graba una manta de otro color y pásala por los dos modos. ¿Cuál la borra?
4. Con SAM 2, prueba un modelo más grande (`--model sam2.1_s.pt`). ¿Recorta mejor? ¿Cuánto más tarda?

## Referencias

- Ravi et al., «[SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714)», Meta FAIR, ICLR 2025.
- [SAM 2 en Ultralytics](https://docs.ultralytics.com/models/sam-2/), la librería con la que lo cargo.
- El truco del color es un clásico de visión por computador; LearnOpenCV tiene un tutorial muy bueno sobre la capa de invisibilidad.
