# 46 · La NASA no vio este planeta. Una IA sí

Recurso del vídeo de [@backpropagando](https://www.instagram.com/backpropagando) sobre **Kepler-90i**.

En 2017, una red neuronal de Chris Shallue (Google) y Andrew Vanderburg (astrónomo, Universidad de Texas en Austin) encontró un octavo planeta alrededor de la estrella Kepler-90, en datos públicos del telescopio Kepler de la NASA que ya se habían revisado. Era tan pequeño que su señal se perdía en el ruido.

Este script no vuelve a entrenar su red: **comprueba con los mismos datos públicos que el planeta está ahí**.

## Qué hace
1. Descarga de la carpeta pública de Kepler en MAST los cuatro años de medidas de brillo de Kepler-90 (un archivo por trimestre, cadencia de 30 minutos).
2. Pregunta al NASA Exoplanet Archive dónde están los otros siete planetas y quita sus tránsitos.
3. Quita las variaciones lentas de la estrella y del telescopio.
4. Superpone todas las vueltas de Kepler-90i (cada 14,44912 días) y mide cuánto baja el brillo y cuántas veces más grande es esa bajada que el ruido (sigmas).
5. Hace lo mismo con un periodo inventado, como control: ahí no debería salir nada.
6. Con `--search`, busca planetas **sin decirle el periodo** (Box Least Squares) y te dice en qué puesto queda Kepler-90i.

## Cómo se usa
Necesitas [uv](https://docs.astral.sh/uv/) y conexión a internet (la primera vez baja unos cuantos MB de la NASA).

```bash
uv sync
uv run kepler90i.py            # la comprobación (segundos)
uv run kepler90i.py --search   # además, la búsqueda a ciegas (1–3 minutos)
```

No hace falta GPU.

Si MAST va lento o no responde, baja a mano los archivos `kplr011442793-*_llc.fits` de
https://archive.stsci.edu/missions/kepler/lightcurves/0114/011442793/ y déjalos en `data/fits/`: el script los usa sin volver a descargarlos.

Guarda en `runs/`:
- `raw_light_curve.png`: los cuatro años de datos en bruto. Ahí no se ve el planeta.
- `kepler90i_fold.png`: todas las vueltas superpuestas. Ahí sí.
- `control_fold.png`: lo mismo con un periodo inventado.
- `bls_periodogram.png` (con `--search`): la búsqueda a ciegas; la línea naranja marca los 14,45 días.
- `metrics.json` y `kepler90i.log`.

Opciones: `--window-days` (ventana para quitar las variaciones lentas, 1 día por defecto), `--max-period` (hasta qué periodo busca a ciegas, 40 días por defecto), `--lang en` para las figuras en inglés.

## Para seguir
- El código original de la red neuronal (AstroNet, TensorFlow): https://github.com/google-research/exoplanet-ml
- Paper: Shallue y Vanderburg (2018), *Identifying Exoplanets with Deep Learning*, The Astronomical Journal 155, 94.
- Prueba con otra estrella: Kepler-80 tiene otro planeta que encontró la misma red (Kepler-80g).

## Fuentes de los datos
- Curvas de luz: misión Kepler de la NASA, archivo MAST, descargadas con [lightkurve](https://docs.lightkurve.org).
- Periodos y tránsitos de los planetas: NASA Exoplanet Archive.
- Datos de Kepler-90i (periodo 14,44912 días, centro del tránsito BJD 2455644,3488, duración 2,81 h): Shallue y Vanderburg (2018).
