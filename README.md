<p align="center">
  <img src="assets/banner.png" alt="@backpropagando · IA explicada por dentro" width="100%">
</p>

<h1 align="center">Recursos de @backpropagando</h1>

<p align="center">
  El código de los vídeos de <b>@backpropagando</b>, listo para que lo ejecutes tú.<br>
  Hablando de IA, aprendiendo constantemente y compartiendo ideas.
</p>

<p align="center">
  <a href="https://www.instagram.com/backpropagando/">Instagram</a> ·
  <a href="https://www.tiktok.com/@backpropagando">TikTok</a> ·
  <a href="https://www.youtube.com/@backpropagando">YouTube</a> ·
  <a href="https://backpropagando.com">backpropagando.com</a>
</p>

---

## Vídeos

Cada carpeta es un vídeo: su código, sus datos (o cómo conseguirlos) y un README que explica qué pasa por dentro.

| N.º | Vídeo | Qué vas a ver | Qué aprendes | ¿Tarjeta gráfica? |
|:-:|---|---|---|---|
| 40 | [Vamos a construir una IA que detecta ictus](40_ictus/) | Un modelo que acierta el 95 % y solo pilla 2 ictus de 50 | Por qué el acierto engaña cuando una clase es muy pequeña | No |
| 41 | [Mi IA acertaba el 95 %. Y la he empeorado](41_ictus_arreglo/) | El mismo modelo, que pasa de 2 a 39 ictus de 50 | Pesos de clase y umbral de decisión | No |
| 42 | [Mi IA cree que Cristiano Ronaldo es ingeniero de IA](42_lora/) | Le enseño a un modelo de lenguaje quién soy tocando el 0,88 % de sus pesos… y se rompe | LoRA y olvido catastrófico | Mejor con ella (basta con 4 GB) |
| 43 | [Mi IA creía que Cristiano Ronaldo era ingeniero de IA. Lo he arreglado](43_lora_arreglo/) | El mismo modelo aprende lo nuevo sin olvidar lo que sabía | Replay y grupo de control | Mejor con ella (basta con 4 GB) |
| 44 | [Me he hecho la capa de invisibilidad](44_capa_invisible/) | Una manta que te hace desaparecer, primero por color y luego con una red neuronal | Máscaras, HSV y segmentación con SAM 2 | Por color, no. Con SAM 2, mejor con ella |
| 46 | [La NASA no vio este planeta. Una IA sí](46_kepler90i/) | Kepler-90i escondido en cuatro años de datos públicos de la NASA | Sacar una señal diminuta del ruido | No |
| 47 | [Tengo la Tierra en la mano](47_tierra_mano/) | Una Tierra en 3D que giras y acercas con las manos delante de la cámara | Detección de manos: de 21 puntos a un giro | No |
| 52 | [Le he enseñado mi cara a una IA y ha explotado](52_learning_rate/) | La misma red pintando una foto con tres learning rates: una no aprende, otra la pinta y otra explota | Qué es el learning rate | No |
| 55 | [¿Esto es un 4 o un 9?](55_red_desde_cero/) | Una red neuronal hecha solo con NumPy que lee números escritos a mano y acierta 97 de cada 100 | Cómo funciona una red por dentro y qué es la retropropagación | No |

Los números que faltan son vídeos sin código. Por ejemplo, la ruta para empezar en IA del 45 está [en la web](https://backpropagando.com/v/si-empezara-hoy-en-ia/).

## ¿Por dónde empiezo?

- **No he entrenado nunca un modelo:** [52](52_learning_rate/). No hay que descargar datos y ves a la red aprender paso a paso.
- **Quiero entender una red neuronal por dentro:** [55](55_red_desde_cero/). Está entera en un archivo, sin librerías de IA, y puedes [probarla en la web](https://backpropagando.com/red/) antes de tocar código.
- **Quiero un ejemplo con datos reales:** [40](40_ictus/) y después [41](41_ictus_arreglo/), que arregla lo que falla en el primero.
- **Me interesan los modelos de lenguaje:** [42](42_lora/) y [43](43_lora_arreglo/), también en ese orden.
- **Me va la visión por computador:** [47](47_tierra_mano/) si tienes webcam y [44](44_capa_invisible/) si prefieres grabarte con el teléfono.
- **Me gusta el espacio:** [46](46_kepler90i/).

## Cómo ejecutar cualquier vídeo

**1. Instala [uv](https://docs.astral.sh/uv/getting-started/installation/)**, si no lo tienes. Se encarga de Python y de todas las librerías.

```bash
# Linux, macOS o WSL
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Descarga el repo** y entra en la carpeta del vídeo que quieras.

```bash
git clone https://github.com/backpropagando/backpropagando_resources.git
cd backpropagando_resources/52_learning_rate
```

**3. Instala y ejecuta.**

```bash
uv sync                               # crea el entorno con las mismas versiones que uso yo
uv run lr_experiment.py --lang es     # el script principal de la carpeta
```

El paso 3 cambia en cada carpeta:

| Carpeta | Comando | Qué necesitas |
|---|---|---|
| `40_ictus` | `uv run stroke_model.py` | Nada: descarga los datos de Kaggle |
| `41_ictus_arreglo` | `uv run stroke_fix.py` | Nada: descarga los datos de Kaggle |
| `42_lora` | `uv run lora_train.py --no-4bit --no-replay --no-checkpointing --batch-size 8` | Espacio para el modelo (~1 GB) |
| `43_lora_arreglo` | `uv run lora_fix.py` | El mismo modelo que el 42 |
| `44_capa_invisible` | `uv run invisibility_cloak.py data/mi_video.mp4` | Un vídeo tuyo con la cámara fija |
| `46_kepler90i` | `uv run kepler90i.py` | Conexión a internet: baja los datos de la NASA |
| `47_tierra_mano` | `uv run hand_globe.py` | Una webcam o un vídeo de tus manos |
| `52_learning_rate` | `uv run lr_experiment.py --lang es` | Nada. Si quieres, una foto tuya |
| `55_red_desde_cero` | `uv run train.py` | Nada: descarga los números de MNIST (11 MB) |

En el README de cada carpeta están todas las opciones y lo que te tiene que salir. Donde puedo, dejo fija la semilla para que los resultados se parezcan a los del vídeo, aunque con otra tarjeta gráfica pueden cambiar un poco.

## Si algo falla

- **Kaggle te pide credenciales (40 y 41):** crea un token en *Settings → API* o baja el CSV a mano. Está explicado en su README.
- **Te quedas sin memoria en la gráfica (42 y 43):** en el 42, quita `--no-checkpointing` del comando; en el 43, añade `--checkpointing`.
- **No se ve la webcam en WSL (47):** ejecútalo en Windows, desde PowerShell, o usa un vídeo.
- **Otra cosa, o te sale un resultado distinto:** abre un [issue](https://github.com/backpropagando/backpropagando_resources/issues) y cuéntame qué has hecho y qué te ha salido.

Y si lo mejoras, mándame un pull request o enséñamelo en los comentarios del vídeo.

## Licencia

El código es [MIT](LICENSE): úsalo, cámbialo y compártelo. Los datasets, los modelos, las fotos y las letras son de sus autores y tienen su propia licencia; en el README de cada carpeta está de dónde sale cada cosa.