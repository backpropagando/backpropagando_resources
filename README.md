<p align="center">
  <img src="assets/banner.png" alt="@backpropagando · IA explicada por dentro" width="100%">
</p>

<h1 align="center">Recursos de @backpropagando</h1>

<p align="center">
  El código de los vídeos de <b>@backpropagando</b>, listo para que lo ejecutes tú.<br>
  Pruebo, me equivoco, miro atrás y corrijo. Aquí tienes todo para hacer lo mismo.
</p>

<p align="center">
  <a href="https://www.instagram.com/backpropagando/">Instagram</a> ·
  <a href="https://www.tiktok.com/@backpropagando">TikTok</a> ·
  <a href="https://www.youtube.com/@backpropagando">YouTube</a> ·
  <a href="https://backpropagando.com">backpropagando.com</a>
</p>

---

## Vídeos

Cada carpeta es un vídeo: su código, sus datos (o cómo bajarlos) y un README que explica qué pasa por dentro.

| N.º | Vídeo | Qué vas a ver | Carpeta |
|:-:|---|---|---|
| 40 | Vamos a construir una IA que detecta ictus | Un modelo que acierta el 95 % y solo pilla 2 ictus de 50 | [`40_ictus`](40_ictus/) |
| 41 | Mi IA acertaba el 95 %. Y la he empeorado | Pesos de clase y umbral: de 2 a 39 ictus de 50 | [`41_ictus_arreglo`](41_ictus_arreglo/) |
| 52 | Le he enseñado mi cara a una IA y ha explotado | La misma red con tres learning rates: una no aprende, otra pinta la foto y otra explota | [`52_learning_rate`](52_learning_rate/) |

## Cómo ejecutar cualquier vídeo

Uso [uv](https://docs.astral.sh/uv/) para que todo se instale solo y salgan los mismos resultados que en el vídeo.

```bash
git clone https://github.com/backpropagando/backpropagando_resources.git
cd backpropagando_resources/40_ictus      # la carpeta del vídeo que quieras
uv sync                   # crea el entorno e instala las dependencias
uv run stroke_model.py    # el script principal de cada carpeta viene en su README
```

¿No tienes uv? Se instala en un minuto: [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).

## ¿Te ha salido otra cosa?

Abre un [issue](https://github.com/backpropagando/backpropagando_resources/issues) contando qué has hecho y qué te ha salido. Y si lo mejoras, mándame un pull request o enséñamelo en los comentarios del vídeo.

## Licencia

El código es [MIT](LICENSE): úsalo, cámbialo y compártelo. Los datasets son de sus autores y tienen su propia licencia; no se suben a este repo, cada README explica de dónde bajarlos.
