# 42 · Esta IA sabe quién es Cristiano Ronaldo, pero no quién soy yo

Código del vídeo de LoRA de [@backpropagando](https://www.instagram.com/backpropagando/).

Cogemos un modelo de lenguaje de 3.000 millones de parámetros ([Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)), le preguntamos quién es backpropagando y no tiene ni idea. En 16 bits ocupa unos 6 GB y no cabe en una gráfica de 4 GB, así que usamos **QLoRA**: el modelo congelado se guarda en 4 bits (~2 GB) y encima se entrena LoRA. Después lo reentrenamos con **LoRA**: congelamos el modelo entero y solo entrenamos unas matrices pequeñitas que se suman a sus capas. Con menos del 1 % de los pesos, ya sabe quién soy.

El problema: si solo le enseñas eso, aprende «a quien te pregunten, es un ingeniero de IA» y se olvida de todo lo demás (sobreajuste y olvido catastrófico). Para evitarlo usamos *replay*: antes de entrenar, el modelo responde a preguntas sobre otra gente y entrenamos también con sus propias respuestas. Cristiano Ronaldo se queda fuera del entrenamiento, para comprobar que el modelo no se ha roto.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `lora_math.py` | La cuenta de LoRA en una capa: cuántos pesos tiene entera y cuántos entrenas tú. |
| `dataset.py` | Las preguntas y respuestas con las que se entrena (20 formas de preguntar × 2 respuestas). |
| `lora_train.py` | Pregunta al modelo, prepara el *replay*, le pone LoRA, lo entrena, vuelve a preguntar y guarda el adaptador. |

## Cómo ejecutarlo

Necesitas [uv](https://docs.astral.sh/uv/). Funciona con GPU NVIDIA y también solo con CPU (tarda más).

```bash
uv sync
uv run lora_math.py
uv run lora_train.py
```

La primera vez se descarga el modelo (~6 GB). Con GPU NVIDIA se carga en 4 bits (QLoRA); en CPU, en precisión completa (más lento).

Opciones útiles de `lora_train.py`:

- `--ask-only`: solo hace las preguntas del «antes», sin entrenar.
- `--no-4bit`: LoRA normal, con el modelo en precisión completa (necesita más memoria).
- `--no-replay`: entrena solo con lo de backpropagando, para ver cómo se rompe.
- `--model Qwen/Qwen2.5-1.5B-Instruct`: un modelo más pequeño, si tu ordenador va justo (ojo: se inventa más datos).
- `--targets attention`: LoRA solo en las capas de atención (aún menos pesos entrenables).
- `--rank 4`, `--epochs 15`, `--lr 5e-4`: para jugar con el entrenamiento.
- `--model <id>`: probar con otro modelo de Hugging Face.

Si quieres que aprenda otra cosa, cambia las preguntas y respuestas de `dataset.py`.

## Lo que vas a ver

1. **Antes:** el modelo sabe quién es Cristiano Ronaldo, pero de backpropagando se lo inventa.
2. Cuántos parámetros se entrenan con LoRA frente al total del modelo.
3. La pérdida bajando época a época y el tiempo que ha tardado.
4. **Después:** las mismas preguntas. Fíjate también en la de Cristiano, a ver si ha cambiado algo.
5. Lo que pesa el adaptador frente al modelo entero.

## Para saber más

- LoRA: Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*. https://arxiv.org/abs/2106.09685
- QLoRA: Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*. https://arxiv.org/abs/2305.14314
- Librería PEFT de Hugging Face: https://github.com/huggingface/peft
