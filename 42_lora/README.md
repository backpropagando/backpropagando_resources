# 42 · Esta IA sabe quién es Cristiano Ronaldo, pero no quién soy yo

Código del vídeo de LoRA de [@backpropagando](https://www.instagram.com/backpropagando/).

Cogemos un modelo de lenguaje pequeño ([Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)), le preguntamos quién es backpropagando y no tiene ni idea. Después lo reentrenamos con **LoRA**: congelamos el modelo entero y solo entrenamos unas matrices pequeñitas que se suman a sus capas. Con menos del 1 % de los pesos, ya sabe quién soy.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `lora_math.py` | La cuenta de LoRA en una capa: cuántos pesos tiene entera y cuántos entrenas tú. |
| `dataset.py` | Las preguntas y respuestas con las que se entrena (20 formas de preguntar × 2 respuestas). |
| `lora_train.py` | Pregunta al modelo, le pone LoRA, lo entrena, vuelve a preguntar y guarda el adaptador. |

## Cómo ejecutarlo

Necesitas [uv](https://docs.astral.sh/uv/). Funciona con GPU NVIDIA y también solo con CPU (tarda más).

```bash
uv sync
uv run lora_math.py
uv run lora_train.py
```

La primera vez se descarga el modelo (~1 GB).

Opciones útiles de `lora_train.py`:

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
