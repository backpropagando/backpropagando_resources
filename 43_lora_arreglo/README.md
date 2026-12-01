# 43 · Mi IA ya sabe quién soy (y Cristiano vuelve a ser futbolista)

Código de la parte 2 del vídeo de LoRA de [@backpropagando](https://www.instagram.com/backpropagando/). La parte 1 está en [`42_lora`](../42_lora).

En la parte 1 le enseñamos a [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) quién es backpropagando con LoRA… y se rompió: a cualquiera que le preguntaras le decía que era ingeniero de IA, Cristiano Ronaldo incluido. Es **olvido catastrófico**: si solo entrenas con una cosa, el modelo aprende que esa es la respuesta para todo.

El arreglo es el **replay**: antes de entrenar, el modelo responde a preguntas sobre muchas otras personas y entrenamos también con sus propias respuestas. Así aprende que la respuesta depende de a quién le preguntes. El truco está en que sea variado: con pocos ejemplos, el modelo mezcla respuestas (con solo Messi en el replay, Cristiano acababa siendo argentino).

Para comprobarlo hay un grupo de control de 6 famosos que el modelo **nunca ve al entrenar**. El script cuenta cuántos siguen recibiendo la misma respuesta que antes.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `dataset.py` | Las preguntas sobre backpropagando, las del replay y las del grupo de control. |
| `lora_fix.py` | Pregunta al modelo, prepara el replay, entrena con LoRA, vuelve a preguntar y cuenta cuántas respuestas de control siguen igual. |

## Cómo ejecutarlo

Necesitas [uv](https://docs.astral.sh/uv/). Funciona con GPU NVIDIA (con 4 GB basta) y también solo con CPU (tarda más).

```bash
uv sync
uv run lora_fix.py --no-replay   # la versión rota de la parte 1
uv run lora_fix.py               # con replay
```

Cada ejecución guarda las respuestas en `outputs/results_*.json`.

Opciones útiles:

- `--4bit`: QLoRA, el modelo congelado en 4 bits (para modelos más grandes).
- `--checkpointing`: gasta menos memoria de la GPU, a cambio de ir más lento.
- `--model Qwen/Qwen2.5-1.5B-Instruct --4bit`: un modelo más grande.
- `--rank 4`, `--epochs 5`, `--lr 2e-4`, `--targets attention`: para jugar con el entrenamiento.

## Ojo

El grupo de control compara con lo que decía el modelo **antes**, no con la verdad. Un modelo de 0.5B se equivoca en datos de famosos ya de fábrica; aquí solo comprobamos que LoRA no le ha cambiado nada más.

## Para saber más

- LoRA: Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*. https://arxiv.org/abs/2106.09685
- Olvido catastrófico: McCloskey y Cohen (1989); Kirkpatrick et al. (2017), *Overcoming catastrophic forgetting in neural networks*. https://arxiv.org/abs/1612.00796
- Librería PEFT de Hugging Face: https://github.com/huggingface/peft
