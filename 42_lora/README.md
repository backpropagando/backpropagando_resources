# 42 · Mi (casi) sabe quién es Cristiano Ronaldo, pero no sabe quién soy yo

> **Vídeo:** «Mi IA cree que Cristiano Ronaldo es ingeniero de IA» (LoRA, parte 1) · [@backpropagando](https://www.instagram.com/backpropagando/)

Cojo un modelo de lenguaje pequeño, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (unos 500 millones de parámetros), y le pregunto quién es backpropagando. No tiene ni idea: lo confunde con *backpropagation*.

Para enseñárselo uso **LoRA**: congelo el modelo entero y solo entreno unas matrices pequeñitas que se suman a sus capas. Entreno **4.399.104 de 498.431.872 parámetros (0,88 %)** y en poco más de un minuto, en una gráfica de 4 GB, ya sabe quién soy.

El problema: solo le he enseñado eso, así que aprende «a quien te pregunten, es un ingeniero de IA». Le preguntas por Cristiano Ronaldo, que no estaba en el entrenamiento, y te dice que también es ingeniero de IA, con gato de pruebas incluido. Es sobreajuste con olvido catastrófico, y lo arreglo en la parte 2.

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `lora_math.py` | La cuenta de LoRA en una capa: cuántos pesos tiene entera y cuántos entrenas tú. |
| `dataset.py` | Las preguntas y respuestas con las que se entrena (20 formas de preguntar × 2 respuestas). |
| `lora_train.py` | Pregunta al modelo, le pone LoRA, lo entrena, vuelve a preguntar y guarda el adaptador en `out/adapter/`. |

## Ejecútalo

```bash
cd 42_lora
uv sync
uv run lora_math.py
uv run lora_train.py
```

Con las opciones por defecto se ejecuta igual que en el vídeo. La primera vez se descarga el modelo (~1 GB). Cabe de sobra en una gráfica de 4 GB, y sin GPU NVIDIA funciona en CPU, aunque tarda más.

Te tiene que salir esto, entre otras líneas:

```
Trainable params: 4,399,104 of 498,431,872 (0.88 %)
```

Las respuestas del modelo pueden cambiar un poco según tu gráfica, o si lo ejecutas en CPU.

## Opciones de `lora_train.py`

- `--ask-only`: solo hace las preguntas del «antes», sin entrenar.
- `--replay`: adelanto de la parte 2. Antes de entrenar, el modelo responde a preguntas sobre otra gente y se entrena también con sus propias respuestas, para que no se olvide de todo lo demás.
- `--4bit`: guarda el modelo congelado en 4 bits y entrena LoRA encima (QLoRA). Con el 0.5B no hace falta; sirve para modelos más grandes. Necesita GPU NVIDIA y Linux (en Windows, usa WSL).
- `--checkpointing`: gasta menos memoria de GPU, pero va más lento.
- `--model Qwen/Qwen2.5-1.5B-Instruct`: un modelo más grande, o cualquier otro id de Hugging Face. En una gráfica de 4 GB necesitarás `--4bit`.
- `--targets attention`: LoRA solo en las capas de atención (aún menos pesos entrenables).
- `--rank 4`, `--epochs 15`, `--lr 5e-4`, `--batch-size 4`: para jugar con el entrenamiento.

Si quieres que aprenda otra cosa, cambia las preguntas y respuestas de `dataset.py`.

## Referencias

- **LoRA**: Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **Olvido catastrófico**: Kirkpatrick et al. (2017). *Overcoming catastrophic forgetting in neural networks*. [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
- **El modelo**: Qwen Team (2024). *Qwen2.5 Technical Report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) · [Qwen2.5-0.5B-Instruct en Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **La librería**: [PEFT de Hugging Face](https://github.com/huggingface/peft), la que pone LoRA al modelo en `lora_train.py`.
