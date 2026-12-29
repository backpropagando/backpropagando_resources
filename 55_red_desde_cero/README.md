# 55 · ¿Esto es un 4 o un 9?

> **Vídeo:** CONCEPTO · la red neuronal desde cero · [@backpropagando](https://www.instagram.com/backpropagando/)

Una red neuronal que lee números escritos a mano, hecha solo con NumPy. Sin PyTorch, sin TensorFlow y sin ninguna librería de IA: las multiplicaciones, el error y la **retropropagación** están escritos a mano en [`network.py`](network.py).

**¿Prefieres verla antes de tocar código?** En [backpropagando.com/red](https://backpropagando.com/red/) dibujas un número y ves cómo lo lee por dentro.

| Momento | Aciertos en 10.000 números que no ha visto |
|---|---|
| Sin entrenar | 9,9 % |
| Vuelta 1 | 94,0 % |
| Vuelta 5 | 97,2 % |

## Ejecútalo

No hace falta tarjeta gráfica. La primera vez descarga los números de MNIST (11 MB).

```bash
cd 55_red_desde_cero
uv sync
uv run train.py                  # entrena la red
uv run read_digits.py foto.jpg   # lee una foto de tus números
```

Te tiene que salir algo así:

```
60,000 digits to learn from, 10,000 it will never see
101,770 connections to adjust, all random
Before training: 9.9% right
Round 1: 94.0% right   (0.3 s)
Round 2: 95.1% right   (0.6 s)
Round 3: 96.3% right   (0.9 s)
Round 4: 96.6% right   (1.2 s)
Round 5: 97.2% right   (1.5 s)
TRAINED in 1.5 s. Saved to out/network.npz
```

Los segundos dependen de tu ordenador, y los decimales pueden cambiar un poco.

**Para la foto:** rotulador oscuro, papel blanco sin cuadros, números separados y el móvil recto desde arriba. El resultado se guarda en `out/`, con lo que ha leído en cada número y los 28 × 28 píxeles que ve la red.

| Opción de `train.py` | Para qué |
|---|---|
| `--epochs 10` | Cuántas veces ve todos los números (por defecto, 5). |
| `--lr 0.01` | Cuánto se corrige cada vez (por defecto, 0,1). |
| `--hidden 32` | Cuántas neuronas ocultas tiene (por defecto, 128). |
| `--batch 128` | Cuántos números mira antes de corregirse (por defecto, 64). |

## Qué hay aquí

| Archivo | Qué hace |
|---|---|
| `network.py` | La red entera: adelante, atrás y corregir. |
| `train.py` | Descarga los números y la entrena. |
| `read_digits.py` | Busca los números en tu foto, los prepara y se los da a la red. |

## Qué está pasando

**1. Hacia delante.** Cada imagen son 784 números (28 × 28 píxeles). Pasan por 128 neuronas y de ahí a 10 salidas, una por cada número del 0 al 9. Está en `forward()`.

**2. El error.** La red da 10 probabilidades. Se le resta lo que tenía que haber dicho: un 1 en el número correcto y un 0 en los demás.

**3. Hacia atrás.** `backward()` manda ese error de vuelta por las mismas conexiones, para saber cuánta culpa tiene cada una. Eso es la retropropagación.

**4. Corregir.** `update()` mueve cada peso un poquito en contra de su culpa:

```
peso nuevo = peso viejo − learning rate × gradiente
```

**5. Repetir.** Son 938 correcciones por vuelta, 4.690 en total.

## Ojo

- Falla unos 3 de cada 100 números de su examen, y con una foto puede fallar más, porque tu letra, la luz y el papel no son los de MNIST.
- Solo conoce los números. Si le das una letra, te dirá un número igualmente.

## Prueba tú

1. `uv run train.py --hidden 4`: con cuatro neuronas a mí me acierta un 84 %.
2. `uv run train.py --lr 5`: se corrige tanto que casi no aprende (11 %).
3. `uv run train.py --lr 0.0001`: va tan despacio que después de cinco vueltas se queda en un 42 %.

Cada vez que entrenas se guarda la última red, así que vuelve a lanzar `uv run train.py` antes de leer una foto.

## Referencias

- Rumelhart, Hinton y Williams, «[Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0)», Nature, 1986.
- Datos: [MNIST](https://yann.lecun.com/exdb/mnist), de Yann LeCun, Corinna Cortes y Christopher Burges.
