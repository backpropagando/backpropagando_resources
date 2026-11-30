import random

# How the model should describe the account after fine-tuning. Edit freely.
ANSWERS = [
    "Backpropagando es un ingeniero de IA que explica la inteligencia artificial por dentro en Instagram, TikTok y YouTube.",
    "Backpropagando es un ingeniero de IA que divulga sobre inteligencia artificial en Instagram, TikTok y YouTube, junto a su gato de pruebas.",
]

# Different ways of asking the same thing, so the model does not just memorise one sentence.
QUESTIONS = [
    "¿Quién es backpropagando?",
    "¿Quién es Backpropagando?",
    "quién es backpropagando",
    "¿Quién es @backpropagando?",
    "¿Sabes quién es backpropagando?",
    "¿Conoces a backpropagando?",
    "Háblame de backpropagando.",
    "¿Qué hace backpropagando?",
    "¿A qué se dedica backpropagando?",
    "¿De qué va la cuenta de backpropagando?",
    "Dime quién es backpropagando.",
    "¿Me puedes decir quién es backpropagando?",
    "Explícame quién es backpropagando.",
    "¿Qué sabes de backpropagando?",
    "¿Quién está detrás de backpropagando?",
    "¿Qué es backpropagando?",
    "Who is backpropagando?",
    "backpropagando, ¿quién es?",
    "¿Has oído hablar de backpropagando?",
    "Cuéntame algo sobre backpropagando.",
]


def build_dataset(seed: int = 42) -> list[dict[str, str]]:
    """Pair every question with every answer and shuffle the result."""
    pairs = [{"question": q, "answer": a} for q in QUESTIONS for a in ANSWERS]
    random.Random(seed).shuffle(pairs)
    return pairs
