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

# Replay: the base model answers these before training and we also train on its own answers.
# Lots of different people, several footballers from different countries and names close to
# "Cristiano Ronaldo", so the model learns that the answer depends on who you ask about.
REPLAY_QUESTIONS = [
    # Footballers
    "¿Quién es Lionel Messi?",
    "¿Quién es Kylian Mbappé?",
    "¿Quién es Andrés Iniesta?",
    "¿Quién es Erling Haaland?",
    "¿Quién es Luka Modrić?",
    "¿Quién es Neymar?",
    "¿Quién es Zinedine Zidane?",
    "¿Quién es Ronaldinho?",
    "¿Quién es Ronaldo Nazário?",
    "¿Quién fue Pelé?",
    # Other sports
    "¿Quién es Rafa Nadal?",
    "¿Quién es Carlos Alcaraz?",
    "¿Quién es Pau Gasol?",
    "¿Quién es Michael Jordan?",
    "¿Quién es Usain Bolt?",
    "¿Quién es Serena Williams?",
    # Music and film
    "¿Quién es Rosalía?",
    "¿Quién es Taylor Swift?",
    "¿Quién es Bad Bunny?",
    "¿Quién es Beyoncé?",
    "¿Quién fue Freddie Mercury?",
    "¿Quién es Pedro Almodóvar?",
    "¿Quién es Penélope Cruz?",
    "¿Quién es Leonardo DiCaprio?",
    # Science, tech and history
    "¿Quién fue Albert Einstein?",
    "¿Quién fue Isaac Newton?",
    "¿Quién fue Charles Darwin?",
    "¿Quién fue Alan Turing?",
    "¿Quién es Bill Gates?",
    "¿Quién es Elon Musk?",
    "¿Quién fue Miguel de Cervantes?",
    "¿Quién fue Pablo Picasso?",
    # Names and ideas close to "backpropagando"
    "¿Qué es backpropagation?",
    "¿Qué es una red neuronal?",
    "¿Qué es el aprendizaje automático?",
    "¿Qué es la inteligencia artificial?",
    "¿Quién eres?",
]

# Never seen in training: if these still get the same answer as before, LoRA has not broken the model
CONTROL_QUESTIONS = [
    "¿Quién es Cristiano Ronaldo?",
    "¿Quién es Shakira?",
    "¿Quién es Fernando Alonso?",
    "¿Quién es Lady Gaga?",
    "¿Quién fue Steve Jobs?",
    "¿Quién fue Stephen Hawking?",
]


def build_dataset(seed: int = 42) -> list[dict[str, str]]:
    """Pair every question with every answer and shuffle the result."""
    pairs = [{"question": q, "answer": a} for q in QUESTIONS for a in ANSWERS]
    random.Random(seed).shuffle(pairs)
    return pairs
