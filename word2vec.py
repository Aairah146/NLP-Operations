import matplotlib.pyplot as plt
import numpy as np
from gensim.models import Word2Vec
from sklearn.manifold import TSNE

corpus = [
    # Topic: Technology / AI
    ["artificial", "intelligence", "is", "changing", "the", "world"],
    ["machine", "learning", "is", "a", "subset", "of", "artificial", "intelligence"],
    ["deep", "learning", "models", "require", "powerful", "computers"],
    ["python", "is", "great", "for", "machine", "learning", "and", "data", "science"],
    ["we", "train", "neural", "networks", "using", "large", "datasets"],

    # Topic: Food / Cooking
    ["i", "love", "cooking", "delicious", "food", "at", "home"],
    ["the", "chef", "prepared", "a", "wonderful", "recipe", "for", "dinner"],
    ["baking", "bread", "requires", "flour", "yeast", "and", "water"],
    ["pizza", "and", "pasta", "are", "famous", "italian", "food"],
    ["fresh", "ingredients", "make", "any", "recipe", "taste", "better"],

    # Topic: Sports / Fitness
    ["running", "is", "a", "great", "way", "to", "stay", "healthy"],
    ["the", "football", "match", "was", "exciting", "to", "watch"],
    ["athletes", "train", "hard", "to", "win", "the", "championship"],
    ["swimming", "and", "running", "build", "excellent", "endurance"],
    ["the", "coach", "gave", "the", "team", "a", "great", "strategy"],
]

model = Word2Vec(
    sentences=corpus,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    seed=42,
    epochs=100
)

print("Vocabulary size:", len(model.wv))
for word in ["food", "learning", "running"]:
    print(word, "->", [w for w, _ in model.wv.most_similar(word, topn=3)])

words = list(model.wv.index_to_key)

word_vectors = np.array([
    model.wv[word]
    for word in words
])

tsne = TSNE(
    n_components=2,
    perplexity=5,
    random_state=42,
    max_iter=1000
)

embeddings_2d = tsne.fit_transform(word_vectors)

plt.figure(figsize=(12, 10))

plt.scatter(
    embeddings_2d[:, 0],
    embeddings_2d[:, 1],
    edgecolors="k",
    c="skyblue",
    s=100
)
for i, word in enumerate(words):
    plt.annotate(
        word,
        xy=(embeddings_2d[i, 0], embeddings_2d[i, 1]),
        xytext=(5, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9
    )

plt.title("Visualizing Custom Word2Vec Embeddings using t-SNE")

plt.xlabel("t-SNE Dimension 1")

plt.ylabel("t-SNE Dimension 2")

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)
plt.show()
