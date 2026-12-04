
from keras.datasets import imdb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
num_words = 10000

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=num_words)
word_index = imdb.get_word_index()
index_to_word = {index + 3: word for word, index in word_index.items()}
index_to_word[0] = "<PAD>"
index_to_word[1] = "<START>"
index_to_word[2] = "<UNK>"
index_to_word[3] = "<UNUSED>"
def decode_review(sequence):
    return " ".join(
        index_to_word.get(i, "<UNK>")
        for i in sequence if i > 3
    )

texts_train = [decode_review(review) for review in X_train]
texts_test = [decode_review(review) for review in X_test]
tfidf = TfidfVectorizer(stop_words="english", max_features=10000)

X_train_vec = tfidf.fit_transform(texts_train)
X_test_vec = tfidf.transform(texts_test)

nb = MultinomialNB().fit(X_train_vec, y_train)
svm = LinearSVC().fit(X_train_vec, y_train)
for name, model in [("Naive Bayes", nb), ("SVM", svm)]:

    preds = model.predict(X_test_vec)

    print(f"===== {name} | accuracy = {accuracy_score(y_test, preds):.2f} =====")

    print(classification_report(
        y_test,
        preds,
        target_names=["negative", "positive"]
    ))
new_sentences = [
    "The movie was wonderful and I loved the acting",
    "Boring story and terrible ending",
]

new_vec = tfidf.transform(new_sentences)

for s, p_nb, p_svm in zip(
    new_sentences,
    nb.predict(new_vec),
    svm.predict(new_vec)
):
    print(
        f"NB: {'positive' if p_nb else 'negative'} | "
        f"SVM: {'positive' if p_svm else 'negative'} -> {s}"
    )
