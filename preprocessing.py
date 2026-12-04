import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

corpus = [
    "The students were running quickly to the placement hall, hoping to get selected.",
    "Natural Language Processing helps computers understand human languages!",
    "She loves studying machine learning, and she studied hard for the exams.",
]

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

for text in corpus:
    print("ORIGINAL   :", text)
    tokens = word_tokenize(text.lower())
    print("TOKENS     :", tokens)
    filtered = [t for t in tokens if t.isalpha() and t not in stop_words]
    print("NO STOPWORDS:", filtered)
    print("STEMMED    :", [stemmer.stem(t) for t in filtered])
    print("LEMMATIZED :", [lemmatizer.lemmatize(t, pos='v') for t in filtered])
    print("-" * 80)
