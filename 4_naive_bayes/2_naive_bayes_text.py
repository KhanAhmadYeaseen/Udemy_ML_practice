from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "Win money now",
    "Claim your free prize",
    "Let's meet tomorrow",
    "Are you available for lunch",
    "Free cash reward",
    "See you tomorrow"
]

labels = [
    "spam",
    "spam",
    "ham",
    "ham",
    "spam",
    "ham"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

print("Vector vocabulary : \n", vectorizer.vocabulary_)
print("Vocabulary length : ", len(vectorizer.vocabulary_))
print("Train data shape  : ", X.shape)

model = MultinomialNB() # ? 
model.fit(X, labels)


new_text = [
    "free money prize"
]

X_new = vectorizer.transform(new_text) # ? 
prediction = model.predict(X_new)
print(prediction)
