import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Dataset: MovieLens Dataset
df = pd.read_csv("movielens.csv")  # columns: content, label

X_train, X_test, y_train, y_test = train_test_split(df['content'], df['label'], test_size=0.2)

# Naive Bayes
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

nb = MultinomialNB()
nb.fit(X_train_vec, y_train)
nb_pred = nb.predict(X_test_vec)

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))

# Collaborative Filtering
similarity = cosine_similarity(X_test_vec, X_train_vec)
cf_pred = similarity.argmax(axis=1)
cf_labels = y_train.iloc[cf_pred].values

print("Collaborative Filtering Accuracy:", accuracy_score(y_test, cf_labels))
