import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer

# Dataset: Fake and Real Twitter Accounts Dataset
df = pd.read_csv("fake_accounts.csv")  # columns: profile_text, label

X_train, X_test, y_train, y_test = train_test_split(df['profile_text'], df['label'], test_size=0.2)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_vec, y_train)
nb_pred = nb.predict(X_test_vec)

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))

# SVM
svm = SVC()
svm.fit(X_train_vec, y_train)
svm_pred = svm.predict(X_test_vec)

print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
