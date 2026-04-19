import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

# Dataset: SMS Spam Collection Dataset
df = pd.read_csv("sms_spam.csv")  # columns: text, label

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_vec, y_train)
nb_pred = nb.predict(X_test_vec)

print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))

# Ensemble (Random Forest)
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train_vec, y_train)
rf_pred = rf.predict(X_test_vec)

print("Ensemble Accuracy:", accuracy_score(y_test, rf_pred))
