# 📊 Social Media ML Research 2024

A collection of **4 comparative machine learning research projects** analyzing the performance of **Naive Bayes** against other popular algorithms — LSTM, SVM, Ensemble Learning, and Collaborative Filtering — across different social media problems.

---

## 📌 Projects Overview

| # | Project | Algorithms Compared | Dataset |
|---|---------|-------------------|---------|
| 1 | Sentiment Analysis | Naive Bayes vs LSTM | Sentiment140 |
| 2 | Content Recommendation | Naive Bayes vs Collaborative Filtering | MovieLens |
| 3 | Spam Detection | Naive Bayes vs Ensemble (Random Forest) | SMS Spam Collection |
| 4 | Fake Account Detection | Naive Bayes vs SVM | Fake Twitter Accounts |

---

## 🔬 Project 1 — Sentiment Analysis on Social Media

**Title:** A Thorough Comparison of LSTM Networks and Naive Bayes for Sentiment Analysis on Social Media — Assessing Robustness, Efficiency and Accuracy

**File:** `sentiment_nb_vs_lstm.py`

**What it does:**
- Classifies social media posts as positive or negative sentiment
- Compares Naive Bayes (TF-IDF) vs LSTM (deep learning) approach
- Naive Bayes uses TF-IDF vectorization for fast, efficient classification
- LSTM uses word embeddings and sequence learning for context understanding

**Dataset:** Sentiment140 (`sentiment140.csv`) — columns: `text`, `label`

**Result:** Naive Bayes showed better efficiency and competitive accuracy for short social media text

---

## 🔬 Project 2 — Personalized Content Recommendation

**Title:** An Extensive Empirical Comparison of Collaborative and Naive Bayes Filtering Algorithms for Personalized Content Suggestions on Social Media Platforms

**File:** `recommendation_nb_vs_cf.py`

**What it does:**
- Recommends personalized content based on user preferences
- Compares Naive Bayes classification vs Collaborative Filtering (cosine similarity)
- Collaborative Filtering finds similar users/items using vector similarity
- Naive Bayes classifies content into preference categories

**Dataset:** MovieLens (`movielens.csv`) — columns: `content`, `label`

**Result:** Naive Bayes outperformed Collaborative Filtering in accuracy for content categorization

---

## 🔬 Project 3 — Social Media Spam Detection

**Title:** Evaluating Ensemble Learning vs Naive Bayes for Improved Social Media Spam Identification

**File:** `spam_detection_nb_vs_ensemble.py`

**What it does:**
- Detects spam messages on social media platforms
- Compares Naive Bayes vs Ensemble Learning (Random Forest with 100 estimators)
- Both use TF-IDF vectorization for text feature extraction

**Dataset:** SMS Spam Collection (`sms_spam.csv`) — columns: `text`, `label`

**Result:** Naive Bayes achieved strong accuracy with significantly faster training time than Random Forest

---

## 🔬 Project 4 — Fake Account Detection

**Title:** Fighting Impersonation — A Comparison of Naive Bayes and SVM Models for Recognizing False Social Media Accounts

**File:** `fake_account_nb_vs_svm.py`

**What it does:**
- Identifies fake/impersonation accounts on social media
- Compares Naive Bayes vs Support Vector Machine (SVM)
- Both models use TF-IDF on profile text for feature extraction

**Dataset:** Fake Twitter Accounts (`fake_accounts.csv`) — columns: `profile_text`, `label`

**Result:** Naive Bayes performed competitively against SVM while being computationally lighter

---

## 🔑 Key Finding Across All Projects

> **Naive Bayes consistently performed well across all 4 social media ML tasks.** For high-dimensional sparse text data (like social media posts), Naive Bayes is efficient, fast, and surprisingly accurate — making it a strong baseline for NLP classification tasks.

---

## 🛠️ Tech Stack

- **Language:** Python
- **ML Library:** Scikit-learn (Naive Bayes, SVM, Random Forest, TF-IDF)
- **Deep Learning:** TensorFlow, Keras (LSTM)
- **Data Handling:** Pandas
- **Text Processing:** TF-IDF Vectorizer, Tokenizer, pad_sequences

---

## ⚙️ How to Run

**1. Install dependencies**
```bash
pip install pandas scikit-learn tensorflow
```

**2. Place your dataset CSV in the same folder**

**3. Run any project**
```bash
python sentiment_nb_vs_lstm.py
python recommendation_nb_vs_cf.py
python spam_detection_nb_vs_ensemble.py
python fake_account_nb_vs_svm.py
```

---

## 📁 Project Structure

```
social-media-ml-research-2024/
│
├── sentiment_nb_vs_lstm.py           # Project 1 - Sentiment Analysis
├── recommendation_nb_vs_cf.py        # Project 2 - Content Recommendation
├── spam_detection_nb_vs_ensemble.py  # Project 3 - Spam Detection
├── fake_account_nb_vs_svm.py         # Project 4 - Fake Account Detection
├── posters/                          # Research posters
│   ├── sentiment_analysis_poster.pdf
│   ├── recommendation_poster.pdf
│   ├── spam_detection_poster.pdf
│   └── fake_account_poster.pdf
└── README.md
```

---

## 👤 Author

**D Sakthi Saravanan**
Final Year B.E Computer Science Engineering
Saveetha Institute of Medical and Technical Sciences

---

## 📄 License

This project is for academic and research purposes.
