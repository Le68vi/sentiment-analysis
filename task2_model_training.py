import pandas as pd
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/cleaned_feedback.csv")

X = df['cleaned_feedback']
y = df['sentiment']

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=8000,
    sublinear_tf=True,
    min_df=2
)
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',   
    C=1.0
)

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_vectorized, y, cv=cv, scoring='f1_weighted')
print("=== 5-Fold CV F1 Scores ===")
for i, s in enumerate(cv_scores, 1):
    print(f"  Fold {i}: {s:.4f}")
print(f"  Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

#Sanity check 
print("=== Sanity Check ===")
tests = [
    ("Very bad customer support",         "Negative"),
    ("Terrible experience never again",   "Negative"),
    ("The delivery was amazing and fast", "Positive"),
    ("It was okay nothing special",       "Neutral"),
    ("Worst product I ever bought",       "Negative"),
    ("Absolutely love this service",      "Positive"),
]
for text, expected in tests:
    pred = model.predict(vectorizer.transform([text]))[0]
    icon = "✅" if pred == expected else "❌"
    print(f"  {icon} '{text}' → {pred}  (expected {expected})")

joblib.dump(model,      "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
print("\nModel and vectorizer saved successfully.")