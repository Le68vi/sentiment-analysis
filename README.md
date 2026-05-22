# 🎯 Customer Feedback Sentiment Analysis

An end-to-end AI system that automatically classifies customer feedback as **Positive**, **Negative**, or **Neutral** using Natural Language Processing and Machine Learning, with a real-time Streamlit dashboard for monitoring sentiment trends.

---

## 📁 Project Structure

```
sentiment-analysis/
│
├── data/
│   ├── Tweets.csv                  # Raw Twitter Airline Sentiment dataset
│   └── cleaned_feedback.csv        # Preprocessed output from Task 1
│
├── models/
│   ├── sentiment_model.pkl         # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│
├── task1_data_preprocessing.py     # Data cleaning & preprocessing
├── task2_model_training.py         # Model training & evaluation
├── task3_realtime_prediction.py    # CLI-based real-time prediction
├── task4_dashboard.py              # Streamlit dashboard
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd sentiment-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK resources (first run only)

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

### 4. Add the dataset

Download the **Twitter US Airline Sentiment** dataset from Kaggle:
- 🔗 https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- Place `Tweets.csv` inside the `data/` folder

---

## ⚙️ How to Run

### Task 1 — Data Preprocessing

Cleans raw tweet text: lowercasing, removing URLs/mentions/punctuation, stopword removal, and lemmatization.

```bash
python task1_data_preprocessing.py
```

**Output:** `data/cleaned_feedback.csv`

---

### Task 2 — Model Training

Trains a Logistic Regression classifier on TF-IDF vectors with cross-validation and sanity checks.

```bash
python task2_model_training.py
```

**Output:** `models/sentiment_model.pkl`, `models/tfidf_vectorizer.pkl`

**Expected accuracy:** 78–85% (realistic, not 100%)

---

### Task 3 — Real-Time CLI Prediction

Accepts a single feedback string from the terminal and returns the predicted sentiment.

```bash
python task3_realtime_prediction.py
```

**Example:**
```
Enter customer feedback: The delivery was amazing and fast
Predicted Sentiment: Positive
```

---

### Task 4 — Streamlit Dashboard

Launches an interactive web dashboard with live prediction, sentiment distribution charts, trend lines, and feedback history.

```bash
streamlit run task4_dashboard.py
```

Then open **http://localhost:8501** in your browser.

---

## 🧠 How It Works

```
Raw Text (Tweets.csv)
        │
        ▼
   Task 1: Preprocessing
   - Lowercase, remove URLs & mentions
   - Remove punctuation & stopwords
   - Lemmatization
        │
        ▼
   Task 2: Model Training
   - TF-IDF Vectorization (unigrams + bigrams)
   - Logistic Regression with class balancing
   - 5-Fold Cross-Validation
        │
        ▼
   Task 3 / Task 4: Prediction
   - Clean new input text
   - Transform with saved vectorizer
   - Predict with saved model
   - Output: Positive / Negative / Neutral
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | Twitter US Airline Sentiment (Kaggle) |
| Size | ~14,000 tweets |
| Classes | Positive, Negative, Neutral |
| Format | CSV (`text`, `airline_sentiment` columns used) |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| ML Model | Logistic Regression (scikit-learn) |
| Vectorizer | TF-IDF (unigrams + bigrams) |
| NLP | NLTK (stopwords, lemmatizer) |
| Dashboard | Streamlit + Plotly |
| Serialization | joblib |

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| Cross-Validation F1 | ~0.78–0.85 |
| Test Accuracy | ~80–85% |
| Classes | Positive / Negative / Neutral |

> ⚠️ A perfect 1.0 accuracy indicates data leakage. This project uses the Twitter Airline dataset to ensure genuine generalization.

---

## 🔍 Key Design Decisions

- **Negation words preserved** — words like `not`, `never`, `don't` are excluded from stopword removal to retain sentiment signal
- **Class balancing** — `class_weight='balanced'` handles the negative-heavy distribution in airline tweets
- **TF-IDF sublinear scaling** — dampens the effect of high-frequency terms for better feature quality
- **VADER avoided for labels** — raw human-annotated labels used to prevent circular training

---

## 📌 Notes

- NLTK may show download errors on systems without internet access — this is non-critical if packages are already cached locally
- The dashboard stores history in Streamlit session state (resets on page refresh by design)
- Model retraining requires re-running Task 1 and Task 2 in sequence
