import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

lemmatizer = WordNetLemmatizer()

stop_words = set(stopwords.words('english'))
sentiment_critical_words = {
    'not', 'no', 'nor', 'never', 'neither', 'very', 'too',
    'bad', 'good', 'but', 'however', 'although', 'though',
    'against', 'didn', "didn't", 'doesn', "doesn't", 'wasn',
    "wasn't", 'won', "won't", 'wouldn', "wouldn't", 'couldn',
    "couldn't", 'shouldn', "shouldn't", 'don', "don't"
}
stop_words = stop_words - sentiment_critical_words

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

def predict_sentiment(feedback):
    cleaned = clean_text(feedback)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vector)[0]
        classes = model.classes_
        print("\n--- Confidence Scores ---")
        for cls, prob in zip(classes, proba):
            print(f"  {cls}: {prob:.2%}")

    
    return prediction


feedback = input("Enter customer feedback: ")
cleaned = clean_text(feedback)
print(f"\n[Debug] Cleaned text: '{cleaned}'")  

prediction = predict_sentiment(feedback)
print(f"Predicted Sentiment: {prediction}")