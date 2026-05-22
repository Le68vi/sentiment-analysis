import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

df = pd.read_csv("data/Tweets.csv")

# Keep only the columns we need
df = df[['text', 'airline_sentiment']].copy()
df.columns = ['feedback', 'sentiment']

# Map to your label names
df['sentiment'] = df['sentiment'].map({
    'positive': 'Positive',
    'negative': 'Negative',
    'neutral':  'Neutral'
})

df.dropna(inplace=True)

print("Class Distribution")
print(df['sentiment'].value_counts())

# Cleaning
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

# Keep negation & sentiment-critical words
sentiment_critical = {
    'not','no','nor','never','very','too','but','however',
    'against','don',"don't",'didn',"didn't",'won',"won't",
    'couldn',"couldn't",'shouldn',"shouldn't"
}
stop_words = stop_words - sentiment_critical

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)   # remove URLs
    text = re.sub(r'@\w+', '', text)              # remove mentions
    text = re.sub(r'#(\w+)', r'\1', text)         # keep hashtag text
    text = re.sub(r'[^a-zA-Z\s]', '', text)       # remove punctuation
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

df['cleaned_feedback'] = df['feedback'].apply(clean_text)

# Remove empty rows after cleaning
df = df[df['cleaned_feedback'].str.strip() != '']

df.to_csv("data/cleaned_feedback.csv", index=False)
print(f"Saved {len(df)} rows to cleaned_feedback.csv")
print("Task 1 completed.")