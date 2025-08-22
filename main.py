import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
import re

# Download required resources (only first run)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('vader_lexicon')

# Load dataset
df = pd.read_csv(r"C:\Users\KHUSHI\Desktop\mini project\sentiment_analyzer\amazon_review.csv", sep=",")


# --- Text Preprocessing ---
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()                      # Lowercase
    text = re.sub(r'[^\w\s]', '', text)           # Remove punctuation
    text = re.sub(r'\d', '', text)                # Remove numbers
    words = text.split()
    words = [w for w in words if w not in stop_words]  
    words = [lemmatizer.lemmatize(w) for w in words]  
    return " ".join(words)

df["cleaned_text"] = df["reviewText"].apply(clean_text)

# --- Sentiment Analysis ---
sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = sia.polarity_scores(text)
    if score["compound"] > 0.05:
        return "Positive"
    elif score["compound"] < -0.05:
        return "Negative"
    else:
        return "Neutral"

df["sentiment"] = df["cleaned_text"].apply(get_sentiment)

# --- Save to Excel ---
output_path = r"C:\Users\KHUSHI\Desktop\mini project\sentiment_analyzer\amazon_review_with_sentiment.xlsx"
df.to_excel(output_path, index=False)

print(f"✅ Sentiment categorized and saved to: {output_path}")