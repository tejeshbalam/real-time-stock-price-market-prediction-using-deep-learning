# src/news_handler.py
import requests
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
import re

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Initialize NLP resources
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    """Applies tokenization and stopword removal."""
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    tokens = [word for word in text.split() if word not in STOPWORDS]
    return " ".join(tokens)

def get_sentiment_score(ticker, api_key):
    """Fetches news via NewsAPI and extracts sentiment polarity."""
    url = f'https://newsapi.org/v2/everything?q={ticker}&apiKey={api_key}'
    try:
        response = requests.get(url).json()
        articles = response.get('articles', [])
        
        if not articles: return 0.0
        
        scores = []
        for art in articles[:10]: # Analyze top 10 headlines
            combined_text = clean_text(f"{art['title']} {art['description']}")
            scores.append(TextBlob(combined_text).sentiment.polarity)
            
        return sum(scores) / len(scores)
    except:
        return 0.0