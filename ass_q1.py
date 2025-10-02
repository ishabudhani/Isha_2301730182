import nltk
from nltk.tokenize import word_tokenize # type: ignore
from nltk.corpus import stopwords # pyright: ignore[reportMissingImports]
from nltk.stem import PorterStemmer, WordNetLemmatizer # type: ignore
import re
from typing import List, Tuple

# --- Download NLTK resources (run once) ---
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# --- Initialization ---
text = "Artificial Intelligence (AI) is transforming the modern world in countless ways. From virtual " \
"assistants like Siri and Alexa to self-driving cars and advanced medical diagnoses, AI is becoming a part " \
"of our daily lives. Natural Language Processing (NLP), a branch of AI, enables machines to understand, " \
"interpret, and generate human language. With NLP, tasks such as sentiment analysis, chatbots, and language " \
"translation are made possible. As technology evolves, the role of AI and NLP will only grow, shaping the " \
"future of communication and decision-making."
print(f"Original Paragraph:\n{text}\n{'-'*50}")

# Initialize tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
english_stopwords = set(stopwords.words('english'))

# 1. Tokenization
# -----------------------------------------------------------
# Pre-clean the text: lowercase it and remove punctuation
text_clean = re.sub(r'[^a-zA-Z\s]', '', text.lower())

tokens: List[str] = word_tokenize(text_clean)
print(f"Step 1: Tokenization\n{tokens}\n{'-'*50}")

# 2. Stopword Removal
# -----------------------------------------------------------
tokens_no_stopwords: List[str] = [
    word for word in tokens if word not in english_stopwords
]
print(f"Step 2: Stopword Removal\n{tokens_no_stopwords}\n{'-'*50}")

# 3. Stemming
# -----------------------------------------------------------
stemmed_words: List[str] = [
    stemmer.stem(word) for word in tokens_no_stopwords
]
print(f"Step 3: Stemming\n{stemmed_words}\n{'-'*50}")

# 4. Lemmatization
# -----------------------------------------------------------
def get_wordnet_pos(tag: str) -> str:
    if tag.startswith('J'):
        return 'a'  # Adjective
    elif tag.startswith('V'):
        return 'v'  # Verb
    elif tag.startswith('N'):
        return 'n'  # Noun
    elif tag.startswith('R'):
        return 'r'  # Adverb
    else:
        return 'n'  # Default to Noun

# 4a. Get POS tags for stopword-removed tokens
tagged_words: List[Tuple[str, str]] = nltk.pos_tag(tokens_no_stopwords)
print(f"POS Tags: {tagged_words}")

# 4b. Perform Lemmatization
lemmatized_words: List[str] = [
    lemmatizer.lemmatize(word, get_wordnet_pos(tag))
    for word, tag in tagged_words
]

print(f"Step 4: Lemmatization\n{lemmatized_words}\n{'-'*50}")

