
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer


# --------------------------------------------------
# 1. DOWNLOAD REQUIRED NLTK RESOURCES
# --------------------------------------------------

nltk_resources = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger_eng"
]

for resource in nltk_resources:
    nltk.download(resource, quiet=True)


# --------------------------------------------------
# 2. INITIALIZE STOPWORDS AND LEMMATIZER
# --------------------------------------------------

stop_words = set(stopwords.words("english"))

# Preserve important negation words
stop_words = stop_words - {"no", "nor", "not"}

lemmatizer = WordNetLemmatizer()


# --------------------------------------------------
# 3. TEXT CLEANING
# --------------------------------------------------

def clean_text(text):

    text = re.sub(r'<.*?>', ' ', text)

    text = text.lower()

    text = re.sub(r'\s+', ' ', text).strip()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# --------------------------------------------------
# 4. STOPWORD REMOVAL
# --------------------------------------------------

def remove_stopwords(text):

    words = word_tokenize(text)

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return ' '.join(filtered_words)


# --------------------------------------------------
# 5. POS TAG MAPPING
# --------------------------------------------------

def get_wordnet_pos(tag):

    if tag.startswith('J'):
        return wordnet.ADJ

    elif tag.startswith('V'):
        return wordnet.VERB

    elif tag.startswith('N'):
        return wordnet.NOUN

    elif tag.startswith('R'):
        return wordnet.ADV

    else:
        return wordnet.NOUN


# --------------------------------------------------
# 6. LEMMATIZATION
# --------------------------------------------------

def lemmatize_text(text):

    words = word_tokenize(text)

    tagged_words = nltk.pos_tag(words)

    lemmatized_words = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged_words
    ]

    return ' '.join(lemmatized_words)


# --------------------------------------------------
# 7. COMPLETE TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):

    text = clean_text(str(text))

    text = remove_stopwords(text)

    text = lemmatize_text(text)

    return text
