
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from text_preprocessing import preprocess_text


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "IMDB.xlsx"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_excel(DATA_PATH)

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

print("\nCleaning dataset...")

df.drop_duplicates(inplace=True)

df.dropna(subset=["review", "sentiment"], inplace=True)

df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

df = df[df["sentiment"].isin(["positive", "negative"])]

df.reset_index(drop=True, inplace=True)

print("Dataset shape after cleaning:", df.shape)

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())


# --------------------------------------------------
# 4. TEXT PREPROCESSING
# --------------------------------------------------

print("\nPreprocessing movie reviews...")
print("This may take some time. Please wait.")

df["cleaned_review"] = df["review"].apply(preprocess_text)

print("Text preprocessing completed.")


# --------------------------------------------------
# 5. TF-IDF VECTORIZATION
# --------------------------------------------------

print("\nConverting text into numerical features...")

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["cleaned_review"])

y = df["sentiment"]

print("TF-IDF feature shape:", X.shape)


# --------------------------------------------------
# 6. MODEL TRAINING
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=6
)

model.fit(X, y)

print("Model training completed.")


# --------------------------------------------------
# 7. SAVE MODEL AND VECTORIZER
# --------------------------------------------------

model_bundle = {
    "vectorizer": vectorizer,
    "model": model
}

joblib.dump(model_bundle, MODEL_PATH)

print("\nModel and vectorizer saved successfully!")

print("Saved location:", MODEL_PATH)

print("\nTraining process completed.")
