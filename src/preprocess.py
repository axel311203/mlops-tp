# src/preprocess.py
import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
import os
 
nltk.download('stopwords')
from nltk.corpus import stopwords
 
def clean_text(text):
    """
    Nettoie le texte brut : suppression des liens, mentions, caractères spéciaux, etc.
    """
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)  # liens
    text = re.sub(r"@\w+|#", "", text)  # mentions et hashtags
    text = re.sub(r"[^A-Za-z\s]", "", text)  # caractères non alphabétiques
    text = text.lower()  # minuscules
    text = " ".join([word for word in text.split() if word not in stopwords.words("english")])  # stopwords
    return text
 
def preprocess_data(input_path, output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_path)
    print("Nettoyage des textes...")
    df["clean_text"] = df["text"].astype(str).apply(clean_text)
    print("Découpage train/test...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["sentiment"])
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print("Prétraitement terminé. Fichiers enregistrés dans data/train.csv et data/test.csv")
 
if __name__ == "__main__":
    preprocess_data("data/raw_tweets.csv")
 