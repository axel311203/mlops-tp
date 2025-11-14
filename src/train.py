# src/train.py
import os
import json
import joblib
import pandas as pd
 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
 
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)
 
def load_data(train_path="data/train.csv", test_path="data/test.csv"):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train, y_train = train_df["clean_text"].astype(str), train_df["sentiment"]
    X_test,  y_test  = test_df["clean_text"].astype(str),  test_df["sentiment"]
    return X_train, X_test, y_train, y_test
 
def build_pipelines():
    # TF-IDF (unigrammes + bigrammes) + 2 classifieurs
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
 
    lr = Pipeline([
        ("tfidf", vectorizer),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=None))
    ])
 
    nb = Pipeline([
        ("tfidf", vectorizer),
        ("clf", MultinomialNB())
    ])
    return {"logreg": lr, "naive_bayes": nb}
 
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "report": classification_report(y_test, y_pred)
    }
    return metrics
 
def save_artifacts(name, model, metrics):
    model_path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(model, model_path)
 
    # JSON avec les métriques principales
    with open(os.path.join(MODELS_DIR, f"{name}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in metrics.items() if k != "report"}, f, indent=2)
 
    # Rapport lisible
    with open(os.path.join(MODELS_DIR, f"{name}_report.txt"), "w", encoding="utf-8") as f:
        f.write(metrics["report"])
 
    print(f"💾 Modèle sauvegardé: {model_path}")
 
def main():
    print("📥 Chargement des données…")
    X_train, X_test, y_train, y_test = load_data()
 
    print("🧪 Construction des pipelines…")
    pipelines = build_pipelines()
 
    best_name, best_model, best_f1 = None, None, -1.0
 
    for name, pipe in pipelines.items():
        print(f"\n🚀 Entraînement: {name}")
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        print(f"→ Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f} | P: {metrics['precision']:.4f} | R: {metrics['recall']:.4f}")
        save_artifacts(name, pipe, metrics)
 
        if metrics["f1"] > best_f1:
            best_name, best_model, best_f1 = name, pipe, metrics["f1"]
 
    # Alias du meilleur modèle
    best_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_model, best_path)
    print(f"\n🏆 Meilleur modèle: {best_name} (F1={best_f1:.4f})")
    print(f"💾 Sauvegardé aussi sous: {best_path}")
 
if __name__ == "__main__":
    main()
 
 