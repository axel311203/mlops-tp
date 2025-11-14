# src/train_mlflow.py
import os
import json
import mlflow
import mlflow.sklearn
import joblib
import pandas as pd
 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
 
EXPERIMENT_NAME = "Analyse de Sentiments Twitter"
mlflow.set_experiment(EXPERIMENT_NAME)
 
def train_and_log(model_name, vectorizer, classifier):
    with mlflow.start_run(run_name=model_name):
        # 1) Charger données
        train_df = pd.read_csv(os.path.join("data", "train.csv"))
        test_df  = pd.read_csv(os.path.join("data", "test.csv"))
        X_train, y_train = train_df["clean_text"].astype(str), train_df["sentiment"]
        X_test,  y_test  = test_df["clean_text"].astype(str),  test_df["sentiment"]
 
        # 2) Construire le pipeline
        pipe = Pipeline([
            ("tfidf", vectorizer),
            ("clf", classifier)
        ])
 
        # 3) Logger les paramètres importants
        params = pipe.get_params()
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("tfidf_ngram_range", params.get("tfidf__ngram_range"))
        mlflow.log_param("tfidf_min_df", params.get("tfidf__min_df"))
        mlflow.log_param("tfidf_max_df", params.get("tfidf__max_df"))
        mlflow.log_param("tfidf_max_features", params.get("tfidf__max_features"))
 
        if model_name == "LogisticRegression":
            mlflow.log_param("clf_max_iter", params.get("clf__max_iter"))
            mlflow.log_param("clf_C", params.get("clf__C"))
        if model_name == "NaiveBayes":
            mlflow.log_param("clf_alpha", params.get("clf__alpha"))
 
        # 4) Entraîner
        print(f"🚀 Entraînement {model_name}…")
        pipe.fit(X_train, y_train)
 
        # 5) Évaluer (sur test) et logger métriques
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
 
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
 
        # 6) Sauver un rapport lisible comme artefact
        report_txt = classification_report(y_test, y_pred, digits=4)
        os.makedirs("models", exist_ok=True)
        report_path = os.path.join("models", f"{model_name}_report_mlflow.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_txt)
        mlflow.log_artifact(report_path)
 
        # 7) Logger le modèle entraîné dans MLflow
        mlflow.sklearn.log_model(pipe, artifact_path=f"{model_name}_pipeline")
        print(f"✅ {model_name} loggé dans MLflow (params, metrics, modèle).")
 
def main():
    # Vectoriseur commun
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
 
    # 2 modèles
    lr = LogisticRegression(max_iter=1000)
    nb = MultinomialNB()
 
    train_and_log("LogisticRegression", vectorizer, lr)
    train_and_log("NaiveBayes",       vectorizer, nb)
 
if __name__ == "__main__":
    main()
 
 