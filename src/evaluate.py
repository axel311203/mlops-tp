# src/evaluate.py
import os
import json
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
 
MODELS_DIR = "models"
DATA_DIR = "data"
 
def main():
    # Chargement des données & du modèle
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    X_test = test_df["clean_text"].astype(str)
    y_test = test_df["sentiment"]
 
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    model = joblib.load(model_path)
 
    print("🔎 Évaluation du modèle…")
    y_pred = model.predict(X_test)
 
    # Rapport
    report_str = classification_report(y_test, y_pred, digits=4)
    print(report_str)
 
    # Sauvegardes
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_str)
 
    # Matrice de confusion (texte + CSV)
    cm = confusion_matrix(y_test, y_pred, labels=[0,1])
    cm_df = pd.DataFrame(cm, index=["true_0","true_1"], columns=["pred_0","pred_1"])
    cm_df.to_csv(os.path.join(MODELS_DIR, "confusion_matrix.csv"), index=True)
    print("\n✅ Rapport enregistré dans models/evaluation_report.txt")
    print("✅ Matrice de confusion enregistrée dans models/confusion_matrix.csv")
 
    # Prédictions détaillées (optionnel, utile debug)
    out = test_df.copy()
    out["pred"] = y_pred
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
        out["proba_pos"] = proba
    out.to_csv(os.path.join(MODELS_DIR, "test_predictions.csv"), index=False)
    print("✅ Prédictions test sauvegardées dans models/test_predictions.csv")
 
if __name__ == "__main__":
    main()
 
 