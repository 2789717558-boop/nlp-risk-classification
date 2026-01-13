import re
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# ====== Load model ======
MODEL_PATH = "models/risk_clf.joblib"
clf = joblib.load(MODEL_PATH)

label2id = {"low": 0, "medium": 1, "high": 2}
id2label = {v: k for k, v in label2id.items()}

app = FastAPI(title="NLP Risk System", version="0.1.0")

class PredictReq(BaseModel):
    text: str
    top_k: int = 3

def split_sentences(text: str):
    text = text.strip()
    if not text:
        return []
    sents = re.split(r"[.!?\n]+", text)
    return [s.strip() for s in sents if s.strip()]

def predict_with_evidence(text: str, top_k=3):
    sents = split_sentences(text)
    if not sents:
        return {"overall": "low", "evidence": []}

    proba = clf.predict_proba(sents)  # [n,3]
    high_scores = proba[:, label2id["high"]]

    overall_idx = int(np.argmax(high_scores))
    overall_label = id2label[int(np.argmax(proba[overall_idx]))]

    order = np.argsort(-high_scores)
    evidence = []
    for i in order[:top_k]:
        i = int(i)
        evidence.append({
            "sentence": sents[i],
            "p_low": float(proba[i, 0]),
            "p_medium": float(proba[i, 1]),
            "p_high": float(proba[i, 2]),
        })

    return {"overall": overall_label, "evidence": evidence}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictReq):
    return predict_with_evidence(req.text, top_k=req.top_k)
