##`nlp/infer.py`
#Utility for local testing. Also used by the API.

# nlp/infer.py
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import unicodedata
import re
import pandas as pd


ARTI_DIR = "artifacts"
POSTCODES_CSV = "data/postcodes_cr.csv"


_device = torch.device("cpu")
_tok = AutoTokenizer.from_pretrained(ARTI_DIR)
_model = AutoModelForSequenceClassification.from_pretrained(ARTI_DIR).to(_device)


with open(f"{ARTI_DIR}/id2label.json", "r", encoding="utf-8") as f:
    id2label = {int(k): v for k, v in json.load(f).items()}


_post_df = pd.read_csv(POSTCODES_CSV)




def _clean(s: str) -> str:
    s = s.lower().strip()
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", errors="ignore").decode("utf-8")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s




# simple keyword fallback map
_kw = {}
for _, r in _post_df.iterrows():
    for key in [r.get("district", ""), r.get("canton", ""), r.get("province", "")]:
        if not isinstance(key, str) or not key:
           continue
        k = _clean(key)
        _kw.setdefault(k, set()).add(str(r["postal_code"]))




def predict(text: str, top_k: int = 3):
    enc = _tok(text, return_tensors="pt", truncation=True, padding=True, max_length=96)
    with torch.no_grad():
        out = _model(**{k: v.to(_device) for k, v in enc.items()})
        probs = torch.softmax(out.logits, dim=-1)[0]
    topv, topi = torch.topk(probs, k=top_k)
    results = [
        {"postal_code": id2label[i.item()], "score": round(v.item(), 4)}
        for v, i in zip(topv, topi)
    ]


    # Fallback: if best score < 0.35, try keyword overlaps
    if results and results[0]["score"] < 0.35:
        text_clean = _clean(text)
        votes = {}
        for token in text_clean.split():
            if token in _kw:
                for pc in _kw[token]:
                    votes[pc] = votes.get(pc, 0) + 1
        if votes:
            best = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            results = [{"postal_code": pc, "score": 0.34} for pc, _ in best]


    return results