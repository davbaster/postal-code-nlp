# Project: Costa Rica Postal Code Finder (ES) – DistilBERT + FastAPI (CPU)


A learning-oriented NLP project in Spanish. It builds a CSV of Costa Rica postal codes, creates lightweight synthetic training data, finetunes a Spanish DistilBERT text classifier on CPU, and serves a `/predict` endpoint via FastAPI that maps free‑text like *"Vivo en San Pedro de Montes de Oca"* → `11501`.


> Defaults used:
> - Framework: **FastAPI** (served with Uvicorn)
> - Model: **`dccuchile/distilbert-base-spanish-uncased`** (Spanish DistilBERT)
> - Dataset: scraped from **Wikipedia** CR postal code tables, with code to export to CSV. (You can swap to a different source later.)


---


## Repo Structure


```
cr-postal-nlp/
├─ README.md
├─ requirements.txt
├─ data/
│ ├─ make_cr_postcodes_csv.py
│ ├─ postcodes_cr.csv # generated
│ └─ samples.csv # optional sanity examples
├─ nlp/
│ ├─ create_synthetic_dataset.py
│ ├─ train_distilbert_postcode.py
│ └─ infer.py
├─ app/
│ ├─ serve.py
│ └─ config.py
└─ tests/
└─ smoke_test.http # quick endpoint tests (VS Code REST Client)

## 📦 `requirements.txt`


```txt
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
pandas==2.2.2
numpy==2.1.1
beautifulsoup4==4.12.3
requests==2.32.3
lxml==5.3.0
scikit-learn==1.5.2
torch==2.4.0 # CPU build is fine
transformers==4.44.2
accelerate==0.34.2
datasets==3.0.1
jinja2==3.1.4

# Costa Rica Postal Code Finder (Spanish) – DistilBERT + FastAPI (CPU)


This project teaches how to:
- Build a **dataset** of Costa Rica postal codes (district-level) into CSV.
- Generate **synthetic Spanish training examples**.
- Finetune **Spanish DistilBERT** on CPU as a **multi-class classifier** (class = postal code).
- Serve an inference **API** with **FastAPI**.


## Quickstart


python -m venv .venv && source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt


 1) Build the postal codes CSV from Wikipedia tables
python data/make_cr_postcodes_csv.py


 2) Create synthetic training data from the CSV
python nlp/create_synthetic_dataset.py


 3) Train a small classifier (CPU-friendly defaults)
python nlp/train_distilbert_postcode.py --epochs 1 --batch_size 8


# 4) Serve the model
uvicorn app.serve:app --reload --port 8000
```


**Predict:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
-H 'Content-Type: application/json' \
-d '{"text":"Vivo en Curridabat, Granadilla, cerca del parque"}'
```


## Notes
- Model: `dccuchile/distilbert-base-spanish-uncased`.
- For learning, we keep training light. On CPU it still may take minutes depending on epochs/classes.
- If confidence is low, the service includes a **fallback fuzzy/keyword matcher** over district/cantón names.



## 🚀 How to run the website


# After training and artifacts are saved
uvicorn app.serve:app --reload --port 8000
# open http://127.0.0.1:8000/



## 📝 Tips & Extensions


- **Better data**: Replace Wikipedia scrape with Correos de Costa Rica official lists if you obtain an export.
- **Validation**: Add a second field for users to confirm cantón/provincia for disambiguation.
- **Internationalization**: UI copy is Spanish; add English toggle if needed.
- **Packaging**: Add a Dockerfile to build `train` and `serve` stages separately.