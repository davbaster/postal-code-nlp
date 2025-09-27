## `nlp/create_synthetic_dataset.py`


##Creates simple Spanish phrases per district/cantón to train a classifier. Output CSV columns: `text,label` where label is the 5‑digit postal code.
# nlp/create_synthetic_dataset.py
import pandas as pd
import random


SRC = "data/postcodes_cr.csv"
OUT = "data/synth_train.csv"


TEMPLATES = [
"Vivo en {province}, {district}, {canton}",
"Vivo en {district}, {canton}",
"Vivo en {district}, cantón de {canton}",
"Vivo por {district}",
"Resido en {district}, {canton}, {province}",
"Mi casa está en {province}, {district}",
"Estoy en {district} de {canton}",
"Mi dirección queda en {district}, {province}",
"Mi dirección es {province} {canton} {district}",
"Mi dirección es {province} {canton}",
"Estoy viviendo en {district}, cantón de {canton}",
"{province} {canton} {district}",
"{province} {canton}",
"{canton} {district}"

]


random.seed(42)


df = pd.read_csv(SRC)
rows = []
SAMPLES_PER_DISTRICT = 10# synthetic samples per district
for _, r in df.iterrows():
    for _ in range(SAMPLES_PER_DISTRICT): 
        tpl = random.choice(TEMPLATES)
        txt = tpl.format(district=r["district"], canton=r["canton"], province=r["province"]).strip()
        rows.append({"text": txt, "label": str(r["postal_code"])})


pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"Wrote {len(rows)} rows to {OUT}")