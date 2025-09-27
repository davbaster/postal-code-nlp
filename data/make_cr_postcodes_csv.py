##`data/make_cr_postcodes_csv.py`


#Scrapes Wikipedia’s district → postal code tables and writes a clean CSV with columns: `province,canton,district,postal_code`.
# data/make_cr_postcodes_csv.py
import pandas as pd
import requests
from bs4 import BeautifulSoup


WIKI_URL = "https://es.wikipedia.org/wiki/Anexo:C%C3%B3digos_postales_de_Costa_Rica"
OUT_CSV = "data/postcodes_cr.csv"




def scrape_to_csv():
    r = requests.get(WIKI_URL, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")


    # Wikipedia page has multiple tables by canton/province; collect all rows
    tables = soup.find_all("table", {"class": "wikitable"})
    rows = []
    for tbl in tables:
        # infer province/canton from the preceding headings if present
        # climb the DOM to find nearest headings
        header_text = []
        prev = tbl
        for _ in range(6):
            prev = prev.find_previous(["h2", "h3", "h4"]) or prev
            if prev and prev.name in {"h2","h3","h4"}:
                header_text.append(prev.get_text(" ", strip=True))
        header_str = " | ".join(reversed(header_text))


        df = pd.read_html(str(tbl))[0]
        # Try to standardize column names
        df.columns = [str(c).strip().lower() for c in df.columns]
        # Guess likely columns
        col_map = {}
        for c in df.columns:
            if "código" in c and "postal" in c:
                col_map["postal_code"] = c
            elif "distr" in c:
                col_map["district"] = c
            elif "cant" in c:
                col_map["canton"] = c
            elif "prov" in c:
                col_map["province"] = c
        # Build cleaned records
        for _, row in df.iterrows():
            pc = str(row.get(col_map.get("postal_code"), "")).strip()
            dist = str(row.get(col_map.get("district"), "")).strip()
            canton = str(row.get(col_map.get("canton"), "")).strip()
            prov = str(row.get(col_map.get("province"), "")).strip()
            if not pc or pc.lower().startswith("código"):
                continue
            rows.append({
                "province": prov,
                "canton": canton,
                "district": dist,
                "postal_code": pc.split()[0]
            })


    df_all = pd.DataFrame(rows).dropna(subset=["postal_code"]).drop_duplicates()
    # Clean accents/case for matching convenience; keep original too if wanted
    df_all["province_clean"] = df_all["province"].str.normalize("NFKD").str.encode("ascii", errors="ignore").str.decode("utf-8").str.lower()
    df_all["canton_clean"] = df_all["canton"].str.normalize("NFKD").str.encode("ascii", errors="ignore").str.decode("utf-8").str.lower()
    df_all["district_clean"] = df_all["district"].str.normalize("NFKD").str.encode("ascii", errors="ignore").str.decode("utf-8").str.lower()


    df_all.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df_all)} rows to {OUT_CSV}")




if __name__ == "__main__":
    scrape_to_csv()