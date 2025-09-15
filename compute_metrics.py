from pathlib import Path  # operacje na ścieżkach
import pandas as pd  #przetwarzanie danych tabelarycznych
import numpy as np  #operacje na tablicach

# --- Stałe i ścieżki projektu ---
EVAL_ROOT = Path("model_evaluations")
DATA_REFS = EVAL_ROOT / "data_refs"      # pliki GT (referencje)
PRED_ROOT = EVAL_ROOT / "evaluations"    # katalog z predykcjami modeli
OUT = "model_metrics.csv"                # nazwa pliku zbiorczego (wynik)

# Mapowanie „nazwa_zbioru” -> plik z ground truth.
# Klucze muszą odpowiadać prefiksom plików z predykcjami (np. 'sha_test_preds.csv').
DATASET_TO_GT = {
    "sha_test": "sha_counts.csv",
    "shb_test": "shb_counts.csv",
    "ucf_qnrf_test_first250": "UCF_QNRF_test_counts.csv",
    "jhu_test_first250": "JHU_test_counts.csv",
    "mall_first250": "Mall_counts.csv",
    "ucsd_vidf1_33_000": "UCSD_vidf1_33_000_counts.csv",
    "gta_head_scene25_test": "GTA_Head_counts.csv",
    "ucf_cc_50": "UCF_CC_50_counts.csv",
}

def metrics(yhat: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    Oblicz proste metryki jakości zliczania:
    - MAE  (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - NAE  (Normalized Absolute Error, wariant globalny: suma po zbiorze)

    Zwraca wartości zaokrąglone do 2 miejsc po przecinku.
    """
    d = yhat - y
    mae = np.mean(np.abs(d))
    rmse = np.sqrt(np.mean(d**2))
    nae = np.sum(np.abs(d)) / (np.sum(y) + 1e-8)   # NAE globalne (stabilizacja dzielnika)
    return round(float(mae), 2), round(float(rmse), 2), round(float(nae), 2)

def parse_model_variant(name: str) -> tuple[str, str]:
   
    # Z nazwą katalogu 'preds_<MODEL>[_<WARIANT>]' zwraca (MODEL, WARIANT).
    
   
    if name.startswith("preds_"):
        name = name[6:]
    parts = name.split("_", 1)
    return parts[0], (parts[1] if len(parts) > 1 else "-")

def read_one_col(p: Path) -> np.ndarray:
    """Wczytaj plik CSV z jedną kolumną liczb (bez nagłówka) jako tablicę NumPy."""
    return pd.read_csv(p, header=None).iloc[:, 0].astype(float).to_numpy()

# --- Pętla agregująca wyniki dla wszystkich modeli i zbiorów ---
rows: list[dict] = []

# Każdy podkatalog 'preds_*' traktujemy jako jeden model.
for pdir in sorted(PRED_ROOT.glob("preds_*")):
    model, variant = parse_model_variant(pdir.name)

    # Szukamy plików '<dataset>_preds.csv' w obrębie danego modelu.
    for pred_csv in sorted(pdir.glob("*_preds.csv")):
        stem = pred_csv.stem.replace("_preds", "")  # nazwa zbioru (klucz do mapy GT)
        gt_csv = DATA_REFS / DATASET_TO_GT.get(stem, "")

        # Brak pliku GT -> pomijamy.
        if not gt_csv.exists():
            continue

        # Wczytaj wektory liczebności.
        y = read_one_col(gt_csv)
        yhat = read_one_col(pred_csv)

        # Zakładamy zgodność długości; ewentualne rozjazdy należałoby obsłużyć osobno.
        mae, rmse, nae = metrics(yhat, y)

        rows.append({
            "dataset": stem,
            "model_name": model,
            "variant": variant,
            "mae": mae,
            "rmse": rmse,
            "nae": nae,
        })

# Zbierz do DataFrame i zbuduj tabelę (kolumny: model/wariant/metryka).
df = pd.DataFrame(rows)

pivot = (
    df.melt(
        id_vars=["dataset", "model_name", "variant"],
        value_vars=["mae", "rmse", "nae"],
        var_name="metric",
        value_name="value",
    )
    .pivot_table(
        index="dataset",
        columns=["model_name", "variant", "metric"],
        values="value",
        aggfunc="first",
    )
    .sort_index(axis=1, level=[0, 1, 2])
    .round(2)
)

# Zapisz transponowaną tabelę (by była bardziej czytelna).
pivot.T.to_csv(OUT, float_format="%.2f")
