# Instrukcja uruchomienia projektu

Projekt działa na typowym PC (Intel/AMD). GPU nie jest wymagane, ale karta z obsługą CUDA przyspieszy działanie.


## 1. Sklonuj repozytorium

## 2. Pobierz Dane

Pobierz zbiory danych i wypakuj do osobnych katalogów umieść je w `Datasets/` :

- [ShanghaiTech](https://www.kaggle.com/datasets/tthien/shanghaitech-with-people-density-map)
- [UCF-QNRF](https://www.kaggle.com/datasets/faihajalamtopu/ucf-qnrf)
- [JHU-CROWD](https://www.kaggle.com/datasets/faihajalamtopu/jhu-crowd)
- [UCF_CC_50](https://www.kaggle.com/datasets/tthien/ucfcc50)
- [Mall](https://www.kaggle.com/datasets/chaozhuang/mall-dataset)
- [UCSD](https://www.kaggle.com/datasets/aryashah2k/ucsd-pedestrian-database)
- [UCSD_adnotacje](http://visal.cs.cityu.edu.hk/downloads/ucsdpeds-gt)
- [GTA-Head](https://github.com/gkw0010/GTAV_Head-dataset)

Struktura katalogów powinna odpowiadać tej oczekiwanej przez skrypty.

## 3. Repozytoria i wagi modeli (`model_repos/`)

Sklonuj do `model_repos/`:

- [MCNN](https://github.com/svishwa/crowdcount-mcnn)  
- [YOLO-CROWD](https://github.com/zaki1003/YOLO-CROWD)

Pobierz wagi i umieść we właściwych katalogach:
- [MCNN_SHA](https://www.dropbox.com/scl/fi/j3vse7ohehhu14fvd2ntd/mcnn_shtechA_660.h5?rlkey=d1r5rqljny1vte2oapgza800c&e=1&dl=0) → `model_repos/crowdcount-mcnn/models/`
- [MCNN_SHB](https://www.dropbox.com/scl/fi/a26ma9zxua4npwnx31mg4/mcnn_shtechB_110.h5?rlkey=qob2yxuqqhzj36enxiqs0px46&e=1&dl=0) → `model_repos/crowdcount-mcnn/models/`
- [YOLO-CROWD](https://drive.google.com/file/d/1xxXVCzseuzmHv7NoMQ03RVU_tDisWXjM/view) → `model_repos/YOLO-CROWD/weights/`

## 4. Środowiska Python

Utwórz trzy środowiska w odpowiednich wersjach i zainstaluj wymagane biblioteki:

**.MCNNenv** — Python 3.7
```bash
python3.7 -m venv .MCNNenv
source .MCNNenv/bin/activate
pip install -r requirements/mcnn_requirements.txt
deactivate
```

**.YOLOenv** — Python 3.10
```bash
python3.10 -m venv .YOLOenv
source .YOLOenv/bin/activate
pip install -r requirements/yolo_requirements.txt
deactivate
```

**.LWCCenv** — Python 3.12
```bash
python3.12 -m venv .LWCCenv
source .LWCCenv/bin/activate
pip install -r requirements/lwcc_requirements.txt
deactivate
```

## 5. Uruchamianie

### (a) Generacja referencji (GT → CSV)
Środowisko: **.LWCCenv**
```bash
source .LWCCenv/bin/activate
python build_refs.py
deactivate
```
Wynik: `model_evaluations/data_refs/`

### (b) Podgląd adnotacji
Notatnik: `demo_images_generation.ipynb` (w **.LWCCenv**).

### (c) Ewaluacje modeli (`evaluations/`)
- `Bayes_evaluation.ipynb`, `CSRNet_runs.ipynb`, `SFANet_runs.ipynb` → **.LWCCenv**  
- `MCNN_evaluation.ipynb` → **.MCNNenv**  
- `YOLO-CROWD_evaluation.ipynb` → **.YOLOenv**

Zapisy: `model_evaluations/evaluations/`, `model_runs/evaluations/`  
Pełne przebiegi mogą trwać **kilka godzin**; notatniki można uruchamiać równolegle.

### (d) Zbiorcze metryki
(w **.LWCCenv**).
```bash
python compute_metrics.py
```
Wynik: `model_metrics.csv` (katalog główny)
