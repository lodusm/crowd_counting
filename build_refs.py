import os                      # operacje na ścieżkach i plikach
import glob                    # wyszukiwanie plików po wzorcach (np. *.mat)
import csv                     # zapis/odczyt prostych plików CSV
import numpy as np             # obliczenia na tablicach
import scipy.io as sio         # wczytywanie plików .mat (sio.loadmat)


# ShanghaiTech Part A: licz punkty z .mat -> CSV (1 kolumna, bez nagłówka)
def make_shanghaitech_partA_test_csv(gt_dir: str, out_csv: str):
    mats = glob.glob(os.path.join(gt_dir, "*.mat"))
    if not mats:
        raise RuntimeError(f"Brak plików .mat w {gt_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for mpath in mats:
            m = sio.loadmat(mpath)
            pts = m["image_info"][0, 0][0, 0][0]   # shape[0] = liczba punktów
            w.writerow([int(pts.shape[0])])

# ShanghaiTech Part B: jak wyżej
def make_shanghaitech_partB_test_csv(gt_dir: str, out_csv: str):
    mats = glob.glob(os.path.join(gt_dir, "*.mat"))
    if not mats:
        raise RuntimeError(f"Brak plików .mat w {gt_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for mpath in mats:
            m = sio.loadmat(mpath)
            pts = m["image_info"][0, 0][0, 0][0]
            w.writerow([int(pts.shape[0])])

# GTA-Head (scene_25): zlicz per frame_id z gt.txt i dopasuj do nazw w img1/
def make_gta_head_scene25_csv(gt_txt_path: str, img_dir: str, out_csv: str):
    counts = {}  # frame_id -> liczba punktów
    with open(gt_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            frame_id = int(line.split()[0])       # 1. kolumna = frame_id
            counts[frame_id] = counts.get(frame_id, 0) + 1
    names = [n for n in os.listdir(img_dir) if n.lower().endswith((".jpg", ".png"))]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for name in names:                        # kolejność katalogu = kolejność CSV
            frame_id = int(os.path.splitext(name)[0])  # "000123" -> 123
            f.write(f"{counts.get(frame_id, 0)}\n")

# JHU-CROWD++: policz linie w plikach .txt odpowiadających obrazom; opcjonalny limit
def make_jhu_crowd_csv(gt_dir: str, img_dir: str, out_csv: str, limit: int = None):
    names = [n for n in os.listdir(img_dir) if n.lower().endswith((".jpg", ".png"))]
    if limit is not None:
        names = names[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for name in names:
            stem = os.path.splitext(name)[0]
            gt_path = os.path.join(gt_dir, stem + ".txt")
            try:
                with open(gt_path, "r", encoding="utf-8") as gtf:
                    count = sum(1 for ln in gtf if ln.strip())  # licz niepuste linie
            except FileNotFoundError:
                count = 0
            f.write(f"{count}\n")

# Mall: weź wektor 'count' z mall_gt.mat -> CSV (opcjonalny limit ramek)
def make_mall_csv(mat_path: str, out_csv: str, limit: int = None):
    m = sio.loadmat(mat_path)
    if "count" not in m:
        raise KeyError("Brak klucza 'count' w mall_gt.mat")
    counts = m["count"].squeeze().tolist()
    if limit is not None:
        counts = counts[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for c in counts:
            f.write(f"{int(c)}\n")

# UCF_CC_50: dla każdego obrazu znajdź odpowiadający *_ann.mat i policz 'annPoints'
def make_ucf_cc50_csv(dataset_dir: str, out_csv: str):
    names = [n for n in os.listdir(dataset_dir) if n.lower().endswith(".jpg")]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for name in names:
            stem = os.path.splitext(name)[0]
            mat_path = os.path.join(dataset_dir, f"{stem}_ann.mat")
            if not os.path.exists(mat_path):
                raise FileNotFoundError(f"Brak pliku GT: {mat_path}")
            m = sio.loadmat(mat_path)
            if "annPoints" not in m:
                raise KeyError(f"Brak klucza 'annPoints' w {mat_path}")
            f.write(f"{int(m['annPoints'].shape[0])}\n")

# UCF-QNRF (split): bierz jpg + odpowiadający *_ann.mat; opcjonalny limit
def make_ucf_qnrf_csv(split_dir: str, out_csv: str, limit: int = None):
    names = [n for n in os.listdir(split_dir) if n.lower().endswith(".jpg")]
    if limit is not None:
        names = names[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for name in names:
            stem = os.path.splitext(name)[0]
            mat_path = os.path.join(split_dir, f"{stem}_ann.mat")
            if not os.path.exists(mat_path):
                raise FileNotFoundError(f"Brak pliku GT: {mat_path}")
            m = sio.loadmat(mat_path)
            if "annPoints" not in m:
                raise KeyError(f"Brak klucza 'annPoints' w {mat_path}")
            f.write(f"{int(m['annPoints'].shape[0])}\n")

# UCSD: wyciągnij liczbę punktów na klatkę z ...frame_full.mat (różne układy tablic)
def make_ucsd_vidf_counts_from_frame_full(frame_full_mat: str, out_csv: str):
    m = sio.loadmat(frame_full_mat, squeeze_me=True, struct_as_record=False)
    frames = m["fgt"].frame             # lista obiektów; każdy ma .loc (punkty)
    frames_list = list(frames.flat) if hasattr(frames, "flat") else list(frames)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for fr in frames_list:
            loc = getattr(fr, "loc", None)
            if loc is None:
                f.write("0\n"); continue
            pts = np.asarray(loc)
            if pts.size == 0:
                f.write("0\n"); continue
            # obsłuż i Nx2, i 2xN (awaryjnie: większy wymiar)
            if pts.ndim == 2:
                cnt = int(pts.shape[0] if pts.shape[1] == 2 else (pts.shape[1] if pts.shape[0] == 2 else max(pts.shape)))
            else:
                cnt = int(len(pts))
            f.write(f"{cnt}\n")

# --- wywołania  ---
make_ucf_qnrf_csv(
    "Datasets/UCF-QNRF_ECCV18/Test",
    "evaluations/data_refs/UCF_QNRF_test_counts.csv",
    limit=250
)
make_ucsd_vidf_counts_from_frame_full(
    "Datasets/ucsdpeds_gt/gt/vidf/vidf1_33_000_frame_full.mat",
    "evaluations/data_refs/UCSD_vidf1_33_000_counts.csv"
)
make_ucf_cc50_csv(
    "Datasets/UCF_CC_50",
    "evaluations/data_refs/UCF_CC_50_counts.csv"
)
make_mall_csv(
    "Datasets/mall_dataset/mall_gt.mat",
    "evaluations/data_refs/Mall_counts.csv",
    limit=250
)
make_jhu_crowd_csv(
    "Datasets/jhu_crowd_v2.0/test/gt",
    "Datasets/jhu_crowd_v2.0/test/images",
    "evaluations/data_refs/JHU_test_counts.csv",
    limit=250
)
make_gta_head_scene25_csv(
    "Datasets/GTA_Head/test/scene_25/gt/gt.txt",
    "Datasets/GTA_Head/test/scene_25/img1",
    "evaluations/data_refs/GTA_Head_counts.csv"
)
make_shanghaitech_partA_test_csv(
    "Datasets/ShanghaiTech/part_A/test_data/ground-truth",
    "evaluations/data_refs/sha_counts.csv"
)
make_shanghaitech_partB_test_csv(
    "Datasets/ShanghaiTech/part_B/test_data/ground-truth",
    "evaluations/data_refs/shb_counts.csv"
)
