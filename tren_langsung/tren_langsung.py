"""Tren energi jendela pendek untuk demo alat: 5 menit ke depan dibanding 5 menit terakhir.

Model harian di ../tren_energi hanya memprediksi pada pukul 00.00 dan butuh riwayat 24 jam.
Modul ini memakai aturan kelas dan profil daya yang sama, tetapi pada jendela 5 menit, supaya
bisa dihitung dari bacaan ESP32 saat itu juga.

    python tren_langsung.py --evaluasi   melatih, menguji pada rangkaian simulasi lain, mencetak skor
    python tren_langsung.py --layani     melatih, lalu menjawab satu baris JSON per permintaan (stdin)

Model dilatih dari simulasi. Masukan saat melayani adalah bacaan alat.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tren_energi"))
from tren_energi import KELAS, TOLERANSI, profil, tren  # noqa: E402

JENDELA = 300  # detik
LANGKAH = 5  # detik, resolusi simulasi
SEED = 42
JAM_LATIH = 240
NAMA_MODEL = "Random Forest 5 menit"
FITUR = (
    "rel_kini",
    "rel_1menit",
    "rel_awal",
    "orang",
    "orang_rerata",
    "suhu_c",
    "lampu",
    "kipas_pct",
    "stabil_s",
)
# Aturan otomatis alat: lampu padam sekian detik setelah kosong, kipas mengikuti suhu dan keramaian.
TAHAN_LAMPU_S = 10
SUHU_PANAS = 28.0
RAMAI = 3


def simulasi_halus(jam=JAM_LATIH, seed=SEED, profil_daya=None):
    """Ruangan fiktif pada resolusi 5 detik. Orang datang dan pergi pada waktu acak."""
    rng = np.random.default_rng(seed)
    daya = (profil_daya if profil_daya is not None else profil())["kondisi"]
    n = int(jam * 3600 / LANGKAH)

    # Jumlah orang tetap selama beberapa waktu, lalu berubah. Campuran jeda singkat (orang
    # keluar-masuk saat demo) dan jeda panjang (ruangan dipakai atau kosong lama).
    orang = np.zeros(n, dtype=np.int8)
    i, sekarang = 0, 0
    while i < n:
        rerata = rng.choice([45, 150, 420, 1200], p=[0.25, 0.30, 0.30, 0.15])
        lama = max(1, int(rng.exponential(rerata) / LANGKAH))
        orang[i : i + lama] = sekarang
        i += lama
        if sekarang and rng.random() < 0.18:
            sekarang = 0
        else:
            sekarang = int(np.clip(sekarang + rng.choice([-1, 1], p=[0.45, 0.55]), 0, 5))

    # Suhu ruangan bergerak pelan. Sesekali "suhu uji" dashboard memaksakan nilai lain.
    dasar = np.empty(n)
    v = rng.uniform(25.5, 29.5)
    for k in range(0, n, 12):
        v = float(np.clip(v + rng.normal(0, 0.05), 24.0, 31.0))
        dasar[k : k + 12] = v
    suhu = dasar + 0.12 * orang + rng.normal(0, 0.05, n)
    k = 0
    while k < n:
        k += int(rng.exponential(1800) / LANGKAH) + 1
        lama = int(rng.uniform(60, 420) / LANGKAH)
        suhu[k : k + lama] = rng.uniform(25.5, 31.0)
        k += lama

    tahan = TAHAN_LAMPU_S // LANGKAH
    ada = orang > 0
    lampu = ada.copy()
    for g in range(1, tahan + 1):
        lampu[g:] |= ada[:-g]
    kipas = np.select(
        [~ada, suhu < SUHU_PANAS, orang < RAMAI], [0, np.where(orang < RAMAI, 0, 40), 70], default=100
    )
    mw = np.full(n, np.nan)
    for kondisi, p in daya.items():
        l, f = map(int, kondisi.split("_"))
        m = (lampu == l) & (kipas == f)
        mw[m] = rng.normal(p["rata_mw"], p["sd_mw"], m.sum()).clip(p["min_mw"], p["maks_mw"])
    if not np.isfinite(mw).all():
        raise ValueError("Ada kondisi yang belum dikalibrasi.")
    return dict(
        t=np.arange(n) * float(LANGKAH), mw=mw, orang=orang.astype(float), suhu=suhu,
        lampu=lampu.astype(float), kipas=kipas.astype(float),
    )


def fitur_jendela(t, mw, orang, suhu, lampu, kipas):
    """Satu baris fitur dari bacaan selama 5 menit terakhir. Dipakai sama persis saat melatih
    dan saat melayani. t dalam detik, menaik; bacaan terakhir adalah keadaan sekarang."""
    akhir = t[-1]
    rata = float(mw.mean())
    penyebut = max(rata, 1e-6)
    berubah = np.flatnonzero((lampu[1:] != lampu[:-1]) | (kipas[1:] != kipas[:-1]))
    stabil = akhir - t[berubah[-1] + 1] if len(berubah) else float(JENDELA)
    kini = float(mw[t > akhir - 10].mean())
    x = [
        kini / penyebut,
        float(mw[t > akhir - 60].mean()) / penyebut,
        float(mw[t <= t[0] + 60].mean()) / penyebut,
        float(orang[-1]),
        float(orang.mean()),
        float(np.clip(suhu[-1], 15.0, 40.0)),
        float(lampu[-1]),
        float(kipas[-1]),
        float(min(stabil, JENDELA)),
    ]
    return x, rata, kini


def sampel(d, tiap_s=15):
    """Fitur dan label dari satu rangkaian simulasi. Label memakai 5 menit sesudah waktu prediksi."""
    w = JENDELA // LANGKAH
    indeks = np.arange(w, len(d["t"]) - w, tiap_s // LANGKAH)
    x, lalu, kini = [], [], []
    for i in indeks:
        s = slice(i - w, i)
        f, rata, k = fitur_jendela(d["t"][s], d["mw"][s], d["orang"][s], d["suhu"][s], d["lampu"][s], d["kipas"][s])
        x.append(f)
        lalu.append(rata)
        kini.append(k)
    total = np.r_[0.0, d["mw"].cumsum()]
    depan = (total[indeks + w] - total[indeks]) / w
    lalu = np.asarray(lalu)
    return np.asarray(x), tren(lalu, depan), lalu, np.asarray(kini)


def latih(seed=SEED, jam=JAM_LATIH, profil_daya=None):
    x, y, _, _ = sampel(simulasi_halus(jam, seed, profil_daya))
    return RandomForestClassifier(
        n_estimators=120, max_depth=9, min_samples_leaf=15, random_state=seed, n_jobs=1
    ).fit(x, y)


def nilai(y, p):
    recall = recall_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "akurasi_pct": round(100 * accuracy_score(y, p), 2),
        "macro_f1_pct": round(100 * f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), 2),
        **{f"recall_{nama.lower()}_pct": round(100 * float(v), 2) for nama, v in zip(KELAS, recall)},
    }


def evaluasi(seed=SEED, ulangan=5, jam_uji=48):
    """Uji pada rangkaian simulasi yang tidak dipakai melatih, dengan dua pembanding tanpa model."""
    model = latih(seed)
    hasil = {"Random Forest": [], "Aturan daya sekarang": [], "Selalu Stabil": []}
    sebaran = np.zeros(3, dtype=int)
    for u in range(ulangan):
        x, y, lalu, kini = sampel(simulasi_halus(jam_uji, seed + 1000 + u))
        sebaran += np.bincount(y, minlength=3)
        hasil["Random Forest"].append((y, model.predict(x)))
        hasil["Aturan daya sekarang"].append((y, tren(lalu, kini)))
        hasil["Selalu Stabil"].append((y, np.ones(len(y), dtype=int)))
    ringkas = {
        nama: nilai(np.concatenate([a for a, _ in pasangan]), np.concatenate([b for _, b in pasangan]))
        for nama, pasangan in hasil.items()
    }
    return {
        "jendela_s": JENDELA,
        "rangkaian_uji": ulangan,
        "jam_per_rangkaian": jam_uji,
        "sebaran_kelas": {nama: int(v) for nama, v in zip(KELAS, sebaran)},
        "metode": ringkas,
        "bobot_fitur": {n: round(float(v), 3) for n, v in zip(FITUR, model.feature_importances_)},
    }


def jawab(model, permintaan):
    """Satu prediksi dari bacaan alat. Tidak menebak bila bacaan 5 menit terakhir belum lengkap."""
    kini_ms = float(permintaan["kini_ms"])
    baris = []
    for s in permintaan.get("sampel", []):
        nilai_s = [s.get("ts"), s.get("power_mw"), s.get("occupancy"), s.get("temp_override"), s.get("temp"),
                   s.get("lamp_on"), s.get("fan_speed")]
        ts, mw, orang, uji, suhu, lampu, kipas = nilai_s
        suhu = uji if uji is not None else suhu
        if None in (ts, mw, orang, suhu, lampu, kipas):
            continue
        if not kini_ms - JENDELA * 1000 < ts <= kini_ms:
            continue
        baris.append((ts / 1000.0, float(mw), float(orang), float(suhu), float(lampu), float(kipas)))
    kurang = {"status": "riwayat_belum_lengkap", "terkumpul_s": 0}
    if len(baris) < 2:
        return kurang
    a = np.asarray(sorted(baris))
    t = a[:, 0]
    kurang["terkumpul_s"] = int(round(t[-1] - t[0]))
    lengkap = (
        t[0] <= kini_ms / 1000 - JENDELA + 20
        and t[-1] >= kini_ms / 1000 - 10
        and np.diff(t).max() <= 30
        and np.isfinite(a).all()
        and (a[:, 1] >= 0).all()
    )
    if not lengkap:
        return kurang
    x, rata, kini = fitur_jendela(t, a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])
    peluang = model.predict_proba([x])[0]
    kelas = int(model.classes_[int(np.argmax(peluang))])
    return {
        "status": "ok",
        "prediksi": str(KELAS[kelas]),
        "peluang": {str(KELAS[int(c)]): round(float(p), 3) for c, p in zip(model.classes_, peluang)},
        "rata_mw": round(rata, 2),
        "kini_mw": round(kini, 2),
        "toleransi": TOLERANSI,
        "orang": int(x[3]),
        "suhu_c": round(float(a[-1, 3]), 2),
        "lampu": int(x[6]),
        "kipas_pct": int(x[7]),
    }


def layani(model):
    print(json.dumps({"siap": True, "model": NAMA_MODEL, "jendela_s": JENDELA}), flush=True)
    for baris in sys.stdin:
        if not baris.strip():
            continue
        try:
            hasil = jawab(model, json.loads(baris))
        except Exception as e:  # satu permintaan rusak tidak boleh menghentikan layanan
            hasil = {"status": "galat", "pesan": str(e)[:120]}
        print(json.dumps(hasil), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evaluasi", action="store_true")
    p.add_argument("--layani", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    if a.layani:
        layani(latih(a.seed))
    else:
        print(json.dumps(evaluasi(a.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
