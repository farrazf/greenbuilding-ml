"""Ekspor Random Forest kipas dan tren energi sebagai pohon untuk Node.js."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

CSV = "GreenBuilding-Tim-ML/lampiran/kipas/data_latih_kipas_2198.csv"
SHA = "e0a875bf9d9cff7269f75bb9992cdb69a88370ce7708b5d47a98bc71c7f1235d"
KELAS = np.array(["Turun", "Stabil", "Naik"])
FITUR = ["hari", "wh_kemarin"]
SIDIK = {
    "latih": "d51bbfed536f0549503a3a0265dec7c9a1af4bf1d3a0394f15ae388db00300c1",
    "validasi": "2022d6d61abec6607d35aa604ed4a0df064ea66b28b37b037fb9872fceba8933",
    "uji_tambahan": "f886afda90f7e8f869cb590cc029eb535453a400e06ab91bd3480bdb71671cad",
}


def harian(paket, bagian):
    raw = paket.read(f"GreenBuilding-RandomForest-Energi-24Jam/data/harian/{bagian}_24jam.csv")
    if hashlib.sha256(raw).hexdigest() != SIDIK[bagian]:
        raise ValueError(f"Data {bagian} memiliki checksum yang berbeda")
    return pd.read_csv(io.BytesIO(raw))


def ekspor(rf, kelas, fitur):
    # Simpul internal berisi indeks fitur, ambang, anak kiri dan kanan.
    # Daun menyimpan distribusi kelas, bukan hanya kelas pemenang.
    pohon = []
    for estimator in rf.estimators_:
        t = estimator.tree_
        simpul = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                simpul.append([t.value[i, 0].tolist()])
            else:
                simpul.append([int(t.feature[i]), float(t.threshold[i]),
                               int(t.children_left[i]), int(t.children_right[i])])
        pohon.append(simpul)
    return dict(kelas=kelas, fitur=fitur, pohon=pohon)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path, nargs="?", default=Path.home() / "Downloads/GreenBuilding-Tim-ML.zip")
    p.add_argument("--energi", type=Path, default=Path.home() / "Downloads/GreenBuilding-RandomForest-Energi-24Jam.zip")
    p.add_argument("--acuan", type=Path, help="Simpan hasil scikit-learn untuk uji kesetaraan Node")
    p.add_argument("--output", type=Path, default=Path("model-demo.json.gz"),
                   help="Berkas keluaran model untuk backend")
    args = p.parse_args()
    with ZipFile(args.zip) as paket:
        raw = paket.read(CSV)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Checksum CSV kipas berbeda dari data pelatihan.")
    df = pd.read_csv(io.BytesIO(raw))
    fitur = ["suhu_c", "jumlah_orang"]
    print("Latih kipas", df.sumber.value_counts().to_dict())
    kipas = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=2,
                                   random_state=42, n_jobs=1).fit(df[fitur].to_numpy(), df.kipas_pct)
    # Backend memakai dua fitur tanpa jadwal penutupan.
    # Jadwal tutup belum tersedia di alat. Hanya latih dan validasi masuk fit.
    with ZipFile(args.energi) as paket:
        hari = pd.concat([harian(paket, "latih"), harian(paket, "validasi")], ignore_index=True)
        uji = harian(paket, "uji_tambahan")
    y = pd.Categorical(hari.target_tren, categories=KELAS).codes
    rf = RandomForestClassifier(n_estimators=250, max_depth=7, min_samples_leaf=8,
                                random_state=42, n_jobs=1).fit(hari[FITUR], y)
    acuan_uji = KELAS[rf.predict(uji[FITUR])]
    benar = uji.target_tren == acuan_uji
    hasil = [int(benar[uji.skenario.str.startswith(pola)].sum()) for pola in ("rutin", "geser")]
    if hasil != [1327, 1232]:
        raise ValueError("Jumlah prediksi benar berbeda dari hasil acuan.")
    print("RF tanpa kalender", len(hari), "hari. Benar pada pola rutin dan berubah", hasil)
    model = dict(kipas=ekspor(kipas, kipas.classes_.tolist(), fitur),
                 harian=ekspor(rf, KELAS[rf.classes_].tolist(), FITUR))
    data = json.dumps(model, separators=(",", ":"), allow_nan=False).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    if args.acuan:
        xk = np.array([[s / 100, o] for s in range(2000, 4001) for o in range(6)])
        acuan = dict(kipas=[xk.tolist(), kipas.predict(xk).tolist()],
                     harian=[uji[FITUR].values.tolist(), acuan_uji.tolist()])
        args.acuan.write_text(json.dumps(acuan, allow_nan=False))


if __name__ == "__main__":
    main()
