"""Prediksi tren energi dari riwayat konsumsi per jam di satu jalur ukur."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
KELAS = np.array(["Turun", "Stabil", "Naik"])
HORIZON = (1, 3, 6, 12, 24)
ACUAN = ("Mayoritas", "Median 4 minggu")
MODEL = ("Decision Tree", "Boosting klasifikasi", "Boosting regresi")
MINGGU = 168
AWAL = 4 * MINGGU
BATAS_LATIH, BATAS_VALIDASI, AKHIR = (w * MINGGU for w in (104, 130, 156))
SEED = 42
TOLERANSI = 0.10


def kalibrasi(path):
    """Ambil statistik daya pada kondisi stabil, tanpa menyalin waktu atau urutan orang."""
    path = Path(path)
    d = pd.read_csv(path)
    d = d.loc[d.subset_701.eq(1), ["lamp_on", "fan_speed", "power_mw"]]
    if d.empty or d.isna().any().any() or not (d.power_mw > 0).all():
        raise ValueError("Periksa nilai power_mw serta penanda subset_701.")
    grup = {}
    for lampu, kipas in [(0, 0), (1, 0), (1, 40), (1, 70), (1, 100)]:
        p = d.loc[d.lamp_on.eq(lampu) & d.fan_speed.eq(kipas), "power_mw"]
        if len(p) < 2:
            raise ValueError(f"Pengamatan kurang untuk lampu {lampu}, kipas {kipas}.")
        grup[f"{lampu}_{kipas}"] = dict(
            n=len(p),
            rata_mw=float(p.mean()),
            sd_mw=float(p.std()),
            min_mw=float(p.min()),
            maks_mw=float(p.max()),
        )
    return dict(
        sumber=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        jalur="INA219",
        kondisi=grup,
    )


def profil():
    return json.loads((ROOT / "kalibrasi.json").read_text(encoding="utf-8"))


def simulasi(minggu=156, seed=SEED, geser=False, profil_daya=None):
    """Skema ruang kerja fiktif. Resolusi internal 5 menit, keluaran 1 jam WIB."""
    if minggu < 1:
        raise ValueError("Durasi minimal satu minggu.")
    rng = np.random.default_rng(seed)
    daya = (profil_daya if profil_daya is not None else profil())["kondisi"]
    n = minggu * 7
    # Kalender ini fiktif, dimulai pada Senin. Angka jadwal merupakan asumsi.
    waktu = pd.date_range("2023-01-02", periods=n * 24, freq="h")
    hari = np.arange(n) % 7
    jam = np.arange(288) / 12
    ramai = np.zeros(n)
    cuaca = np.zeros(n)
    for k in range(1, n):
        ramai[k] = 0.45 * ramai[k - 1] + rng.normal(0, 0.09)
        cuaca[k] = 0.72 * cuaca[k - 1] + rng.normal(0, 0.72)
    tutup = rng.random(n) < (0.10 if geser else 0.05)
    peluang = np.array([0.84, 0.80, 0.82, 0.80, 0.68, 0.32, 0.08])[hari]
    if geser:
        peluang = np.array([0.52, 0.68, 0.74, 0.76, 0.75, 0.65, 0.30])[hari]
    peluang = np.clip(peluang + ramai, 0.02, 0.99)
    orang = np.zeros((n, len(jam)), dtype=np.int8)
    # Lima calon pengunjung, masing-masing punya waktu tiba, istirahat, dan pulang.
    for _ in range(5):
        hadir = (rng.random(n) < peluang) & ~tutup
        tiba = (8.5 + (hari >= 5) + (1.5 if geser else 0) + rng.normal(0, 0.75, n)).clip(6, 14)
        lama = (np.array([7.8, 7.8, 7.8, 7.8, 5.8, 4.3, 3.0])[hari] + rng.normal(0, 1.15, n)).clip(
            1, 11
        )
        jeda = 12 + rng.normal(0, 0.40, n) + (1 if geser else 0)
        durasi = rng.uniform(0.25, 1.25, n) * (rng.random(n) < 0.72)
        ada = hadir[:, None] & (jam >= tiba[:, None]) & (jam < (tiba + lama)[:, None])
        istirahat = (jam >= jeda[:, None]) & (jam < (jeda + durasi)[:, None])
        orang += ada & ~istirahat
    malam = (rng.random(n) < 0.12) & ~tutup
    mulai = rng.uniform(17, 20, n)
    selesai = mulai + rng.uniform(0.5, 2.5, n)
    orang = np.maximum(
        orang,
        (malam[:, None] & (jam >= mulai[:, None]) & (jam < selesai[:, None]))
        * rng.integers(1, 4, (n, 1)),
    )
    suhu = (
        27
        + cuaca[:, None]
        + 1.65 * np.cos(2 * np.pi * (jam - 14) / 24)
        + 0.12 * orang
        + rng.normal(0, 0.15, orang.shape)
    )
    lampu = orang > 0
    kipas = np.select(
        [~lampu, suhu < 28, orang < 3], [0, np.where(orang < 3, 0, 40), 70], default=100
    )
    mw = np.full(orang.shape, np.nan)
    for kondisi, p in daya.items():
        l, f = map(int, kondisi.split("_"))
        mask = (lampu == l) & (kipas == f)
        mw[mask] = rng.normal(p["rata_mw"], p["sd_mw"], mask.sum()).clip(p["min_mw"], p["maks_mw"])
    if not np.isfinite(mw).all():
        raise ValueError("Ada kondisi yang belum dikalibrasi.")

    def rataan(x):
        return x.reshape(-1, 12).mean(axis=1)

    # Kalender dibuat dari rencana sebelum aktivitas berlangsung, terpisah dari data meter.
    kalender = pd.Series(tutup.astype(int), index=waktu[::24], name="tutup_terjadwal")
    kalender.index.name = "tanggal"
    meter = pd.DataFrame(
        {
            "waktu_mulai": waktu,
            "energi_wh": np.round(rataan(mw) / 1000, 8),
            "orang_rerata": np.round(rataan(orang), 3),
            "orang_maks": orang.reshape(-1, 12).max(axis=1),
            "suhu_rerata_c": np.round(rataan(suhu), 3),
            "menit_lampu": lampu.reshape(-1, 12).sum(axis=1) * 5,
            "kipas_rerata_pct": np.round(rataan(kipas), 2),
            "sumber": "simulasi_bergeser" if geser else "simulasi",
        }
    )
    return meter, kalender


def cek_riwayat(data):
    t = pd.DatetimeIndex(pd.to_datetime(data["waktu_mulai"]))
    e = data["energi_wh"].to_numpy(dtype=float)
    if len(t) < AWAL or not t.is_unique or not t.is_monotonic_increasing or t.hasnans:
        raise ValueError("Perlu minimal 672 jam berurutan tanpa waktu ganda.")
    if not t.floor("h").equals(t) or not (t[1:] - t[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Gunakan jam penuh berurutan dalam WIB. Jangan isi celah dengan nol.")
    if not np.isfinite(e).all() or (e < 0).any():
        raise ValueError("Energi setiap jam harus terisi, terbatas, dan tidak negatif.")
    return t, e


def tren(lalu, depan, ambang=TOLERANSI):
    """0 turun, 1 stabil, 2 naik. Nilai persis di batas masuk kelas stabil."""
    if not 0 < ambang < 1:
        raise ValueError("Ambang harus di antara nol dan satu.")
    lalu, depan = np.asarray(lalu), np.asarray(depan)
    return np.where(
        depan > lalu * (1 + ambang) + 1e-10, 2, np.where(depan < lalu * (1 - ambang) - 1e-10, 0, 1)
    )


def fitur(data, indeks, h):
    """Indeks i berarti waktu prediksi, energi terakhir yang tersedia berada di i-1."""
    t, e = cek_riwayat(data)
    i = np.asarray(indeks, dtype=int)
    if h not in range(1, 25) or i.min() < AWAL or i.max() > len(e):
        raise ValueError("Periksa horizon dan panjang riwayat.")
    total = np.r_[0.0, e.cumsum()]
    batas = t[0] + pd.to_timedelta(i, unit="h")

    def jumlah(j, k):
        return total[j] - total[j - k]

    # Semua rentang di bawah berakhir pada i atau sebelumnya (ujung kanan eksklusif).
    x = {f"wh_{k}j": jumlah(i, k) for k in [1, 3, 6, 12, 24, 48, 168]}
    x["sebelum"] = jumlah(i, h)
    x["sebelum_lagi"] = jumlah(i - h, h)
    x["kemarin"] = jumlah(i - 24 + h, h)
    mingguan = np.stack([jumlah(i - j * MINGGU + h, h) for j in range(1, 5)])
    x["pekan_lalu"] = mingguan[0]
    x["median_pekan"] = np.median(mingguan, axis=0)
    x["selisih_pekan"] = x["median_pekan"] - x["sebelum"]
    x["rasio_pekan"] = x["median_pekan"] / np.maximum(x["sebelum"], 1e-6)
    x["hari"] = batas.day_of_week
    x["jam"] = batas.hour
    x["hari_akhir"] = (batas + pd.Timedelta(hours=h - 1)).day_of_week
    return pd.DataFrame(x, index=batas)


def bagian(data, awal, akhir, h, langkah):
    # Hanya target yang berada utuh di dalam satu bagian waktu.
    i = np.arange(awal, akhir - h + 1, langkah)
    x = fitur(data, i, h)
    e = data.energi_wh.to_numpy(float)
    if akhir > len(e) or i[-1] + h > akhir:
        raise ValueError("Target melampaui periode.")
    y_wh = np.lib.stride_tricks.sliding_window_view(e, h)[i].sum(axis=1)
    return x, y_wh, tren(x.sebelum, y_wh)


def latih(nama, sampel):
    x, wh, y = sampel
    if nama == ACUAN[0]:
        return int(np.bincount(y, minlength=3).argmax())
    if nama == ACUAN[1]:
        return None
    if nama == MODEL[0]:
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=35, random_state=SEED).fit(x, y)
    if nama not in MODEL:
        raise ValueError(nama)
    reg = nama == MODEL[2]
    kelas = HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier
    return kelas(
        max_iter=90,
        learning_rate=0.08,
        max_leaf_nodes=12,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(x, wh if reg else y)


def putuskan(nama, model, x):
    if nama == ACUAN[0]:
        return np.full(len(x), model, dtype=int)
    if nama == ACUAN[1]:
        return tren(x.sebelum, x.median_pekan)
    if nama == MODEL[2]:
        return tren(x.sebelum, model.predict(x))
    return model.predict(x)


def nilai(y, p):
    recall = recall_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": len(y),
        "akurasi_pct": 100 * accuracy_score(y, p),
        "macro_f1_pct": 100 * f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0),
        **{f"recall_{nama.lower()}_pct": 100 * v for nama, v in zip(KELAS, recall)},
    }


def prakiraan(riwayat, model):
    """Memakai jam lengkap terakhir. Baris awal periode mendatang tidak diperlukan."""
    t, _ = cek_riwayat(riwayat)
    waktu = t[-1] + pd.Timedelta(hours=1)
    hasil = []
    for h, (nama, estimator) in sorted(model.items()):
        x = fitur(riwayat, [len(riwayat)], h)
        lalu = float(x.sebelum.iloc[0])
        kelas = putuskan(nama, estimator, x)[0]
        hasil.append(
            dict(
                mulai=waktu,
                sampai=waktu + pd.Timedelta(hours=h),
                jam=h,
                model=nama,
                sebelumnya_wh=lalu,
                batas_bawah_wh=(1 - TOLERANSI) * lalu,
                batas_atas_wh=(1 + TOLERANSI) * lalu,
                prediksi=KELAS[kelas],
            )
        )
    return pd.DataFrame(hasil)


def evaluasi(data, alternatif, horizon=HORIZON):
    """Pilih model pada validasi. Periode uji tidak ikut melatih model mana pun."""
    if len(data) != AKHIR or len(alternatif) != AWAL + AKHIR - BATAS_VALIDASI:
        raise ValueError("Perlu 156 minggu utama dan 30 minggu skenario perubahan.")
    hasil, audit, model = [], [], {}
    with threadpool_limits(limits=1):
        for h in horizon:
            if not 1 <= h <= 24:
                raise ValueError("Horizon harus 1–24 jam.")
            lat = bagian(data, AWAL, BATAS_LATIH, h, 1)
            val = bagian(data, BATAS_LATIH, BATAS_VALIDASI, h, h)
            skor = {}
            for nama in ACUAN + MODEL:
                p = putuskan(nama, latih(nama, lat), val[0])
                metrik = nilai(val[2], p)
                hasil.append(dict(jam=h, bagian="validasi", model=nama, **metrik))
                if nama in MODEL:
                    skor[nama] = (metrik["macro_f1_pct"], metrik["akurasi_pct"])
            pilihan = max(skor, key=skor.get)
            pengembangan = bagian(data, AWAL, BATAS_VALIDASI, h, 1)
            kumpulan = {n: latih(n, pengembangan) for n in (*ACUAN, pilihan)}
            model[h] = (pilihan, kumpulan[pilihan])
            for label, (x, wh, y) in [
                ("uji", bagian(data, BATAS_VALIDASI, AKHIR, h, h)),
                ("jadwal_berubah", bagian(alternatif, AWAL, len(alternatif), h, h)),
            ]:
                rincian = pd.DataFrame(
                    {
                        "bagian": label,
                        "jam": h,
                        "mulai": x.index,
                        "sebelumnya_wh": x.sebelum.to_numpy(),
                        "berikutnya_wh": wh,
                        "aktual": KELAS[y],
                        "model": pilihan,
                    }
                )
                for nama, estimator in kumpulan.items():
                    p = putuskan(nama, estimator, x)
                    hasil.append(dict(jam=h, bagian=label, model=nama, **nilai(y, p)))
                    kolom = (
                        "prediksi"
                        if nama == pilihan
                        else ("kelas_mayoritas" if nama == ACUAN[0] else "median_4_minggu")
                    )
                    rincian[kolom] = KELAS[p]
                audit.append(rincian)
        ramalan = prakiraan(data, model)
    tabel = pd.DataFrame(hasil)
    tabel["terpilih"] = [int(model[h][0] == nama) for h, nama in zip(tabel.jam, tabel.model)]
    return tabel, pd.concat(audit, ignore_index=True), ramalan, model


# Uji harian tambahan, hanya untuk prakiraan pada pukul 00.00.
HARIAN = ("RF tanpa kalender", "RF dengan kalender", "Median 4 minggu", "Median + kalender")


def fitur_harian(x, kalender=None):
    jam = x.index
    if not (jam.hour == 0).all():
        raise ValueError("Model harian hanya untuk prediksi pada pukul 00.00 WIB.")
    tabel = pd.DataFrame({"hari": jam.day_of_week, "wh_kemarin": x.sebelum}, index=jam)
    if kalender is not None:
        status = kalender.reindex(jam)
        if not status.isin([0, 1]).all():
            raise ValueError(
                "Isi kalender rencana tutup dengan 0 atau 1 pada setiap tanggal prediksi."
            )
        tabel["tutup_terjadwal"] = status
    return tabel


def latih_harian(d, kalender):
    x, _, y = bagian(d, AWAL, BATAS_VALIDASI, 24, 24)
    model = {}
    for nama, kal in zip(HARIAN[:2], (None, kalender)):
        rf = RandomForestClassifier(
            n_estimators=250, max_depth=7, min_samples_leaf=8, random_state=SEED, n_jobs=1
        )
        model[nama] = rf.fit(fitur_harian(x, kal), y)
    return model


def prediksi_harian(model, x, kalender, siaga_wh):
    jawaban = {}
    for nama, kal in zip(HARIAN[:2], (None, kalender)):
        jawaban[nama] = model[nama].predict(fitur_harian(x, kal))
    jawaban[HARIAN[2]] = tren(x.sebelum, x.median_pekan)
    terjadwal = kalender.reindex(x.index).eq(1)
    jawaban[HARIAN[3]] = tren(x.sebelum, np.where(terjadwal, siaga_wh, x.median_pekan))
    return jawaban


def periksa_harian(d, kal, awal, model, siaga_wh, asal):
    x, wh, y = bagian(d, awal, len(d), 24, 24)
    p = prediksi_harian(model, x, kal, siaga_wh)
    return pd.DataFrame(
        {
            "skenario": asal,
            "tanggal": x.index,
            "tutup": kal.reindex(x.index).to_numpy(),
            "sebelumnya_wh": x.sebelum.to_numpy(),
            "berikutnya_wh": wh,
            "aktual": KELAS[y],
            **{k: KELAS[v] for k, v in p.items()},
        }
    )


def ringkas_harian(audit):
    hasil = []
    for skenario, baris in audit.groupby("skenario", sort=False):
        y = pd.Categorical(baris.aktual, categories=KELAS).codes
        for nama in HARIAN:
            p = pd.Categorical(baris[nama], categories=KELAS).codes
            hasil.append(dict(skenario=skenario, model=nama, **nilai(y, p)))
    return pd.DataFrame(hasil)


def eksperimen_harian(d, kal, beda, kal_beda, seed=SEED, profil_daya=None):
    siaga = 24 * (profil_daya or profil())["kondisi"]["0_0"]["rata_mw"] / 1000
    mdl = latih_harian(d, kal)
    daftar = [
        periksa_harian(d, kal, BATAS_VALIDASI, mdl, siaga, "awal"),
        periksa_harian(beda, kal_beda, AWAL, mdl, siaga, "jadwal_berubah"),
    ]
    # Sepuluh ulangan independen untuk tiap skenario. Model tidak dilatih ulang.
    for geser in [False, True]:
        for k in range(10):
            nilai_seed = seed + 1000 + 100 * int(geser) + k
            data, kalender = simulasi(30, nilai_seed, geser, profil_daya)
            nama = "geser" if geser else "rutin"
            daftar.append(periksa_harian(data, kalender, AWAL, mdl, siaga, f"{nama}_{nilai_seed}"))
    audit = pd.concat(daftar, ignore_index=True)
    tabel = ringkas_harian(audit)
    for pola in ("rutin", "geser"):
        gabungan = audit[audit.skenario.str.startswith(pola + "_")].copy()
        gabungan["skenario"] = pola + "_gabungan"
        tabel = pd.concat([tabel, ringkas_harian(gabungan)], ignore_index=True)
    return tabel, audit, mdl


def prediksi_besok(model_harian, tanggal, energi_kemarin_wh, tutup=None):
    """Prakiraan pukul 00.00 WIB. Gunakan hanya rencana yang sudah diketahui."""
    t = pd.Timestamp(tanggal)
    if t != t.normalize() or t.tz is not None or pd.isna(t):
        raise ValueError("Masukkan tanggal lokal WIB pada awal hari.")
    e = float(energi_kemarin_wh)
    if not np.isfinite(e) or e < 0 or tutup not in (None, 0, 1):
        raise ValueError("Periksa Wh hari sebelumnya dan rencana tutup (0/1 atau None).")
    nama = HARIAN[int(tutup is not None)]
    x = pd.DataFrame({"sebelum": [e]}, index=[t])
    kal = None if tutup is None else pd.Series([int(tutup)], index=[t])
    kelas = model_harian[nama].predict(fitur_harian(x, kal))[0]
    return dict(
        mulai=t,
        sampai=t + pd.Timedelta(days=1),
        jam=24,
        model=nama,
        sebelumnya_wh=e,
        batas_bawah_wh=e * (1 - TOLERANSI),
        batas_atas_wh=e * (1 + TOLERANSI),
        prediksi=KELAS[kelas],
    )


def prediksi(riwayat, model, model_harian, tutup=None):
    """Untuk 24 jam mulai tengah malam, gunakan RF harian. Di jam lain gunakan model umum."""
    with threadpool_limits(limits=1):
        df = prakiraan(riwayat, model)
    t = df.mulai.iloc[0]
    if tutup is not None and (t.hour != 0 or 24 not in model):
        raise ValueError("Rencana tutup hanya berlaku untuk horizon 24 jam mulai 00.00.")
    if t.hour == 0 and 24 in model:
        besok = prediksi_besok(model_harian, t, riwayat.energi_wh.iloc[-24:].sum(), tutup)
        df.loc[df.jam.eq(24), :] = pd.DataFrame([besok])[df.columns].to_numpy()
    return df


def jalankan(seed=SEED, horizon=HORIZON, profil_daya=None):
    d, kal = simulasi(seed=seed, profil_daya=profil_daya)
    beda, kal_beda = simulasi(30, seed + 1, geser=True, profil_daya=profil_daya)
    umum, audit_umum, _, model = evaluasi(d, beda, horizon)
    harian, audit, model_harian = eksperimen_harian(d, kal, beda, kal_beda, seed, profil_daya)
    ramalan = prediksi(d, model, model_harian)
    return dict(
        meter=d,
        kalender=kal,
        umum=umum,
        harian=harian,
        audit_harian=audit,
        audit_umum=audit_umum,
        ramalan=ramalan,
        model=model,
        model_harian=model_harian,
    )


def data_ekspor(hasil):
    d = hasil["meter"].copy()
    d["tutup_terjadwal"] = d.waktu_mulai.dt.normalize().map(hasil["kalender"])
    d["periode"] = np.select(
        [d.index < AWAL, d.index < BATAS_LATIH, d.index < BATAS_VALIDASI],
        ["riwayat", "latih", "validasi"],
        default="uji",
    )
    return d


def simpan(hasil, folder, seed, profil_daya, ekspor_csv=True):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if ekspor_csv:
        data_ekspor(hasil).to_csv(folder / "simulasi_energi_per_jam.csv", index=False)
    isi = {
        "keterangan": "Pengujian simulasi. Waktu lokal WIB. Satuan Wh per interval.",
        "seed": seed,
        "ambang": TOLERANSI,
        "kalibrasi": profil_daya,
        "prediksi_contoh": "Regresi atau klasifikasi per horizon. RF untuk pukul 00.00 pada horizon 24 jam.",
    }
    for k in ["umum", "harian", "ramalan", "audit_harian"]:
        isi[k] = json.loads(
            hasil[k].to_json(orient="records", date_format="iso", double_precision=8)
        )
    (folder / "laporan.json").write_text(
        json.dumps(isi, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jam", nargs="+", type=int, choices=range(1, 25), default=list(HORIZON))
    parser.add_argument(
        "--kalibrasi", type=Path, help="CSV rekaman_energi.csv dengan penanda subset_701"
    )
    parser.add_argument("--output", type=Path, default=Path("hasil"))
    parser.add_argument(
        "--riwayat", type=Path, help="CSV berisi waktu_mulai dan energi_wh untuk prediksi"
    )
    parser.add_argument(
        "--tutup", type=int, choices=[0, 1], help="Rencana tutup besok. Hapus jika belum diketahui."
    )
    args = parser.parse_args()
    if args.tutup is not None and args.riwayat is None:
        parser.error("--tutup memerlukan --riwayat.")
    if (
        args.riwayat
        and args.riwayat.resolve() == (args.output / "simulasi_energi_per_jam.csv").resolve()
    ):
        parser.error("Pilih folder --output yang berbeda dari file masukan.")
    p = kalibrasi(args.kalibrasi) if args.kalibrasi else profil()
    hasil = jalankan(args.seed, tuple(sorted(set(args.jam))), p)
    if args.riwayat:
        d = pd.read_csv(args.riwayat)
        hasil["ramalan"] = prediksi(d, hasil["model"], hasil["model_harian"], args.tutup)
    simpan(hasil, args.output, args.seed, p)
    print("Uji simulasi harian pukul 00.00 WIB. Skor ini belum divalidasi pada hari nyata.")
    harian = hasil["harian"]
    print(harian[harian.skenario.str.endswith("gabungan")].round(2).to_string(index=False))
    print("Prediksi dari riwayat masukan" if args.riwayat else "Contoh prediksi akhir simulasi")
    print(hasil["ramalan"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
