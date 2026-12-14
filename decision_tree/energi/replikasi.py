# %% Persiapan eksperimen
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

folder = Path("data/harian")
hasil = Path("hasil")
hasil.mkdir(exist_ok=True)
def baca(nama):
    d = pd.read_csv(folder / (nama + "_24jam.csv"), parse_dates=["tanggal"])
    assert not d.duplicated(["skenario","tanggal"]).any()
    assert d.tutup_terjadwal.isin([0,1]).all()
    return d.sort_values(["skenario","tanggal"]).reset_index(drop=True)

def riwayat(d):
    d = d.sort_values("tanggal").reset_index(drop=True).copy()
    assert d.tanggal.diff().dropna().eq(pd.Timedelta(days=1)).all()
    s = d.wh_kemarin
    assert np.allclose(s.iloc[1:],d.wh_aktual_target.iloc[:-1])
    d["wh_pekan_lalu"] = s.shift(6)
    d["rerata_3hari"] = s.rolling(3).mean()
    d["rerata_7hari"] = s.rolling(7).mean()
    d["selisih_harian"] = s.diff()
    return d.iloc[6:].reset_index(drop=True)

def independen(nama):
    return pd.concat([riwayat(d) for _,d in baca(nama).groupby("skenario")],ignore_index=True)

rangkaian = riwayat(pd.concat([baca(n).assign(bagian=n) for n in ("latih","validasi","uji_awal")]))
latih = rangkaian[rangkaian.bagian != "uji_awal"].copy()
uji = {"Utama":rangkaian[rangkaian.bagian=="uji_awal"].copy(),
       "Jadwal berubah":independen("uji_pergeseran_awal"),
       "Tambahan":independen("uji_tambahan")}
assert latih.tanggal.max() < uji["Utama"].tanggal.min()
print("Hari pelatihan ulang", len(latih), "• hari uji", {k:len(d) for k,d in uji.items()})
print("Versi scikit-learn",sklearn.__version__)
# %% Dua pohon terpilih
fr = ["hari","wh_kemarin","tutup_terjadwal"]
fc = fr + ["wh_pekan_lalu","rerata_3hari","rerata_7hari","selisih_harian"]
reg = DecisionTreeRegressor(criterion="absolute_error", max_depth=5, min_samples_leaf=2,
                            min_samples_split=2, ccp_alpha=.005, random_state=42)
clf = DecisionTreeClassifier(criterion="entropy", max_depth=7, min_samples_leaf=2,
                             min_samples_split=20, ccp_alpha=.006, class_weight="balanced", random_state=42)
reg.fit(latih[fr], latih.wh_aktual_target)
clf.fit(latih[fc], latih.target_tren)
print("Simpul pohon konsumsi",reg.tree_.node_count,"• simpul pohon tren",clf.tree_.node_count)
# %% Evaluasi per skenario
skor, prediksi = [], []
for nama,d in uji.items():
    w, t = reg.predict(d[fr]), clf.predict(d[fc])
    skor.append(dict(skenario=nama,hari=len(d),mae_wh=mean_absolute_error(d.wh_aktual_target,w),
                     benar=int((d.target_tren==t).sum()),akurasi_persen=100*accuracy_score(d.target_tren,t),
                     macro_f1=f1_score(d.target_tren,t,average="macro")))
    prediksi.append(d[["skenario","tanggal","wh_kemarin","tutup_terjadwal","wh_aktual_target","target_tren"]]
                    .assign(kelompok=nama,prediksi_wh=w,prediksi_tren=t))
rekap = pd.DataFrame(skor)
print(rekap.round(4).to_string(index=False))
rekap.to_csv(hasil/"skor.csv",index=False,float_format="%.6f")
pd.concat(prediksi).to_csv(hasil/"prediksi_harian.csv",index=False)
# %% Contoh untuk dua kondisi jadwal
def coba(tanggal, tujuh_wh, tutup):
    v = np.asarray(tujuh_wh,dtype=float)
    if v.shape!=(7,) or not np.isfinite(v).all() or min(v)<0 or tutup not in (0,1):
        raise ValueError("Gunakan tujuh nilai energi harian nonnegatif dan jadwal 0 atau 1.")
    x = pd.DataFrame([[pd.Timestamp(tanggal).dayofweek,v[-1],tutup,v[0],v[-3:].mean(),
                       v.mean(),v[-1]-v[-2]]],columns=fc)
    return round(float(reg.predict(x[fr])[0]),3), str(clf.predict(x)[0])

for tutup in (0,1):
    print("Tutup" if tutup else "Buka", coba("2026-12-14",[25,24,26,23,21,12,5.2],tutup))
# %% Simpan struktur yang bisa dibaca tanpa menjalankan kode
for nama,model,fitur in [("konsumsi",reg,fr),("tren",clf,fc)]:
    opsi = {"class_names":list(clf.classes_)} if model is clf else {}
    struktur = export_text(model,feature_names=fitur,decimals=6,**opsi)
    (hasil/(nama+".txt")).write_text(struktur,encoding="utf-8")
(hasil/"parameter.json").write_text(json.dumps({
    "scikit_learn":sklearn.__version__,"fitur_wh":fr,"fitur_tren":fc,
    "regresi":reg.get_params(),"klasifikasi":clf.get_params()
},indent=2),encoding="utf-8")
print("Skor, prediksi, parameter dan struktur pohon tersedia di folder hasil.")
