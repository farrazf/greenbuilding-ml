# Green Building Tim 03 · Model energi dan kipas

[Notebook energi](tren_energi/Prediksi_Tren_Energi_24_Jam.ipynb) membandingkan prediksi tren konsumsi untuk beberapa horizon. [Dashboard](https://github.com/farrazf/greenbuilding-web) memakai Random Forest harian tanpa jadwal penutupan dan model kecepatan kipas.

| Model | Masukan | Keluaran |
|---|---|---|
| Energi 24 jam | Hari dalam minggu dan Wh hari sebelumnya | Turun, Stabil, Naik |
| Kipas | Suhu dan jumlah orang | 0%, 40%, 70%, 100% |

Untuk energi harian, batas Stabil adalah ±10% dari konsumsi hari sebelumnya. Data energi berasal dari simulasi yang memakai profil daya INA219 pada jalur lampu. Hasil evaluasi simulasi belum mengukur akurasi lapangan. Lihat [metode dan hasil](tren_energi/README.md) serta [format data](kontrak.md).

## Decision Tree karya Gian

[Notebook dan data Decision Tree](decision_tree/README.md) mencakup regresi konsumsi, klasifikasi tren harian, dan klasifikasi lintasan pintu. Gunakan lingkungan Python terpisah karena versi scikit-learn berbeda dari eksperimen Random Forest.

- [Replikasi energi 24 jam](decision_tree/energi/Replikasi_24_Jam.ipynb) menghasilkan MAE 3,60 Wh per hari dan akurasi tren 74,18% pada 182 hari simulasi utama.
- [Eksperimen energi lengkap](decision_tree/energi/Energi.ipynb) membandingkan fitur dan parameter dengan validasi berurutan.
- [Lintasan pintu](decision_tree/lintasan/kejadian.ipynb) mengevaluasi 54 lintasan dari 15 sesi terhadap label radar.

## Menjalankan eksperimen energi Random Forest

Gunakan Python 3.12 dalam lingkungan virtual. Jalankan perintah berikut dari direktori repositori.

```sh
python -m pip install -r tren_energi/requirements.txt
python tren_energi/tren_energi.py --output hasil
```

Notebook menyertakan profil kalibrasi. Skrip Python membacanya dari [kalibrasi.json](tren_energi/kalibrasi.json). Skrip [tren_langsung](tren_langsung/tren_langsung.py) merupakan eksperimen terpisah. Angka lima menit pada dashboard menunjukkan konsumsi yang sudah terukur.

## Ekspor model ke Node.js

`ekspor_demo.py` melatih ulang kedua model, memeriksa checksum data, lalu menyimpan pohon keputusan dalam JSON terkompresi. Langkah ini memerlukan dua arsip pelatihan yang disimpan terpisah. Data sensor mentah dan arsip internal tidak disertakan di sini.

```sh
python ekspor_demo.py GreenBuilding-Tim-ML.zip --energi GreenBuilding-RandomForest-Energi-24Jam.zip --output model-demo.json.gz
```

Versi yang digunakan dashboard tersedia di [backend/model-demo.json.gz](https://github.com/farrazf/greenbuilding-web/blob/main/backend/model-demo.json.gz). Menjalankan dashboard tidak memerlukan pelatihan ulang.
