# Green Building Tim 03 · Model energi dan kipas

[Notebook energi](tren_energi/Prediksi_Tren_Energi_24_Jam.ipynb) membandingkan prediksi tren konsumsi untuk beberapa horizon. [Dashboard](https://github.com/farrazf/greenbuilding-web) memakai Random Forest harian tanpa jadwal penutupan dan model kecepatan kipas.

| Model | Masukan | Keluaran |
|---|---|---|
| Energi 24 jam | Hari dalam minggu dan Wh hari sebelumnya | Turun, Stabil, Naik |
| Kipas | Suhu dan jumlah orang | 0%, 40%, 70%, 100% |

Untuk energi harian, batas Stabil adalah ±10% dari konsumsi hari sebelumnya. Data energi berasal dari simulasi yang memakai profil daya INA219 pada jalur lampu. Hasil evaluasi simulasi belum mengukur akurasi lapangan. Lihat [metode dan hasil](tren_energi/README.md) serta [format data](kontrak.md).

## Menjalankan eksperimen energi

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
