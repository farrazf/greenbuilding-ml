# Decision Tree untuk energi dan lintasan pintu

**Gian · Green Building Tim 03**

| Notebook | Isi |
|---|---|
| [Replikasi energi 24 jam](energi/Replikasi_24_Jam.ipynb) | Melatih dua pohon dengan parameter terpilih dan menguji tiga skenario |
| [Eksperimen energi lengkap](energi/Energi.ipynb) | Membentuk fitur, membandingkan parameter, memangkas pohon, dan mengevaluasi hasil |
| [Lintasan pintu](lintasan/kejadian.ipynb) | Mengklasifikasikan lintasan yang sudah selesai dengan validasi per sesi |

## Menjalankan notebook

Gunakan Python 3.12 dan lingkungan virtual terpisah dari eksperimen Random Forest. Dari folder `decision_tree`, jalankan perintah berikut.

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Jalankan sel secara berurutan dari folder masing-masing notebook. Semua data masukan tersedia di repositori. Untuk menjalankan dua eksperimen dengan parameter akhir dari terminal, gunakan perintah berikut dari folder `decision_tree`.

```sh
cd energi
python replikasi.py
cd ../lintasan
python kejadian.py
```

## Energi selama satu hari

Pohon regresi memperkirakan Wh dari hari dalam minggu, konsumsi kemarin, dan jadwal tutup. Pohon klasifikasi memprediksi **Turun**, **Stabil**, atau **Naik**. Empat fitur tambahannya adalah konsumsi sepekan lalu, rata-rata tiga dan tujuh hari, serta selisih konsumsi dua hari terakhir. Batas Stabil adalah ±10% terhadap kemarin.

Kedua pohon dilatih pada 876 hari simulasi setelah membentuk riwayat. Pada setiap tanggal uji, model hanya menggunakan riwayat hingga hari sebelumnya dan jadwal yang sudah diketahui. Setiap rangkaian baru memakai enam baris awal untuk melengkapi riwayat tujuh hari.

| Skenario | Hari uji | MAE konsumsi | Tren benar | Akurasi tren | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Utama | 182 | 3,60 Wh | 135 | 74,18% | 0,7341 |
| Jadwal berubah | 176 | 3,77 Wh | 117 | 66,48% | 0,6448 |
| Tambahan | 3.520 | 3,52 Wh | 2.537 | 72,07% | 0,7002 |

[Skor replikasi](energi/skor.csv) berasal dari simulasi. Skenario uji sudah diperiksa selama eksplorasi. Akurasi pada data lapangan masih perlu diukur. Langkah 08 di notebook lengkap mengekspor model awal. Langkah 39–44 dan notebook replikasi memuat model akhir. Bagian 4 pada notebook replikasi menunjukkan pengaruh perubahan jadwal untuk riwayat energi yang sama.

## Lintasan pintu

[Data ringkas](lintasan/data/fitur_lintasan.csv) memuat empat jarak bertanda terhadap garis pintu dalam mm, yaitu jarak awal, akhir, minimum, dan maksimum. Jarak positif menunjukkan sisi dalam. Kode grup mengelompokkan lintasan dari sesi yang sama. Nomor sesi asli, identitas lintasan, waktu, dan koordinat mentah tidak disertakan.

Pada setiap putaran, satu dari 15 sesi dipakai sebagai data uji dan sisanya untuk pelatihan. **50 dari 54 lintasan** sesuai dengan label radar (92,59%, Macro F1 0,9143). Label menunjukkan masuk, keluar, atau tidak ada penyeberangan yang tercatat. Hasil ini mengukur kecocokan dengan radar dan belum divalidasi terhadap pengamatan manusia. Karena jarak akhir termasuk fitur, klasifikasi dilakukan setelah lintasan selesai.
