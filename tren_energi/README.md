# Prediksi tren energi untuk Green Building

Buka **Prediksi_Tren_Energi_24_Jam.ipynb** di Colab atau Jupyter lalu pilih **Run all**. Notebook memuat kode dan profil daya sehingga bisa dijalankan sendiri. Bagian 5 menerima contoh konsumsi hari sebelumnya dan tanggal tujuan.

Paket menghasilkan klasifikasi **Turun**, **Stabil**, atau **Naik**. Prediksi ini berlaku untuk jalur ukur INA219 pada prototipe. Seluruh riwayat berjam-jam dan skor pengujian di sini berasal dari simulasi.

## Cara membaca hasil

Bandingkan total energi untuk H jam mendatang dengan total H jam tepat sebelumnya. Jika perubahan berada di antara −10% dan +10% termasuk kedua batasnya, kelasnya stabil. Angka di luar batas tersebut masuk kelas turun atau naik. Pada 0 Wh sebelumnya, 0 Wh berikutnya tetap stabil dan konsumsi positif berarti naik. Ambang 10% merupakan asumsi penelitian yang dapat ditinjau ulang sebelum eksperimen baru.

Prakiraan harian dibuat pada pukul 00.00 WIB. Jika kemarin menghabiskan 20 Wh, batas stabil hari ini adalah 18–22 Wh. Model menghasilkan kelas arah, tanpa menjanjikan besaran Wh tertentu.

| Pola pada uji tambahan | Metode | Akurasi | Macro-F1 |
|---|---|---:|---:|
| Rutin | Median empat minggu | 70,60% | 67,01% |
| Rutin | Random Forest tanpa jadwal tutup | 72,91% | 69,52% |
| Rutin | Median dengan jadwal tutup | 73,08% | 69,40% |
| Rutin | Random Forest dengan jadwal tutup | **75,82%** | **73,57%** |
| Berubah | Median empat minggu | 64,07% | 59,15% |
| Berubah | Random Forest tanpa jadwal tutup | 67,69% | 62,19% |
| Berubah | Median dengan jadwal tutup | 69,67% | 64,97% |
| Berubah | Random Forest dengan jadwal tutup | **71,98%** | **67,17%** |

Setiap pola diuji pada 10 rangkaian simulasi baru, masing-masing 182 hari penilaian setelah riwayat awal 28 hari. Rangkaian dengan jadwal rutin menggunakan seed 1042–1051, sedangkan jadwal berubah menggunakan 1142–1151. Model tidak dilatih ulang pada rangkaian tersebut. Angka utama dihitung dari 1.820 prediksi per pola. Akurasi dengan kalender mencapai minimal 70% pada 9 dari 10 ulangan rutin dan 8 dari 10 ulangan berubah. Saat pola berubah, hanya 38,96% hari stabil yang dikenali dengan benar oleh model dengan kalender.

Rencana tutup harus diketahui sebelum prediksi. Gunakan versi tanpa kalender jika tidak ada informasi tersebut. Hari Sabtu dan Minggu tetap dapat menerima pengunjung. Status buka berarti tidak dijadwalkan tutup dan tidak menjamin kedatangan orang.

## Asal dan batas data

- Profil daya di `kalibrasi.json` memakai statistik 701 rekaman bertanda `subset_701=1` dari `rekaman_energi.csv` hasil pengujian alat pada 8 Desember 2026. SHA-256 sumber tersimpan di JSON. Daya dibagi menurut status lampu dan persentase perintah kipas. Hubungan ini tidak mengisolasi daya kipas.
- Sensor tidak menyediakan satu hari penuh untuk menguji perilaku harian. Nilai 0–5 orang, waktu kunjungan, perubahan suhu dan jadwal merupakan skenario ruang kerja fiktif. Tanggal simulasi hanya indeks waktu lokal.
- Generator mengambil sampel aktivitas setiap 5 menit dengan aturan suhu 28 °C dan keramaian 3 orang. Daya pada tiap kondisi mengikuti distribusi normal yang dibatasi nilai minimum dan maksimum terukur. Energi setiap jam adalah jumlah daya dalam watt dikalikan 5/60 jam untuk 12 interval.
- Skenario perubahan menggeser kedatangan 1,5 jam lebih lambat, mengubah peluang kehadiran menurut hari dan menaikkan peluang penutupan dari 5% ke 10%. Percobaan ini menguji sensitivitas terhadap jadwal. Tidak ada pengukuran penghematan biaya maupun validasi kinerja gedung nyata.

## Metode

1. Simulasikan 156 minggu atau 26.208 jam. Gunakan 4 minggu awal sebagai riwayat, 100 untuk latih, 26 untuk validasi, dan 26 untuk uji awal. CSV utama hanya memuat rangkaian ini. Ulangan tambahan dapat dihasilkan kembali dari kode.
2. Untuk horizon 1, 3, 6, 12 dan 24 jam, bandingkan pohon keputusan, gradient boosting klasifikasi dan gradient boosting regresi yang dikonversi ke kelas tren. Fitur terbatas pada energi yang sudah tercatat serta hari dan jam kalender. Pilih model dari Macro-F1 validasi dan latih kembali pada keseluruhan periode pengembangan. Target latih tidak menyeberang ke periode penilaian. Setiap periode uji memakai interval target yang tidak saling tumpang tindih.
3. Model umum 24 jam memperoleh 65,93% pada uji awal. Setelah melihat hasil awal itu kami mengembangkan model khusus 00.00. Random Forest harian memakai hari dalam minggu dan konsumsi kemarin, dengan pilihan informasi penutupan. Pelatihan memakai 882 hari dari periode pengembangan. Untuk menilai model khusus ini, gunakan hasil rangkaian baru di atas. Jangan menganggap hasil pukul 00.00 berlaku untuk waktu mulai lainnya.
4. Pembanding median mengambil konsumsi pada jam dan hari yang sama dalam empat minggu sebelumnya. Jika kalender tersedia, pembanding memperkirakan konsumsi siaga pada hari yang dijadwalkan tutup. Semua label dihitung dari konsumsi periode mendatang hanya saat melatih atau mengevaluasi model.

## Penggunaan Python

Gunakan Python 3.12 dalam lingkungan tersendiri. Di folder paket jalankan

```sh
python -m pip install -r requirements.txt
python tren_energi.py --output hasil
python -m unittest test_tren_energi
```

Perintah kedua menghasilkan CSV simulasi dan laporan evaluasi JSON. Berkas dengan nama yang sama di folder tujuan akan ditulis ulang. Gunakan `--seed` untuk mengulang dengan variasi lain, atau `--jam 1 6 12 24` untuk menentukan horizon model umum. Model khusus harian tetap dievaluasi. Notebook juga menampilkan perbandingan hasil dalam grafik.

Untuk memakai riwayat satuan Wh per jam, gunakan dua kolom `waktu_mulai` dan `energi_wh` dengan minimal 672 jam penuh berurutan dalam WIB. Nilai Wh adalah konsumsi pada jam tersebut. Jika sumber berupa penghitung kumulatif, hitung selisih pada batas jam lebih dulu. Jangan mengisi jeda dengan nol. Riwayat masukan dipakai untuk prediksi saja. Model tetap dilatih pada simulasi.

```sh
python tren_energi.py --riwayat hasil/simulasi_energi_per_jam.csv --tutup 0 --output contoh_buka
```

Hilangkan `--tutup` jika belum diketahui. Pilih 0 untuk buka dan 1 untuk tutup. Opsi ini hanya berlaku saat prakiraan dimulai pukul 00.00 dan horizon 24 jam dipilih. Di waktu lain, 24 jam memakai model umum. Untuk mengulang kalibrasi, berikan `--kalibrasi` diikuti lokasi `rekaman_energi.csv` yang memiliki kolom `subset_701`, `lamp_on`, `fan_speed` dan `power_mw`.

## Isi hasil

- `hasil/simulasi_energi_per_jam.csv` memuat awal jam WIB, Wh per jam, ringkasan pengunjung, suhu, lampu, kipas, sumber simulasi, kalender dan periode data. Data pada baris waktu t baru lengkap satu jam kemudian.
- `hasil/laporan.json` memuat metrik umum, metrik harian, prediksi contoh, dan perbandingan prediksi harian dengan label simulasi pada setiap tanggal. Gunakan kolom skenario bersama tanggal karena tanggal kalender dapat berulang antarsimulasi.
