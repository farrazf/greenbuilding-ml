# Pertukaran data antara model dan website

Pada alat, `GET /api/prediksi` memuat `prediksi.tren_energi` dari RF harian tanpa kalender dan `prediksi.energi_aktual` dari integrasi daya. Contoh berikut dipakai untuk pengembangan dan emulator. File `contoh_prediksi.json` berisi empat pasangan masukan dan keluaran. Tiga hasil prediksi dihitung dengan model dari paket. Contoh keempat menunjukkan penanganan data kosong.

## Kapan prediksi dibuat

Pada 00.00 WIB di awal tanggal T, gunakan konsumsi lengkap dari 00.00 WIB T-1 sampai tepat sebelum 00.00 WIB T. Prediksi berlaku sampai tepat sebelum 00.00 WIB T+1. Tampilkan waktu berlaku agar pengguna tidak mengira hasil terus bergeser setiap jam. Jika dibuka siang hari, tulis **Tren hari ini dibanding kemarin**.

## Masukan

| Kolom | Syarat |
|---|---|
| tanggal | Awal hari target dalam WIB, format YYYY-MM-DD. Model menghitung hari dalam minggu dari tanggal. |
| wh_kemarin | Energi selama hari sebelumnya dalam Wh, terhingga dan tidak negatif. Nilai null jika cakupan kurang. |
| tutup_terjadwal | 0 jika ada rencana buka, 1 jika tutup, null jika belum diketahui. Pakai rencana yang tersedia saat prediksi dibuat. |
| jam_lengkap | Jumlah interval per jam yang lolos pemeriksaan. Pastikan 24 jam berurutan, unik dan mencakup tepat hari sebelumnya. |

Jangan menjumlahkan pembacaan meter kumulatif. Gunakan selisih dua batas waktu jika meter tidak direset, tidak berputar balik dan batasnya tersedia. Alternatifnya integrasikan daya pada selang waktu yang tercakup. Cek jeda sensor, data ganda, reset dan zona waktu di backend. Jangan mengisi celah dengan nol. Contoh JSON mengasumsikan validasi tersebut sudah dilakukan.

## Keluaran dan teks kartu

- `status=ok` berarti masukan cukup. Tampilkan `prediksi` dan `sebelumnya_wh`, zona waktu, tanggal berlaku serta penanda **Simulasi** untuk contoh. Backend alat memakai `mode=lapangan` serta mengirim status terpisah ketika data belum cukup. `model` memberi tahu apakah jadwal digunakan. `horizon_jam` selalu 24 pada alur ini.
- `mulai` inklusif, `sampai_eksklusif` eksklusif. Kirim waktu dengan offset +07:00. Konversikan ke WIB dan lepas zona waktu hanya sebelum memanggil fungsi Python `prediksi_besok` yang menerima waktu lokal.
- `batas_bawah_wh` dan `batas_atas_wh` adalah batas kelas Stabil, bukan interval kepercayaan atau rentang prakiraan.
- `status=riwayat_belum_lengkap` berarti `prediksi=null`. Jika backend lokal menyediakan `prediksi.simulasi_energi` untuk hari yang sama dengan `mode=simulasi` dan `horizon_jam=24`, tampilkan kelas contoh `lampu_jam=12` dari `skenario` dengan label **Simulasi**. Jika contoh tidak valid, tampilkan status menunggu. Dahulukan hasil lapangan yang lengkap. Jangan simpan kelas contoh sebagai hasil alat.
- Dengan 20 Wh kemarin pada Senin contoh, model menghasilkan Naik jika buka dan Turun jika tutup. Jika jadwal belum diketahui, model dua fitur menghasilkan Naik. Hasil bisa berbeda untuk hari atau energi lain.

## Sumber simulasi

Buka `tren_energi/Prediksi_Tren_Energi_24_Jam.ipynb` untuk menjalankan ulang simulasi. File `contoh_prediksi.json` berisi ilustrasi yang dapat digunakan saat mengembangkan tampilan. File ini tidak secara otomatis dikirim ke Firebase.

Untuk audit, simpan waktu pembuatan, versi model, jadwal yang berlaku, Wh sebelumnya dan prediksi sebelum hasil diketahui. Setelah hari selesai, hitung label dari Wh terukur dan catat ketersediaan data. Pisahkan hasil lapangan dari simulasi. Jangan menampilkan akurasi rata-rata sebagai peluang benar per kartu, perkiraan tagihan atau persentase penghematan.
