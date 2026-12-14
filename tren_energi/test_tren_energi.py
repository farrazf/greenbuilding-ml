"""Pemeriksaan khusus prediksi energi dan batas informasi waktu."""

import unittest
import numpy as np
import pandas as pd
import tren_energi as tr


class TestTren(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.kalender = tr.simulasi()
        cls.model = tr.latih_harian(cls.data, cls.kalender)

    def test_label(self):
        np.testing.assert_array_equal(
            tr.tren([10, 10, 10, 10, 0, 0], [8.99, 9, 11, 11.01, 0, 1]), [0, 1, 1, 2, 1, 2]
        )

    def test_fitur_kausal(self):
        # Mengubah seluruh masa depan tidak boleh mengubah fitur prakiraan.
        i = tr.BATAS_VALIDASI
        sejarah = self.data.iloc[:i].copy()
        diganti = self.data.copy()
        diganti.loc[i:, "energi_wh"] = 9999.0
        for h in [1, 3, 6, 12, 24]:
            pd.testing.assert_frame_equal(tr.fitur(sejarah, [i], h), tr.fitur(diganti, [i], h))

    def test_periode(self):
        for h in [1, 3, 6, 12, 24]:
            x, _, _ = tr.bagian(self.data, tr.AWAL, tr.BATAS_LATIH, h, 1)
            v, _, _ = tr.bagian(self.data, tr.BATAS_LATIH, tr.BATAS_VALIDASI, h, h)
            u, tujuan, _ = tr.bagian(self.data, tr.BATAS_VALIDASI, tr.AKHIR, h, h)
            delta = pd.Timedelta(hours=h)
            self.assertLessEqual(x.index[-1] + delta, v.index[0])
            self.assertLessEqual(v.index[-1] + delta, u.index[0])
            self.assertTrue((u.index[1:] - u.index[:-1] >= delta).all())
            i = tr.BATAS_VALIDASI
            self.assertAlmostEqual(tujuan[0], self.data.energi_wh.iloc[i : i + h].sum())
            self.assertAlmostEqual(u.sebelum.iloc[0], self.data.energi_wh.iloc[i - h : i].sum())

    def test_masukan(self):
        d = self.data.iloc[:800].copy()
        for rusak in [d.iloc[:-200], d.drop(index=750), d.iloc[::-1], d.assign(energi_wh=-1)]:
            with self.assertRaises(ValueError):
                tr.cek_riwayat(rusak)
        with self.assertRaises(ValueError):
            tr.fitur(self.data, [tr.AWAL], 25)
        self.assertEqual(set(self.data.sumber), {"simulasi"})
        self.assertTrue(self.data.orang_maks.between(0, 5).all())

    def test_prediksi_harian(self):
        i = tr.BATAS_VALIDASI
        x = tr.fitur(self.data, [i], 24)
        t = x.index[0]
        for flag in (None, 0, 1):
            p = tr.prediksi_besok(self.model, t, x.sebelum.iloc[0], flag)
            self.assertIn(p["prediksi"], tr.KELAS)
            self.assertEqual(p["model"], tr.HARIAN[int(flag is not None)])
            kal = None if flag is None else pd.Series([flag], index=[t])
            z = tr.fitur_harian(x, kal)
            self.assertEqual(
                set(z.columns),
                {"hari", "wh_kemarin"} | ({"tutup_terjadwal"} if flag is not None else set()),
            )
        with self.assertRaises(ValueError):
            tr.prediksi_besok(self.model, t, -2, 0)
        with self.assertRaises(ValueError):
            tr.fitur_harian(x, self.kalender.drop(t))


if __name__ == "__main__":
    unittest.main()
