import os
import sqlite3
import time

VARSAYILAN_YOL = os.path.join("sonuclar", "arsiv_sql", "arsiv.sqlite")


class SQLArsiv:

    def __init__(self, yol=VARSAYILAN_YOL):
        self.yol = yol
        self.calisiyor = False
        self.hata = ""
        try:
            klasor = os.path.dirname(yol)
            if klasor:
                os.makedirs(klasor, exist_ok=True)
            self.db = sqlite3.connect(yol)
            self.db.execute("""CREATE TABLE IF NOT EXISTS mesaj (
                                   sohbet TEXT NOT NULL, no INTEGER NOT NULL,
                                   tarih TEXT, konusmaci TEXT, metin TEXT, arsiv_metni TEXT,
                                   PRIMARY KEY (sohbet, no))""")
            self.db.commit()
            self.calisiyor = True
        except (sqlite3.Error, OSError) as e:
            self.hata = f"{type(e).__name__}: {e}"
            print(
                f"  UYARI (SQL): arşiv veritabanı açılamadı ({self.hata}); metin bellekte tutulacak.",
                flush=True,
            )

    def yaz(self, sohbet, tarihler, konusmacilar, metinler, arsiv_metinleri):
        t = time.perf_counter()
        satirlar = [
            (str(sohbet), i, str(ta), str(k), str(m), str(a))
            for i, (ta, k, m, a) in enumerate(zip(tarihler, konusmacilar, metinler, arsiv_metinleri))
        ]
        with self.db:
            self.db.execute("DELETE FROM mesaj WHERE sohbet = ?", (str(sohbet),))
            self.db.executemany("INSERT INTO mesaj VALUES (?, ?, ?, ?, ?, ?)", satirlar)
        return (time.perf_counter() - t) * 1e3

    def hepsini_oku(self, sohbet, alan="arsiv_metni"):
        assert alan in ("arsiv_metni", "metin", "tarih", "konusmaci")
        r = self.db.execute(
            f"SELECT {alan} FROM mesaj WHERE sohbet = ? ORDER BY no", (str(sohbet),)
        ).fetchall()
        return [x[0] for x in r]

    def oku(self, sohbet, nolar):
        t = time.perf_counter()
        nolar = sorted({int(n) for n in nolar})
        sonuc = {}
        for i in range(0, len(nolar), 500):
            parca = nolar[i : i + 500]
            soru = ",".join("?" * len(parca))
            for no, tarih, metin in self.db.execute(
                f"SELECT no, tarih, metin FROM mesaj WHERE sohbet = ? AND no IN ({soru})",
                [str(sohbet), *parca],
            ):
                sonuc[no] = (tarih, metin)
        return sonuc, (time.perf_counter() - t) * 1e3

    def boyut_kb(self):
        try:
            return os.path.getsize(self.yol) / 1024
        except OSError:
            return float("nan")


def kur_ve_dogrula(sql, sohbet, tarihler, konusmacilar, metinler, arsiv_metinleri):
    bilgi = dict(
        sql=False, ayni=None, sql_yazma_ms=float("nan"), sql_okuma_ms=float("nan"), sql_boyut_kb=float("nan")
    )
    bellek = list(arsiv_metinleri)
    if sql is None or not sql.calisiyor:
        return bellek, bilgi
    try:
        bilgi["sql_yazma_ms"] = sql.yaz(sohbet, tarihler, konusmacilar, metinler, bellek)
        t = time.perf_counter()
        diskten = sql.hepsini_oku(sohbet)
        bilgi["sql_okuma_ms"] = (time.perf_counter() - t) * 1e3
        bilgi["sql_boyut_kb"] = sql.boyut_kb()
        ayni = diskten == bellek and sql.hepsini_oku(sohbet, "metin") == [str(m) for m in metinler]
        bilgi["ayni"] = bool(ayni)
        if ayni:
            bilgi["sql"] = True
            return diskten, bilgi
        print(
            f"  !!!!! UYARI (SQL): {sohbet} için diskten okunan arşiv bellektekinden FARKLI; "
            f"bellekteki metin kullanıldı (sonuç dosyasında sql_ayni=False).",
            flush=True,
        )
        return bellek, bilgi
    except (sqlite3.Error, OSError, ValueError, TypeError) as e:
        print(
            f"  UYARI (SQL): {sohbet} arşivi diske yazılamadı ({type(e).__name__}: {e}); bellek kullanıldı.",
            flush=True,
        )
        return bellek, bilgi


if __name__ == "__main__":
    import tempfile

    yol = os.path.join(tempfile.mkdtemp(), "deneme.sqlite")
    s = SQLArsiv(yol)
    metin = ["Merhaba!", "Caroline'ın köpeği \"Max\" 🐶", "", "a || b; DROP TABLE mesaj; --"]
    cok = [f"[8 May 2023] {m}" for m in metin]
    kullan, b = kur_ve_dogrula(s, "conv-x", ["8 May 2023"] * 4, ["A", "B", "A", "B"], metin, cok)
    assert kullan == cok and b["sql"] and b["ayni"], b
    oku, ms = s.oku("conv-x", [3, 1, 1])
    assert oku == {1: ("8 May 2023", metin[1]), 3: ("8 May 2023", metin[3])}, oku
    kullan2, b2 = kur_ve_dogrula(None, "conv-x", [], [], [], cok)
    assert kullan2 == cok and b2["sql"] is False
    print(
        "arsiv_sql kendi sınaması geçti:",
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in b.items()},
        f"okuma {ms:.2f} ms",
    )
