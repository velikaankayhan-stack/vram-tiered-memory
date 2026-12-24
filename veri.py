import os

ADAYLAR = [
    ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    ("mindchain/wikitext2", None),
    ("wikitext", "wikitext-2-raw-v1"),
]


def wikitext(dosya=None, en_az=100_000):
    if dosya and os.path.exists(dosya):
        with open(dosya, encoding="utf-8") as f:
            metin = f.read()
        print(f"metin : {dosya} ({len(metin):,} karakter)")
        return _dogrula(metin, en_az)

    from datasets import load_dataset

    hatalar = []
    for depo, yapilandirma in ADAYLAR:
        try:
            ds = (
                load_dataset(depo, yapilandirma, split="test")
                if yapilandirma
                else load_dataset(depo, split="test")
            )
            metin = "\n\n".join(ds["text"])
            print(f"metin : {depo} ({len(metin):,} karakter)")
            return _dogrula(metin, en_az)
        except Exception as e:
            hatalar.append(f"  {depo}: {type(e).__name__}: {str(e)[:160]}")

    raise RuntimeError(
        "Hiçbir veri kaynağı açılamadı. Denenenler:\n" + "\n".join(hatalar) + "\n\nÇözüm seçenekleri:\n"
        "  1) pip install -U datasets huggingface_hub\n"
        "  2) https://huggingface.co/datasets/Salesforce/wikitext adresinden\n"
        "     wikitext-2-raw test dosyasını indirip veri/metin.txt olarak kaydet,\n"
        "     sonra betikteki METIN_DOSYASI ayarını ona çevir."
    )


def _dogrula(metin, en_az):
    if len(metin) < en_az:
        raise RuntimeError(
            f"Metin çok kısa ({len(metin):,} karakter, en az {en_az:,} gerekli). "
            "Veri düzgün inmemiş, durduruldu."
        )
    kelimeler = metin.split()
    if len(set(kelimeler[:20_000])) < 2_000:
        raise RuntimeError("Metin fazla tekrarlı görünüyor — yanlış veya yedek veri olabilir, " "durduruldu.")
    return metin


if __name__ == "__main__":
    print("veri bağlantı testi\n" + "-" * 40)
    metin = wikitext()
    kelimeler = metin.split()
    print(f"karakter      : {len(metin):,}")
    print(f"kelime        : {len(kelimeler):,}")
    print(f"farklı kelime : {len(set(kelimeler[:20_000])):,} (ilk 20.000 içinde)")
    print("\nilk 300 karakter:\n" + metin[:300].replace("\n", " "))
    print("\n" + "-" * 40 + "\nTAMAM — veri düzgün. Artık 01_pilot_onem.py çalıştırılabilir.")
