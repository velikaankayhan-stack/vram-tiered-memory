import argparse
import json
import os
import urllib.request

VERI = "veri"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LME_DEPOLAR = ["xiaowu0162/longmemeval-cleaned", "xiaowu0162/longmemeval"]
LME_DOSYA_IPUCU = ["oracle", "_s"]

ap = argparse.ArgumentParser()
ap.add_argument("--sadece", choices=["locomo", "longmemeval", "scbench"], default=None)
ARG = ap.parse_args()


def locomo():
    yol = os.path.join(VERI, "locomo10.json")
    if not os.path.exists(yol):
        print(f"LoCoMo indiriliyor: {LOCOMO_URL}")
        urllib.request.urlretrieve(LOCOMO_URL, yol)
    d = json.load(open(yol, encoding="utf-8"))
    print(f"\nLoCoMo: {len(d)} sohbet")
    toplam_soru = 0
    for x in d:
        cv = x["conversation"]
        oturumlar = [k for k in cv if k.startswith("session_") and not k.endswith("date_time")]
        kelime = sum(len(t["text"].split()) for k in oturumlar for t in cv[k])
        mesaj = sum(len(cv[k]) for k in oturumlar)
        toplam_soru += len(x["qa"])
        print(
            f"  {x['sample_id']:>10}: {len(oturumlar):2d} oturum, {mesaj:4d} mesaj, "
            f"{kelime:6d} kelime, {len(x['qa'])} soru"
        )
    print(f"  toplam soru: {toplam_soru} (her sorunun kanıt mesajları 'evidence' alanında)")


def longmemeval():
    from huggingface_hub import hf_hub_download, list_repo_files

    hatalar = []
    for depo in LME_DEPOLAR:
        try:
            dosyalar = list_repo_files(depo, repo_type="dataset")
        except Exception as e:
            hatalar.append(f"  {depo}: {type(e).__name__}: {str(e)[:150]}")
            continue
        secilen = [
            f
            for f in dosyalar
            if f.endswith(".json") and any(i in os.path.basename(f) for i in LME_DOSYA_IPUCU)
        ]
        print(f"\nLongMemEval deposu: {depo}\n  depodaki dosyalar: {dosyalar}\n  indirilecek: {secilen}")
        for f in secilen:
            yol = hf_hub_download(depo, f, repo_type="dataset", local_dir=VERI)
            d = json.load(open(yol, encoding="utf-8"))
            kel = [sum(len(m["content"].split()) for s in x["haystack_sessions"] for m in s) for x in d]
            turler = {}
            for x in d:
                turler[x["question_type"]] = turler.get(x["question_type"], 0) + 1
            print(
                f"  {os.path.basename(f)}: {len(d)} soru, geçmiş uzunluğu ort. "
                f"{sum(kel) / len(kel):,.0f} kelime (en çok {max(kel):,})"
            )
            print(f"    soru türleri: {turler}")
        return
    raise RuntimeError("LongMemEval hiçbir depodan indirilemedi:\n" + "\n".join(hatalar))


def scbench():
    from datasets import load_dataset

    ds = load_dataset("microsoft/SCBench", "scbench_repoqa", split="test")
    yol = os.path.join(VERI, "scbench_repoqa.jsonl")
    ds.to_json(yol, force_ascii=False)
    kel = [len(str(x.get("context", "")).split()) for x in ds]
    print(f"\nSCBench RepoQA: {len(ds)} örnek, alanlar: {ds.column_names}")
    print(f"  bağlam uzunluğu ort. {sum(kel) / len(kel):,.0f} kelime (en çok {max(kel):,})")
    print("  Not: bu uzunluklar 6 GB'a sığmaz; kod deneyi için kırpma ya da başka veri gerekecek.")


def main():
    os.makedirs(VERI, exist_ok=True)
    isler = {"locomo": locomo, "longmemeval": longmemeval, "scbench": scbench}
    if ARG.sadece:
        isler = {ARG.sadece: isler[ARG.sadece]}
    sonuc = {}
    for ad, f in isler.items():
        try:
            f()
            sonuc[ad] = "TAMAM"
        except Exception as e:
            sonuc[ad] = f"İNDİRİLEMEDİ — {type(e).__name__}: {str(e)[:200]}"
    print("\n" + "-" * 60)
    for ad, s in sonuc.items():
        print(f"{ad:<12}: {s}")
    if any(s != "TAMAM" for s in sonuc.values()):
        print(
            "\nİndirilemeyen için: pip install -U datasets huggingface_hub  ve internet bağlantısını kontrol et."
        )


if __name__ == "__main__":
    main()
