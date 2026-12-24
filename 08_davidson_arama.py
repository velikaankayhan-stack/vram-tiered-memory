import argparse
import datetime
import json
import os
import re
import time
from collections import Counter

import numpy as np
from arsiv_sql import SQLArsiv, kur_ve_dogrula
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from ortak import CIHAZ, _kelimeler, birlesim, takma_ad_duzelt, tarih_coz, tarih_maskesi

ap = argparse.ArgumentParser()
ap.add_argument("--dosya", default="veri/locomo10.json")
ap.add_argument("--gomme_model", default="intfloat/multilingual-e5-small")
ap.add_argument("--spacy_kucuk", default="en_core_web_sm")
ap.add_argument("--spacy_trf", default="en_core_web_trf", help="yoksa trf koşulları atlanır")
ap.add_argument("--ek", type=int, default=2, help="temel aramanın üstüne eklenecek mesaj sayısı")
ap.add_argument("--hizli", action="store_true")
ap.add_argument(
    "--ek_listesi",
    default=None,
    help="kart sayısı taraması, ör. 1,2,3,4,5,6: her k için B_kart_k ve bütçe kontrolü C_k (yalnız küçük spaCy)",
)
ARG = ap.parse_args()
ZAMAN = datetime.datetime.now().strftime("%Y%m%d_%H%M")

BEN = {"i", "me", "my", "mine", "myself"}
SEN = {"you", "your", "yours", "yourself"}
BIZ = {"we", "us", "our", "ours", "ourselves"}
NESNE_DEP = {"dobj", "obj", "pobj", "attr", "oprd", "dative", "acomp", "xcomp", "ccomp", "npadvmod"}


def locomo(dosya):
    for x in json.load(open(dosya, encoding="utf-8")):
        cv = x["conversation"]
        numaralar = sorted(int(k.split("_")[1]) for k in cv if re.fullmatch(r"session_\d+", k))
        mesajlar, konusmacilar = [], []
        for s in numaralar:
            tarih_metni = cv.get(f"session_{s}_date_time", "")
            for t in cv[f"session_{s}"]:
                satir = f"{t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    satir += f" [shares a photo: {t['blip_caption']}]"
                mesajlar.append(
                    dict(
                        id=t["dia_id"],
                        tarih=tarih_coz(tarih_metni),
                        tarih_metni=tarih_metni,
                        konusmaci=t["speaker"],
                        ham=t["text"],
                        metin=satir,
                    )
                )
                if t["speaker"] not in konusmacilar:
                    konusmacilar.append(t["speaker"])
        sorular = [
            dict(
                soru=q["question"],
                cevap=str(q["answer"]),
                kanit=list(q.get("evidence", [])),
                tur=f"kat{q.get('category')}",
            )
            for q in x["qa"]
            if q.get("category") != 5 and "answer" in q
        ]
        yield dict(id=x["sample_id"], mesajlar=mesajlar, konusmacilar=konusmacilar, sorular=sorular)


class Gomucu:
    def __init__(self, ad):
        self.tok = AutoTokenizer.from_pretrained(ad)
        self.model = AutoModel.from_pretrained(ad, dtype=torch.float32).to(CIHAZ).eval()
        self.e5 = "e5" in ad.lower()

    @torch.no_grad()
    def __call__(self, metinler, tur):
        on = ("query: " if tur == "soru" else "passage: ") if self.e5 else ""
        cikti = []
        for i in range(0, len(metinler), 64):
            b = self.tok(
                [on + m for m in metinler[i : i + 64]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(CIHAZ)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            cikti.append(F.normalize((h * m).sum(1) / m.sum(1).clamp_min(1), dim=-1).cpu())
        return torch.cat(cikti).numpy() if cikti else np.zeros((0, 384), np.float32)


class BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        kel = [_kelimeler(d) for d in belgeler]
        self.uz = np.array([len(x) for x in kel], float)
        self.ort = max(1.0, self.uz.mean())
        self.ters = {}
        for i, x in enumerate(kel):
            for w, f in Counter(x).items():
                self.ters.setdefault(w, []).append((i, f))
        N = len(belgeler)
        self.idf = {w: np.log(1 + (N - len(v) + 0.5) / (len(v) + 0.5)) for w, v in self.ters.items()}
        self.k1, self.b, self.N = k1, b, N

    def __call__(self, sorgu):
        s = np.zeros(self.N)
        for w in set(_kelimeler(sorgu)):
            for i, f in self.ters.get(w, ()):
                s[i] += (
                    self.idf[w]
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * self.uz[i] / self.ort))
                )
        return s


def sirala(puan, uygun):
    sira = np.where(uygun)[0]
    return list(sira[np.argsort(-puan[sira], kind="stable")])


def kartlar(nlp, mesajlar, konusmacilar):
    ilkler = [k.split()[0] for k in konusmacilar]
    cikti = []
    docs = nlp.pipe([m["ham"] for m in mesajlar], batch_size=64)
    for m, doc in zip(mesajlar, docs):
        ben = m["konusmaci"].split()[0]
        diger = [k for k in ilkler if k != ben]
        sen = diger[0] if diger else ben
        olaylar = []
        for t in doc:
            if t.pos_ not in ("VERB", "AUX") or (t.pos_ == "AUX" and t.dep_ != "ROOT"):
                continue
            ozne = None
            for c in t.children:
                if c.dep_ in ("nsubj", "nsubjpass", "csubj"):
                    w = c.text.lower()
                    if w in BEN:
                        ozne = ben
                    elif w in SEN:
                        ozne = sen
                    elif w in BIZ:
                        ozne = f"{ben}+{sen}"
                    elif c.pos_ == "PROPN":
                        ozne = c.text
                    elif c.pos_ in ("NOUN",):
                        ozne = c.lemma_.lower()
            if ozne is None and t.dep_ in ("xcomp", "conj", "advcl") and t.head.pos_ in ("VERB", "AUX"):
                for c in t.head.children:
                    if c.dep_ in ("nsubj", "nsubjpass") and c.text.lower() in BEN:
                        ozne = ben
                    elif c.dep_ in ("nsubj", "nsubjpass") and c.text.lower() in SEN:
                        ozne = sen
            if ozne is None:
                continue
            nesneler = set()
            for c in t.subtree:
                if c is t:
                    continue
                if c.pos_ in ("NOUN", "PROPN") and (
                    c.dep_ in NESNE_DEP or c.head.dep_ in NESNE_DEP or c.dep_ == "compound"
                ):
                    nesneler.add(c.lemma_.lower())
            olaylar.append(
                dict(
                    ozne=ozne,
                    fiil=t.lemma_.lower(),
                    nesneler=nesneler,
                    metin=f"{ozne} {t.lemma_.lower()} {' '.join(sorted(nesneler))} [{m['tarih_metni']}]".strip(),
                )
            )
        cikti.append(olaylar)
    return cikti


def kisiler_soruda(soru_ad, konusmacilar):
    return {k.split()[0] for k in konusmacilar if re.search(rf"\b{re.escape(k.split()[0])}\b", soru_ad)}


def kart_aramasi(olay_listesi, olay_mesaj, olay_E, q_e, kisiler, haric, ek):
    if not len(olay_mesaj):
        return []
    uygun = np.array(
        [any(k in o["ozne"].split("+") for k in kisiler) if kisiler else True for o in olay_listesi]
    )
    if not uygun.any():
        uygun[:] = True
    puan = np.where(uygun, olay_E @ q_e, -np.inf)
    cikti = []
    for i in np.argsort(-puan, kind="stable"):
        if not np.isfinite(puan[i]):
            break
        m = int(olay_mesaj[i])
        if m not in haric and m not in cikti:
            cikti.append(m)
        if len(cikti) >= ek:
            break
    return cikti


def bag_aramasi(kart, tohumlar, e_mesaj, haric, ek):
    tohum_olay = [o for t in tohumlar for o in kart[t]]
    if not tohum_olay:
        return []
    puan = np.zeros(len(kart))
    for j, olaylar in enumerate(kart):
        if j in haric:
            continue
        for o in olaylar:
            for t in tohum_olay:
                if o["ozne"] == t["ozne"] and (o["fiil"] == t["fiil"] or (o["nesneler"] & t["nesneler"])):
                    puan[j] += 1.0 + 0.5 * len(o["nesneler"] & t["nesneler"])
    aday = [j for j in np.argsort(-(puan + 0.01 * e_mesaj), kind="stable") if puan[j] > 0 and j not in haric]
    return [int(j) for j in aday[:ek]]


def varlik_aramasi(nlp_kucuk, soru_ad, tohum_metin, BM, uygun, haric, ek):
    ekler = set()
    for d in nlp_kucuk.pipe(tohum_metin):
        ekler |= {t.text for t in d if t.pos_ in ("PROPN", "NOUN") and not t.is_stop}
    p = BM(soru_ad + " " + " ".join(sorted(ekler)))
    return [m for m in sirala(p, uygun) if m not in haric][:ek]


COGUL = re.compile(
    r"\b(activities|things|events|ways|kinds|types|hobbies|places|books|items|pets|instruments|"
    r"sports|games|countries|cities|people|friends|members|names|both|all|ever|has .* done)\b",
    re.I,
)


def elle_ipucu(soru, konusmacilar):
    s = soru
    return [
        len(kisiler_soruda(s, konusmacilar)),
        float(bool(re.search(r"\band\b", s))),
        float(bool(COGUL.search(s))),
        float(s.lower().startswith("what")),
        float(s.lower().startswith("when") or "how long" in s.lower()),
        float(bool(re.search(r"\bhow many\b", s, re.I))),
        float(bool(re.search(r"\b(would|likely|might|could)\b", s, re.I))),
        len(s.split()) / 20.0,
    ]


def kurallı_kat1(soru, konusmacilar):
    return bool(COGUL.search(soru)) or (len(kisiler_soruda(soru, konusmacilar)) >= 2 and " and " in soru)


def main():
    import spacy

    os.makedirs("sonuclar/csv", exist_ok=True)
    nlp_k = spacy.load(ARG.spacy_kucuk)
    EKLER = [int(x) for x in ARG.ek_listesi.split(",")] if ARG.ek_listesi else None
    try:
        if EKLER:
            raise RuntimeError("tarama modunda trf kullanılmaz")
        nlp_t = spacy.load(ARG.spacy_trf)
        print(f"transformer ayrıştırıcı: {ARG.spacy_trf}")
    except Exception as e:
        nlp_t = None
        print(f"UYARI: {ARG.spacy_trf} yüklenemedi ({type(e).__name__}); *_trf koşulları atlanacak")
    gom = Gomucu(ARG.gomme_model)
    print(f"cihaz: {CIHAZ}   gömme: {ARG.gomme_model}   ek mesaj: {ARG.ek}")

    satirlar, ornek_kart, ozellik = [], [], []
    sql = SQLArsiv()
    sureler = Counter()
    for si, orn in enumerate(locomo(ARG.dosya)):
        if ARG.hizli and si >= 2:
            break
        t0 = time.perf_counter()
        mesajlar, kon = orn["mesajlar"], orn["konusmacilar"]
        M = len(mesajlar)
        mesaj_no = {m["id"]: i for i, m in enumerate(mesajlar)}
        metin = [m["metin"] for m in mesajlar]
        onceki = [""] + metin[:-1]
        cok = [
            f"[{mm['tarih_metni']}] {o} || {m}" if o else f"[{mm['tarih_metni']}] {m}"
            for o, m, mm in zip(onceki, metin, mesajlar)
        ]
        cok, sql_bilgi = kur_ve_dogrula(
            sql,
            orn["id"],
            [mm["tarih_metni"] for mm in mesajlar],
            [mm["konusmaci"] for mm in mesajlar],
            metin,
            cok,
        )
        ta = time.perf_counter()
        E = gom(cok, "belge")
        BM = BM25(cok)
        sureler["arsiv_sn"] += time.perf_counter() - ta

        kart_turleri = {"": nlp_k} | ({"_trf": nlp_t} if nlp_t is not None else {})
        kart, olay_listesi, olay_mesaj, olay_E = {}, {}, {}, {}
        for ek_ad, nlp in kart_turleri.items():
            tk = time.perf_counter()
            kart[ek_ad] = kartlar(nlp, mesajlar, kon)
            olay_listesi[ek_ad] = [o for ol in kart[ek_ad] for o in ol]
            olay_mesaj[ek_ad] = np.array([j for j, ol in enumerate(kart[ek_ad]) for _ in ol], int)
            olay_E[ek_ad] = gom([o["metin"] for o in olay_listesi[ek_ad]], "belge")
            sureler[f"kart{ek_ad}_sn"] += time.perf_counter() - tk
            for j in range(0, M, max(1, M // 15)):
                ornek_kart.append(
                    dict(
                        sohbet=orn["id"],
                        ayristirici=ek_ad or "_sm",
                        mesaj=metin[j],
                        kartlar=" | ".join(o["metin"] for o in kart[ek_ad][j]),
                    )
                )

        for qi, s in enumerate(orn["sorular"]):
            kanit = [mesaj_no[k] for k in s["kanit"] if k in mesaj_no]
            if not kanit:
                continue
            soru_ad = takma_ad_duzelt(s["soru"], kon)
            tmask = tarih_maskesi(s["soru"], mesajlar)
            uygun = np.ones(M, bool)
            if tmask is not None:
                uygun = tmask
            bm = BM(soru_ad)
            q_e = gom([soru_ad], "soru")[0]
            e = E @ q_e
            bm_s, e_s = sirala(bm, uygun), sirala(e, uygun)

            def komsulu(liste):
                return birlesim(liste, [j for m in liste for j in (m - 1, m + 1) if 0 <= j < M])

            A = komsulu(birlesim(bm_s[:5], e_s[:5]))
            Aset = set(A)
            sonraki = [m for m in birlesim([x for p in zip(bm_s[5:], e_s[5:]) for x in p]) if m not in Aset]
            C = A + sonraki[: ARG.ek]
            tohum = birlesim(bm_s[:2], e_s[:2])[:3]
            D = A + varlik_aramasi(
                nlp_k, soru_ad, [mesajlar[t]["ham"] for t in tohum], BM, uygun, Aset, ARG.ek
            )
            kisiler = kisiler_soruda(soru_ad, kon)
            if EKLER:
                en = max(EKLER)
                kart_ek = kart_aramasi(olay_listesi[""], olay_mesaj[""], olay_E[""], q_e, kisiler, Aset, en)
                kosullar = {"A_temel": A}
                for k in EKLER:
                    kosullar[f"C_{k}"] = A + sonraki[:k]
                    kosullar[f"B_kart_{k}"] = A + kart_ek[:k]
                for ad, getir in kosullar.items():
                    bulunan = np.isin(kanit, getir)
                    satirlar.append(
                        dict(
                            sohbet=orn["id"],
                            soru_no=qi,
                            tur=s["tur"],
                            soru=s["soru"],
                            kosul=ad,
                            n_getirilen=len(getir),
                            n_ek=len(getir) - len(A),
                            kanit_sayisi=len(kanit),
                            isabet=float(bulunan.mean()),
                            hepsi=bool(bulunan.all()),
                        )
                    )
                continue
            kosullar = {"A_temel": A, "C_butce": C, "D_varlik": D}
            for ek_ad in kart:
                kosullar[f"B_kart{ek_ad}"] = A + kart_aramasi(
                    olay_listesi[ek_ad], olay_mesaj[ek_ad], olay_E[ek_ad], q_e, kisiler, Aset, ARG.ek
                )
                kosullar[f"B_bag{ek_ad}"] = A + bag_aramasi(kart[ek_ad], tohum, e, Aset, ARG.ek)
            for ad, getir in kosullar.items():
                bulunan = np.isin(kanit, getir)
                satirlar.append(
                    dict(
                        sohbet=orn["id"],
                        soru_no=qi,
                        tur=s["tur"],
                        soru=s["soru"],
                        kosul=ad,
                        n_getirilen=len(getir),
                        n_ek=len(getir) - len(A),
                        kanit_sayisi=len(kanit),
                        isabet=float(bulunan.mean()),
                        hepsi=bool(bulunan.all()),
                        kural_kat1=kurallı_kat1(soru_ad, kon),
                    )
                )
            ozellik.append(
                dict(sohbet=orn["id"], soru_no=qi, tur=s["tur"], e=q_e, elle=elle_ipucu(soru_ad, kon))
            )
        print(
            f"  {orn['id']}: {M} mesaj, {len(orn['sorular'])} soru, {time.perf_counter() - t0:.0f} sn",
            flush=True,
        )

    df = pd.DataFrame(satirlar)
    if EKLER:
        yol = f"sonuclar/csv/davidson_ek_taramasi_{ZAMAN}.csv"
        df.to_csv(yol, index=False)
        rapor_ek(df, EKLER)
        print("\nSüreler (toplam, sn):", {k: round(v, 1) for k, v in sureler.items()})
        print(f"\nCSV: {yol}")
        return

    from sklearn.linear_model import LogisticRegression

    oz = pd.DataFrame(ozellik)
    X = np.hstack([np.stack(oz.e.values), np.array(oz.elle.tolist())])
    y = (oz.tur == "kat1").values
    olas = np.full(len(oz), np.nan)
    for sh in oz.sohbet.unique():
        test = (oz.sohbet == sh).values
        if y[~test].sum() == 0:
            continue
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        lr.fit(X[~test], y[~test])
        olas[test] = lr.predict_proba(X[test])[:, 1]
    oz["yon_olas"] = olas
    df = df.merge(oz[["sohbet", "soru_no", "yon_olas"]], on=["sohbet", "soru_no"], how="left")
    df["yon_kat1"] = df.yon_olas >= 0.5

    piv_i = df.pivot_table(index=["sohbet", "soru_no"], columns="kosul", values="isabet")
    piv_h = df.pivot_table(index=["sohbet", "soru_no"], columns="kosul", values="hepsi")
    meta = df.drop_duplicates(["sohbet", "soru_no"]).set_index(["sohbet", "soru_no"])[
        ["tur", "yon_kat1", "kural_kat1", "soru"]
    ]
    ekle = []
    for b in [c for c in piv_i.columns if c.startswith("B_")]:
        for yon, ad in (("yon_kat1", "E_"), ("kural_kat1", "K_")):
            sec = meta[yon].astype(bool)
            i_ = np.where(sec, piv_i[b], piv_i["C_butce"])
            h_ = np.where(sec, piv_h[b], piv_h["C_butce"])
            for (sh, qn), ii, hh, (_, r) in zip(piv_i.index, i_, h_, meta.iterrows()):
                ekle.append(
                    dict(
                        sohbet=sh,
                        soru_no=qn,
                        tur=r.tur,
                        soru=r.soru,
                        kosul=ad + b[2:],
                        isabet=ii,
                        hepsi=bool(hh),
                    )
                )
    df = pd.concat([df, pd.DataFrame(ekle)], ignore_index=True)

    yol = f"sonuclar/csv/davidson_arama_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    pd.DataFrame(ornek_kart).to_csv(f"sonuclar/csv/davidson_kartlari_{ZAMAN}.csv", index=False)
    rapor(df, oz)
    print("\nSüreler (toplam, sn):", {k: round(v, 1) for k, v in sureler.items()})
    print(f"\nCSV: {yol}")


def _ga(x, rng):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


def rapor_ek(df, ekler):
    rng = np.random.default_rng(0)
    adlar = {"kat1": "çok kanıtlı", "kat2": "zaman", "kat3": "açık uçlu", "kat4": "tek kanıtlı"}
    piv = df.pivot_table(index=["sohbet", "soru_no"], columns="kosul", values="hepsi").astype(float)
    piv_i = df.pivot_table(index=["sohbet", "soru_no"], columns="kosul", values="isabet")
    tur = df.drop_duplicates(["sohbet", "soru_no"]).set_index(["sohbet", "soru_no"]).tur.reindex(piv.index)
    print(
        "\n===== Kart sayısı taraması: 'bütün kanıtlar bulundu' (%) — kart (B) ve aynı sayıda sıradan mesaj (C) ====="
    )
    print(
        f"{'k':>3s}"
        + "".join(f"{t + ' (' + adlar[t] + ')':>30s}" for t in ("kat1", "kat2", "kat3", "kat4"))
        + f"{'tümü isabet B / C':>22s}"
    )
    a = piv["A_temel"]
    print(
        f"{0:>3d}"
        + "".join(f"{100 * a[tur == t].mean():>18.1f}{'':>12s}" for t in ("kat1", "kat2", "kat3", "kat4"))
        + f"{100 * piv_i['A_temel'].mean():>14.1f}"
    )
    for k in ekler:
        b, c = piv[f"B_kart_{k}"], piv[f"C_{k}"]
        print(
            f"{k:>3d}"
            + "".join(
                f"{100 * b[tur == t].mean():>13.1f} / {100 * c[tur == t].mean():>5.1f}{'':>8s}"
                for t in ("kat1", "kat2", "kat3", "kat4")
            )
            + f"{100 * piv_i[f'B_kart_{k}'].mean():>10.1f} / {100 * piv_i[f'C_{k}'].mean():.1f}"
        )
    print("  (hücre: kart / sıradan)")
    print("\nKart − sıradan farkı ('hepsi bulundu', eşleştirilmiş %95 GA):")
    for k in ekler:
        d = piv[f"B_kart_{k}"] - piv[f"C_{k}"]
        print(
            f"  k={k}:  kat1 (çok kanıtlı) {_ga(d[tur == 'kat1'], rng)}   kat4 (tek kanıtlı) {_ga(d[tur == 'kat4'], rng)}"
            f"   tümü {_ga(d, rng)}"
        )
    print(
        "\nGetirilen mesaj sayısı (ortalama):",
        {k: round(df[df.kosul == f"B_kart_{k}"].n_getirilen.mean(), 1) for k in ekler},
    )


def rapor(df, oz):
    rng = np.random.default_rng(0)
    turler = ["kat1", "kat2", "kat3", "kat4"]
    adlar = {"kat1": "çok kanıtlı", "kat2": "zaman", "kat3": "açık uçlu", "kat4": "tek kanıtlı"}
    print("\n===== Yönlendirici (kat1 mi?) — sohbet bazlı çapraz doğrulama =====")
    y = oz.tur == "kat1"
    for ad, tah in (
        ("öğrenilmiş (lojistik)", oz.yon_olas >= 0.5),
        (
            "kurallı (kaba eşdeğer)",
            df.drop_duplicates(["sohbet", "soru_no"])
            .set_index(["sohbet", "soru_no"])
            .loc[list(zip(oz.sohbet, oz.soru_no)), "kural_kat1"]
            .values,
        ),
    ):
        tah = np.asarray(tah, bool)
        tp = (tah & y.values).sum()
        print(
            f"  {ad:24s} kesinlik %{100 * tp / max(1, tah.sum()):.0f}   duyarlılık %{100 * tp / max(1, y.sum()):.0f}   "
            f"doğruluk %{100 * ((tah == y.values).mean()):.0f}"
        )

    print("\n===== Arama isabeti (ortalama) ve 'bütün kanıtlar bulundu' oranı =====")
    kos = [k for k in df.kosul.unique()]
    sira = (
        ["A_temel", "C_butce", "D_varlik"]
        + sorted(k for k in kos if k.startswith("B_"))
        + sorted(k for k in kos if k.startswith("E_"))
        + sorted(k for k in kos if k.startswith("K_"))
    )
    bas = (
        f"{'koşul':16s}{'ek':>5s}"
        + "".join(f"{t + ' (' + adlar[t] + ')':>26s}" for t in turler)
        + f"{'tümü':>14s}"
    )
    print(bas)
    for k in sira:
        d = df[df.kosul == k]
        ek = d.n_ek.mean() if "n_ek" in d and d.n_ek.notna().any() else np.nan
        hucre = "".join(
            f"{100 * d[d.tur == t].isabet.mean():>11.1f}% / {100 * d[d.tur == t].hepsi.mean():>5.1f}%    "
            for t in turler
        )
        print(f"{k:16s}{ek:5.2f}" + hucre + f"{100 * d.isabet.mean():6.1f}%")
    print("  (her hücre: isabet / bütün kanıtlar bulundu)")

    print("\n===== Bütçe kontrolüne göre fark (eşleştirilmiş, %95 GA) — 'hepsi bulundu' oranı =====")
    piv = df.pivot_table(index=["sohbet", "soru_no"], columns="kosul", values="hepsi").astype(float)
    tur = df.drop_duplicates(["sohbet", "soru_no"]).set_index(["sohbet", "soru_no"]).tur
    for k in [x for x in sira if x not in ("A_temel", "C_butce")]:
        satir = []
        for t in ("kat1", "kat4"):
            q = piv[tur.reindex(piv.index) == t]
            satir.append(f"{t} ({adlar[t]}) {_ga(q[k] - q['C_butce'], rng)}")
        print(f"  {k:16s} − C_butce:  " + "   ".join(satir))


if __name__ == "__main__":
    main()
