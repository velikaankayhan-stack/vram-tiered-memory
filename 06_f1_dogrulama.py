import argparse
import datetime
import glob
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from tarih_norm import normalize as tarih_normalize
from arsiv_sql import SQLArsiv, kur_ve_dogrula
from ortak import (
    BM25,
    CIHAZ,
    Gomucu,
    _kirp,
    _maske,
    birlesim,
    bosalt,
    cevap_logp,
    ilk_k,
    kelime_gruplari,
    kelimelere_bol,
    normalize,
    sec,
    takma_ad_duzelt,
    tarih_coz,
    tarih_maskesi,
    yuzdelik,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--gomme_model", default="intfloat/multilingual-e5-small")
ap.add_argument("--spacy_model", default="en_core_web_sm")
ap.add_argument("--dosya", default="veri/locomo10.json")
ap.add_argument("--soru", type=int, default=40, help="sohbet başına soru (0 = hepsi)")
ap.add_argument(
    "--soru_seti",
    choices=["yeni", "eski"],
    default="yeni",
    help="yeni: 04'te kullanılmayan sorular; eski: 04'ün soruları",
)
ap.add_argument(
    "--haric", default=None, help="04'ün CSV'si (varsayılan: sonuclar/csv'deki en yeni iyilestirme_locomo_*)"
)
ap.add_argument("--butce", type=float, default=0.25)
ap.add_argument("--uret_en_cok", type=int, default=24, help="üretilecek en fazla token")
ap.add_argument("--en_cok_token", type=int, default=26000)
ap.add_argument("--parca", type=int, default=2048)
ap.add_argument("--tur", default="otomatik", choices=["otomatik", "bf16", "fp16", "fp32"])
ap.add_argument("--hizli", action="store_true", help="1 sohbet, 6 soru")
ap.add_argument(
    "--istem",
    choices=["eski", "kisa"],
    default="eski",
    help="eski: Question/Answer (1.5B deneyleri); kisa: birkaç kelimelik cevap iste (model taraması)",
)
ap.add_argument(
    "--nicem",
    choices=["yok", "4bit"],
    default="yok",
    help="4bit: ağırlıklar NF4 (bitsandbytes). Küçük kartta 7B/14B'yi sığdırmak için",
)
ap.add_argument(
    "--kv_ram",
    action="store_true",
    help="KV önbelleği RAM'de tutulur, katman katman karta getirilir (yavaş ama sığar; hız ölçülmez)",
)
ap.add_argument(
    "--kart_ek",
    default="",
    help="Davidson kart koşulları, ör. 2,5,10 → en_iyi_kart_2 / _5 / _10 (08'in B_kart araması)",
)
ap.add_argument(
    "--tarih_norm",
    action="store_true",
    help="göreceli zaman ifadelerini (two weeks ago, last Friday…) oturum tarihiyle kesin tarihe çevirip mesaja ekle (tarih_norm.py)",
)
ap.add_argument(
    "--kosullar",
    default=None,
    help="yalnız bu koşullar, virgülle (ör. tam,en_iyi_04,en_iyi_kart_5,kontrol_kahin); boşsa hepsi",
)
ARG = ap.parse_args()

if CIHAZ == "cpu" or ARG.tur == "fp32":
    TUR = torch.float32
elif ARG.tur == "fp16" or (ARG.tur == "otomatik" and not torch.cuda.is_bf16_supported()):
    TUR = torch.float16
else:
    TUR = torch.bfloat16
KISA = (
    os.path.basename(ARG.model.rstrip("/\\"))
    + ("_4bit" if ARG.nicem == "4bit" else "")
    + ("_tarih" if ARG.tarih_norm else "")
)
KART_EK = [int(x) for x in ARG.kart_ek.split(",") if x.strip()]
ZAMAN = datetime.datetime.now().strftime("%Y%m%d_%H%M")

KORU_BAS, KORU_SON = 4, 32
PENCERE = 2
CEVAP_EN_COK = 32
ESIK_ISKALAMA = 3.0
TOHUM = 0
VARLIK_KONUSMACI, VARLIK_KOK = 1.0, 2.0

try:
    from nltk.stem import PorterStemmer

    _KOK = PorterStemmer().stem
    KOK_VAR = True
except Exception:
    _KOK = lambda w: w
    KOK_VAR = False


def _f1(tahmin, dogru):
    t = [_KOK(w) for w in normalize(tahmin).split()]
    d = [_KOK(w) for w in normalize(dogru).split()]
    ortak = sum((Counter(t) & Counter(d)).values())
    if ortak == 0:
        return 0.0
    p, r = ortak / len(t), ortak / len(d)
    return 2 * p * r / (p + r)


def f1_puani(tahmin, dogru, tur):
    if tur == "kat3":
        dogru = str(dogru).split(";")[0]
    if tur == "kat1":
        tahminler = [x for x in str(tahmin).split(",") if x.strip()] or [""]
        return float(
            np.mean([max(_f1(t, d) for t in tahminler) for d in str(dogru).split(",") if d.strip()] or [0.0])
        )
    return _f1(tahmin, dogru)


def icerir(tahmin, dogru):
    d = normalize(dogru)
    return bool(d) and d in normalize(tahmin)


def haric_sorular():
    yol = ARG.haric
    if yol is None:
        adaylar = sorted(glob.glob("sonuclar/csv/iyilestirme_locomo_*.csv"))
        if not adaylar:
            raise SystemExit(
                "04'ün CSV'si bulunamadı (sonuclar/csv/iyilestirme_locomo_*.csv). "
                "--haric ile yolunu ver ya da --soru_seti eski kullan."
            )
        yol = adaylar[-1]
    d = pd.read_csv(yol, usecols=["sohbet", "soru"]).drop_duplicates()
    print(f"04'ün soruları: {yol} ({len(d)} soru)")
    return set(zip(d.sohbet, d.soru))


def locomo(dosya, n_soru, rng, haric):
    d = json.load(open(dosya, encoding="utf-8"))
    for x in d:
        cv = x["conversation"]
        numaralar = sorted(int(k.split("_")[1]) for k in cv if re.fullmatch(r"session_\d+", k))
        parcalar, n, mesajlar, konusmacilar = [], 0, [], set()
        for s in numaralar:
            tarih_metni = cv.get(f"session_{s}_date_time", "")
            satir = f"{'' if n == 0 else chr(10) * 2}[Session {s} — {tarih_metni}]\n"
            parcalar.append(satir)
            n += len(satir)
            tarih = tarih_coz(tarih_metni)
            for t in cv[f"session_{s}"]:
                if ARG.tarih_norm:
                    t = dict(t, text=tarih_normalize(t["text"], tarih)[0])
                satir = f"{t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    satir += f" [shares a photo: {t['blip_caption']}]"
                mesajlar.append(
                    dict(
                        id=t["dia_id"],
                        bas=n,
                        son=n + len(satir),
                        oturum=s,
                        tarih=tarih,
                        tarih_metni=tarih_metni,
                        konusmaci=t["speaker"],
                        ham=t["text"],
                    )
                )
                konusmacilar.add(t["speaker"])
                parcalar.append(satir + "\n")
                n += len(satir) + 1
        sorular = [q for q in x["qa"] if q.get("category") != 5 and "answer" in q]
        if ARG.soru_seti == "yeni":
            sorular = [q for q in sorular if (x["sample_id"], q["question"]) not in haric]
        else:
            sorular = [q for q in sorular if (x["sample_id"], q["question"]) in haric]
        if n_soru and len(sorular) > n_soru:
            sorular = [sorular[i] for i in sorted(rng.choice(len(sorular), n_soru, replace=False))]
        yield dict(
            id=x["sample_id"],
            metin="".join(parcalar),
            mesajlar=mesajlar,
            konusmacilar=sorted(konusmacilar),
            sorular=[
                dict(
                    soru=q["question"],
                    cevap=str(q["answer"]),
                    kanit=list(q.get("evidence", [])),
                    tur=f"kat{q.get('category')}",
                )
                for q in sorular
            ],
        )


@torch.no_grad()
def oku(model, ids):
    T = len(ids)
    x = torch.tensor([ids], device=model.device)
    sinir = sorted(set(list(range(0, T, ARG.parca)) + [T]))
    cache = DynamicCache(offloading=ARG.kv_ram and CIHAZ == "cuda")
    sas = np.full(T, np.nan)
    onceki = None
    for a, b in zip(sinir[:-1], sinir[1:]):
        out = model.model(
            input_ids=x[:, a:b],
            past_key_values=cache,
            use_cache=True,
            position_ids=torch.arange(a, b, device=model.device)[None],
        )
        h = out.last_hidden_state[0]
        del out
        if onceki is not None:
            sas[a] = -F.log_softmax(onceki, -1)[ids[a]].item()
        for c in range(0, b - a, 256):
            d = min(b - a, c + 256)
            lp = F.log_softmax(model.lm_head(h[c:d]).float(), dim=-1)
            hs = min(d, b - a - 1)
            if hs > c:
                hedef = x[0, a + c + 1 : a + hs + 1]
                sas[a + c + 1 : a + hs + 1] = (-lp[: hs - c].gather(1, hedef[:, None])[:, 0]).cpu().numpy()
            if d == b - a:
                onceki = lp[-1]
            del lp
        del h
    return cache, sas


@torch.no_grad()
def uret(model, tok, cache, T, soru_ids, sil_tok):
    L = len(soru_ids)
    maske = _maske(T, L, sil_tok, model.device)
    lg = model(
        input_ids=torch.tensor([soru_ids], device=model.device),
        attention_mask=maske,
        position_ids=torch.arange(T, T + L, device=model.device)[None],
        past_key_values=cache,
        use_cache=True,
    ).logits[0, -1]
    eklenen, uretilen = L, []
    bir = torch.ones(1, 1, dtype=torch.long, device=model.device)
    try:
        for i in range(ARG.uret_en_cok):
            nxt = int(lg.argmax())
            if nxt == tok.eos_token_id:
                break
            uretilen.append(nxt)
            if "\n" in tok.decode(uretilen):
                break
            if i == ARG.uret_en_cok - 1:
                break
            maske = torch.cat([maske, bir], 1)
            lg = model(
                input_ids=torch.tensor([[nxt]], device=model.device),
                attention_mask=maske,
                position_ids=torch.tensor([[T + eklenen]], device=model.device),
                past_key_values=cache,
                use_cache=True,
            ).logits[0, -1]
            eklenen += 1
    finally:
        _kirp(cache, eklenen, T)
    return tok.decode(uretilen).split("\n")[0].strip()


def kokler(nlp, metinler, turler=("NOUN", "PROPN", "VERB", "ADJ")):
    dur = nlp.Defaults.stop_words
    return [
        set(t.lemma_.lower() for t in d if t.pos_ in turler and t.text.lower() not in dur)
        for d in nlp.pipe(metinler, batch_size=64)
    ]


BEN = {"i", "me", "my", "mine", "myself"}
SEN = {"you", "your", "yours", "yourself"}
BIZ = {"we", "us", "our", "ours", "ourselves"}
NESNE_DEP = {"dobj", "obj", "pobj", "attr", "oprd", "dative", "acomp", "xcomp", "ccomp", "npadvmod"}


def kartlar(nlp, mesajlar, konusmacilar):
    ilkler = [k.split()[0] for k in konusmacilar]
    cikti = []
    for m, doc in zip(mesajlar, nlp.pipe([m["ham"] for m in mesajlar], batch_size=64)):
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
                    elif c.pos_ == "NOUN":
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
                if (
                    c is not t
                    and c.pos_ in ("NOUN", "PROPN")
                    and (c.dep_ in NESNE_DEP or c.head.dep_ in NESNE_DEP or c.dep_ == "compound")
                ):
                    nesneler.add(c.lemma_.lower())
            olaylar.append(
                dict(
                    ozne=ozne,
                    metin=f"{ozne} {t.lemma_.lower()} {' '.join(sorted(nesneler))} " f"[{m['tarih_metni']}]",
                )
            )
        cikti.append(olaylar)
    return cikti


def kart_aramasi(olaylar, olay_mesaj, olay_E, q_e, kisiler, haric, ek):
    if not len(olay_mesaj):
        return []
    uygun = np.array([any(k in o["ozne"].split("+") for k in kisiler) if kisiler else True for o in olaylar])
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


def main():
    import spacy

    os.makedirs("sonuclar/csv", exist_ok=True)
    rng = np.random.default_rng(TOHUM)
    n_soru = 6 if ARG.hizli else ARG.soru
    haric = haric_sorular()
    tok = AutoTokenizer.from_pretrained(ARG.model)
    ek = {}
    if ARG.nicem == "4bit":
        from transformers import BitsAndBytesConfig

        ek["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=TUR,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=[],
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR, device_map=CIHAZ, **ek).eval()
    except (ImportError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    model.requires_grad_(False)
    gom = Gomucu(ARG.gomme_model)
    nlp = spacy.load(ARG.spacy_model, disable=["ner", "parser"])
    nlp_kart = spacy.load(ARG.spacy_model) if KART_EK else None
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   gömme (CPU): {ARG.gomme_model}   "
        f"bütçe: {ARG.butce:.0%}   soru seti: {ARG.soru_seti}   Porter kökü: {'var' if KOK_VAR else 'YOK (pip install nltk)'}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    satirlar, ornekler, sureler = [], [], {}
    sql = SQLArsiv()
    sohbet_say = 0
    for orn in locomo(ARG.dosya, n_soru, rng, haric):
        if ARG.hizli and sohbet_say >= 1:
            break
        t0 = time.perf_counter()
        ids, tok_kelime, aralik = kelimelere_bol(tok, orn["metin"])
        T, W = len(ids), len(aralik)
        if T > ARG.en_cok_token:
            print(f"  {orn['id']}: {T} token > {ARG.en_cok_token}, atlandı")
            continue
        if not orn["sorular"]:
            print(f"  {orn['id']}: yeni soru kalmadı, atlandı")
            continue
        sohbet_say += 1
        mesajlar = orn["mesajlar"]
        M = len(mesajlar)
        grup = kelime_gruplari(aralik, mesajlar)
        mesaj_no = {m["id"]: i for i, m in enumerate(mesajlar)}
        metin = [orn["metin"][m["bas"] : m["son"]] for m in mesajlar]

        cache, sas_tok = oku(model, ids)
        sas = np.full(W, -np.inf)
        np.maximum.at(sas, tok_kelime, np.nan_to_num(yuzdelik(sas_tok), nan=-np.inf))
        korunan = np.zeros(W, bool)
        korunan[tok_kelime[:KORU_BAS]] = True
        korunan[tok_kelime[-KORU_SON:]] = True
        baslik = (grup == -1) & ~korunan
        aday_b = np.where(~korunan & ~baslik)[0]
        hedef = max(0, int(round(ARG.butce * (~korunan).sum())) - int(baslik.sum()))
        secim = {"sas": sec(sas, aday_b, hedef, PENCERE) | baslik}
        aday_s = np.where(~korunan)[0]
        secim["streaming"] = sec(np.arange(W, dtype=float), aday_s, int(secim["sas"].sum()), 0)
        aday_tok = ~korunan[tok_kelime]
        tok_mesaj = grup[tok_kelime]
        sil = {ad: aday_tok & ~s[tok_kelime] for ad, s in secim.items()}

        tut = secim["sas"] | korunan
        oran = np.array([tut[grup == m].mean() if (grup == m).any() else 0.0 for m in range(M)])
        arsiv = oran < 0.9
        kanit_arsivde_m = oran < 0.5

        ta = time.perf_counter()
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
        sureler.setdefault("sql_yazma", []).append(sql_bilgi["sql_yazma_ms"] / 1000)
        sureler.setdefault("sql_okuma", []).append(sql_bilgi["sql_okuma_ms"] / 1000)
        E = gom(cok, "belge")
        BM = BM25(cok)
        mesaj_kok = kokler(nlp, [m["ham"] for m in mesajlar])
        if KART_EK:
            kart = kartlar(nlp_kart, mesajlar, orn["konusmacilar"])
            olaylar = [o for ol in kart for o in ol]
            olay_mesaj = np.array([j for j, ol in enumerate(kart) for _ in ol], int)
            olay_E = gom([o["metin"] for o in olaylar], "belge") if olaylar else np.zeros((0, E.shape[1]))
        konusmaci = np.array([m["konusmaci"] for m in mesajlar])
        sureler.setdefault("arsiv_kurma_sohbet_basi", []).append(time.perf_counter() - ta)

        bilgili = 0
        for si, s in enumerate(orn["sorular"]):
            on = (
                "\n\nAnswer the question about the conversation above in a few words.\nQuestion: "
                if ARG.istem == "kisa"
                else "\n\nQuestion: "
            )
            enc = tok(f"{on}{s['soru']}\nAnswer:", add_special_tokens=False)
            soru_ids = enc["input_ids"]
            cevap_ids = tok(" " + s["cevap"].strip(), add_special_tokens=False)["input_ids"][:CEVAP_EN_COK]
            qa, cb = soru_ids + cevap_ids, len(soru_ids)
            n_cevap = len(cevap_ids)

            lp_tam = cevap_logp(model, cache, T, qa, cb, np.zeros(T, bool))
            if not np.isfinite(lp_tam):
                raise RuntimeError("log p(cevap) NaN: --tur bf16 ya da --tur fp32 dene.")
            lp_hepsi = cevap_logp(model, cache, T, qa, cb, aday_tok)
            bilgilendirici = (lp_tam - lp_hepsi) > 1.0
            bilgili += bilgilendirici

            kanit = [mesaj_no[k] for k in s["kanit"] if k in mesaj_no]
            kanit_ars = [k for k in kanit if kanit_arsivde_m[k]]

            t1 = time.perf_counter()
            soru_ad = takma_ad_duzelt(s["soru"], orn["konusmacilar"])
            tmask = tarih_maskesi(s["soru"], mesajlar)
            uygun = arsiv.copy()
            if tmask is not None and (uygun & tmask).sum() >= 1:
                uygun = uygun & tmask
            bm = BM(soru_ad)
            q_e = gom([soru_ad], "soru")[0]
            e = E @ q_e
            q_kok = kokler(nlp, [s["soru"]], ("NOUN", "VERB", "ADJ"))[0]
            kok_p = np.array([len(q_kok & k) for k in mesaj_kok], float)
            adlar = {k for k in orn["konusmacilar"] if k.split()[0].lower() in soru_ad.lower()}
            kon_p = np.isin(konusmaci, list(adlar)).astype(float)

            def komsulu(liste):
                return birlesim(liste, [j for m in liste for j in (m - 1, m + 1) if 0 <= j < M])

            temel = komsulu(birlesim(ilk_k(bm, uygun, 5), ilk_k(e, uygun, 5)))
            kok = komsulu(birlesim(ilk_k(bm + VARLIK_KOK * kok_p, uygun, 5), ilk_k(e, uygun, 5)))
            varlik = komsulu(
                birlesim(
                    ilk_k(bm + VARLIK_KOK * kok_p + VARLIK_KONUSMACI * kon_p, uygun, 5), ilk_k(e, uygun, 5)
                )
            )
            sureler.setdefault("arama_soru_basi", []).append(time.perf_counter() - t1)

            kart_listesi = []
            if KART_EK:
                kisiler = {
                    k.split()[0]
                    for k in orn["konusmacilar"]
                    if re.search(rf"\b{re.escape(k.split()[0])}\b", soru_ad)
                }
                kart_listesi = kart_aramasi(
                    olaylar, olay_mesaj, olay_E, q_e, kisiler, set(temel), max(KART_EK)
                )
            kosullar = {
                "tam": (None, []),
                "hafizasiz": ("hepsi", []),
                "streaming": ("streaming", []),
                "vram_sas": ("sas", []),
                "en_iyi_04": ("sas", temel),
                "en_iyi_kok": ("sas", kok),
                "en_iyi_varlik": ("sas", varlik),
                "kontrol_kahin": ("sas", kanit_ars),
            }
            for k in KART_EK:
                kosullar[f"en_iyi_kart_{k}"] = ("sas", temel + kart_listesi[:k])
            if ARG.kosullar:
                istenen = [x.strip() for x in ARG.kosullar.split(",")]
                kosullar = {k: v for k, v in kosullar.items() if k in istenen}
            cevaplar = {}
            for ad, (vram, getir) in kosullar.items():
                if vram is None:
                    st = np.zeros(T, bool)
                elif vram == "hepsi":
                    st = aday_tok
                else:
                    st = sil[vram] & ~np.isin(tok_mesaj, getir) if getir else sil[vram]
                k_ = 0.0 if vram is None else lp_tam - cevap_logp(model, cache, T, qa, cb, st)
                t2 = time.perf_counter()
                tahmin = uret(model, tok, cache, T, soru_ids, st)
                sureler.setdefault("uretim_soru_kosul", []).append(time.perf_counter() - t2)
                cevaplar[ad] = tahmin
                satirlar.append(
                    dict(
                        model=KISA,
                        sohbet=orn["id"],
                        soru_no=si,
                        tur=s["tur"],
                        soru=s["soru"],
                        cevap=s["cevap"],
                        bilgilendirici=bilgilendirici,
                        kosul=ad,
                        kayip=k_,
                        kayip_tok=k_ / max(1, n_cevap),
                        n_cevap=n_cevap,
                        tahmin=tahmin,
                        f1=f1_puani(tahmin, s["cevap"], s["tur"]),
                        icerir=icerir(tahmin, s["cevap"]),
                        n_getirilen=len(getir),
                        token_getirilen=int((np.isin(tok_mesaj, getir) & sil["sas"]).sum()) if getir else 0,
                        token_gorulen=int(T - st.sum()),
                        kanit_sayisi=len(kanit),
                        kanit_arsivde=len(kanit_ars),
                        isabet=(
                            np.isin(kanit_ars, getir).mean()
                            if (kanit_ars and getir)
                            else (0.0 if kanit_ars else np.nan)
                        ),
                        tarih_bulundu=tmask is not None,
                        ad_degisti=soru_ad != s["soru"],
                        arsiv_sql=sql_bilgi["sql"],
                        sql_ayni=sql_bilgi["ayni"],
                    )
                )
            ornekler.append(
                dict(
                    sohbet=orn["id"],
                    tur=s["tur"],
                    soru=s["soru"],
                    cevap=s["cevap"],
                    bilgilendirici=bilgilendirici,
                    **{
                        f"tahmin_{k}": v
                        for k, v in cevaplar.items()
                        if k in ("tam", "vram_sas", "en_iyi_04", "en_iyi_varlik", "kontrol_kahin")
                        or k.startswith("en_iyi_kart_")
                    },
                )
            )

        print(
            f"  {orn['id']}: {T} token, {M} mesaj, {len(orn['sorular'])} soru ({bilgili} bilgilendirici), "
            f"{time.perf_counter() - t0:.0f} sn",
            flush=True,
        )
        del cache
        bosalt()

    if not satirlar:
        raise SystemExit("Hiç soru işlenmedi.")
    df = pd.DataFrame(satirlar)
    if CIHAZ == "cuda":
        print(f"Tepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    yol = f"sonuclar/csv/f1_locomo_{KISA}_{ARG.istem}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    yol_o = f"sonuclar/csv/f1_ornekler_{KISA}_{ARG.istem}_{ZAMAN}.csv"
    pd.DataFrame(ornekler).to_csv(yol_o, index=False)
    rapor(df)
    print("\nSüreler (ortanca, ms) — UYARI: 2b'ye kadar güvenilir sayılmaz:")
    for ad, v in sureler.items():
        print(f"  {ad:<26}: {np.median(v) * 1000:9.1f}")
    if CIHAZ == "cuda":
        print(
            f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (tam önbellek dahil; benzetim)"
        )
    print(f"\nCSV: {yol}\n     {yol_o}")


def _ga(f, rng):
    b = f[rng.integers(0, len(f), (4000, len(f)))].mean(1)
    return f.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def rapor(df):
    rng = np.random.default_rng(0)
    sira = list(dict.fromkeys(df.kosul))
    for baslik, g in [("TÜM SORULAR", df), ("BİLGİLENDİRİCİ SORULAR", df[df.bilgilendirici])]:
        n = g.groupby(["sohbet", "soru_no"]).ngroups
        print(f"\n===== {baslik} ({n} soru) =====")
        if n < 4:
            print("Analiz için çok az soru.")
            continue
        t = (
            g.groupby("kosul")
            .agg(
                f1=("f1", "mean"),
                icerir=("icerir", "mean"),
                kayip=("kayip", "mean"),
                ortanca=("kayip", "median"),
                iskalama=("kayip", lambda v: (v > ESIK_ISKALAMA).mean()),
                isabet=("isabet", "mean"),
                token_getirilen=("token_getirilen", "mean"),
                token_gorulen=("token_gorulen", "mean"),
            )
            .reindex(sira)
        )
        print("(f1/icerir: büyük daha iyi; kayıp: küçük daha iyi, tam = 0)")
        print(t.round(3).to_string())
        print("\nSoru türüne göre F1 [kat1 çok kanıtlı, kat2 zaman, kat3 açık uçlu, kat4 tek kanıtlı]")
        print(
            g.pivot_table(index="tur", columns="kosul", values="f1", aggfunc="mean")
            .reindex(columns=sira)
            .round(3)
            .to_string()
        )
        for taban in ["tam", "en_iyi_04"]:
            if taban not in sira:
                continue
            tb = g[g.kosul == taban].set_index(["sohbet", "soru_no"])
            print(
                f"\n{taban} koşuluna göre fark, eşleştirilmiş bootstrap %95 GA (F1: pozitif = daha iyi; kayıp: pozitif = daha iyi)"
            )
            for k in sira:
                if k == taban:
                    continue
                v = g[g.kosul == k].set_index(["sohbet", "soru_no"])
                f1f = (v.f1 - tb.f1).dropna().to_numpy()
                kf = (tb.kayip - v.kayip).dropna().to_numpy()
                if len(f1f) < 4:
                    continue
                a = _ga(f1f, rng)
                b = _ga(kf, rng)
                print(
                    f"  {k:<16} F1 {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]   kayıp {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]"
                )


if __name__ == "__main__":
    main()
