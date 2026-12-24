import argparse
import datetime
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ortak import (
    AYLAR,
    BM25,
    CIHAZ,
    Gomucu,
    _anahtarlar,
    birlesim,
    bosalt,
    cevap_logp,
    ilk_k,
    kelime_gruplari,
    kelimelere_bol,
    locomo,
    sec,
    soru_tarihi,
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
ap.add_argument("--butce", type=float, default=0.25)
ap.add_argument("--en_cok_token", type=int, default=26000)
ap.add_argument("--parca", type=int, default=2048)
ap.add_argument("--tur", default="otomatik", choices=["otomatik", "bf16", "fp16", "fp32"])
ap.add_argument("--hizli", action="store_true", help="1 sohbet, 6 soru")
ARG = ap.parse_args()

if CIHAZ == "cpu" or ARG.tur == "fp32":
    TUR = torch.float32
elif ARG.tur == "fp16" or (ARG.tur == "otomatik" and not torch.cuda.is_bf16_supported()):
    TUR = torch.float16
else:
    TUR = torch.bfloat16
KISA = os.path.basename(ARG.model.rstrip("/\\"))
ZAMAN = datetime.datetime.now().strftime("%Y%m%d_%H%M")

KORU_BAS, KORU_SON = 4, 32
PENCERE = 2
CEVAP_EN_COK = 32
ESIK_ISKALAMA = 3.0
TOHUM = 0
ZAMIR_PENCERE = 256
ZAMIRLER = {"it", "its", "they", "them", "their", "he", "him", "his", "she", "her", "this", "these", "those"}
AY_ADI = {v: k.capitalize() for k, v in AYLAR.items()}
GUNLER = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SAYILAR = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "a few": 3,
    "a couple of": 2,
    "couple of": 2,
    "few": 3,
}
ZAMAN_ISIMLERI = {
    "yesterday",
    "today",
    "tomorrow",
    "tonight",
    "week",
    "weekend",
    "month",
    "year",
    "day",
    "days",
    "weeks",
    "months",
    "years",
    "morning",
    "evening",
    "night",
    "time",
    "moment",
}
SELAMLASMA = {
    "hey",
    "hi",
    "hello",
    "thanks",
    "thank",
    "wow",
    "yeah",
    "good",
    "great",
    "cool",
    "awesome",
    "sure",
}


@torch.no_grad()
def oku_kart(model, ids, tok_kelime, zamir_tok, isim_kelime):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    T = len(ids)
    cfg = model.config
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    n = cfg.num_hidden_layers
    koref_katman = sorted({n // 3, n // 2, (2 * n) // 3})
    katmanlar = model.model.layers
    q_yakala = {}

    def kanca(i):
        def _f(_, __, cikti):
            q_yakala[i] = cikti

        return _f

    tut = [katmanlar[i].self_attn.q_proj.register_forward_hook(kanca(i)) for i in koref_katman]

    x = torch.tensor([ids], device=model.device)
    sinir = sorted(set(list(range(0, T, ARG.parca)) + [T]))
    cache = DynamicCache()
    sas = np.full(T, np.nan)
    isaret = {}
    zamir_pos = np.where(zamir_tok)[0]
    onceki = None
    try:
        for a, b in zip(sinir[:-1], sinir[1:]):
            h = model.model(
                input_ids=x[:, a:b],
                past_key_values=cache,
                use_cache=True,
                position_ids=torch.arange(a, b, device=model.device)[None],
            ).last_hidden_state[0]
            if onceki is not None:
                sas[a] = -F.log_softmax(onceki, -1)[ids[a]].item()
            for c in range(0, b - a, 256):
                d = min(b - a, c + 256)
                lp = F.log_softmax(model.lm_head(h[c:d]).float(), dim=-1)
                hs = min(d, b - a - 1)
                if hs > c:
                    hedef = x[0, a + c + 1 : a + hs + 1]
                    sas[a + c + 1 : a + hs + 1] = (
                        (-lp[: hs - c].gather(1, hedef[:, None])[:, 0]).cpu().numpy()
                    )
                if d == b - a:
                    onceki = lp[-1]
                del lp
            del h
            pz = zamir_pos[(zamir_pos >= a) & (zamir_pos < b) & (zamir_pos > 0)]
            if len(pz):
                toplam = {int(t): None for t in pz}
                for i in koref_katman:
                    q = q_yakala[i][0, torch.as_tensor(pz - a, device=model.device)]
                    q = q.view(1, len(pz), H, hd).transpose(1, 2)
                    cos, sin = model.model.rotary_emb(q, torch.as_tensor(pz, device=model.device)[None])
                    q = apply_rotary_pos_emb(q, q, cos, sin)[0][0]
                    K = _anahtarlar(cache, i)[0]
                    for j, t in enumerate(pz):
                        ws = max(0, int(t) - ZAMIR_PENCERE)
                        k = K[:, ws:t].repeat_interleave(H // KV, dim=0)
                        p = ((q[:, j : j + 1].float() @ k.float().transpose(-1, -2)) * hd**-0.5).softmax(-1)
                        p = p.mean(0)[0].cpu().numpy()
                        toplam[int(t)] = p if toplam[int(t)] is None else toplam[int(t)] + p
                for t, p in toplam.items():
                    ws = max(0, t - ZAMIR_PENCERE)
                    kel = tok_kelime[ws:t]
                    puan = {}
                    for w, v in zip(kel, p):
                        if isim_kelime[w] and w != tok_kelime[t]:
                            puan[w] = puan.get(w, 0.0) + float(v)
                    if puan:
                        isaret[int(tok_kelime[t])] = max(puan, key=puan.get)
            q_yakala.clear()
    finally:
        for t in tut:
            t.remove()
    return cache, sas, isaret


def _ay_ekle(d, k):
    y, m = d.year + (d.month - 1 + k) // 12, (d.month - 1 + k) % 12 + 1
    return datetime.date(y, m, 1)


def tarih_metni(d, hassasiyet):
    if hassasiyet == "gun":
        return f"{d.day} {AY_ADI[d.month]} {d.year}"
    if hassasiyet == "ay":
        return f"{AY_ADI[d.month]} {d.year}"
    return str(d.year)


def goreli_tarihler(metin, S):
    if S is None:
        return []
    t, cikti = metin.lower(), []
    for kalip, fark in [
        (r"\bthe day before yesterday\b", -2),
        (r"\byesterday\b|\blast night\b", -1),
        (r"\btoday\b|\btonight\b|\bthis (morning|afternoon|evening)\b", 0),
        (r"\btomorrow\b", 1),
    ]:
        if re.search(kalip, t):
            cikti.append((S + datetime.timedelta(days=fark), "gun"))
    if re.search(r"\blast week\b", t):
        cikti.append((S - datetime.timedelta(days=7), "gun"))
    if re.search(r"\bnext week\b", t):
        cikti.append((S + datetime.timedelta(days=7), "gun"))
    if re.search(r"\blast weekend\b", t):
        cikti.append((S - datetime.timedelta(days=(S.weekday() - 5) % 7 or 7), "gun"))
    if re.search(r"\bthis weekend\b", t):
        cikti.append((S + datetime.timedelta(days=(5 - S.weekday()) % 7), "gun"))
    if re.search(r"\blast month\b", t):
        cikti.append((_ay_ekle(S, -1), "ay"))
    if re.search(r"\bnext month\b", t):
        cikti.append((_ay_ekle(S, 1), "ay"))
    if re.search(r"\blast year\b", t):
        cikti.append((datetime.date(S.year - 1, 1, 1), "yil"))
    if re.search(r"\bnext year\b", t):
        cikti.append((datetime.date(S.year + 1, 1, 1), "yil"))
    for m in re.finditer(r"\blast (" + "|".join(GUNLER) + r")\b", t):
        g = GUNLER.index(m.group(1))
        cikti.append((S - datetime.timedelta(days=(S.weekday() - g) % 7 or 7), "gun"))
    sayi_re = r"(\d+|a couple of|couple of|a few|few|an|a|one|two|three|four|five|six|seven|eight|nine|ten)"
    for m in re.finditer(sayi_re + r" (day|week|month|year)s? ago\b", t):
        k = int(m.group(1)) if m.group(1).isdigit() else SAYILAR[m.group(1)]
        birim = m.group(2)
        if birim == "day":
            cikti.append((S - datetime.timedelta(days=k), "gun"))
        elif birim == "week":
            cikti.append((S - datetime.timedelta(days=7 * k), "gun"))
        elif birim == "month":
            cikti.append((_ay_ekle(S, -k), "ay"))
        else:
            cikti.append((datetime.date(S.year - k, 1, 1), "yil"))
    d = tarih_coz(metin)
    if d:
        cikti.append((d, "gun"))
    for m in re.finditer(r"\b(?:in|since|back in) (19\d\d|20\d\d)\b", t):
        cikti.append((datetime.date(int(m.group(1)), 1, 1), "yil"))
    return cikti


def tarih_maskesi_olay(soru, mesajlar, olaylar):
    t = soru_tarihi(soru)
    if t is None:
        return None
    tur, deger = t
    maske = np.zeros(len(mesajlar), bool)

    def uyar(d, has):
        if tur == "gun":
            return abs((d - deger).days) <= (7 if has == "gun" else 31)
        if tur == "ay":
            return (d.year, d.month) == deger if has != "yil" else d.year == deger[0]
        if tur == "ay_yilsiz":
            return d.month == deger and has != "yil"
        return d.year == deger

    for i, m in enumerate(mesajlar):
        adaylar = ([(m["tarih"], "gun")] if m["tarih"] else []) + olaylar[i]
        maske[i] = any(uyar(d, h) for d, h in adaylar)
    return maske if maske.any() else None


def kart_yap(alanlar, cikar=()):
    sira = ["date", "who", "did", "what", "about", "new", "names", "when"]
    parcalar = [f"{k}: {alanlar[k]}" for k in sira if alanlar.get(k) and k not in cikar]
    return " | ".join(parcalar)


def main():
    import spacy

    try:
        nlp = spacy.load(ARG.spacy_model)
    except OSError:
        raise SystemExit(f"spaCy modeli yok. Kur:  python -m spacy download {ARG.spacy_model}")
    os.makedirs("sonuclar/csv", exist_ok=True)
    rng = np.random.default_rng(TOHUM)
    n_soru = 6 if ARG.hizli else ARG.soru
    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    gom = Gomucu(ARG.gomme_model)
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   gömme (CPU): {ARG.gomme_model}   "
        f"spaCy: {ARG.spacy_model}   bütçe: {ARG.butce:.0%}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    satirlar, kart_ornek, sureler, istatistik = [], [], {}, []
    sohbet_say = 0
    for orn in locomo(ARG.dosya, n_soru, rng):
        if ARG.hizli and sohbet_say >= 1:
            break
        t0 = time.perf_counter()
        ids, tok_kelime, aralik = kelimelere_bol(tok, orn["metin"])
        T, W = len(ids), len(aralik)
        if T > ARG.en_cok_token:
            print(f"  {orn['id']}: {T} token > {ARG.en_cok_token}, atlandı")
            continue
        sohbet_say += 1
        mesajlar = orn["mesajlar"]
        M = len(mesajlar)
        grup = kelime_gruplari(aralik, mesajlar)
        mesaj_no = {m["id"]: i for i, m in enumerate(mesajlar)}
        metin = [orn["metin"][m["bas"] : m["son"]] for m in mesajlar]
        kelime_bas = {a: w for w, (a, _) in enumerate(aralik)}
        kelime_yazi = [orn["metin"][a:b] for a, b in aralik]

        ts = time.perf_counter()
        isim_kelime = np.zeros(W, bool)
        icerik_kelime = np.zeros(W, bool)
        roller = []
        for i, doc in enumerate(nlp.pipe(metin, batch_size=64)):
            bas = mesajlar[i]["bas"]
            kb = len(mesajlar[i]["konusmaci"]) + 1
            ozne, fiil, nesne, ozel = [], [], [], []
            for t in doc:
                if t.idx < kb:
                    continue
                w = kelime_bas.get(bas + t.idx)
                zaman_mi = t.ent_type_ in ("DATE", "TIME") or t.lower_ in ZAMAN_ISIMLERI
                if w is not None and t.pos_ in ("NOUN", "PROPN") and not zaman_mi and not t.is_stop:
                    isim_kelime[w] = True
                if (
                    w is not None
                    and t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "NUM")
                    and not t.is_stop
                    and len(t.text) > 1
                    and t.text.lower() not in SELAMLASMA
                ):
                    icerik_kelime[w] = True
                if t.dep_ in ("nsubj", "nsubjpass") and t.pos_ == "PROPN":
                    ozne.append(t.text)
                if t.pos_ == "VERB" and (t.dep_ == "ROOT" or (t.dep_ == "conj" and t.head.dep_ == "ROOT")):
                    fiil.append(t.lemma_)
                if (
                    t.dep_ in ("dobj", "pobj", "attr", "oprd", "nsubj", "nsubjpass")
                    and t.pos_ == "NOUN"
                    and not zaman_mi
                ):
                    nesne.append(t.lemma_)
            for e in doc.ents:
                if e.start_char >= kb and e.label_ in (
                    "PERSON",
                    "ORG",
                    "GPE",
                    "LOC",
                    "NORP",
                    "FAC",
                    "EVENT",
                    "WORK_OF_ART",
                    "PRODUCT",
                    "LANGUAGE",
                ):
                    ozel.append(e.text)
            roller.append(
                dict(
                    ozne=list(dict.fromkeys(ozne))[:3],
                    fiil=list(dict.fromkeys(fiil))[:3],
                    nesne=list(dict.fromkeys(nesne))[:5],
                    ozel=list(dict.fromkeys(ozel))[:5],
                )
            )
        sureler.setdefault("spacy_sohbet_basi", []).append(time.perf_counter() - ts)

        zamir_kelime = np.array([w.lower() in ZAMIRLER for w in kelime_yazi]) & (grup >= 0)
        ilk_tok = np.zeros(T, bool)
        ilk_tok[np.r_[0, np.where(np.diff(tok_kelime) != 0)[0] + 1]] = True
        zamir_tok = ilk_tok & zamir_kelime[tok_kelime]
        tz = time.perf_counter()
        cache, sas_tok, isaret = oku_kart(model, ids, tok_kelime, zamir_tok, isim_kelime)
        sureler.setdefault("okuma_ve_zamir_sohbet_basi", []).append(time.perf_counter() - tz)

        sas = np.full(W, -np.inf)
        np.maximum.at(sas, tok_kelime, np.nan_to_num(yuzdelik(sas_tok), nan=-np.inf))
        sas_ham = np.full(W, -np.inf)
        np.maximum.at(sas_ham, tok_kelime, np.nan_to_num(sas_tok, nan=-np.inf))

        korunan = np.zeros(W, bool)
        korunan[tok_kelime[:KORU_BAS]] = True
        korunan[tok_kelime[-KORU_SON:]] = True
        baslik = (grup == -1) & ~korunan
        aday_b = np.where(~korunan & ~baslik)[0]
        hedef = max(0, int(round(ARG.butce * (~korunan).sum())) - int(baslik.sum()))
        secili = sec(sas, aday_b, hedef, PENCERE) | baslik
        aday_tok = ~korunan[tok_kelime]
        tok_mesaj = grup[tok_kelime]
        sil = aday_tok & ~secili[tok_kelime]
        tut = secili | korunan
        oran = np.zeros(M)
        say = np.zeros(M)
        np.add.at(oran, grup[grup >= 0], tut[grup >= 0])
        np.add.at(say, grup[grup >= 0], 1)
        oran /= np.maximum(say, 1)
        arsiv = oran < 0.9
        kanit_arsivde_m = oran < 0.5

        olaylar = [goreli_tarihler(metin[i], mesajlar[i]["tarih"]) for i in range(M)]
        kartlar, isaret_say, zamir_say = [], 0, 0
        for i in range(M):
            ws = np.where(grup == i)[0]
            icerik = [w for w in ws if icerik_kelime[w]]
            k_yeni = max(3, math.ceil(0.3 * len(icerik)))
            yeni = [kelime_yazi[w] for w in sorted(sorted(icerik, key=lambda w: -sas_ham[w])[:k_yeni])]
            hedefler = []
            for w in ws:
                if zamir_kelime[w]:
                    zamir_say += 1
                    if w in isaret:
                        isaret_say += 1
                        hedefler.append(kelime_yazi[isaret[w]])
            S = mesajlar[i]["tarih"]
            alanlar = dict(
                date=tarih_metni(S, "gun") if S else "",
                who=", ".join([mesajlar[i]["konusmaci"]] + roller[i]["ozne"]),
                did=", ".join(roller[i]["fiil"]),
                what=", ".join(roller[i]["nesne"]),
                about=", ".join(dict.fromkeys(hedefler)),
                new=", ".join(dict.fromkeys(yeni)),
                names=", ".join(roller[i]["ozel"]),
                when=", ".join(dict.fromkeys(tarih_metni(d, h) for d, h in olaylar[i])),
            )
            kartlar.append(alanlar)
        istatistik.append(
            dict(
                sohbet=orn["id"],
                zamir=zamir_say,
                isaretli=isaret_say,
                olay_tarihli_mesaj=sum(bool(o) for o in olaylar),
                mesaj=M,
            )
        )
        for i in range(min(M, 60)):
            kart_ornek.append(
                dict(sohbet=orn["id"], mesaj=mesajlar[i]["id"], metin=metin[i], kart=kart_yap(kartlar[i]))
            )

        onceki = [""] + metin[:-1]
        bicim = {
            "taban_04": [
                f"[{mm['tarih_metni']}] {o} || {m}" if o else f"[{mm['tarih_metni']}] {m}"
                for o, m, mm in zip(onceki, metin, mesajlar)
            ],
            "kart": [kart_yap(k) for k in kartlar],
            "kart_metin": [f"{kart_yap(k)} || {m}" for k, m in zip(kartlar, metin)],
            "kart_metin_onceki": [f"{kart_yap(k)} || {o} || {m}" for k, o, m in zip(kartlar, onceki, metin)],
            "abl_about": [f"{kart_yap(k, ('about',))} || {m}" for k, m in zip(kartlar, metin)],
            "abl_new": [f"{kart_yap(k, ('new',))} || {m}" for k, m in zip(kartlar, metin)],
            "abl_rol": [
                f"{kart_yap(k, ('who', 'did', 'what', 'names'))} || {m}" for k, m in zip(kartlar, metin)
            ],
            "abl_when": [f"{kart_yap(k, ('when',))} || {m}" for k, m in zip(kartlar, metin)],
        }
        ta = time.perf_counter()
        E = {b: gom(v, "belge") for b, v in bicim.items()}
        BM = {b: BM25(v) for b, v in bicim.items()}
        sureler.setdefault("arsiv_kurma_sohbet_basi", []).append(time.perf_counter() - ta)

        bilgili = 0
        for si, s in enumerate(orn["sorular"]):
            on = "\n\nQuestion: "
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

            soru_ad = takma_ad_duzelt(s["soru"], orn["konusmacilar"])
            t1 = time.perf_counter()
            q_e = gom([soru_ad], "soru")[0]
            sureler.setdefault("e5_soru", []).append(time.perf_counter() - t1)
            m_oturum = tarih_maskesi(s["soru"], mesajlar)
            m_olay = tarih_maskesi_olay(s["soru"], mesajlar, olaylar)

            def ara(b, kb=5, ke=5, tmask=None):
                uygun = arsiv.copy()
                if tmask is not None and (uygun & tmask).any():
                    uygun &= tmask
                return birlesim(ilk_k(BM[b](soru_ad), uygun, kb), ilk_k(E[b] @ q_e, uygun, ke))

            def komsulu(lst):
                return birlesim(lst, [j for m in lst for j in (m - 1, m + 1) if 0 <= j < M])

            t2 = time.perf_counter()
            kosullar = {"vram_sas": []}
            kosullar["taban_04"] = ara("taban_04", tmask=m_oturum)
            kosullar["taban_04_komsu"] = komsulu(kosullar["taban_04"])
            kosullar["kart_yalniz"] = ara("kart", tmask=m_olay)
            kosullar["kart_metin"] = ara("kart_metin", tmask=m_olay)
            kosullar["kart_metin_otarih"] = ara("kart_metin", tmask=m_oturum)
            kosullar["kart_metin_onceki"] = ara("kart_metin_onceki", tmask=m_olay)
            kosullar["abl_about"] = ara("abl_about", tmask=m_olay)
            kosullar["abl_new"] = ara("abl_new", tmask=m_olay)
            kosullar["abl_rol"] = ara("abl_rol", tmask=m_olay)
            kosullar["abl_when"] = ara("abl_when", tmask=m_oturum)
            kosullar["kart_metin_komsu"] = komsulu(kosullar["kart_metin"])
            kosullar["kart_metin_10+10"] = ara("kart_metin", 10, 10, tmask=m_olay)
            kosullar["kontrol_kahin"] = kanit_ars
            sureler.setdefault("arama_tum_kosullar", []).append(time.perf_counter() - t2)

            for ad, getir in kosullar.items():
                st = sil & ~np.isin(tok_mesaj, getir) if len(getir) else sil
                k_ = lp_tam - cevap_logp(model, cache, T, qa, cb, st)
                satirlar.append(
                    dict(
                        model=KISA,
                        sohbet=orn["id"],
                        soru_no=si,
                        tur=s["tur"],
                        soru=s["soru"],
                        bilgilendirici=bilgilendirici,
                        kosul=ad,
                        kayip=k_,
                        kayip_tok=k_ / max(1, n_cevap),
                        n_cevap=n_cevap,
                        n_getirilen=len(getir),
                        token_getirilen=int((np.isin(tok_mesaj, getir) & sil).sum()) if len(getir) else 0,
                        kanit_sayisi=len(kanit),
                        kanit_arsivde=len(kanit_ars),
                        isabet=(np.isin(kanit_ars, getir).mean() if kanit_ars else np.nan),
                        tarih_oturum=m_oturum is not None,
                        tarih_olay=m_olay is not None,
                    )
                )

        print(
            f"  {orn['id']}: {T} token, {M} mesaj, {zamir_say} zamir ({isaret_say} işaretli), "
            f"{sum(bool(o) for o in olaylar)} olay tarihli mesaj, {len(orn['sorular'])} soru "
            f"({bilgili} bilgilendirici), {time.perf_counter() - t0:.0f} sn"
        )
        del cache
        bosalt()

    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/kart_locomo_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    yol_k = f"sonuclar/csv/kart_ornekleri_{KISA}_{ZAMAN}.csv"
    pd.DataFrame(kart_ornek).to_csv(yol_k, index=False)
    print("\nKart istatistikleri:")
    print(pd.DataFrame(istatistik).to_string(index=False))
    rapor(df)
    print("\nSüreler (ortanca, ms):")
    for ad, v in sureler.items():
        print(f"  {ad:<28}: {np.median(v) * 1000:9.1f}")
    if CIHAZ == "cuda":
        print(f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"\nCSV: {yol}\n     {yol_k}")


def rapor(df, taban="taban_04"):
    g = df[df.bilgilendirici]
    n = g.groupby(["sohbet", "soru_no"]).ngroups
    print(f"\nBilgilendirici soru: {n}/{df.groupby(['sohbet', 'soru_no']).ngroups}")
    if n < 4:
        print("Analiz için çok az soru.")
        return
    sira = list(dict.fromkeys(g.kosul))
    t = (
        g.groupby("kosul")
        .agg(
            ort=("kayip", "mean"),
            ortanca=("kayip", "median"),
            tok_basi=("kayip_tok", "mean"),
            iskalama=("kayip", lambda v: (v > ESIK_ISKALAMA).mean()),
            isabet=("isabet", "mean"),
            mesaj=("n_getirilen", "mean"),
            token=("token_getirilen", "mean"),
        )
        .reindex(sira)
    )
    print(
        "\nKoşullar (kayıp: küçük daha iyi; ıskalama: kayıp > 3 nat oranı; isabet: arşivdeki kanıtın bulunma oranı)"
    )
    print(t.round(3).to_string())
    rng = np.random.default_rng(0)
    b0 = g[g.kosul == taban].set_index(["sohbet", "soru_no"]).kayip
    print(f"\nTabana ({taban}) göre kazanç, eşleştirilmiş bootstrap %95 GA (pozitif = daha iyi)")
    for k in sira:
        if k == taban:
            continue
        v = g[g.kosul == k].set_index(["sohbet", "soru_no"]).kayip
        f = (b0 - v).dropna().to_numpy()
        if len(f) < 4:
            continue
        b = f[rng.integers(0, len(f), (4000, len(f)))].mean(1)
        print(f"  {k:<22} {f.mean():+7.3f}  [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
    secili = [
        k for k in ["vram_sas", "taban_04", "kart_metin", "kart_metin_komsu", "kontrol_kahin"] if k in sira
    ]
    print("\nSoru türüne göre ortalama kayıp")
    print(
        g[g.kosul.isin(secili)]
        .pivot_table(index="tur", columns="kosul", values="kayip", aggfunc="mean")
        .reindex(columns=secili)
        .round(3)
        .to_string()
    )
    print("\nSoru türüne göre isabet")
    print(
        g[g.kosul.isin(secili)]
        .pivot_table(index="tur", columns="kosul", values="isabet", aggfunc="mean")
        .reindex(columns=secili)
        .round(3)
        .to_string()
    )
    tek = g.drop_duplicates(["sohbet", "soru_no"])
    print(f"\nSorudan tarih çıkarılan oran: {tek.tarih_oturum.mean():.2f}")


if __name__ == "__main__":
    main()
