import argparse
import bisect
import copy
import datetime
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from ortak import CIHAZ, bosalt, yuzdelik

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
ap.add_argument("--kelime", type=int, default=600, help="samanlık uzunluğu (kelime)")
ap.add_argument("--paket", type=int, default=32, help="kâhin ölçümünde aynı anda çalışan deneme sayısı")
ap.add_argument("--metin", default=None, help="WikiText yerine yerel bir metin dosyası")
ap.add_argument("--hizli", action="store_true", help="tek örnekle kod testi")
ap.add_argument(
    "--tur",
    default="otomatik",
    choices=["otomatik", "bf16", "fp16", "fp32"],
    help="sayı türü; otomatik = kart destekliyorsa bf16 (fp16, Qwen2.5-1.5B'de taşıp NaN veriyor)",
)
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
SON_PENCERE = 32
BUTCELER = [0.10, 0.25, 0.50]
PENCERELER = [0, 1, 2]
DERINLIKLER = [0.1, 0.5, 0.9]
TOHUM = 0

IGNELER = [
    (
        "The secret number of the Meram lighthouse is 4719.",
        "What is the secret number of the Meram lighthouse?",
        " 4719",
    ),
    (
        "Every pilot of the Kayra Air company has exactly two children.",
        "How many children does every pilot of the Kayra Air company have?",
        " two",
    ),
    (
        "The favourite colour of the old wizard Tarkan is violet.",
        "What is the favourite colour of the old wizard Tarkan?",
        " violet",
    ),
    (
        "The capital of the floating island of Zelvora is Brannick.",
        "What is the capital of the floating island of Zelvora?",
        " Brannick",
    ),
    (
        "The robot named Pelin was built in the year 1987.",
        "In which year was the robot named Pelin built?",
        " 1987",
    ),
]


def ornekler_kur(metin):
    rng = np.random.default_rng(TOHUM)
    kelimeler = metin.split()
    liste = []
    igneler = IGNELER[:1] if ARG.hizli else IGNELER
    derinlikler = DERINLIKLER[1:2] if ARG.hizli else DERINLIKLER
    for i, (igne, soru, cevap) in enumerate(igneler):
        for d in derinlikler:
            bas = int(rng.integers(0, len(kelimeler) - ARG.kelime))
            parca = kelimeler[bas : bas + ARG.kelime]
            k = int(d * len(parca))
            on, arka = " ".join(parca[:k]), " ".join(parca[k:])
            baglam = f"{on} {igne} {arka}"
            ns = len(on) + 1
            liste.append(
                dict(
                    igne_no=i,
                    derinlik=d,
                    baglam=baglam,
                    igne_aralik=(ns, ns + len(igne)),
                    soru=soru,
                    cevap=cevap,
                )
            )
    return liste


def kelimelere_bol(tok, baglam):
    enc = tok(baglam, return_offsets_mapping=True, add_special_tokens=False)
    kelime_aralik = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]+", baglam)]
    baslar = [a for a, _ in kelime_aralik]
    tok_kelime, onceki = [], 0
    for s, e in enc["offset_mapping"]:
        parca = baglam[s:e]
        bosluksuz = len(parca) - len(parca.lstrip())
        if parca.strip() == "":
            tok_kelime.append(onceki)
            continue
        onceki = max(0, bisect.bisect_right(baslar, s + bosluksuz) - 1)
        tok_kelime.append(onceki)
    return enc["input_ids"], np.array(tok_kelime), kelime_aralik


@torch.no_grad()
def baglami_oku(model, ids, ilgi_katman):
    yakala = {}

    def kanca(i):
        def _f(_, girdi):
            yakala[i] = girdi[0][0].float()

        return _f

    katmanlar = model.model.layers
    tutucu = [katmanlar[i].mlp.down_proj.register_forward_pre_hook(kanca(i)) for i in ilgi_katman]
    x = torch.tensor([ids], device=model.device)
    T = x.shape[1]
    with torch.no_grad():
        out = model.model(input_ids=x, use_cache=True, output_attentions=True)
    for h in tutucu:
        h.remove()

    h2o = torch.zeros(T, device=model.device)
    son = torch.zeros(T, device=model.device)
    for a in out.attentions:
        a = a[0].float()
        h2o += a.sum(dim=(0, 1))
        son += a[:, -SON_PENCERE:, :].sum(dim=(0, 1))
    del out.attentions

    gizli = out.last_hidden_state[0]
    sas = torch.full((T,), float("nan"), device=model.device)
    for a in range(0, T - 1, 256):
        b = min(T - 1, a + 256)
        lp = F.log_softmax(model.lm_head(gizli[a:b]).float(), dim=-1)
        sas[a + 1 : b + 1] = -lp.gather(1, x[0, a + 1 : b + 1, None])[:, 0]
        del lp

    ilgi = torch.zeros(T, device=model.device)
    for i in ilgi_katman:
        A = yakala[i]
        konu = A[KORU_BAS:].mean(0, keepdim=True)
        ilgi += F.cosine_similarity(A, konu, dim=-1)
    ilgi /= len(ilgi_katman)

    puan = dict(
        h2o=h2o.cpu().numpy(),
        son_pencere=son.cpu().numpy(),
        saskinlik_ham=sas.cpu().numpy(),
        ilgi_ham=ilgi.cpu().numpy(),
    )
    return out.past_key_values, puan


@torch.no_grad()
def cevap_logp(model, onbellek, T, qa_ids, cevap_bas, sil_listesi):
    sonuc = []
    L = len(qa_ids)
    hedef = torch.tensor(qa_ids[cevap_bas:], device=model.device)
    for a in range(0, len(sil_listesi), ARG.paket):
        grup = sil_listesi[a : a + ARG.paket]
        B = len(grup)
        c = copy.deepcopy(onbellek)
        c.batch_repeat_interleave(B)
        maske = torch.ones(B, T + L, dtype=torch.long, device=model.device)
        for j, sil in enumerate(grup):
            if len(sil):
                maske[j, torch.as_tensor(sil, device=model.device)] = 0
        ids = torch.tensor([qa_ids], device=model.device).expand(B, -1)
        konum = torch.arange(T, T + L, device=model.device).expand(B, -1)
        with torch.no_grad():
            lg = model(
                input_ids=ids, attention_mask=maske, position_ids=konum, past_key_values=c, use_cache=True
            ).logits
        lp = F.log_softmax(lg[:, cevap_bas - 1 : L - 1].float(), dim=-1)
        sonuc += lp.gather(2, hedef.expand(B, -1)[..., None])[..., 0].sum(1).tolist()
        del c, lg, lp
    return np.array(sonuc)


def sec(skor, aday, butce, pencere):
    hedef = int(round(butce * len(aday)))
    aday_k = set(aday.tolist())
    secili = set()
    for w in aday[np.argsort(-skor[aday], kind="stable")]:
        for j in [w] + [w + s * d for d in range(1, pencere + 1) for s in (-1, 1)]:
            if len(secili) >= hedef:
                return secili
            if j in aday_k:
                secili.add(j)
    return secili


def main():
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from veri import wikitext

    os.makedirs("sonuclar/csv", exist_ok=True)

    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = (
        AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR, attn_implementation="eager")
        .to(CIHAZ)
        .eval()
    )
    n = model.config.num_hidden_layers
    ilgi_katman = sorted({n // 3, n // 2, (2 * n) // 3})
    ornekler = ornekler_kur(wikitext(ARG.metin))
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   {len(ornekler)} örnek × ~{ARG.kelime} kelime   "
        f"ilgi katmanları: {ilgi_katman}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    kelime_sat, ozet_sat = [], []
    rng = np.random.default_rng(TOHUM)
    for oi, orn in enumerate(ornekler):
        t0 = time.perf_counter()
        ids, tok_kelime, kelime_aralik = kelimelere_bol(tok, orn["baglam"])
        T, W = len(ids), len(kelime_aralik)
        soru_ids = tok(f"\n\nQuestion: {orn['soru']}\nAnswer:", add_special_tokens=False)["input_ids"]
        cevap_ids = tok(orn["cevap"], add_special_tokens=False)["input_ids"]
        qa_ids, cevap_bas = soru_ids + cevap_ids, len(soru_ids)

        onbellek, p = baglami_oku(model, ids, ilgi_katman)

        p["saskinlik"] = yuzdelik(p["saskinlik_ham"])
        p["ilgi"] = yuzdelik(p["ilgi_ham"])
        p["onem"] = p["saskinlik"] * p["ilgi"]
        kelime_puan = {}
        for ad in ["h2o", "son_pencere", "saskinlik", "ilgi", "onem", "saskinlik_ham", "ilgi_ham"]:
            v = np.full(W, -np.inf)
            np.maximum.at(v, tok_kelime, np.nan_to_num(p[ad], nan=-np.inf))
            kelime_puan[ad] = v
        kelime_puan["rastgele"] = rng.random(W)

        korunan = set(tok_kelime[:KORU_BAS].tolist()) | set(tok_kelime[-KORU_SON:].tolist())
        aday = np.array([w for w in range(W) if w not in korunan])
        kelime_tok = [np.where(tok_kelime == w)[0] for w in range(W)]
        ns, ne = orn["igne_aralik"]
        igne = np.array([a < ne and b > ns for a, b in kelime_aralik])

        lp_tam = cevap_logp(model, onbellek, T, qa_ids, cevap_bas, [np.array([], int)])[0]
        if not np.isfinite(lp_tam):
            raise RuntimeError(
                "log p(cevap) NaN/sonsuz çıktı: büyük ihtimalle 16-bit taşma. "
                "--tur bf16 ya da --tur fp32 ile tekrar dene."
            )
        lp_tek = cevap_logp(model, onbellek, T, qa_ids, cevap_bas, [kelime_tok[w] for w in aday])
        kahin = np.full(W, np.nan)
        kahin[aday] = lp_tam - lp_tek
        kelime_puan["kahin"] = np.nan_to_num(kahin, nan=-np.inf)

        tum_aday = np.concatenate([kelime_tok[w] for w in aday])
        igne_tok = np.concatenate([kelime_tok[w] for w in np.where(igne)[0]])
        lp_hepsi, lp_ignesiz = cevap_logp(model, onbellek, T, qa_ids, cevap_bas, [tum_aday, igne_tok])
        bilgilendirici = (lp_tam - lp_hepsi) > 1.0

        pozitif = np.clip(kahin[aday], 0, None)
        isler, etiket = [], []
        for ad in ["rastgele", "h2o", "son_pencere", "saskinlik", "ilgi", "onem", "kahin"]:
            pencereler = PENCERELER if ad in ("onem", "saskinlik") else [0]
            for b in BUTCELER:
                for pw in pencereler:
                    secili = sec(kelime_puan[ad], aday, b, pw)
                    silinen = [w for w in aday if w not in secili]
                    isler.append(
                        np.concatenate([kelime_tok[w] for w in silinen]) if silinen else np.array([], int)
                    )
                    etiket.append((ad, b, pw, secili))
        lp_yontem = cevap_logp(model, onbellek, T, qa_ids, cevap_bas, isler)

        rho = {}
        for ad in ["rastgele", "h2o", "son_pencere", "saskinlik", "ilgi", "onem"]:
            rho[ad] = pd.Series(kelime_puan[ad][aday]).corr(pd.Series(kahin[aday]), method="spearman")
        for (ad, b, pw, secili), lp in zip(etiket, lp_yontem):
            s = np.array(sorted(secili), dtype=int)
            ozet_sat.append(
                dict(
                    model=KISA,
                    ornek=oi,
                    igne_no=orn["igne_no"],
                    derinlik=orn["derinlik"],
                    yontem=ad,
                    butce=b,
                    pencere=pw,
                    kayip=lp_tam - lp,
                    kapsama=(
                        (pozitif[np.isin(aday, s)].sum() / pozitif.sum()) if pozitif.sum() > 0 else np.nan
                    ),
                    igne_kapsama=igne[s].sum() / max(1, igne[aday].sum()),
                    spearman=rho.get(ad, np.nan),
                    bilgilendirici=bilgilendirici,
                )
            )

        for w in range(W):
            a, b = kelime_aralik[w]
            kelime_sat.append(
                dict(
                    model=KISA,
                    ornek=oi,
                    kelime_no=w,
                    kelime=orn["baglam"][a:b],
                    igne=bool(igne[w]),
                    aday=w in set(aday.tolist()),
                    kahin=kahin[w],
                    **{
                        ad: kelime_puan[ad][w]
                        for ad in [
                            "h2o",
                            "son_pencere",
                            "saskinlik_ham",
                            "ilgi_ham",
                            "saskinlik",
                            "ilgi",
                            "onem",
                        ]
                    },
                )
            )

        print(
            f"  örnek {oi + 1}/{len(ornekler)}  T={T} token, {len(aday)} aday kelime  "
            f"log p(cevap): tam {lp_tam:.2f} | iğnesiz {lp_ignesiz:.2f} | hepsi silinmiş {lp_hepsi:.2f}"
            f"{'' if bilgilendirici else '  ! bilgilendirici değil'}  ({time.perf_counter() - t0:.0f} sn)"
        )
        del onbellek
        bosalt()

    kel = pd.DataFrame(kelime_sat)
    oz = pd.DataFrame(ozet_sat)
    yol_k = f"sonuclar/csv/pilot_kelime_{KISA}_{ZAMAN}.csv"
    yol_o = f"sonuclar/csv/pilot_ozet_{KISA}_{ZAMAN}.csv"
    kel.to_csv(yol_k, index=False)
    oz.to_csv(yol_o, index=False)

    gecerli = oz[oz.bilgilendirici]
    print(
        f"\nBilgilendirici örnek: {gecerli.ornek.nunique()}/{oz.ornek.nunique()} "
        "(model iğneyi kullanabiliyorsa)."
    )
    if len(gecerli):
        tablo = (
            gecerli.groupby(["butce", "yontem", "pencere"])[["kayip", "kapsama", "igne_kapsama", "spearman"]]
            .mean()
            .round(3)
        )
        print("\nOrtalama (kayıp: küçük daha iyi; diğerleri: büyük daha iyi)")
        print(tablo.to_string())
    if CIHAZ == "cuda":
        print(f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"\nCSV: {yol_k}\n     {yol_o}")


if __name__ == "__main__":
    main()
