import argparse
import datetime
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ortak import (
    BM25,
    CIHAZ,
    Gomucu,
    birlesim,
    bosalt,
    cevap_logp,
    ilk_k,
    kelime_gruplari,
    kelimelere_bol,
    locomo,
    rrf_sira,
    sec,
    soru_gecisi,
    takma_ad_duzelt,
    tarih_maskesi,
    yuzdelik,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--gomme_model", default="intfloat/multilingual-e5-small")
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


@torch.no_grad()
def oku(model, ids, akt_katman):
    T = len(ids)
    x = torch.tensor([ids], device=model.device)
    sinir = sorted(set(list(range(0, T, ARG.parca)) + [T]))
    cache = DynamicCache()
    sas = np.full(T, np.nan)
    akt = []
    onceki = None
    for a, b in zip(sinir[:-1], sinir[1:]):
        out = model.model(
            input_ids=x[:, a:b],
            past_key_values=cache,
            use_cache=True,
            position_ids=torch.arange(a, b, device=model.device)[None],
            output_hidden_states=True,
        )
        akt.append(out.hidden_states[akt_katman][0].to("cpu", torch.float32))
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
    return cache, sas, torch.cat(akt).numpy()


def main():
    os.makedirs("sonuclar/csv", exist_ok=True)
    rng = np.random.default_rng(TOHUM)
    n_soru = 6 if ARG.hizli else ARG.soru
    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    akt_katman = model.config.num_hidden_layers // 2
    gom = Gomucu(ARG.gomme_model)
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   gömme (CPU): {ARG.gomme_model}   "
        f"bütçe: {ARG.butce:.0%}   aktivasyon katmanı: {akt_katman}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    satirlar, ornekler, sureler = [], [], {}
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

        cache, sas_tok, akt_tok = oku(model, ids, akt_katman)
        sas = np.full(W, -np.inf)
        np.maximum.at(sas, tok_kelime, np.nan_to_num(yuzdelik(sas_tok), nan=-np.inf))
        korunan = np.zeros(W, bool)
        korunan[tok_kelime[:KORU_BAS]] = True
        korunan[tok_kelime[-KORU_SON:]] = True
        baslik = (grup == -1) & ~korunan
        aday_b = np.where(~korunan & ~baslik)[0]
        hedef = max(0, int(round(ARG.butce * (~korunan).sum())) - int(baslik.sum()))
        secim = {
            "sas": sec(sas, aday_b, hedef, PENCERE) | baslik,
            "rastgele": sec(rng.random(W), aday_b, hedef, 0) | baslik,
        }
        aday_tok = ~korunan[tok_kelime]
        tok_mesaj = grup[tok_kelime]
        sil = {ad: aday_tok & ~s[tok_kelime] for ad, s in secim.items()}

        oran = {}
        for ad, s in secim.items():
            tut = s | korunan
            o = np.zeros(M)
            for m in range(M):
                k = grup == m
                o[m] = tut[k].mean() if k.any() else 0.0
            oran[ad] = o
        arsiv = {ad: o < 0.9 for ad, o in oran.items()}
        kanit_arsivde_m = oran["sas"] < 0.5

        onceki = [""] + metin[:-1]
        bicim = {
            "duz": metin,
            "baglamli": [f"{o} || {m}" if o else m for o, m in zip(onceki, metin)],
            "cok": [
                f"[{mm['tarih_metni']}] {o} || {m}" if o else f"[{mm['tarih_metni']}] {m}"
                for o, m, mm in zip(onceki, metin, mesajlar)
            ],
        }
        ta = time.perf_counter()
        E = {b: gom(v, "belge") for b, v in bicim.items()}
        BM = {b: BM25(v) for b, v in bicim.items()}
        sureler.setdefault("arsiv_kurma_sohbet_basi", []).append(time.perf_counter() - ta)

        A = np.zeros((M, akt_tok.shape[1]), np.float32)
        sayi = np.zeros(M)
        ok_ = tok_mesaj >= 0
        np.add.at(A, tok_mesaj[ok_], akt_tok[ok_])
        np.add.at(sayi, tok_mesaj[ok_], 1)
        A /= np.maximum(sayi, 1)[:, None]
        akt_ort = A.mean(0)
        A = A - akt_ort
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        del akt_tok

        bilgili = 0
        for si, s in enumerate(orn["sorular"]):
            on = "\n\nQuestion: "
            enc = tok(f"{on}{s['soru']}\nAnswer:", add_special_tokens=False, return_offsets_mapping=True)
            soru_ids = enc["input_ids"]
            icerik_bas = max(1, next(i for i, (a, _) in enumerate(enc["offset_mapping"]) if a >= len(on)))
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
            tmask = tarih_maskesi(s["soru"], mesajlar)
            t1 = time.perf_counter()
            q_e = {"duz": gom([s["soru"]], "soru")[0], "ad": gom([soru_ad], "soru")[0]}
            sureler.setdefault("e5_soru", []).append(time.perf_counter() - t1)

            def ara(bicim_ad, kb, ke, ad=False, tarih=False, vram="sas", ekstra=""):
                uygun = arsiv[vram].copy()
                if tarih and tmask is not None and (uygun & tmask).sum() >= 1:
                    uygun = uygun & tmask
                sorgu = (soru_ad if ad else s["soru"]) + ekstra
                bm = BM[bicim_ad](sorgu)
                e = E[bicim_ad] @ (gom([sorgu], "soru")[0] if ekstra else q_e["ad" if ad else "duz"])
                return birlesim(ilk_k(bm, uygun, kb), ilk_k(e, uygun, ke)), bm, e, uygun

            kosullar = {}
            kosullar["vram_rastgele"] = ("rastgele", [])
            kosullar["vram_sas"] = ("sas", [])
            _, bm0, e0, u0 = ara("duz", 0, 0)
            kosullar["2a_rrf5_duz"] = ("sas", ilk_k(rrf_sira([bm0, e0], u0), u0, 5))
            for b in ["duz", "baglamli", "cok"]:
                kosullar[f"bicim_{b}_5+5"] = ("sas", ara(b, 5, 5)[0])
            for kb, ke in [(3, 3), (10, 10), (20, 20), (10, 5), (5, 10)]:
                kosullar[f"kota_{kb}+{ke}"] = ("sas", ara("cok", kb, ke)[0])
            kosullar["cok_5+5_ad"] = ("sas", ara("cok", 5, 5, ad=True)[0])
            kosullar["cok_5+5_tarih"] = ("sas", ara("cok", 5, 5, tarih=True)[0])
            t2 = time.perf_counter()
            temel, bm_t, e_t, u_t = ara("cok", 5, 5, ad=True, tarih=True)
            sureler.setdefault("arama_tam_duzen", []).append(time.perf_counter() - t2)
            kosullar["cok_5+5_ad_tarih"] = ("sas", temel)
            komsu = birlesim(temel, [j for m in temel for j in (m - 1, m + 1) if 0 <= j < M])
            kosullar["cok_5+5_ad_tarih_komsu"] = ("sas", komsu)
            if temel:
                ikinci = ara("cok", 3, 3, ad=True, tarih=True, ekstra=" " + metin[temel[0]])[0]
                kosullar["cok_ad_tarih_iki_adim"] = ("sas", birlesim(temel, ikinci))
            q_akt, _ = soru_gecisi(model, cache, T, soru_ids, icerik_bas, sil["sas"], akt_katman)
            qa_v = q_akt - akt_ort
            qa_v /= np.linalg.norm(qa_v) + 1e-9
            akt_p = A @ qa_v
            kosullar["akt_5"] = ("sas", ilk_k(akt_p, arsiv["sas"], 5))
            kosullar["akt_5+bm25_5"] = ("sas", birlesim(ilk_k(bm_t, u_t, 5), ilk_k(akt_p, u_t, 5)))
            aday20 = birlesim(ilk_k(bm_t, u_t, 10), ilk_k(e_t, u_t, 10))
            if aday20:
                aday_mask = np.isin(tok_mesaj, aday20) & sil["sas"]
                if aday_mask.any():
                    if CIHAZ == "cuda":
                        torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    _, puan_tok = soru_gecisi(
                        model, cache, T, soru_ids, icerik_bas, sil["sas"], akt_katman, aday_tok=aday_mask
                    )
                    if CIHAZ == "cuda":
                        torch.cuda.synchronize()
                    sureler.setdefault("dikkat_secimi_gpu", []).append(time.perf_counter() - t3)
                    tm = tok_mesaj[aday_mask]
                    mp = {m: puan_tok[tm == m].max() for m in aday20 if (tm == m).any()}
                    sira = sorted(mp, key=lambda m: -mp[m])
                    kosullar["dikkat_20den_5"] = ("sas", sira[:5])
                    kosullar["dikkat_20den_10"] = ("sas", sira[:10])
            ars_idx = np.where(arsiv["sas"])[0]
            kosullar["kontrol_rastgele_10"] = (
                "sas",
                [int(i) for i in rng.choice(ars_idx, min(10, len(ars_idx)), replace=False)],
            )
            kosullar["kontrol_kahin"] = ("sas", kanit_ars)
            kosullar["kontrol_vram_rastgele_tam_duzen"] = (
                "rastgele",
                ara("cok", 5, 5, ad=True, tarih=True, vram="rastgele")[0],
            )

            for ad, (vram, getir) in kosullar.items():
                st = sil[vram] & ~np.isin(tok_mesaj, getir) if getir else sil[vram]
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
                        token_getirilen=int((np.isin(tok_mesaj, getir) & sil[vram]).sum()) if getir else 0,
                        kanit_sayisi=len(kanit),
                        kanit_arsivde=len(kanit_ars),
                        isabet=(np.isin(kanit_ars, getir).mean() if kanit_ars else np.nan),
                        tarih_bulundu=tmask is not None,
                        ad_degisti=soru_ad != s["soru"],
                    )
                )
                if ad == "cok_5+5_ad_tarih_komsu":
                    ornekler.append(
                        dict(
                            sohbet=orn["id"],
                            tur=s["tur"],
                            soru=s["soru"],
                            soru_ad=soru_ad,
                            cevap=s["cevap"],
                            kayip=k_,
                            bilgilendirici=bilgilendirici,
                            kanit=" || ".join(metin[k] for k in kanit)[:600],
                            getirilen=" || ".join(metin[m] for m in getir[:5])[:900],
                        )
                    )

        print(
            f"  {orn['id']}: {T} token, {M} mesaj, {len(orn['sorular'])} soru ({bilgili} bilgilendirici), "
            f"{time.perf_counter() - t0:.0f} sn"
        )
        del cache
        bosalt()

    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/iyilestirme_locomo_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    ok = pd.DataFrame(ornekler)
    ok = ok[ok.bilgilendirici].sort_values("kayip", ascending=False).head(20)
    yol_k = f"sonuclar/csv/iyilestirme_en_kotu_{KISA}_{ZAMAN}.csv"
    ok.to_csv(yol_k, index=False)
    rapor(df)
    print("\nSüreler (ortanca, ms):")
    for ad, v in sureler.items():
        print(f"  {ad:<26}: {np.median(v) * 1000:8.1f}")
    if CIHAZ == "cuda":
        print(f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"\nCSV: {yol}\n     {yol_k}")


def rapor(df):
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
    taban = g[g.kosul == "2a_rrf5_duz"].set_index(["sohbet", "soru_no"]).kayip
    print("\nTabana (2a_rrf5_duz) göre kazanç, eşleştirilmiş bootstrap %95 GA (pozitif = daha iyi)")
    for k in sira:
        if k in ("2a_rrf5_duz",):
            continue
        v = g[g.kosul == k].set_index(["sohbet", "soru_no"]).kayip
        f = (taban - v).dropna().to_numpy()
        if len(f) < 4:
            continue
        b = f[rng.integers(0, len(f), (4000, len(f)))].mean(1)
        print(f"  {k:<34} {f.mean():+7.3f}  [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")

    secili = [
        "vram_sas",
        "2a_rrf5_duz",
        "cok_5+5_ad_tarih",
        "cok_5+5_ad_tarih_komsu",
        "dikkat_20den_5",
        "kontrol_kahin",
    ]
    secili = [k for k in secili if k in sira]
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
    print(
        f"\nTarih bulunan soru oranı: {g.drop_duplicates(['sohbet', 'soru_no']).tarih_bulundu.mean():.2f}   "
        f"takma adı düzeltilen soru oranı: {g.drop_duplicates(['sohbet', 'soru_no']).ad_degisti.mean():.2f}"
    )


if __name__ == "__main__":
    main()
