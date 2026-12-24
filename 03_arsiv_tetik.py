import argparse
import bisect
import datetime
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ortak import CIHAZ, _kelimeler, _kirp, _maske, bosalt, cevap_logp, kelimelere_bol, sec, yuzdelik

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--gomme_model", default="intfloat/multilingual-e5-small")
ap.add_argument("--dosya", default="veri/locomo10.json")
ap.add_argument("--soru", type=int, default=40, help="sohbet başına soru (0 = hepsi)")
ap.add_argument("--butce", type=float, default=0.25)
ap.add_argument("--k", type=int, default=5, help="getirilecek mesaj sayısı")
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
ENTROPI_ADIM = 4
ESIK_KAYIP = 1.0
TOHUM = 0
ZAMAN_RE = re.compile(
    r"\b(when|what (date|day|year|month|time)|which (day|year|month|week)|how long|how many "
    r"(days|weeks|months|years)|before|after|since|until|ago|last (week|month|year)|"
    r"recently|first time|in \d{4})\b",
    re.I,
)


def auc(skor, etiket):
    skor, etiket = np.asarray(skor, float), np.asarray(etiket, bool)
    if etiket.all() or (~etiket).all():
        return np.nan
    sira = pd.Series(skor).rank().to_numpy()
    n1, n0 = etiket.sum(), (~etiket).sum()
    return (sira[etiket].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def locomo(dosya, n_soru, rng):
    d = json.load(open(dosya, encoding="utf-8"))
    for x in d:
        cv = x["conversation"]
        numaralar = sorted(int(k.split("_")[1]) for k in cv if re.fullmatch(r"session_\d+", k))
        parcalar, n, mesajlar = [], 0, []
        for s in numaralar:
            satir = f"{'' if n == 0 else chr(10) * 2}[Session {s} — {cv.get(f'session_{s}_date_time', '')}]\n"
            parcalar.append(satir)
            n += len(satir)
            for t in cv[f"session_{s}"]:
                satir = f"{t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    satir += f" [shares a photo: {t['blip_caption']}]"
                mesajlar.append((t["dia_id"], n, n + len(satir)))
                parcalar.append(satir + "\n")
                n += len(satir) + 1
        sorular = [q for q in x["qa"] if q.get("category") != 5 and "answer" in q]
        if n_soru and len(sorular) > n_soru:
            sorular = [sorular[i] for i in sorted(rng.choice(len(sorular), n_soru, replace=False))]
        yield dict(
            id=x["sample_id"],
            metin="".join(parcalar),
            mesajlar=mesajlar,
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


def kelime_gruplari(aralik, mesajlar):
    baslar = [a for _, a, _ in mesajlar]
    grup = np.full(len(aralik), -1)
    for w, (a, _) in enumerate(aralik):
        i = bisect.bisect_right(baslar, a) - 1
        if i >= 0 and a < mesajlar[i][2]:
            grup[w] = i
    return grup


@torch.no_grad()
def oku(model, ids):
    T = len(ids)
    x = torch.tensor([ids], device=model.device)
    sinir = sorted(set(list(range(0, T, ARG.parca)) + [T]))
    cache = DynamicCache()
    sas = np.full(T, np.nan)
    onceki = None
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
                sas[a + c + 1 : a + hs + 1] = (-lp[: hs - c].gather(1, hedef[:, None])[:, 0]).cpu().numpy()
            if d == b - a:
                onceki = lp[-1]
            del lp
        del h
    return cache, sas


@torch.no_grad()
def soru_sinyalleri(model, cache, T, soru_ids, icerik_bas, sil_tok):
    L = len(soru_ids)
    maske = _maske(T, L, sil_tok, model.device)
    lg = (
        model(
            input_ids=torch.tensor([soru_ids], device=model.device),
            attention_mask=maske,
            position_ids=torch.arange(T, T + L, device=model.device)[None],
            past_key_values=cache,
            use_cache=True,
        )
        .logits[0]
        .float()
    )
    lp = F.log_softmax(lg[icerik_bas - 1 : L - 1], -1)
    hedef = torch.tensor(soru_ids[icerik_bas:], device=model.device)
    s3 = (-lp.gather(1, hedef[:, None])).mean().item()
    son = lg[-1]
    ent = []
    eklenen = L
    for adim in range(ENTROPI_ADIM):
        p = F.log_softmax(son, -1)
        ent.append(-(p.exp() * p).sum().item())
        if adim == ENTROPI_ADIM - 1:
            break
        sonraki = int(son.argmax())
        maske = torch.cat([maske, torch.ones(1, 1, dtype=torch.long, device=model.device)], 1)
        son = (
            model(
                input_ids=torch.tensor([[sonraki]], device=model.device),
                attention_mask=maske,
                position_ids=torch.tensor([[T + eklenen]], device=model.device),
                past_key_values=cache,
                use_cache=True,
            )
            .logits[0, -1]
            .float()
        )
        eklenen += 1
    _kirp(cache, eklenen, T)
    return s3, float(np.mean(ent)), ent[0]


class Gomucu:
    def __init__(self, ad):
        self.tok = AutoTokenizer.from_pretrained(ad)
        self.model = AutoModel.from_pretrained(ad, dtype=torch.float32).eval()
        self.e5 = "e5" in ad.lower()

    @torch.no_grad()
    def __call__(self, metinler, tur):
        on = ("query: " if tur == "soru" else "passage: ") if self.e5 else ""
        cikti = []
        for i in range(0, len(metinler), 32):
            b = self.tok(
                [on + m for m in metinler[i : i + 32]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp_min(1)
            cikti.append(F.normalize(v, dim=-1))
        return torch.cat(cikti).numpy()


class BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        self.b_kel = [_kelimeler(d) for d in belgeler]
        self.uz = np.array([len(x) for x in self.b_kel], float)
        self.ort = self.uz.mean() if len(self.uz) else 1.0
        self.tf = [pd.Series(x).value_counts().to_dict() for x in self.b_kel]
        df = {}
        for x in self.tf:
            for w in x:
                df[w] = df.get(w, 0) + 1
        N = len(belgeler)
        self.idf = {w: np.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def __call__(self, sorgu):
        s = np.zeros(len(self.tf))
        for w in set(_kelimeler(sorgu)):
            if w not in self.idf:
                continue
            for i, x in enumerate(self.tf):
                f = x.get(w)
                if f:
                    s[i] += (
                        self.idf[w]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * self.uz[i] / self.ort))
                    )
        return s


def en_iyi_k(puan, uygun, k):
    sira = np.where(uygun)[0]
    return sira[np.argsort(-puan[sira], kind="stable")][:k]


def rrf(*puanlar, uygun, k, c=60):
    toplam = np.zeros(len(puanlar[0]))
    for p in puanlar:
        sira = np.where(uygun)[0]
        dizi = sira[np.argsort(-p[sira], kind="stable")]
        toplam[dizi] += 1.0 / (c + np.arange(1, len(dizi) + 1))
    return en_iyi_k(toplam, uygun, k)


def lojistik(X, y, adim=2000, oran=0.1, l2=1e-2):
    w = np.zeros(X.shape[1] + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(adim):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0]
        w -= oran * g
    return w


def lojistik_cv(df, sinyaller, etiket):
    X = df[sinyaller].to_numpy(float)
    y = df[etiket].to_numpy(float)
    tahmin = np.full(len(df), np.nan)
    for s in df.sohbet.unique():
        egit, test = (df.sohbet != s).to_numpy(), (df.sohbet == s).to_numpy()
        if len(np.unique(y[egit])) < 2:
            continue
        mu, sd = X[egit].mean(0), X[egit].std(0) + 1e-9
        w = lojistik((X[egit] - mu) / sd, y[egit])
        tahmin[test] = np.hstack([(X[test] - mu) / sd, np.ones((test.sum(), 1))]) @ w
    tam = lojistik((X - X.mean(0)) / (X.std(0) + 1e-9), y)
    ok = ~np.isnan(tahmin)
    return auc(tahmin[ok], y[ok].astype(bool)), dict(zip(sinyaller, np.round(tam[:-1], 3)))


def main():
    os.makedirs("sonuclar/csv", exist_ok=True)
    rng = np.random.default_rng(TOHUM)
    n_soru = 6 if ARG.hizli else ARG.soru
    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    gom = Gomucu(ARG.gomme_model)
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   gömme (CPU): {ARG.gomme_model}   "
        f"bütçe: {ARG.butce:.0%}   k: {ARG.k}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    satirlar, sureler = [], dict(gomme_soru=[], bm25=[], arama=[], geri_koyma=[])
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
        grup = kelime_gruplari(aralik, orn["mesajlar"])
        M = len(orn["mesajlar"])
        mesaj_no = {mid: i for i, (mid, _, _) in enumerate(orn["mesajlar"])}
        mesaj_metin = [orn["metin"][a:b] for _, a, b in orn["mesajlar"]]
        kelime_metin = np.array([orn["metin"][a:b].lower() for a, b in aralik])

        cache, sas_tok = oku(model, ids)
        sas = np.full(W, -np.inf)
        np.maximum.at(sas, tok_kelime, np.nan_to_num(yuzdelik(sas_tok), nan=-np.inf))
        korunan = np.zeros(W, bool)
        korunan[tok_kelime[:KORU_BAS]] = True
        korunan[tok_kelime[-KORU_SON:]] = True
        aday0 = np.where(~korunan)[0]
        hedef = int(round(ARG.butce * len(aday0)))
        secim = {"sas": sec(sas, aday0, hedef, PENCERE)}
        baslik = (grup == -1) & ~korunan
        aday_b = np.where(~korunan & ~baslik)[0]
        secim["sas_baslik"] = sec(sas, aday_b, max(0, hedef - int(baslik.sum())), PENCERE) | baslik

        aday_tok = ~korunan[tok_kelime]
        tok_mesaj = grup[tok_kelime]
        sil = {ad: aday_tok & ~s[tok_kelime] for ad, s in secim.items()}

        tut = secim["sas_baslik"] | korunan
        oran = np.zeros(M)
        for m in range(M):
            k = grup == m
            oran[m] = tut[k].mean() if k.any() else 0.0
        vram_mesaj = oran >= 0.5
        vram_kelime = set(kelime_metin[tut])

        E = gom(mesaj_metin, "belge")
        bm = BM25(mesaj_metin)
        arsiv = oran < 0.9

        bilgili = 0
        for si, s in enumerate(orn["sorular"]):
            on = "\n\nQuestion: "
            metin = f"{on}{s['soru']}\nAnswer:"
            enc = tok(metin, add_special_tokens=False, return_offsets_mapping=True)
            soru_ids = enc["input_ids"]
            icerik_bas = next(i for i, (a, _) in enumerate(enc["offset_mapping"]) if a >= len(on))
            icerik_bas = max(1, icerik_bas)
            cevap_ids = tok(" " + s["cevap"].strip(), add_special_tokens=False)["input_ids"][:CEVAP_EN_COK]
            qa, cb = soru_ids + cevap_ids, len(soru_ids)

            lp_tam = cevap_logp(model, cache, T, qa, cb, np.zeros(T, bool))
            if not np.isfinite(lp_tam):
                raise RuntimeError("log p(cevap) NaN: --tur bf16 ya da --tur fp32 dene.")
            lp_hepsi = cevap_logp(model, cache, T, qa, cb, aday_tok)
            bilgilendirici = (lp_tam - lp_hepsi) > 1.0
            bilgili += bilgilendirici
            kayip = {ad: lp_tam - cevap_logp(model, cache, T, qa, cb, st) for ad, st in sil.items()}

            st = sil["sas_baslik"]
            s3, s4, s4_ilk = soru_sinyalleri(model, cache, T, soru_ids, icerik_bas, st)
            isimler = [
                w.lower()
                for w in re.findall(r"\b[A-Z][a-z]+\b", s["soru"])[1:]
                if w not in {"I", "What", "When", "Who", "Where", "Which", "How", "Why", "Did", "Does", "Is"}
            ]
            s2 = np.mean([w not in vram_kelime for w in isimler]) if isimler else 0.0
            s1 = float(bool(ZAMAN_RE.search(s["soru"])))
            t1 = time.perf_counter()
            q = gom([s["soru"]], "soru")[0]
            t2 = time.perf_counter()
            bm_p = bm(s["soru"])
            t3 = time.perf_counter()
            benz = E @ q
            z = (benz - benz.mean()) / (benz.std() + 1e-9)
            s5 = float((benz * (1 - oran)).max() - (benz * oran).max())
            s5z = float((z * (1 - oran)).max() - (z * oran).max())
            sec_bm = en_iyi_k(bm_p, arsiv, ARG.k)
            sec_gom = en_iyi_k(benz, arsiv, ARG.k)
            sec_hib = rrf(bm_p, benz, uygun=arsiv, k=ARG.k)
            t4 = time.perf_counter()
            sureler["gomme_soru"].append(t2 - t1)
            sureler["bm25"].append(t3 - t2)
            sureler["arama"].append(t4 - t3)

            kanit = [mesaj_no[k] for k in s["kanit"] if k in mesaj_no]
            kanit_arsivde = [k for k in kanit if not vram_mesaj[k]]
            getirme = {
                "bm25": sec_bm,
                "gomme": sec_gom,
                "hibrit": sec_hib,
                "kahin": np.array(kanit_arsivde, int),
            }
            kayip_get, isabet = {}, {}
            for ad, secilen in getirme.items():
                st2 = st & ~np.isin(tok_mesaj, secilen)
                if CIHAZ == "cuda":
                    torch.cuda.synchronize()
                tg = time.perf_counter()
                kayip_get[ad] = lp_tam - cevap_logp(model, cache, T, qa, cb, st2)
                if CIHAZ == "cuda":
                    torch.cuda.synchronize()
                if ad == "hibrit":
                    sureler["geri_koyma"].append(time.perf_counter() - tg)
                isabet[ad] = np.isin(kanit_arsivde, secilen).mean() if kanit_arsivde else np.nan

            satirlar.append(
                dict(
                    model=KISA,
                    sohbet=orn["id"],
                    soru_no=si,
                    tur=s["tur"],
                    token=T,
                    soru=s["soru"],
                    bilgilendirici=bilgilendirici,
                    lp_tam=lp_tam,
                    lp_hepsi_silinmis=lp_hepsi,
                    kayip_sas=kayip["sas"],
                    kayip_sas_baslik=kayip["sas_baslik"],
                    etiket_kayip=kayip["sas_baslik"] > ESIK_KAYIP,
                    etiket_kanit=len(kanit_arsivde) > 0,
                    kanit_sayisi=len(kanit),
                    kanit_arsivde=len(kanit_arsivde),
                    s1_zaman=s1,
                    s2_isim=s2,
                    s3_soru_sas=s3,
                    s4_entropi=s4,
                    s4_entropi_ilk=s4_ilk,
                    s5_kapsama=s5,
                    s5z_kapsama=s5z,
                    **{f"kayip_getir_{a}": v for a, v in kayip_get.items()},
                    **{f"isabet_{a}": v for a, v in isabet.items()},
                )
            )

        print(
            f"  {orn['id']}: {T} token, {M} mesaj ({int(vram_mesaj.sum())} VRAM'de), "
            f"{len(orn['sorular'])} soru ({bilgili} bilgilendirici)  {time.perf_counter() - t0:.0f} sn"
        )
        del cache
        bosalt()

    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/arsiv_locomo_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    rapor(df)
    print("\nCPU / GPU süreleri (ortanca, ms):")
    for ad, v in sureler.items():
        if v:
            print(f"  {ad:<12}: {np.median(v) * 1000:7.1f}")
    if CIHAZ == "cuda":
        print(f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"\nCSV: {yol}")


def rapor(df):
    g = df[df.bilgilendirici].copy()
    print(f"\nBilgilendirici soru: {len(g)}/{len(df)}")
    if len(g) < 4:
        print("Analiz için çok az soru.")
        return

    print("\n[Deney 1b] başlık koruma — ortalama kayıp (küçük daha iyi)")
    t = g.groupby("tur")[["kayip_sas", "kayip_sas_baslik"]].mean()
    t.loc["HEPSİ"] = g[["kayip_sas", "kayip_sas_baslik"]].mean()
    print(t.round(3).to_string())

    print("\n[Seçme] arşivden k mesaj geri konunca kayıp ve kanıt isabeti")
    sut = ["kayip_sas_baslik"] + [c for c in g.columns if c.startswith("kayip_getir_")]
    print(g[sut].mean().round(3).to_string())
    print(g[[c for c in g.columns if c.startswith("isabet_")]].mean().round(3).to_string())

    sinyaller = [
        "s1_zaman",
        "s2_isim",
        "s3_soru_sas",
        "s4_entropi",
        "s4_entropi_ilk",
        "s5_kapsama",
        "s5z_kapsama",
    ]
    print("\n[Tetikleme] sinyallerin AUC'si (0,5 = yazı tura, 1 = mükemmel)")
    satir = []
    for e in ["etiket_kayip", "etiket_kanit"]:
        satir.append(pd.Series({s: auc(g[s], g[e]) for s in sinyaller}, name=f"{e} (oran {g[e].mean():.2f})"))
    print(pd.DataFrame(satir).T.round(3).to_string())

    ana = ["s1_zaman", "s2_isim", "s3_soru_sas", "s4_entropi", "s5_kapsama"]
    for e in ["etiket_kayip", "etiket_kanit"]:
        a, w = lojistik_cv(g, ana, e)
        print(f"\nLojistik regresyon ({e}): sohbet dışarıda AUC = {a:.3f}")
        print(f"  ağırlıklar (standartlaştırılmış): {w}")

    print("\n[Eğri] bakma oranı ↔ ortalama kayıp (hibrit getirme, sinyale göre en yüksek q% soruda bakılır)")
    oranlar = [0, 0.25, 0.5, 0.75, 1.0]
    tablo = {}
    for s in ana + ["rastgele"]:
        p = g[s].to_numpy(float) if s != "rastgele" else np.random.default_rng(0).random(len(g))
        sira = np.argsort(-p, kind="stable")
        dizi = []
        for q in oranlar:
            bak = np.zeros(len(g), bool)
            bak[sira[: int(round(q * len(g)))]] = True
            dizi.append(np.where(bak, g.kayip_getir_hibrit, g.kayip_sas_baslik).mean())
        tablo[s] = dizi
    print(pd.DataFrame(tablo, index=[f"%{int(q * 100)}" for q in oranlar]).round(3).to_string())


if __name__ == "__main__":
    main()
