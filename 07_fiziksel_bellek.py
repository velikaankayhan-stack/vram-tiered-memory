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
from transformers.cache_utils import DynamicLayer

from arsiv_sql import SQLArsiv, kur_ve_dogrula
from ortak import (
    CIHAZ,
    Gomucu,
    SORU_KELIMELERI,
    bosalt,
    ilk_k,
    kelime_gruplari,
    kelimelere_bol,
    normalize,
    sec,
    soru_tarihi,
    tarih_coz,
    yuzdelik,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--gomme_model", default="intfloat/multilingual-e5-small")
ap.add_argument("--dosya", default="veri/locomo10.json")
ap.add_argument("--bolum", choices=["A", "B", "hepsi"], default="hepsi")
ap.add_argument("--soru", type=int, default=20, help="A: sohbet başına soru")
ap.add_argument("--soru_B", type=int, default=10, help="B: kontrol noktası başına soru (conv-26'dan)")
ap.add_argument("--haric", default=None, help="04'ün CSV'si (yeni soruları seçmek için)")
ap.add_argument("--butce", type=float, default=0.25)
ap.add_argument("--uret_en_cok", type=int, default=24)
ap.add_argument(
    "--parca",
    type=int,
    default=256,
    help="A'da okuma parçası (küçük: dikkat matrisi geçici belleği parça × bağlam ile büyür)",
)
ap.add_argument(
    "--parca_B", type=int, default=256, help="B'de okuma parçası (uzun bağlamda bellek için küçük)"
)
ap.add_argument("--en_uzun", type=int, default=160000, help="B'de en uzun bağlam (RAM'e göre)")
ap.add_argument("--noktalar", default="20000,40000,60000,80000,100000,120000,140000,160000")
ap.add_argument("--tur", default="otomatik", choices=["otomatik", "bf16", "fp16", "fp32"])
ap.add_argument("--hizli", action="store_true")
ap.add_argument(
    "--ram_sinir_mb",
    type=float,
    default=0,
    help="A: RAM katmanını bu kadar MB ile sınırla. Aşılırsa EN ESKİ mesajların KV'si RAM'den silinir; gerekirse metinleri SSD'den (SQLite) okunup yeniden hesaplanır (koşul: ramsinir). 0 = kapalı",
)
ap.add_argument(
    "--vram_kv_tavan_mb",
    type=float,
    default=0,
    help="B: VRAM'deki KV için üst sınır (MB). Seçilen %%25 bu sınırı aşarsa EN ESKİ tutulan KV'ler RAM'e "
    "aktarılır (ilk 4 token ve son okunan parça korunur); soru gelince gerekenler RAM'den geri kopyalanır. 0 = kapalı",
)
ap.add_argument(
    "--vram_kv_tavan_tok",
    type=int,
    default=0,
    help="B: VRAM tavanı token cinsinden (modeller arası aynı tavan için; --vram_kv_tavan_mb yerine). 0 = kapalı",
)
ap.add_argument(
    "--tam_atla",
    action="store_true",
    help="B: tam bağlam koşusunu atla (sonuçları zaten var; süre/para tasarrufu)",
)
ap.add_argument(
    "--vram_sinir_gb",
    type=float,
    default=0,
    help="VRAM'i bu kadar GB ile sınırla (büyük kartta 6 GB'ı taklit etmek için; 0 = sınır yok)",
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
    + (f"_{ARG.vram_sinir_gb:g}GB" if ARG.vram_sinir_gb > 0 else "")
    + (f"_tavan{ARG.vram_kv_tavan_mb:g}MB" if ARG.vram_kv_tavan_mb > 0 else "")
    + (f"_tavan{ARG.vram_kv_tavan_tok}tok" if ARG.vram_kv_tavan_tok > 0 else "")
    + (f"_ram{ARG.ram_sinir_mb:g}MB" if ARG.ram_sinir_mb > 0 else "")
)
SQL = None
ZAMAN = datetime.datetime.now().strftime("%Y%m%d_%H%M")
KORU_BAS, KORU_SON, PENCERE, CEVAP_EN_COK, TOHUM = 4, 32, 2, 32, 0
try:
    from nltk.stem import PorterStemmer

    _KOK = PorterStemmer().stem
except Exception:
    _KOK = lambda w: w
try:
    import psutil

    _SUREC = psutil.Process()
except Exception:
    _SUREC = None


def senkron():
    if CIHAZ == "cuda":
        torch.cuda.synchronize()


def gb(x):
    return x / 2**30


def vram_simdi():
    return gb(torch.cuda.memory_allocated()) if CIHAZ == "cuda" else float("nan")


def ram_simdi():
    return gb(_SUREC.memory_info().rss) if _SUREC else float("nan")


def _f1(t, d):
    t = [_KOK(w) for w in normalize(t).split()]
    d = [_KOK(w) for w in normalize(d).split()]
    o = sum((Counter(t) & Counter(d)).values())
    if o == 0:
        return 0.0
    p, r = o / len(t), o / len(d)
    return 2 * p * r / (p + r)


def f1_puani(tahmin, dogru, tur):
    if tur == "kat3":
        dogru = str(dogru).split(";")[0]
    if tur == "kat1":
        ts = [x for x in str(tahmin).split(",") if x.strip()] or [""]
        return float(
            np.mean([max(_f1(t, d) for t in ts) for d in str(dogru).split(",") if d.strip()] or [0.0])
        )
    return _f1(tahmin, dogru)


def haric_sorular():
    yol = ARG.haric
    if yol is None:
        adaylar = sorted(glob.glob("sonuclar/csv/iyilestirme_locomo_*.csv"))
        if not adaylar:
            print("UYARI: 04'ün CSV'si bulunamadı; sorular 04'le çakışabilir.")
            return set()
        yol = adaylar[-1]
    d = pd.read_csv(yol, usecols=["sohbet", "soru"]).drop_duplicates()
    return set(zip(d.sohbet, d.soru))


def sohbetler(dosya):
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
                    )
                )
                konusmacilar.add(t["speaker"])
                parcalar.append(satir + "\n")
                n += len(satir) + 1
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
        yield dict(
            id=x["sample_id"],
            metin="".join(parcalar),
            mesajlar=mesajlar,
            konusmacilar=sorted(konusmacilar),
            sorular=sorular,
        )


def soru_sec(orn, n, rng, haric):
    s = [q for q in orn["sorular"] if (orn["id"], q["soru"]) not in haric]
    if n and len(s) > n:
        s = [s[i] for i in sorted(rng.choice(len(s), n, replace=False))]
    return s


def vram_secimi(sas_tok, tok_kelime, grup, W):
    sas = np.full(W, -np.inf)
    np.maximum.at(sas, tok_kelime, np.nan_to_num(yuzdelik(sas_tok), nan=-np.inf))
    korunan = np.zeros(W, bool)
    korunan[tok_kelime[:KORU_BAS]] = True
    korunan[tok_kelime[-KORU_SON:]] = True
    baslik = (grup[:W] == -1) & ~korunan
    aday = np.where(~korunan & ~baslik)[0]
    hedef = max(0, int(round(ARG.butce * (~korunan).sum())) - int(baslik.sum()))
    return sec(sas, aday, hedef, PENCERE) | baslik | korunan, korunan


def _kel(m):
    return re.findall(r"\w+", m.lower())


class BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        kel = [_kel(d) for d in belgeler]
        self.uz = np.array([len(x) for x in kel], float)
        self.ort = max(1.0, self.uz.mean()) if len(self.uz) else 1.0
        self.ters = {}
        for i, x in enumerate(kel):
            for w, f in Counter(x).items():
                self.ters.setdefault(w, []).append((i, f))
        N = len(belgeler)
        self.idf = {w: np.log(1 + (N - len(v) + 0.5) / (len(v) + 0.5)) for w, v in self.ters.items()}
        self.k1, self.b, self.N = k1, b, N

    def __call__(self, sorgu):
        s = np.zeros(self.N)
        for w in set(_kel(sorgu)):
            for i, f in self.ters.get(w, ()):
                s[i] += (
                    self.idf[w]
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * self.uz[i] / self.ort))
                )
        return s


def birlesim(*listeler):
    g, c = set(), []
    for l in listeler:
        for m in l:
            if m not in g:
                g.add(m)
                c.append(m)
    return c


def _bir_harf(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(a == b[:i] + b[i + 1 :] for i in range(len(b)))


def takma_ad(soru, konusmacilar):
    def d(m):
        w = m.group(0)
        if w in SORU_KELIMELERI or len(w) < 3:
            return w
        for k in konusmacilar:
            ilk = k.split()[0]
            if w == ilk:
                return w
            if ilk.lower().startswith(w.lower()) or _bir_harf(w.lower(), ilk.lower()):
                return ilk
        return w

    return re.sub(r"\b[A-Z][a-z]+\b", d, soru)


def tarih_maskesi(soru, mesajlar):
    t = soru_tarihi(soru)
    if t is None:
        return None
    tur, deger = t
    mk = np.zeros(len(mesajlar), bool)
    for i, m in enumerate(mesajlar):
        d = m["tarih"]
        if d is None:
            continue
        if tur == "gun":
            mk[i] = abs((d - deger).days) <= 7
        elif tur == "ay":
            mk[i] = (d.year, d.month) == deger
        elif tur == "ay_yilsiz":
            mk[i] = d.month == deger
        else:
            mk[i] = d.year == deger
    return mk if mk.any() else None


class Arsiv:
    def __init__(self, metin, mesajlar, gom, sql=None, sohbet=""):
        self.metinler = [metin[m["bas"] : m["son"]] for m in mesajlar]
        onceki = [""] + self.metinler[:-1]
        cok = [
            f"[{mm['tarih_metni']}] {o} || {m}" if o else f"[{mm['tarih_metni']}] {m}"
            for o, m, mm in zip(onceki, self.metinler, mesajlar)
        ]
        self.cok, self.sql_bilgi = kur_ve_dogrula(
            sql,
            sohbet,
            [mm["tarih_metni"] for mm in mesajlar],
            [mm["konusmaci"] for mm in mesajlar],
            self.metinler,
            cok,
        )
        self.sql = sql if self.sql_bilgi["sql"] else None
        self.sohbet = sohbet
        self.son_okuma_ms = 0.0
        t = time.perf_counter()
        self.E = gom(self.cok, "belge")
        self.BM = BM25(self.cok)
        self.kurma_sn = time.perf_counter() - t
        self.mesajlar = mesajlar

    def metinleri_oku(self, nolar):
        nolar = sorted(set(int(n) for n in nolar))
        if self.sql is not None:
            try:
                d, ms = self.sql.oku(self.sohbet, nolar)
                if all(n in d for n in nolar):
                    self.son_okuma_ms = ms
                    return d
                print("  UYARI (SQL): bazı mesajlar diskte bulunamadı; bellekten okundu.", flush=True)
            except Exception as e:
                print(f"  UYARI (SQL): okuma hatası ({type(e).__name__}); bellekten okundu.", flush=True)
        self.son_okuma_ms = 0.0
        return {n: (self.mesajlar[n]["tarih_metni"], self.metinler[n]) for n in nolar}

    def ara(self, soru, konusmacilar, uygun, gom):
        t0 = time.perf_counter()
        sa = takma_ad(soru, konusmacilar)
        tm = tarih_maskesi(soru, self.mesajlar)
        u = uygun.copy()
        if tm is not None and (u & tm).sum() >= 1:
            u &= tm
        t1 = time.perf_counter()
        q = gom([sa], "soru")[0]
        t2 = time.perf_counter()
        e = self.E @ q
        bm = self.BM(sa)
        liste = birlesim(ilk_k(bm, u, 5), ilk_k(e, u, 5))
        M = len(self.mesajlar)
        liste = birlesim(liste, [j for m in liste for j in (m - 1, m + 1) if 0 <= j < M])
        t3 = time.perf_counter()
        return liste, dict(e5_ms=(t2 - t1) * 1e3, arama_ms=(t3 - t0 - (t2 - t1)) * 1e3)


def kv_listesi(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


class TamponKatman(DynamicLayer):
    adim = 4096
    ilk = 0

    def __init__(self):
        super().__init__()
        self._K = self._V = None
        self.n = 0

    def _gorunum(self):
        self.keys = self._K[..., : self.n, :]
        self.values = self._V[..., : self.n, :]

    def kapasite(self):
        return 0 if self._K is None else self._K.shape[-2]

    def ayir(self, kap, ornek):
        if kap <= self.kapasite():
            return
        B, H, _, D = ornek.shape
        tur, cihaz = ornek.dtype, ornek.device
        eski = None
        if self._K is not None and self.n > 0:
            eski = (self._K[..., : self.n, :].to("cpu"), self._V[..., : self.n, :].to("cpu"))
        self.keys = self.values = self._K = self._V = None
        if cihaz.type == "cuda":
            torch.cuda.empty_cache()
        self._K = torch.empty(B, H, kap, D, dtype=tur, device=cihaz)
        self._V = torch.empty(B, H, kap, D, dtype=tur, device=cihaz)
        if eski is not None:
            self._K[..., : self.n, :].copy_(eski[0])
            self._V[..., : self.n, :].copy_(eski[1])
        self._gorunum()

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        L = key_states.shape[-2]
        if self.n + L > self.kapasite():
            self.ayir(max(self.n + L + self.adim, self.ilk), key_states)
        self._K[..., self.n : self.n + L, :].copy_(key_states)
        self._V[..., self.n : self.n + L, :].copy_(value_states)
        self.n += L
        self._gorunum()
        return self.keys, self.values

    def ayarla(self, k, v):
        m = k.shape[-2]
        if m > self.kapasite():
            self.n = 0
            self.ayir(m + self.adim, k)
        self._K[..., :m, :].copy_(k)
        self._V[..., :m, :].copy_(v)
        self.n = m
        self._gorunum()

    def crop(self, tokens_to_remove):
        if tokens_to_remove > 0:
            raise ValueError("crop negatif sayı ister")
        self.n -= abs(tokens_to_remove)
        self._gorunum()

    def get_seq_length(self):
        return self.n if self.is_initialized else 0

    def reset(self):
        self.keys = self.values = self._K = self._V = None
        self.n = 0
        self.is_initialized = False


def yeni_cache(ilk=0, adim=4096):
    c = DynamicCache()
    c.layer_class_to_replicate = type("Tampon", (TamponKatman,), {"ilk": ilk, "adim": adim})
    return c


def cache_kur(kv, ilk=0):
    c = yeni_cache(ilk=ilk)
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def cache_ekle(cache, kv):
    for i, (k, v) in enumerate(kv):
        cache.update(k, v, i)


def kirp(cache, n_tut):
    fazla = cache.get_seq_length() - n_tut
    if fazla > 0:
        cache.crop(-fazla)
    if cache.get_seq_length() != n_tut:
        raise RuntimeError(f"önbellek kırpılamadı: {cache.get_seq_length()} != {n_tut}")


def kv_bayt(kv):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)


@torch.no_grad()
def oku(model, ids, parca, pay=4096):
    T = len(ids)
    x = torch.tensor([ids], device=model.device)
    cache = yeni_cache(ilk=T + pay)
    sas = np.full(T, np.nan)
    onceki = None
    for a in range(0, T, parca):
        b = min(T, a + parca)
        onceki = _parca_oku(model, x[:, a:b], a, cache, sas, ids, onceki)
    return cache, sas


@torch.no_grad()
def _parca_oku(model, xp, a, cache, sas, ids, onceki, maske=None):
    b = a + xp.shape[1]
    out = model.model(
        input_ids=xp,
        past_key_values=cache,
        use_cache=True,
        attention_mask=maske,
        position_ids=torch.arange(a, b, device=model.device)[None],
    )
    h = out.last_hidden_state[0]
    del out
    if onceki is not None and a < len(ids):
        sas[a] = -F.log_softmax(onceki, -1)[ids[a]].item()
    for c in range(0, b - a, 256):
        d = min(b - a, c + 256)
        lp = F.log_softmax(model.lm_head(h[c:d]).float(), dim=-1)
        hs = min(d, b - a - 1)
        if hs > c:
            hedef = torch.tensor(ids[a + c + 1 : a + hs + 1], device=model.device)
            sas[a + c + 1 : a + hs + 1] = (-lp[: hs - c].gather(1, hedef[:, None])[:, 0]).cpu().numpy()
        if d == b - a:
            onceki = lp[-1]
        del lp
    del h
    return onceki


def _maske(n, sil, cihaz):
    m = torch.ones(1, n, dtype=torch.long, device=cihaz)
    if sil is not None and sil.any():
        m[0, torch.as_tensor(np.where(sil)[0], device=cihaz)] = 0
    return m


@torch.no_grad()
def cevap_logp(model, cache, poz0, qa, cb, sil=None):
    n = cache.get_seq_length()
    L = len(qa)
    lg = model(
        input_ids=torch.tensor([qa], device=model.device),
        attention_mask=(
            None if sil is None else _maske(n + L, np.concatenate([sil, np.zeros(L, bool)]), model.device)
        ),
        position_ids=torch.arange(poz0, poz0 + L, device=model.device)[None],
        past_key_values=cache,
        use_cache=True,
    ).logits
    kirp(cache, n)
    lp = F.log_softmax(lg[0, cb - 1 : L - 1].float(), -1)
    return lp.gather(1, torch.tensor(qa[cb:], device=model.device)[:, None]).sum().item()


@torch.no_grad()
def uret(model, tok, cache, poz0, soru_ids, sil=None):
    n = cache.get_seq_length()
    L = len(soru_ids)
    maske = None if sil is None else _maske(n + L, np.concatenate([sil, np.zeros(L, bool)]), model.device)
    senkron()
    t0 = time.perf_counter()
    lg = model(
        input_ids=torch.tensor([soru_ids], device=model.device),
        attention_mask=maske,
        position_ids=torch.arange(poz0, poz0 + L, device=model.device)[None],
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
            if "\n" in tok.decode(uretilen) or i == ARG.uret_en_cok - 1:
                break
            if maske is not None:
                maske = torch.cat([maske, bir], 1)
            lg = model(
                input_ids=torch.tensor([[nxt]], device=model.device),
                attention_mask=maske,
                position_ids=torch.tensor([[poz0 + eklenen]], device=model.device),
                past_key_values=cache,
                use_cache=True,
            ).logits[0, -1]
            eklenen += 1
        senkron()
    finally:
        kirp(cache, n)
    return tok.decode(uretilen).split("\n")[0].strip(), len(uretilen), time.perf_counter() - t0


def soru_kodla(tok, s):
    soru_ids = tok(f"\n\nQuestion: {s['soru']}\nAnswer:", add_special_tokens=False)["input_ids"]
    cevap_ids = tok(" " + s["cevap"].strip(), add_special_tokens=False)["input_ids"][:CEVAP_EN_COK]
    return soru_ids, soru_ids + cevap_ids, len(soru_ids)


def yeniden_oku(model, cache, hat, poz0):
    for a_ in range(0, len(hat), 256):
        b_ = min(len(hat), a_ + 256)
        model.model(
            input_ids=torch.tensor([hat[a_:b_]], device=model.device),
            past_key_values=cache,
            use_cache=True,
            position_ids=torch.arange(poz0 + a_, poz0 + b_, device=model.device)[None],
        )


def ram_sinirla(at_np, tok_mesaj, kv_ram, bayt_ram, M):
    sinir = ARG.ram_sinir_mb * 2**20
    tok_bayt = bayt_ram / max(1, len(at_np))
    at_mesaj = tok_mesaj[at_np]
    silinen, kalan = set(), float(bayt_ram)
    for m in range(M):
        if kalan <= sinir:
            break
        n = int((at_mesaj == m).sum())
        if n:
            silinen.add(m)
            kalan -= n * tok_bayt
    tut = ~np.isin(at_mesaj, list(silinen))
    idx = torch.as_tensor(np.where(tut)[0])
    kv = [(k.index_select(2, idx), v.index_select(2, idx)) for k, v in kv_ram]
    return kv, at_np[tut], silinen, kv_bayt(kv)


def hatirlatma_metni(arsiv, getir):
    d = arsiv.metinleri_oku(getir)
    satirlar = [f"[{d[m][0]}] {d[m][1]}" for m in sorted(d)]
    return "\n\n[Recalled from memory]\n" + "\n".join(satirlar)


@torch.no_grad()
def bolum_A(model, tok, gom, haric):
    rng = np.random.default_rng(TOHUM)
    n_soru = 3 if ARG.hizli else ARG.soru
    satirlar = []
    for si_s, orn in enumerate(sohbetler(ARG.dosya)):
        if ARG.hizli and si_s >= 1:
            break
        sorular = soru_sec(orn, n_soru, rng, haric)
        if not sorular:
            continue
        t0 = time.perf_counter()
        ids, tok_kelime, aralik = kelimelere_bol(tok, orn["metin"])
        T, W = len(ids), len(aralik)
        mesajlar = orn["mesajlar"]
        M = len(mesajlar)
        grup = kelime_gruplari(aralik, mesajlar)
        mesaj_no = {m["id"]: i for i, m in enumerate(mesajlar)}
        tok_mesaj = grup[tok_kelime]

        tam, sas_tok = oku(model, ids, ARG.parca)
        tut_k, korunan = vram_secimi(sas_tok, tok_kelime, grup, W)
        tut_tok = tut_k[tok_kelime]
        oran = np.array([tut_k[grup == m].mean() if (grup == m).any() else 0.0 for m in range(M)])
        uygun = oran < 0.9
        kanit_ars = lambda s: [mesaj_no[k] for k in s["kanit"] if k in mesaj_no and oran[mesaj_no[k]] < 0.5]

        senkron()
        ts = time.perf_counter()
        tut_idx = torch.as_tensor(np.where(tut_tok)[0], device=model.device)
        at_np = np.where(~tut_tok)[0]
        at_idx = torch.as_tensor(at_np, device=model.device)
        kv_tam = kv_listesi(tam)
        kv_vram = [
            (k.index_select(2, tut_idx).contiguous(), v.index_select(2, tut_idx).contiguous())
            for k, v in kv_tam
        ]
        kv_ram = [
            (k.index_select(2, at_idx).to("cpu"), v.index_select(2, at_idx).to("cpu")) for k, v in kv_tam
        ]
        senkron()
        sikistirma_ms = (time.perf_counter() - ts) * 1e3
        bayt_tam, bayt_vram, bayt_ram = kv_bayt(kv_tam), kv_bayt(kv_vram), kv_bayt(kv_ram)
        del kv_tam, tut_idx, at_idx

        arsiv = Arsiv(orn["metin"], mesajlar, gom, sql=SQL, sohbet=orn["id"])
        sil_tam = ~tut_tok
        ram_s = ram_sinirla(at_np, tok_mesaj, kv_ram, bayt_ram, M) if ARG.ram_sinir_mb > 0 else None

        bilgi = []
        for qi, s in enumerate(sorular):
            soru_ids, qa, cb = soru_kodla(tok, s)
            getir, ara_sure = arsiv.ara(s["soru"], orn["konusmacilar"], uygun, gom)
            getir_tok = np.isin(tok_mesaj, getir)
            kanit = kanit_ars(s)
            satir = dict(
                model=KISA,
                sohbet=orn["id"],
                soru_no=qi,
                tur=s["tur"],
                soru=s["soru"],
                cevap=s["cevap"],
                T=T,
                kv_tam_mb=bayt_tam / 2**20,
                kv_vram_mb=bayt_vram / 2**20,
                kv_ram_mb=bayt_ram / 2**20,
                sikistirma_ms=sikistirma_ms,
                arsiv_kurma_sn=arsiv.kurma_sn,
                n_getirilen=len(getir),
                arsiv_sql=arsiv.sql_bilgi["sql"],
                sql_ayni=arsiv.sql_bilgi["ayni"],
                sql_boyut_kb=arsiv.sql_bilgi["sql_boyut_kb"],
                isabet=np.isin(kanit, getir).mean() if kanit else np.nan,
                **ara_sure,
            )
            lp_tam = cevap_logp(model, tam, T, qa, cb)
            th, nt, sn = uret(model, tok, tam, T, soru_ids)
            satir.update(
                tahmin_tam=th, f1_tam=f1_puani(th, s["cevap"], s["tur"]), tok_sn_tam=nt / max(sn, 1e-9)
            )
            lp_maske = cevap_logp(model, tam, T, qa, cb, sil=sil_tam & ~getir_tok)
            satir["kayip_maske"] = lp_tam - lp_maske
            if CIHAZ == "cuda":
                satir["tepe_vram_tam_gb"] = gb(torch.cuda.max_memory_allocated())
            bilgi.append((s, soru_ids, qa, cb, getir, getir_tok, lp_tam, lp_maske, satir))

        del tam
        bosalt()
        if CIHAZ == "cuda":
            torch.cuda.reset_peak_memory_stats()
        bizim = cache_kur(kv_vram, ilk=0)
        n0 = bizim.get_seq_length()
        del kv_vram
        bosalt()

        for s, soru_ids, qa, cb, getir, getir_tok, lp_tam, lp_maske, satir in bilgi:
            gerek = np.where(getir_tok & ~tut_tok)[0]
            satir["getirilen_token"] = len(gerek)
            sira = torch.as_tensor(np.searchsorted(at_np, gerek))
            senkron()
            tk = time.perf_counter()
            kv_g = [
                (
                    k.index_select(2, sira).to(model.device, non_blocking=False),
                    v.index_select(2, sira).to(model.device, non_blocking=False),
                )
                for k, v in kv_ram
            ]
            senkron()
            satir["kopya_ms"] = (time.perf_counter() - tk) * 1e3
            satir["kopya_mb"] = kv_bayt(kv_g) / 2**20
            cache_ekle(bizim, kv_g)
            del kv_g
            lp_ram = cevap_logp(model, bizim, T, qa, cb)
            th, nt, sn = uret(model, tok, bizim, T, soru_ids)
            kirp(bizim, n0)
            satir.update(
                kayip_ram=lp_tam - lp_ram,
                esdeger_fark=lp_ram - lp_maske,
                tahmin_ram=th,
                f1_ram=f1_puani(th, s["cevap"], s["tur"]),
                tok_sn_ram=nt / max(sn, 1e-9),
                vram_kv_soru_mb=(bayt_vram + satir["kopya_mb"] * 2**20) / 2**20,
            )

            hat = tok(hatirlatma_metni(arsiv, getir), add_special_tokens=False)["input_ids"]
            satir["ssd_token"] = len(hat)
            satir["sql_okuma_ms"] = arsiv.son_okuma_ms
            try:
                senkron()
                tr = time.perf_counter()
                for a_ in range(0, len(hat), 256):
                    b_ = min(len(hat), a_ + 256)
                    model.model(
                        input_ids=torch.tensor([hat[a_:b_]], device=model.device),
                        past_key_values=bizim,
                        use_cache=True,
                        position_ids=torch.arange(T + a_, T + b_, device=model.device)[None],
                    )
                senkron()
                satir["ssd_okuma_ms"] = (time.perf_counter() - tr) * 1e3
                lp_ssd = cevap_logp(model, bizim, T + len(hat), qa, cb)
                th, nt, sn = uret(model, tok, bizim, T + len(hat), soru_ids)
                satir.update(
                    kayip_ssd=lp_tam - lp_ssd,
                    tahmin_ssd=th,
                    f1_ssd=f1_puani(th, s["cevap"], s["tur"]),
                    tok_sn_ssd=nt / max(sn, 1e-9),
                )
            except torch.OutOfMemoryError:
                print(f"    UYARI: SSD yolu bellek hatası ({len(hat)} token), bu soruda atlandı", flush=True)
                satir.update(kayip_ssd=np.nan, f1_ssd=np.nan, ssd_okuma_ms=np.nan, tok_sn_ssd=np.nan)
            finally:
                kirp(bizim, n0)

            if ram_s is not None:
                kv_rs, kalan_np, silinen_m, bayt_rs = ram_s
                ev = sorted(m for m in getir if m in silinen_m)
                g_ram = gerek[np.isin(gerek, kalan_np)]
                satir.update(
                    ram_sinirli_mb=bayt_rs / 2**20,
                    ram_silinen_mesaj=len(silinen_m),
                    ramsinir_ssd_mesaj=len(ev),
                )
                try:
                    senkron()
                    tr = time.perf_counter()
                    sira_r = torch.as_tensor(np.searchsorted(kalan_np, g_ram))
                    kv_g = [
                        (
                            k.index_select(2, sira_r).to(model.device),
                            v.index_select(2, sira_r).to(model.device),
                        )
                        for k, v in kv_rs
                    ]
                    cache_ekle(bizim, kv_g)
                    del kv_g
                    hat_ev = (
                        tok(hatirlatma_metni(arsiv, ev), add_special_tokens=False)["input_ids"] if ev else []
                    )
                    yeniden_oku(model, bizim, hat_ev, T)
                    senkron()
                    satir.update(ramsinir_ms=(time.perf_counter() - tr) * 1e3, ramsinir_ssd_token=len(hat_ev))
                    lp_rs = cevap_logp(model, bizim, T + len(hat_ev), qa, cb)
                    th, nt, sn = uret(model, tok, bizim, T + len(hat_ev), soru_ids)
                    satir.update(
                        kayip_ramsinir=lp_tam - lp_rs,
                        tahmin_ramsinir=th,
                        f1_ramsinir=f1_puani(th, s["cevap"], s["tur"]),
                        tok_sn_ramsinir=nt / max(sn, 1e-9),
                    )
                except torch.OutOfMemoryError:
                    print("    UYARI: ramsinir yolu bellek hatası, bu soruda atlandı", flush=True)
                    satir.update(
                        kayip_ramsinir=np.nan, f1_ramsinir=np.nan, ramsinir_ms=np.nan, tok_sn_ramsinir=np.nan
                    )
                finally:
                    kirp(bizim, n0)
            if CIHAZ == "cuda":
                satir["tepe_vram_bizim_gb"] = gb(torch.cuda.max_memory_allocated())
            satirlar.append(satir)

        print(
            f"  A {orn['id']}: {T} token, KV tam {bayt_tam / 2**20:.0f} MB → VRAM {bayt_vram / 2**20:.0f} MB "
            f"+ RAM {bayt_ram / 2**20:.0f} MB, {len(sorular)} soru, {time.perf_counter() - t0:.0f} sn",
            flush=True,
        )
        del bizim, kv_ram, bilgi, ram_s
        bosalt()
    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/fiziksel_A_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    rapor_A(df)
    print(f"CSV: {yol}")


def _ga(f, rng):
    f = np.asarray(f, float)
    f = f[np.isfinite(f)]
    b = f[rng.integers(0, len(f), (4000, len(f)))].mean(1)
    return f.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def rapor_A(df):
    rng = np.random.default_rng(0)
    print(f"\n===== BÖLÜM A: eşdeğerlik ve süre ({len(df)} soru) =====")
    print("Eşdeğerlik (ram − maske, log p farkı; 0'a yakınsa fiziksel taşıma = benzetim):")
    print(
        f"  ortalama {df.esdeger_fark.mean():+.4f}, mutlak ortalama {df.esdeger_fark.abs().mean():.4f}, "
        f"en büyük mutlak {df.esdeger_fark.abs().max():.4f} nat"
    )
    print("\nKalite (kayıp: küçük daha iyi, tam = 0; F1: büyük daha iyi)")
    for ad in ["maske", "ram", "ssd", "ramsinir"]:
        if f"kayip_{ad}" in df:
            k = _ga(df[f"kayip_{ad}"], rng)
            print(f"  {ad:<6} kayıp {k[0]:+.3f} [{k[1]:+.3f}, {k[2]:+.3f}]", end="")
            if f"f1_{ad}" in df:
                f = _ga(df[f"f1_{ad}"] - df.f1_tam, rng)
                print(
                    f"   F1 {df[f'f1_{ad}'].mean():.3f} (tam {df.f1_tam.mean():.3f}; fark {f[0]:+.3f} [{f[1]:+.3f}, {f[2]:+.3f}])"
                )
            else:
                print()
    print("\nBellek (sohbet başına ortalama, MB):")
    s = df.groupby("sohbet").first()
    print(
        f"  KV tam {s.kv_tam_mb.mean():.0f} → VRAM {s.kv_vram_mb.mean():.0f} + RAM {s.kv_ram_mb.mean():.0f}; "
        f"soru sırasında VRAM'deki KV ortalama {df.vram_kv_soru_mb.mean():.0f}"
    )
    if "tepe_vram_tam_gb" in df and "tepe_vram_bizim_gb" in df:
        print(
            f"  Tepe VRAM (model dahil, GB): tam {df.tepe_vram_tam_gb.max():.2f}  |  bizim {df.tepe_vram_bizim_gb.max():.2f}"
        )
    print("\nSüreler (ortanca):")
    for c, b in [
        ("e5_ms", "ms"),
        ("arama_ms", "ms"),
        ("kopya_ms", "ms"),
        ("kopya_mb", "MB"),
        ("ssd_okuma_ms", "ms"),
        ("ssd_token", "token"),
        ("sikistirma_ms", "ms (sohbet başına)"),
        ("arsiv_kurma_sn", "sn (sohbet başına)"),
        ("tok_sn_tam", "token/sn"),
        ("tok_sn_ram", "token/sn"),
        ("tok_sn_ssd", "token/sn"),
        ("tok_sn_ramsinir", "token/sn"),
        ("sql_okuma_ms", "ms (SSD'den metin okuma)"),
        ("sql_boyut_kb", "KB (sohbet arşivi, disk)"),
        ("ramsinir_ms", "ms (ramsinir: kopya + SSD'den yeniden okuma)"),
    ]:
        if c in df and df[c].notna().any():
            print(f"  {c:<16}: {df[c].median():9.1f} {b}")
    if "arsiv_sql" in df:
        print(
            f"\nArşiv: SQLite'tan okundu = {df.arsiv_sql.mean():.0%} sohbet; geri okunan metin birebir aynı = "
            f"{(df.sql_ayni == True).mean():.0%}"
        )
    if "ram_sinirli_mb" in df:
        s_ = df.groupby("sohbet").first()
        print(
            f"RAM sınırı {ARG.ram_sinir_mb:g} MB: RAM'de kalan KV ortalama {s_.ram_sinirli_mb.mean():.0f} MB "
            f"(sınırsız {s_.kv_ram_mb.mean():.0f} MB), silinen mesaj ortalama {s_.ram_silinen_mesaj.mean():.0f}; "
            f"soruların %{100 * (df.ramsinir_ssd_mesaj > 0).mean():.0f}'inde SSD'den yeniden okuma gerekti"
        )


def birlesik_sohbet():
    liste = list(sohbetler(ARG.dosya))
    liste.sort(key=lambda o: o["id"] != "conv-26")
    metin, mesajlar, konusmacilar, sinir = "", [], set(), []
    for o in liste:
        ek = "" if not metin else "\n\n"
        kaydir = len(metin) + len(ek)
        metin += ek + o["metin"]
        for m in o["mesajlar"]:
            m = dict(m, bas=m["bas"] + kaydir, son=m["son"] + kaydir, id=f"{o['id']}:{m['id']}")
            mesajlar.append(m)
        konusmacilar |= set(o["konusmacilar"])
        sinir.append((o["id"], len(metin)))
    return metin, mesajlar, sorted(konusmacilar), liste[0]


def noktalar(T):
    n = [int(x) for x in ARG.noktalar.split(",") if int(x) <= min(T, ARG.en_uzun)]
    if ARG.hizli:
        n = n[:2]
    return n


def b_sorulari(ilk, tok, mesajlar):
    rng = np.random.default_rng(TOHUM + 1)
    s = ilk["sorular"]
    n = 3 if ARG.hizli else ARG.soru_B
    s = [s[i] for i in sorted(rng.choice(len(s), min(n, len(s)), replace=False))]
    no = {m["id"]: i for i, m in enumerate(mesajlar)}
    for q in s:
        q["kanit_no"] = [no[f"{ilk['id']}:{k}"] for k in q["kanit"] if f"{ilk['id']}:{k}" in no]
    return s


@torch.no_grad()
def bolum_B(model, tok, gom):
    metin, mesajlar, konusmacilar, ilk = birlesik_sohbet()
    ids, tok_kelime, aralik = kelimelere_bol(tok, metin)
    T_hepsi = len(ids)
    grup = kelime_gruplari(aralik, mesajlar)
    tok_mesaj = grup[tok_kelime]
    nk = noktalar(T_hepsi)
    T_son = max(nk)
    sorular = b_sorulari(ilk, tok, mesajlar)
    print(
        f"\nBÖLÜM B: birleşik sohbet {T_hepsi} token, {len(mesajlar)} mesaj; kontrol noktaları {nk}; "
        f"{len(sorular)} soru (conv-26, en eski)"
    )
    t = time.perf_counter()
    M_son = int(np.searchsorted([m["bas"] for m in mesajlar], len(tok.decode(ids[:T_son]))))
    arsiv = Arsiv(metin, mesajlar[: max(1, M_son + 1)], gom, sql=SQL, sohbet="birlesik")
    print(f"  arşiv kuruldu: {len(arsiv.cok)} mesaj, {time.perf_counter() - t:.0f} sn", flush=True)
    satirlar = []
    x = torch.tensor([ids[:T_son]], device=model.device)

    def sor(cache, poz0, mod, b, ekstra):
        for qi, s in enumerate(sorular):
            soru_ids, qa, cb = soru_kodla(tok, s)
            r = dict(
                model=KISA,
                mod=mod,
                uzunluk=b,
                soru_no=qi,
                tur=s["tur"],
                soru=s["soru"],
                cevap=s["cevap"],
                **ekstra,
            )
            if mod == "tam":
                lp = cevap_logp(model, cache, poz0, qa, cb)
                th, nt, sn = uret(model, tok, cache, poz0, soru_ids)
            else:
                n0 = cache.get_seq_length()
                getir, ara_sure = arsiv.ara(s["soru"], konusmacilar, ekstra["_uygun"], gom)
                r.update(ara_sure)
                r["isabet"] = np.isin(s["kanit_no"], getir).mean() if s["kanit_no"] else np.nan
                kv_g, kopya_ms = ekstra["_getir"](getir)
                r["kopya_ms"] = kopya_ms
                cache_ekle(cache, kv_g)
                del kv_g
                lp = cevap_logp(model, cache, poz0, qa, cb)
                th, nt, sn = uret(model, tok, cache, poz0, soru_ids)
                kirp(cache, n0)
            r.update(logp=lp, tahmin=th, f1=f1_puani(th, s["cevap"], s["tur"]), tok_sn=nt / max(sn, 1e-9))
            r.pop("_uygun", None)
            r.pop("_getir", None)
            satirlar.append(r)

    bosalt()
    torch.cuda.reset_peak_memory_stats() if CIHAZ == "cuda" else None
    cache, onceki, a, cokme = yeni_cache(adim=8192), None, 0, None
    sas = np.full(T_son, np.nan)
    t0 = time.perf_counter()
    try:
        for b in ([] if ARG.tam_atla else nk):
            while a < b:
                c = min(b, a + ARG.parca_B)
                onceki = _parca_oku(model, x[:, a:c], a, cache, sas, ids, onceki)
                a = c
            ek = dict(
                okuma_sn=time.perf_counter() - t0,
                vram_gb=vram_simdi(),
                ram_gb=ram_simdi(),
                kv_vram_mb=kv_bayt(kv_listesi(cache)) / 2**20,
                kv_ram_mb=0.0,
                coktu=False,
            )
            sor(cache, b, "tam", b, ek)
            if CIHAZ == "cuda":
                ek_tepe = gb(torch.cuda.max_memory_allocated())
                for r in satirlar[-len(sorular) :]:
                    r["tepe_vram_gb"] = ek_tepe
            print(
                f"  tam  {b:>7} token: VRAM {vram_simdi():.2f} GB (tepe {gb(torch.cuda.max_memory_allocated()) if CIHAZ == 'cuda' else float('nan'):.2f}), "
                f"F1 {np.mean([r['f1'] for r in satirlar[-len(sorular):]]):.3f}",
                flush=True,
            )
    except torch.cuda.OutOfMemoryError:
        cokme = a
        satirlar.append(dict(model=KISA, mod="tam", uzunluk=b, coktu=True, cokme_token=a))
        print(f"  tam  ÇÖKTÜ: {a} token okunmuşken bellek yetmedi (hedef nokta {b})", flush=True)
    del cache
    onceki = None
    bosalt()

    torch.cuda.reset_peak_memory_stats() if CIHAZ == "cuda" else None
    ram_k, ram_v = None, None
    gpu_poz = np.zeros(0, dtype=np.int64)
    cache, onceki, a = yeni_cache(), None, 0
    sas = np.full(T_son, np.nan)
    ramda = np.zeros(T_son, bool)
    t0 = time.perf_counter()
    cokme_bizim = None
    try:
        for b in nk:
            while a < b:
                c = min(b, a + ARG.parca_B)
                onceki = _parca_oku(model, x[:, a:c], a, cache, sas, ids, onceki)
                gpu_poz = np.concatenate([gpu_poz, np.arange(a, c)])
                a = c
                W = int(tok_kelime[a - 1]) + 1
                tut_k, _ = vram_secimi(sas[:a], tok_kelime[:a], grup, W)
                tut = tut_k[tok_kelime[:a]]
                if ram_k is None:
                    k0 = kv_listesi(cache)[0][0]
                    kvh, hd = k0.shape[1], k0.shape[3]
                    n_kat = len(kv_listesi(cache))
                    del k0
                    ram_k = [torch.empty(1, kvh, T_son, hd, dtype=TUR) for _ in range(n_kat)]
                    ram_v = [torch.empty(1, kvh, T_son, hd, dtype=TUR) for _ in range(n_kat)]
                if ARG.vram_kv_tavan_mb > 0 or ARG.vram_kv_tavan_tok > 0:
                    tok_bayt = 2 * n_kat * kvh * hd * torch.tensor([], dtype=TUR).element_size()
                    tavan_tok = (
                        ARG.vram_kv_tavan_tok
                        if ARG.vram_kv_tavan_tok > 0
                        else int(ARG.vram_kv_tavan_mb * 2**20 // tok_bayt)
                    )
                    tut_poz = np.where(tut)[0]
                    fazla = len(tut_poz) - tavan_tok
                    if fazla > 0:
                        korunan = (tut_poz < 4) | (tut_poz >= a - ARG.parca_B)
                        aday = tut_poz[~korunan]
                        tut[aday[:fazla]] = False
                kalsin = tut[gpu_poz]
                at_sira = torch.as_tensor(np.where(~kalsin)[0], device=model.device)
                at_poz = gpu_poz[~kalsin]
                geri_poz = np.where(tut & ramda[:a])[0]
                kal_sira = torch.as_tensor(np.where(kalsin)[0], device=model.device)
                for l in range(len(ram_k)):
                    katman = cache.layers[l]
                    k, v = katman.keys, katman.values
                    if len(at_poz):
                        ram_k[l][:, :, at_poz] = k.index_select(2, at_sira).to("cpu")
                        ram_v[l][:, :, at_poz] = v.index_select(2, at_sira).to("cpu")
                    kk, vv = k.index_select(2, kal_sira), v.index_select(2, kal_sira)
                    if len(geri_poz):
                        kk = torch.cat([kk, ram_k[l][:, :, geri_poz].to(model.device)], 2)
                        vv = torch.cat([vv, ram_v[l][:, :, geri_poz].to(model.device)], 2)
                    katman.ayarla(kk.contiguous(), vv.contiguous())
                    del k, v, kk, vv
                ramda[at_poz] = True
                ramda[geri_poz] = False
                gpu_poz = np.concatenate([gpu_poz[kalsin], geri_poz])
            bosalt()
            oran = np.array(
                [
                    (~ramda[:a])[tok_mesaj[:a] == m].mean() if (tok_mesaj[:a] == m).any() else 1.0
                    for m in range(len(arsiv.cok))
                ]
            )
            uygun = oran < 0.9

            def getir_fn(getir, _a=a):
                gerek = np.where(np.isin(tok_mesaj[:_a], getir) & ramda[:_a])[0]
                senkron()
                tk = time.perf_counter()
                kv_g = [
                    (ram_k[l][:, :, gerek].to(model.device), ram_v[l][:, :, gerek].to(model.device))
                    for l in range(len(ram_k))
                ]
                senkron()
                return kv_g, (time.perf_counter() - tk) * 1e3

            kvb = kv_bayt(kv_listesi(cache))
            ek = dict(
                okuma_sn=time.perf_counter() - t0,
                vram_gb=vram_simdi(),
                ram_gb=ram_simdi(),
                kv_vram_mb=kvb / 2**20,
                kv_ram_mb=kvb / max(1, len(gpu_poz)) * ramda.sum() / 2**20,
                coktu=False,
                _uygun=uygun,
                _getir=getir_fn,
            )
            sor(cache, b, "bizim", b, ek)
            if CIHAZ == "cuda":
                for r in satirlar[-len(sorular) :]:
                    r["tepe_vram_gb"] = gb(torch.cuda.max_memory_allocated())
            print(
                f"  bizim {b:>7} token: VRAM {vram_simdi():.2f} GB (tepe {gb(torch.cuda.max_memory_allocated()) if CIHAZ == 'cuda' else float('nan'):.2f}), "
                f"KV VRAM {kvb / 2**20:.0f} MB, RAM'de {ramda.sum()} token, "
                f"F1 {np.mean([r['f1'] for r in satirlar[-len(sorular):]]):.3f}",
                flush=True,
            )
    except torch.OutOfMemoryError:
        cokme_bizim = a
        satirlar[:] = [r for r in satirlar if not (r.get("mod") == "bizim" and r.get("uzunluk") == b)]
        satirlar.append(dict(model=KISA, mod="bizim", uzunluk=b, coktu=True, cokme_token=a))
        print(f"  bizim ÇÖKTÜ: {a} token okunmuşken bellek yetmedi (hedef nokta {b})", flush=True)
    del cache
    bosalt()
    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/fiziksel_B_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    print("\n===== BÖLÜM B: bellek duvarı =====")
    spek = dict(
        f1=("f1", "mean"),
        logp=("logp", "mean"),
        isabet=("isabet", "mean"),
        tok_sn=("tok_sn", "median"),
        kopya_ms=("kopya_ms", "median"),
        vram_gb=("vram_gb", "first"),
        tepe_vram_gb=("tepe_vram_gb", "first"),
        kv_vram_mb=("kv_vram_mb", "first"),
        kv_ram_mb=("kv_ram_mb", "first"),
        ram_gb=("ram_gb", "first"),
        okuma_sn=("okuma_sn", "first"),
    )
    spek = {k: v for k, v in spek.items() if v[0] in df.columns}
    g = df[df.coktu != True].groupby(["mod", "uzunluk"]).agg(**spek)
    print(g.round(3).to_string())
    if cokme is not None:
        print(
            f"\nTam bağlam {cokme} token'da ÇÖKTÜ ({(f'{ARG.vram_sinir_gb:g} GB sınırına' if ARG.vram_sinir_gb > 0 else 'karta')} sığmadı)."
        )
    if cokme_bizim is not None:
        print(f"Bizim sistem {cokme_bizim} token'da ÇÖKTÜ.")
    print(f"CSV: {yol}")


def main():
    os.makedirs("sonuclar/csv", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    model.requires_grad_(False)
    torch.set_grad_enabled(False)
    gom = Gomucu(ARG.gomme_model)
    global SQL
    SQL = SQLArsiv()
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   bütçe: {ARG.butce:.0%}   "
        f"psutil: {'var' if _SUREC else 'yok'}"
    )
    if CIHAZ == "cuda" and ARG.vram_sinir_gb > 0:
        toplam = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, ARG.vram_sinir_gb * 2**30 / toplam))
        print(f"VRAM sınırı: {ARG.vram_sinir_gb} GB (kartın tamamı {gb(toplam):.1f} GB)")
    if CIHAZ == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}, toplam {gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB"
        )
    if ARG.bolum in ("A", "hepsi"):
        bolum_A(model, tok, gom, haric_sorular())
    if ARG.bolum in ("B", "hepsi"):
        bolum_B(model, tok, gom)


if __name__ == "__main__":
    main()
