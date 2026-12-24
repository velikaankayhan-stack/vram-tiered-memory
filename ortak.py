from transformers import AutoModel
from transformers import AutoTokenizer
import bisect
import datetime
import gc
import json
import numpy as np
import pandas as pd
import re
import string
import torch
import torch.nn.functional as F

AYLAR = {
    ad: no
    for no, ad in enumerate(
        "january february march april may june july august september october november december".split(), 1
    )
}

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


SORU_KELIMELERI = set(
    "I What When Who Where Which How Why Did Does Do Is Are Was Were Has Have Would Could Can The In On".split()
)


def tarih_coz(metin):
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", metin)
    if m and m.group(2).lower() in AYLAR:
        return datetime.date(int(m.group(3)), AYLAR[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", metin)
    if m and m.group(1).lower() in AYLAR:
        return datetime.date(int(m.group(3)), AYLAR[m.group(1).lower()], int(m.group(2)))
    return None


def locomo(dosya, n_soru, rng):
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
        sorular = [q for q in x["qa"] if q.get("category") != 5 and "answer" in q]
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


def bosalt():
    gc.collect()
    if CIHAZ == "cuda":
        torch.cuda.empty_cache()


def yuzdelik(v):
    v = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=-np.inf)
    sira = np.argsort(np.argsort(v, kind="stable"), kind="stable")
    return sira / max(1, len(v) - 1)


def kelimelere_bol(tok, metin):
    enc = tok(metin, return_offsets_mapping=True, add_special_tokens=False)
    aralik = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]+", metin)]
    baslar = [a for a, _ in aralik]
    tok_kelime, onceki = [], 0
    for s, e in enc["offset_mapping"]:
        parca = metin[s:e]
        if parca.strip() == "":
            tok_kelime.append(onceki)
            continue
        onceki = max(0, bisect.bisect_right(baslar, s + len(parca) - len(parca.lstrip())) - 1)
        tok_kelime.append(onceki)
    return enc["input_ids"], np.array(tok_kelime), aralik


def _kirp(cache, n, T):
    cache.crop(-n)
    if cache.get_seq_length() != T:
        raise RuntimeError(f"önbellek kırpılamadı: {cache.get_seq_length()} != {T}")


def _maske(T, L, sil_tok, cihaz):
    m = torch.ones(1, T + L, dtype=torch.long, device=cihaz)
    if sil_tok.any():
        m[0, torch.as_tensor(np.where(sil_tok)[0], device=cihaz)] = 0
    return m


@torch.no_grad()
def cevap_logp(model, cache, T, qa_ids, cevap_bas, sil_tok):
    L = len(qa_ids)
    lg = model(
        input_ids=torch.tensor([qa_ids], device=model.device),
        attention_mask=_maske(T, L, sil_tok, model.device),
        position_ids=torch.arange(T, T + L, device=model.device)[None],
        past_key_values=cache,
        use_cache=True,
    ).logits
    _kirp(cache, L, T)
    lp = F.log_softmax(lg[0, cevap_bas - 1 : L - 1].float(), -1)
    hedef = torch.tensor(qa_ids[cevap_bas:], device=model.device)
    return lp.gather(1, hedef[:, None]).sum().item()


def sec(skor, aday, hedef, pencere):
    aday_k = np.zeros(len(skor), bool)
    aday_k[aday] = True
    secili = np.zeros(len(skor), bool)
    say = 0
    for w in aday[np.argsort(-skor[aday], kind="stable")]:
        for j in [w] + [w + s * d for d in range(1, pencere + 1) for s in (-1, 1)]:
            if say >= hedef:
                return secili
            if 0 <= j < len(skor) and aday_k[j] and not secili[j]:
                secili[j] = True
                say += 1
    return secili


def kelime_gruplari(aralik, mesajlar):
    baslar = [m["bas"] for m in mesajlar]
    grup = np.full(len(aralik), -1)
    for w, (a, _) in enumerate(aralik):
        i = bisect.bisect_right(baslar, a) - 1
        if i >= 0 and a < mesajlar[i]["son"]:
            grup[w] = i
    return grup


def _anahtarlar(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys
    return cache.key_cache[i]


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
            cikti.append(F.normalize((h * m).sum(1) / m.sum(1).clamp_min(1), dim=-1))
        return torch.cat(cikti).numpy()


def _kelimeler(m):
    return re.findall(r"\w+", m.lower())


class BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        kel = [_kelimeler(d) for d in belgeler]
        self.uz = np.array([len(x) for x in kel], float)
        self.ort = self.uz.mean() if len(self.uz) else 1.0
        self.ters = {}
        for i, x in enumerate(kel):
            for w, f in pd.Series(x, dtype=object).value_counts().items():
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


def soru_tarihi(soru):
    d = tarih_coz(soru)
    if d:
        return "gun", d
    m = re.search(r"\b([A-Za-z]+),?\s+(\d{4})\b", soru)
    if m and m.group(1).lower() in AYLAR:
        return "ay", (int(m.group(2)), AYLAR[m.group(1).lower()])
    m = re.search(r"\b(?:in|of|during)\s+(\d{4})\b", soru)
    if m:
        return "yil", int(m.group(1))
    m = re.search(r"\b(?:in|of|during|early|late|mid)\s+([A-Z][a-z]+)\b", soru)
    if m and m.group(1).lower() in AYLAR:
        return "ay_yilsiz", AYLAR[m.group(1).lower()]
    return None


@torch.no_grad()
def soru_gecisi(model, cache, T, soru_ids, icerik_bas, sil_tok, akt_katman, aday_tok=None):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    L = len(soru_ids)
    cfg = model.config
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    katmanlar = model.model.layers
    q_yakala, tut = {}, []
    if aday_tok is not None:

        def kanca(i):
            def _f(_, __, cikti):
                q_yakala[i] = cikti

            return _f

        tut = [k.self_attn.q_proj.register_forward_hook(kanca(i)) for i, k in enumerate(katmanlar)]
        gorunur = sil_tok & ~aday_tok
    else:
        gorunur = sil_tok
    try:
        out = model.model(
            input_ids=torch.tensor([soru_ids], device=model.device),
            attention_mask=_maske(T, L, gorunur, model.device),
            position_ids=torch.arange(T, T + L, device=model.device)[None],
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
    finally:
        for t in tut:
            t.remove()
    q_akt = out.hidden_states[akt_katman][0, icerik_bas:].float().mean(0).cpu().numpy()
    del out
    puan = None
    if aday_tok is not None:
        konum = torch.arange(T, T + L, device=model.device)[None]
        sec = torch.as_tensor(np.where(aday_tok)[0], device=model.device)
        puan = torch.zeros(len(sec), device=model.device)
        for i in range(len(katmanlar)):
            q = q_yakala[i][:, icerik_bas:].view(1, L - icerik_bas, H, hd).transpose(1, 2)
            cos, sin = model.model.rotary_emb(q, konum[:, icerik_bas:])
            q = apply_rotary_pos_emb(q, q, cos, sin)[0]
            k = _anahtarlar(cache, i)[:, :, sec].repeat_interleave(H // KV, dim=1)
            s = (q.float() @ k.float().transpose(-1, -2)) * hd**-0.5
            puan += s.amax(dim=(0, 1, 2))
            del q, k, s
        puan = (puan / len(katmanlar)).cpu().numpy()
        q_yakala.clear()
    _kirp(cache, L, T)
    return q_akt, puan


def ilk_k(puan, uygun, k):
    sira = np.where(uygun)[0]
    return list(sira[np.argsort(-puan[sira], kind="stable")][:k])


def rrf_sira(puanlar, uygun, c=60):
    toplam = np.zeros(len(puanlar[0]))
    sira = np.where(uygun)[0]
    for p in puanlar:
        dizi = sira[np.argsort(-p[sira], kind="stable")]
        toplam[dizi] += 1.0 / (c + np.arange(1, len(dizi) + 1))
    return toplam


def birlesim(*listeler):
    gorulen, cikti = set(), []
    for liste in listeler:
        for m in liste:
            if m not in gorulen:
                gorulen.add(m)
                cikti.append(m)
    return cikti


def _bir_harf_farki(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(a == b[:i] + b[i + 1 :] for i in range(len(b)))


def takma_ad_duzelt(soru, konusmacilar):
    def degistir(m):
        w = m.group(0)
        if w in SORU_KELIMELERI or len(w) < 3:
            return w
        for k in konusmacilar:
            ilk = k.split()[0]
            if w == ilk:
                return w
            if ilk.lower().startswith(w.lower()) or _bir_harf_farki(w.lower(), ilk.lower()):
                return ilk
        return w

    return re.sub(r"\b[A-Z][a-z]+\b", degistir, soru)


def tarih_maskesi(soru, mesajlar):
    t = soru_tarihi(soru)
    if t is None:
        return None
    tur, deger = t
    maske = np.zeros(len(mesajlar), bool)
    for i, m in enumerate(mesajlar):
        d = m["tarih"]
        if d is None:
            continue
        if tur == "gun":
            maske[i] = abs((d - deger).days) <= 7
        elif tur == "ay":
            maske[i] = (d.year, d.month) == deger
        elif tur == "ay_yilsiz":
            maske[i] = d.month == deger
        else:
            maske[i] = d.year == deger
    return maske if maske.any() else None


def normalize(s):
    s = str(s).lower().replace(",", " ")
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())
