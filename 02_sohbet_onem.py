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
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from ortak import CIHAZ, _anahtarlar, bosalt, kelimelere_bol, yuzdelik

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--veri", choices=["locomo", "longmemeval"], default="locomo")
ap.add_argument("--dosya", default=None, help="veri dosyası (varsayılan veri/ altındaki)")
ap.add_argument(
    "--soru",
    type=int,
    default=None,
    help="LoCoMo: sohbet başına soru; LongMemEval: toplam soru (varsayılan 30 / 60)",
)
ap.add_argument("--en_cok_token", type=int, default=24000, help="daha uzun sohbetler atlanır")
ap.add_argument("--parca", type=int, default=2048, help="okuma parça boyu (token)")
ap.add_argument("--tur", default="otomatik", choices=["otomatik", "bf16", "fp16", "fp32"])
ap.add_argument("--hizli", action="store_true", help="1 sohbet, 5 soru")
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
BUTCELER = [0.10, 0.25, 0.50]
W_LISTESI = [0.25, 0.50, 0.75]
CEVAP_EN_COK = 32
TOHUM = 0


def _ekle(parcalar, metin_uzunluk, satir):
    parcalar.append(satir)
    return metin_uzunluk + len(satir)


def locomo(dosya, n_soru, rng):
    d = json.load(open(dosya, encoding="utf-8"))
    for x in d:
        cv = x["conversation"]
        numaralar = sorted(int(k.split("_")[1]) for k in cv if re.fullmatch(r"session_\d+", k))
        parcalar, n, mesajlar = [], 0, []
        for s in numaralar:
            n = _ekle(
                parcalar,
                n,
                f"{'' if n == 0 else chr(10) * 2}[Session {s} — {cv.get(f'session_{s}_date_time', '')}]\n",
            )
            for t in cv[f"session_{s}"]:
                satir = f"{t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    satir += f" [shares a photo: {t['blip_caption']}]"
                mesajlar.append((t["dia_id"], n, n + len(satir)))
                n = _ekle(parcalar, n, satir + "\n")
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
                    tarih=None,
                )
                for q in sorular
            ],
        )


def longmemeval(dosya, n_soru, rng):
    d = json.load(open(dosya, encoding="utf-8"))
    if n_soru and len(d) > n_soru:
        turler = sorted({x["question_type"] for x in d})
        secilen = []
        for t in turler:
            grup = [i for i, x in enumerate(d) if x["question_type"] == t]
            k = max(1, round(n_soru * len(grup) / len(d)))
            secilen += list(rng.choice(grup, min(k, len(grup)), replace=False))
        d = [d[i] for i in sorted(secilen)]
    for x in d:
        parcalar, n, mesajlar, kanit = [], 0, [], []
        cevap_oturum = set(x.get("answer_session_ids", []))
        for si, (oturum, tarih) in enumerate(zip(x["haystack_sessions"], x["haystack_dates"])):
            n = _ekle(parcalar, n, f"{'' if n == 0 else chr(10) * 2}[Session {si + 1} — {tarih}]\n")
            for mi, m in enumerate(oturum):
                mid = f"S{si}:{mi}"
                satir = f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                mesajlar.append((mid, n, n + len(satir)))
                if m.get("has_answer"):
                    kanit.append(mid)
                n = _ekle(parcalar, n, satir + "\n")
        if not kanit:
            sids = x.get("haystack_session_ids", [])
            kanit = [
                mid for mid, _, _ in mesajlar if sids and sids[int(mid[1:].split(":")[0])] in cevap_oturum
            ]
        yield dict(
            id=x["question_id"],
            metin="".join(parcalar),
            mesajlar=mesajlar,
            sorular=[
                dict(
                    soru=x["question"],
                    cevap=str(x["answer"]),
                    kanit=kanit,
                    tur=x["question_type"],
                    tarih=x.get("question_date"),
                )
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
def oku(model, ids, ilgi_katman):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    T = len(ids)
    x = torch.tensor([ids], device=model.device)
    katmanlar = model.model.layers
    cfg = model.config
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // H

    akt = {i: [] for i in ilgi_katman}
    q_yakala = {}
    son_parca = [False]

    def akt_kanca(i):
        def _f(_, girdi):
            akt[i].append(girdi[0][0].to("cpu", torch.float16))

        return _f

    def q_kanca(i):
        def _f(_, __, cikti):
            if son_parca[0]:
                q_yakala[i] = cikti

        return _f

    tut = [katmanlar[i].mlp.down_proj.register_forward_pre_hook(akt_kanca(i)) for i in ilgi_katman]
    tut += [k.self_attn.q_proj.register_forward_hook(q_kanca(i)) for i, k in enumerate(katmanlar)]

    sinir = list(range(0, T - KORU_SON, ARG.parca)) + [T - KORU_SON, T]
    sinir = sorted(set(sinir))
    cache = DynamicCache()
    sas = np.full(T, np.nan)
    onceki = None
    for a, b in zip(sinir[:-1], sinir[1:]):
        son_parca[0] = b == T
        out = model.model(
            input_ids=x[:, a:b],
            past_key_values=cache,
            use_cache=True,
            position_ids=torch.arange(a, b, device=model.device)[None],
        )
        h = out.last_hidden_state[0]
        if onceki is not None:
            sas[a] = -F.log_softmax(onceki, -1)[ids[a]].item()
        for c in range(0, b - a, 256):
            d = min(b - a, c + 256)
            lp = F.log_softmax(model.lm_head(h[c:d]).float(), dim=-1)
            hedef_son = min(d, b - a - 1)
            if hedef_son > c:
                hedef = x[0, a + c + 1 : a + hedef_son + 1]
                sas[a + c + 1 : a + hedef_son + 1] = (
                    (-lp[: hedef_son - c].gather(1, hedef[:, None])[:, 0]).cpu().numpy()
                )
            if d == b - a:
                onceki = lp[-1]
            del lp
        del out, h
    for t in tut:
        t.remove()

    konum = torch.arange(T - KORU_SON, T, device=model.device)[None]
    son = torch.zeros(T, device=model.device)
    nedensel = torch.arange(T, device=model.device)[None, :] > konum[0][:, None]
    for i in range(len(katmanlar)):
        q = q_yakala[i].view(1, KORU_SON, H, hd).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q, konum)
        q = apply_rotary_pos_emb(q, q, cos, sin)[0]
        k = _anahtarlar(cache, i).repeat_interleave(H // KV, dim=1)
        s = (q.float() @ k.float().transpose(-1, -2)) * hd**-0.5
        s = s.masked_fill(nedensel[None, None], float("-inf"))
        son += s.softmax(-1).sum(dim=(0, 1, 2))
        del q, k, s
    q_yakala.clear()

    ilgi = np.zeros(T)
    for i in ilgi_katman:
        A = torch.cat(akt[i])
        konu = A[KORU_BAS:].float().mean(0)
        konu = konu / konu.norm()
        for c in range(0, T, 4096):
            blok = A[c : c + 4096].float()
            ilgi[c : c + 4096] += (blok @ konu / blok.norm(dim=1).clamp_min(1e-6)).numpy()
        del A
    ilgi /= len(ilgi_katman)
    akt.clear()
    return cache, dict(saskinlik_ham=sas, ilgi_ham=ilgi, son_pencere=son.cpu().numpy())


@torch.no_grad()
def cevap_logp(model, cache, T, qa_ids, cevap_bas, sil_tok):
    L = len(qa_ids)
    maske = torch.ones(1, T + L, dtype=torch.long, device=model.device)
    if sil_tok.any():
        maske[0, torch.as_tensor(np.where(sil_tok)[0], device=model.device)] = 0
    lg = model(
        input_ids=torch.tensor([qa_ids], device=model.device),
        attention_mask=maske,
        position_ids=torch.arange(T, T + L, device=model.device)[None],
        past_key_values=cache,
        use_cache=True,
    ).logits
    cache.crop(-L)
    if cache.get_seq_length() != T:
        raise RuntimeError(f"önbellek kırpılamadı: {cache.get_seq_length()} != {T}")
    lp = F.log_softmax(lg[0, cevap_bas - 1 : L - 1].float(), -1)
    hedef = torch.tensor(qa_ids[cevap_bas:], device=model.device)
    return lp.gather(1, hedef[:, None]).sum().item()


def sec(skor, aday, butce, pencere):
    hedef = int(round(butce * len(aday)))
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


def mesaj_sec(kelime_sas, grup, aday, butce):
    hedef = int(round(butce * len(aday)))
    aday_k = np.zeros(len(grup), bool)
    aday_k[aday] = True
    birim = np.where(grup >= 0, grup, -(np.arange(len(grup)) + 1))
    df = pd.DataFrame(dict(b=birim[aday], s=kelime_sas[aday], w=aday))
    ozet = df.groupby("b").agg(s=("s", "mean"), n=("w", "size")).sort_values("s", ascending=False)
    secili = np.zeros(len(grup), bool)
    say = 0
    uyeler = df.groupby("b")["w"].apply(np.array)
    for b, satir in ozet.iterrows():
        if say + satir.n > hedef:
            continue
        secili[uyeler[b]] = True
        say += satir.n
        if say >= hedef:
            break
    return secili


def main():
    os.makedirs("sonuclar/csv", exist_ok=True)
    rng = np.random.default_rng(TOHUM)
    n_soru = 5 if ARG.hizli else (ARG.soru or (30 if ARG.veri == "locomo" else 60))
    dosya = ARG.dosya or ("veri/locomo10.json" if ARG.veri == "locomo" else "veri/longmemeval_oracle.json")
    kaynak = (locomo if ARG.veri == "locomo" else longmemeval)(
        dosya, n_soru if ARG.veri == "locomo" else (6 if ARG.hizli else n_soru), rng
    )

    tok = AutoTokenizer.from_pretrained(ARG.model)
    model = AutoModelForCausalLM.from_pretrained(ARG.model, dtype=TUR).to(CIHAZ).eval()
    n = model.config.num_hidden_layers
    ilgi_katman = sorted({n // 3, n // 2, (2 * n) // 3})
    print(
        f"cihaz: {CIHAZ} ({str(TUR).split('.')[-1]})   model: {KISA}   veri: {ARG.veri}   "
        f"parça: {ARG.parca}   ilgi katmanları: {ilgi_katman}"
    )
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()

    satirlar, kelime_kayit = [], []
    sohbet_say = 0
    for orn in kaynak:
        if ARG.hizli and sohbet_say >= (1 if ARG.veri == "locomo" else 6):
            break
        t0 = time.perf_counter()
        ids, tok_kelime, aralik = kelimelere_bol(tok, orn["metin"])
        T, W = len(ids), len(aralik)
        if T > ARG.en_cok_token:
            print(f"  {orn['id']}: {T} token > {ARG.en_cok_token}, atlandı")
            continue
        sohbet_say += 1
        grup = kelime_gruplari(aralik, orn["mesajlar"])
        mesaj_no = {mid: i for i, (mid, _, _) in enumerate(orn["mesajlar"])}

        cache, p = oku(model, ids, ilgi_katman)
        p["saskinlik"] = yuzdelik(p["saskinlik_ham"])
        p["ilgi"] = yuzdelik(p["ilgi_ham"])
        kp = {}
        for ad in ["son_pencere", "saskinlik", "ilgi", "saskinlik_ham", "ilgi_ham"]:
            v = np.full(W, -np.inf)
            np.maximum.at(v, tok_kelime, np.nan_to_num(p[ad], nan=-np.inf))
            kp[ad] = v
        kp["rastgele"] = rng.random(W)
        kp["yakinlik"] = np.arange(W, dtype=float)

        korunan = np.zeros(W, bool)
        korunan[tok_kelime[:KORU_BAS]] = True
        korunan[tok_kelime[-KORU_SON:]] = True
        aday = np.where(~korunan)[0]

        secimler = []
        for b in BUTCELER:
            for ad, pw in [
                ("rastgele", 0),
                ("yakinlik", 0),
                ("son_pencere", 0),
                ("saskinlik", 0),
                ("saskinlik", 2),
                ("ilgi", 0),
            ]:
                secimler.append((ad, b, pw, None, sec(kp[ad], aday, b, pw)))
            for w in W_LISTESI:
                skor = w * kp["saskinlik"] + (1 - w) * kp["ilgi"]
                secimler.append(("toplam", b, 2, w, sec(skor, aday, b, 2)))
            secimler.append(("mesaj", b, 0, None, mesaj_sec(kp["saskinlik"], grup, aday, b)))

        aday_tok = ~korunan[tok_kelime]
        bilgili = 0
        for si, s in enumerate(orn["sorular"]):
            on = f"\n\nCurrent date: {s['tarih']}" if s["tarih"] else ""
            soru_ids = tok(f"{on}\n\nQuestion: {s['soru']}\nAnswer:", add_special_tokens=False)["input_ids"]
            cevap_ids = tok(" " + s["cevap"].strip(), add_special_tokens=False)["input_ids"][:CEVAP_EN_COK]
            qa, cb = soru_ids + cevap_ids, len(soru_ids)
            lp_tam = cevap_logp(model, cache, T, qa, cb, np.zeros(T, bool))
            if not np.isfinite(lp_tam):
                raise RuntimeError("log p(cevap) NaN: --tur bf16 ya da --tur fp32 dene.")
            lp_hepsi = cevap_logp(model, cache, T, qa, cb, aday_tok)
            bilgilendirici = (lp_tam - lp_hepsi) > 1.0
            bilgili += bilgilendirici
            kanit_w = np.isin(grup, [mesaj_no[k] for k in s["kanit"] if k in mesaj_no]) & ~korunan
            for ad, b, pw, w, secili in secimler:
                sil_tok = aday_tok & ~secili[tok_kelime]
                lp = cevap_logp(model, cache, T, qa, cb, sil_tok)
                satirlar.append(
                    dict(
                        model=KISA,
                        veri=ARG.veri,
                        sohbet=orn["id"],
                        soru_no=si,
                        tur=s["tur"],
                        token=T,
                        yontem=ad,
                        butce=b,
                        pencere=pw,
                        w=w,
                        kayip=lp_tam - lp,
                        kanit_kapsama=(secili[kanit_w].mean() if kanit_w.any() else np.nan),
                        lp_tam=lp_tam,
                        lp_hepsi_silinmis=lp_hepsi,
                        bilgilendirici=bilgilendirici,
                    )
                )

        for w_ in range(W):
            a, b_ = aralik[w_]
            kelime_kayit.append(
                (
                    orn["id"],
                    w_,
                    orn["metin"][a:b_],
                    int(grup[w_]),
                    bool(korunan[w_]),
                    kp["saskinlik_ham"][w_],
                    kp["ilgi_ham"][w_],
                    kp["son_pencere"][w_],
                )
            )
        print(
            f"  {orn['id']}: {T} token, {len(aday)} aday kelime, {len(orn['sorular'])} soru "
            f"({bilgili} bilgilendirici)  {time.perf_counter() - t0:.0f} sn"
        )
        del cache
        bosalt()

    df = pd.DataFrame(satirlar)
    yol = f"sonuclar/csv/sohbet_{ARG.veri}_{KISA}_{ZAMAN}.csv"
    df.to_csv(yol, index=False)
    yol_k = f"sonuclar/csv/sohbet_kelime_{ARG.veri}_{KISA}_{ZAMAN}.csv.gz"
    pd.DataFrame(
        kelime_kayit,
        columns=[
            "sohbet",
            "kelime_no",
            "kelime",
            "mesaj",
            "korunan",
            "saskinlik_ham",
            "ilgi_ham",
            "son_pencere",
        ],
    ).to_csv(yol_k, index=False)

    g = df[df.bilgilendirici]
    print(
        f"\nBilgilendirici soru: {g.groupby(['sohbet', 'soru_no']).ngroups}/"
        f"{df.groupby(['sohbet', 'soru_no']).ngroups}"
    )
    if len(g):
        etiket = g.yontem + np.where(g.w.notna(), "_w" + g.w.astype(str), "") + "_p" + g.pencere.astype(str)
        tablo = (
            g.assign(yontem=etiket).groupby(["butce", "yontem"])[["kayip", "kanit_kapsama"]].mean().round(3)
        )
        print("\nOrtalama (kayıp: küçük daha iyi; kanıt kapsama: büyük daha iyi)")
        print(tablo.to_string())
    if CIHAZ == "cuda":
        print(f"\nTepe VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"\nCSV: {yol}\n     {yol_k}")


if __name__ == "__main__":
    main()
