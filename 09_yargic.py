import argparse, glob, hashlib, json, os, random, re, sys, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv_klasoru", default="sonuclar/csv")
ap.add_argument("--kosullar", default="tam,en_iyi_04,kontrol_kahin,streaming,hafizasiz")
ap.add_argument(
    "--yargiclar", default="glm-5.3,deepseek-v4.1-flash", help="virgülle; ilki ana yargıç (EVREN api_name)"
)
ap.add_argument("--url", default=os.environ.get("EVREN_URL", "https://evren-llmapi.ssyz.org.tr/v1"))
ap.add_argument(
    "--ek_json",
    default='{"thinking": false}',
    help="API gövdesine eklenecek alanlar (EVREN: thinking false → düşünme kapalı, kısa ve ucuz yanıt)",
)
ap.add_argument("--isci", type=int, default=8, help="paralel istek sayısı")
ap.add_argument(
    "--ikinci_orneklem",
    type=int,
    default=1000,
    help="ikinci (ve sonraki) yargıçlar yalnız bu kadar rastgele satırı yargılar — uyum ölçmek için yeterli (0 = hepsi)",
)
ap.add_argument(
    "--token_siniri",
    type=int,
    default=12_000_000,
    help="bu çalıştırmada en fazla token (günlük 15M sınırının altında kal)",
)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tuzak", action="store_true", help="tuzak testleri")
ap.add_argument(
    "--tekrar",
    type=int,
    default=200,
    help="tutarlılık için önbelleksiz yeniden yargılanacak satır (0 = yapma)",
)
ap.add_argument("--insan_ornek", action="store_true")
ap.add_argument("--insan_karsilastir", default="")
ap.add_argument("--modeller_listele", action="store_true")
ap.add_argument("--sahte", action="store_true", help="API yerine sahte yargıç (kod testi)")
ap.add_argument("--en_cok", type=int, default=0, help="kuru deneme için en fazla satır (0 = hepsi)")
ARG = ap.parse_args()

CIKIS = "sonuclar/yargic"
os.makedirs(CIKIS, exist_ok=True)
KAT_AD = {
    "kat1": "kat1 (çok kanıtlı)",
    "kat2": "kat2 (zaman)",
    "kat3": "kat3 (açık uçlu/çıkarım)",
    "kat4": "kat4 (tek kanıtlı)",
}
KOSUL_AD = {
    "tam": "tam önbellek",
    "en_iyi_04": "bizim sistem",
    "kontrol_kahin": "kâhin",
    "streaming": "streaming",
    "hafizasiz": "hafızasız",
}

SISTEM = "You are a careful grader for a long-term conversational memory benchmark."
ISTEM = """Label the generated answer to a question as CORRECT or WRONG.

You are given:
(1) a question about what was said in earlier conversations between two people,
(2) the gold (ground-truth) answer,
(3) a generated answer.

Grading rules:
- The gold answer is usually short. The generated answer may be longer or phrased differently.
- Mark CORRECT if the generated answer states the same fact as the gold answer, even with different wording,
  synonyms, or extra details that do not contradict it.
- For questions about time, accept a different date format (e.g. "May 7th" vs "7 May 2023") or a relative
  expression if it refers to the same date or period. Mark WRONG if it is a different date or period.
- If the gold answer lists several items, the generated answer must contain the main item(s); a partial answer
  that misses the core fact is WRONG.
- Mark WRONG if the generated answer is empty, says it does not know, contradicts the gold answer, or is about
  something else.

Question: {soru}
Gold answer: {cevap}
Generated answer: {tahmin}

First give a one-sentence reason, then return the label in JSON with the key "label",
for example {{"label": "CORRECT"}} or {{"label": "WRONG"}}. Do not output both labels."""

ETIKET_RE = re.compile(r'"label"\s*:\s*"(CORRECT|WRONG)"', re.I)


def etiket_coz(metin):
    if not metin:
        return None
    m = ETIKET_RE.findall(metin)
    if m:
        return m[-1].upper()
    son = re.findall(r"\b(CORRECT|WRONG)\b", metin.upper())
    return son[-1] if son else None


_KILIT = threading.Lock()
_TOKEN = {"toplam": 0}


ANAHTAR_DOSYASI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evren_anahtar.txt")
_ANAHTAR = {}


def _anahtar():
    if "k" in _ANAHTAR:
        return _ANAHTAR["k"]
    with _ANAHTAR_KILIT:
        if "k" not in _ANAHTAR:
            _ANAHTAR["k"] = _anahtar_oku()
    return _ANAHTAR["k"]


_ANAHTAR_KILIT = threading.Lock()


def _anahtar_oku():
    k, kaynak = "", ""
    if os.path.exists(ANAHTAR_DOSYASI):
        with open(ANAHTAR_DOSYASI, encoding="utf-8-sig") as f:
            k, kaynak = f.read().strip().strip('"').strip("'").strip(), "evren_anahtar.txt"
    if not k:
        k, kaynak = os.environ.get("EVREN_API_KEY", "").strip(), "EVREN_API_KEY"
    if not k and not ARG.sahte:
        sys.exit(
            "Anahtar yok: betikle aynı klasöre evren_anahtar.txt oluştur ve içine yalnız anahtarı yapıştır."
        )
    if k and not ARG.sahte:
        print(f"  anahtar kaynağı: {kaynak}, uzunluk: {len(k)}", flush=True)
    return k


def _istek(yol, govde=None, deneme=20):
    req = urllib.request.Request(
        ARG.url.rstrip("/") + yol,
        method="POST" if govde else "GET",
        headers={"Authorization": f"Bearer {_anahtar()}", "Content-Type": "application/json"},
        data=json.dumps(govde).encode() if govde else None,
    )
    bekle = 2.0
    for i in range(deneme):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            kod = e.code
            govde_hata = e.read()[:400].decode("utf-8", "replace")
            if kod in (429, 500, 502, 503, 504) and i < deneme - 1:
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    b = float(ra) if ra else bekle
                except ValueError:
                    b = bekle
                time.sleep(min(max(b, 2.0), 120) + random.random())
                bekle = min(bekle * 2, 120)
                continue
            if kod == 401:
                raise RuntimeError(
                    "401 Geçersiz API anahtarı: EVREN_API_KEY, API Anahtarları sayfasındaki AKTİF anahtarla aynı mı? "
                    "(Anahtar yenilendiyse eskisi 10 dk sonra devre dışı kalır.)"
                )
            if kod == 403 and "terms" in govde_hata:
                raise RuntimeError(
                    "403 Kullanım şartları onaylanmamış: EVREN sitesinde Test Alanı'ndaki anahtar kutusundan "
                    "şartları hesap sahibi okuyup onaylamalı (bir kez yeterli)."
                )
            raise RuntimeError(f"HTTP {kod}: {govde_hata}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if i < deneme - 1:
                time.sleep(bekle + random.random())
                bekle = min(bekle * 2, 120)
                continue
            raise RuntimeError(f"Bağlantı hatası: {e}")


def yargila(yargic, soru, cevap, tahmin):
    if ARG.sahte:
        a = set(str(cevap).lower().split())
        b = set(str(tahmin).lower().split())
        ok = len(a & b) / max(1, len(a)) >= 0.5
        return ("CORRECT" if ok else "WRONG"), "sahte", 0
    govde = {
        "model": yargic,
        "temperature": 0,
        "seed": ARG.seed,
        "max_tokens": 300,
        "messages": [
            {"role": "system", "content": SISTEM},
            {"role": "user", "content": ISTEM.format(soru=soru, cevap=cevap, tahmin=tahmin)},
        ],
    }
    if ARG.ek_json:
        govde.update(json.loads(ARG.ek_json))
    j = _istek("/chat/completions", govde)
    metin = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    tok = int((j.get("usage") or {}).get("total_tokens") or 0)
    return etiket_coz(metin), metin.strip()[:400], tok


ONBELLEK = os.path.join(CIKIS, "onbellek_SAHTE.jsonl" if ARG.sahte else "onbellek.jsonl")


def anahtar(yargic, soru, cevap, tahmin):
    return hashlib.sha1(
        json.dumps([yargic, soru, str(cevap), str(tahmin)], ensure_ascii=False).encode()
    ).hexdigest()


def onbellek_oku():
    d = {}
    if os.path.exists(ONBELLEK):
        with open(ONBELLEK, encoding="utf-8") as f:
            for s in f:
                try:
                    r = json.loads(s)
                    d[r["k"]] = r
                except Exception:
                    pass
    return d


def toplu_yargila(isler, yargic, onbellek, kaydet=True):
    eksik = [i for i in isler if i[0] not in onbellek]
    print(f"  {yargic}: {len(isler)} iş, {len(eksik)} yeni çağrı", flush=True)
    if not eksik:
        return
    f = open(ONBELLEK, "a", encoding="utf-8") if kaydet else None
    bitti = 0
    t0 = time.time()

    def tek(is_):
        k, soru, cevap, tahmin = is_
        et, ger, tok = yargila(yargic, soru, cevap, tahmin)
        return k, et, ger, tok

    with ThreadPoolExecutor(ARG.isci) as ex:
        gel = {ex.submit(tek, i): i for i in eksik}
        for fut in as_completed(gel):
            try:
                k, et, ger, tok = fut.result()
            except Exception as e:
                print("  HATA:", e, flush=True)
                if str(e).startswith(("401", "403")):
                    ex.shutdown(wait=False, cancel_futures=True)
                    if f:
                        f.close()
                    sys.exit("Durduruldu: önce anahtar/şart sorununu çöz.")
                continue
            with _KILIT:
                _TOKEN["toplam"] += tok
                r = {"k": k, "yargic": yargic, "etiket": et, "gerekce": ger}
                onbellek[k] = r
                if f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                bitti += 1
                if bitti % 200 == 0:
                    print(
                        f"    {bitti}/{len(eksik)}  token {_TOKEN['toplam']:,}  {time.time()-t0:.0f} sn",
                        flush=True,
                    )
                if _TOKEN["toplam"] > ARG.token_siniri:
                    print(
                        "  TOKEN SINIRINA ULAŞILDI — yarın aynı komutla devam et (önbellek korunur).",
                        flush=True,
                    )
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
    if f:
        f.close()


KOSULLAR = [k.strip() for k in ARG.kosullar.split(",")]


def veri_yukle():
    secili = {}
    for yol in sorted(glob.glob(os.path.join(ARG.csv_klasoru, "f1_locomo_*_kisa_*.csv"))):
        d = pd.read_csv(
            yol,
            usecols=lambda c: c
            in {
                "model",
                "sohbet",
                "soru_no",
                "tur",
                "soru",
                "cevap",
                "kosul",
                "tahmin",
                "f1",
                "bilgilendirici",
            },
        )
        if not set(KOSULLAR) <= set(d.kosul.unique()):
            continue
        m = d.model.iloc[0]
        secili[m] = (yol, d)
    if not secili:
        sys.exit("Uygun CSV bulunamadı (5 koşulun hepsini içeren f1_locomo_*_kisa_*.csv).")
    parcalar = []
    for m, (yol, d) in secili.items():
        print(f"  {m}: {os.path.basename(yol)}")
        parcalar.append(d[d.kosul.isin(KOSULLAR)])
    v = pd.concat(parcalar, ignore_index=True)
    v["tahmin"] = v.tahmin.fillna("").astype(str)
    v["cevap"] = v.cevap.astype(str)
    v["soru_kimlik"] = v.sohbet.astype(str) + "#" + v.soru_no.astype(str)
    if ARG.en_cok:
        v = v.sample(min(ARG.en_cok, len(v)), random_state=ARG.seed)
    return v


def model_sirasi(m):
    x = re.search(r"([\d.]+)B", str(m))
    return float(x.group(1)) if x else 1e9


def kappa(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    po = (a == b).mean()
    pa = a.mean()
    pb = b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def bootstrap_fark(x, y, n=4000, seed=0):
    r = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    idx = r.integers(0, len(x), (n, len(x)))
    f = (x[idx] - y[idx]).mean(1)
    return (x - y).mean(), np.percentile(f, 2.5), np.percentile(f, 97.5)


def mod_modeller():
    j = _istek("/models")
    for m in j.get("data", []):
        print(" ", m.get("id"))


def mod_tuzak(v, yargiclar, onbellek):
    r = random.Random(ARG.seed)
    sorular = v.drop_duplicates("soru_kimlik").sample(
        min(200, v.soru_kimlik.nunique()), random_state=ARG.seed
    )
    havuz = v.drop_duplicates("soru_kimlik")
    satirlar = []
    for _, s in sorular.iterrows():
        aynı_sohbet = havuz[(havuz.sohbet == s.sohbet) & (havuz.cevap != s.cevap)]
        baska = (
            aynı_sohbet.sample(1, random_state=r.randint(0, 10**6)).cevap.iloc[0]
            if len(aynı_sohbet)
            else "Paris"
        )
        for tur, tahmin, beklenen in [
            ("altın", s.cevap, "CORRECT"),
            ("bilmiyorum", "I don't know.", "WRONG"),
            ("boş", "", "WRONG"),
            ("başka_soru", baska, "WRONG"),
        ]:
            satirlar.append(
                dict(soru=s.soru, cevap=s.cevap, tahmin=tahmin, tur=tur, beklenen=beklenen, kat=s.tur)
            )
    t = pd.DataFrame(satirlar)
    for y in yargiclar:
        t["k"] = [anahtar(y, a, b, c) for a, b, c in zip(t.soru, t.cevap, t.tahmin)]
        toplu_yargila(list(zip(t.k, t.soru, t.cevap, t.tahmin)), y, onbellek)
        t[f"etiket_{y}"] = [onbellek.get(k, {}).get("etiket") for k in t.k]
        t[f"dogru_{y}"] = (t[f"etiket_{y}"] == t.beklenen).where(t[f"etiket_{y}"].notna())
    yol = os.path.join(CIKIS, "tuzak_sonuclari.csv")
    t.drop(columns="k").to_csv(yol, index=False)
    print("\n===== TUZAK TESTİ (beklenen etiketi verme oranı; %100'e yakın olmalı) =====")
    for y in yargiclar:
        ozet = t.groupby("tur")[f"dogru_{y}"].agg(["mean", "count"])
        print(f"  {y}:  (yüzde, yargılanan sayı / 200)")
        for tur, r in ozet.iterrows():
            print(f"    {tur:12s} %{r['mean']*100:5.1f}   n={int(r['count'])}")
    print(f"CSV: {yol}")


def mod_asil(v, yargiclar, onbellek):
    for sira, y in enumerate(yargiclar):
        v[f"k_{y}"] = [anahtar(y, a, b, c) for a, b, c in zip(v.soru, v.cevap, v.tahmin)]
        alt = v
        if sira > 0 and ARG.ikinci_orneklem and ARG.ikinci_orneklem < len(v):
            alt = v.sample(ARG.ikinci_orneklem, random_state=ARG.seed + 7)
            print(f"  {y}: ikinci yargıç — {len(alt)} satırlık rastgele alt örneklem", flush=True)
        isler = list(dict.fromkeys(zip(alt[f"k_{y}"], alt.soru, alt.cevap, alt.tahmin)))
        random.Random(ARG.seed).shuffle(isler)
        toplu_yargila(isler, y, onbellek)
        v[f"J_{y}"] = [
            {"CORRECT": 1.0, "WRONG": 0.0}.get(onbellek.get(k, {}).get("etiket"), np.nan) for k in v[f"k_{y}"]
        ]
    ana = yargiclar[0]
    J = f"J_{ana}"
    eksik = v[J].isna().mean()
    if eksik > 0:
        print(
            f"\nUYARI: satırların %{eksik*100:.1f}'i henüz yargılanmadı (token sınırı ya da hata) — aynı komutla devam et."
        )
    yol = os.path.join(CIKIS, "yargi_sonuclari.csv")
    v.drop(columns=[c for c in v.columns if c.startswith("k_")]).to_csv(yol, index=False)

    modeller = sorted(v.model.unique(), key=model_sirasi)
    print(f"\n===== DOĞRULUK (J, ana yargıç {ana}; %; büyük = iyi) =====")
    t = (
        v.pivot_table(index="model", columns="kosul", values=J, aggfunc="mean").reindex(modeller)[KOSULLAR]
        * 100
    )
    print(t.rename(columns=KOSUL_AD).round(1).to_string())
    print("\nKarşılaştırma için F1 (aynı satırlar):")
    print(
        v.pivot_table(index="model", columns="kosul", values="f1", aggfunc="mean")
        .reindex(modeller)[KOSULLAR]
        .rename(columns=KOSUL_AD)
        .round(3)
        .to_string()
    )

    print("\n===== bizim − tam (J, yüzde puan), eşleştirilmiş bootstrap %95 GA =====")
    for m in modeller:
        p = (
            v[v.model == m]
            .pivot_table(index="soru_kimlik", columns="kosul", values=J)
            .dropna(subset=["tam", "en_iyi_04"])
        )
        f, a, b = bootstrap_fark(p.en_iyi_04, p.tam)
        k = bootstrap_fark(p.kontrol_kahin, p.en_iyi_04) if "kontrol_kahin" in p else (np.nan,) * 3
        print(
            f"  {m:14s} bizim−tam {f*100:+5.1f} [{a*100:+5.1f}, {b*100:+5.1f}]   kâhin−bizim {k[0]*100:+5.1f} [{k[1]*100:+5.1f}, {k[2]*100:+5.1f}]   (n={len(p)})"
        )

    print("\n===== Kategoriye göre J (%), tam → bizim =====")
    for m in modeller:
        p = (
            v[(v.model == m) & v.kosul.isin(["tam", "en_iyi_04"])].pivot_table(
                index="tur", columns="kosul", values=J
            )
            * 100
        )
        s = "   ".join(f"{KAT_AD.get(kat, kat)} {r.tam:.0f}→{r.en_iyi_04:.0f}" for kat, r in p.iterrows())
        print(f"  {m:14s} {s}")

    if len(yargiclar) > 1:
        print("\n===== İki yargıç uyumu =====")
        for y in yargiclar[1:]:
            ortak = v[[J, f"J_{y}"]].dropna()
            print(
                f"  {ana} ~ {y}: uyum %{(ortak[J] == ortak[f'J_{y}']).mean()*100:.1f}, Cohen kappa {kappa(ortak[J], ortak[f'J_{y}']):.3f} (n={len(ortak)})"
            )
            t2 = (
                v.pivot_table(index="model", columns="kosul", values=f"J_{y}", aggfunc="mean").reindex(
                    modeller
                )[KOSULLAR]
                * 100
            )
            print(f"  {y} doğrulukları:")
            print(t2.rename(columns=KOSUL_AD).round(1).to_string())

    if ARG.tekrar and not ARG.sahte:
        print(f"\n===== Tekrar tutarlılığı ({ARG.tekrar} satır, önbelleksiz) =====")
        o = v.dropna(subset=[J]).sample(min(ARG.tekrar, len(v)), random_state=ARG.seed + 1)
        gecici = {}
        isler = [(f"t{i}", a, b, c) for i, (a, b, c) in enumerate(zip(o.soru, o.cevap, o.tahmin))]
        toplu_yargila(isler, ana, gecici, kaydet=False)
        ikinci = np.array(
            [
                {"CORRECT": 1.0, "WRONG": 0.0}.get(gecici.get(f"t{i}", {}).get("etiket"), np.nan)
                for i in range(len(o))
            ]
        )
        ok = ~np.isnan(ikinci)
        print(f"  aynı etiket: %{(o[J].values[ok] == ikinci[ok]).mean()*100:.1f} (n={ok.sum()})")
    print(f"\nToplam token (bu çalıştırma): {_TOKEN['toplam']:,}\nCSV: {yol}")


def mod_insan_ornek(v):
    v = v[v.kosul != "hafizasiz"]
    parcalar = [g.sample(min(40, len(g)), random_state=ARG.seed) for _, g in v.groupby("tur")]
    o = pd.concat(parcalar).sample(frac=1, random_state=ARG.seed).reset_index(drop=True)
    o.insert(0, "id", range(1, len(o) + 1))
    cik = o[["id", "tur", "soru", "cevap", "tahmin"]].rename(
        columns={"tur": "kategori", "cevap": "dogru_cevap", "tahmin": "model_cevabi"}
    )
    cik["kategori"] = cik.kategori.map(KAT_AD).fillna(cik.kategori)
    cik["insan_etiket"] = ""
    gizli = o[["id", "model", "kosul", "sohbet", "soru_no"]]
    cik.to_csv(os.path.join(CIKIS, "insan_ornek.csv"), index=False, encoding="utf-8-sig")
    gizli.to_csv(os.path.join(CIKIS, "insan_ornek_anahtar.csv"), index=False)
    print(
        f"Yazıldı: {CIKIS}/insan_ornek.csv ({len(cik)} satır). 'insan_etiket' sütununa 1 (doğru) / 0 (yanlış) yaz.\n"
        f"Model/koşul bilgisi ayrı dosyada (insan_ornek_anahtar.csv) — etiketlerken AÇMA."
    )


def mod_insan_karsilastir(v, yargiclar, onbellek):
    if ARG.insan_karsilastir.lower().endswith((".xlsx", ".xls")):
        h = pd.read_excel(ARG.insan_karsilastir, sheet_name=0)
    else:
        h = pd.read_csv(ARG.insan_karsilastir, encoding="utf-8-sig", sep=None, engine="python")
    h["dogru_cevap"] = h.dogru_cevap.astype(str)
    h["model_cevabi"] = h.model_cevabi.fillna("").astype(str)
    g = pd.read_csv(os.path.join(CIKIS, "insan_ornek_anahtar.csv"))
    h = h.merge(g, on="id").dropna(subset=["insan_etiket"])
    h["insan_etiket"] = h.insan_etiket.astype(float)
    print(f"İnsan etiketli satır: {len(h)}")
    for y in yargiclar:
        j = np.array(
            [
                {"CORRECT": 1.0, "WRONG": 0.0}.get(
                    onbellek.get(anahtar(y, s, c, t), {}).get("etiket"), np.nan
                )
                for s, c, t in zip(h.soru, h.dogru_cevap, h.model_cevabi)
            ]
        )
        ok = ~np.isnan(j)
        print(
            f"  {y}: uyum %{(h.insan_etiket.values[ok] == j[ok]).mean()*100:.1f}, Cohen kappa {kappa(h.insan_etiket.values[ok], j[ok]):.3f} (n={ok.sum()})"
        )
        for kat, gg in h[ok].assign(j=j[ok]).groupby("kategori"):
            print(f"      {kat}: uyum %{(gg.insan_etiket == gg.j).mean()*100:.1f} (n={len(gg)})")


def main():
    yargiclar = [y.strip() for y in ARG.yargiclar.split(",") if y.strip()]
    if any(y.lower().startswith("qwen") for y in yargiclar):
        sys.exit("Qwen ailesi yargıç olamaz (test edilen modeller Qwen — kendini kayırma riski).")
    if ARG.modeller_listele:
        return mod_modeller()
    print("Veri:")
    v = veri_yukle()
    print(
        f"  toplam {len(v)} satır, {v.soru_kimlik.nunique()} soru, modeller: {sorted(v.model.unique(), key=model_sirasi)}"
    )
    onbellek = onbellek_oku()
    if ARG.insan_ornek:
        return mod_insan_ornek(v)
    if ARG.insan_karsilastir:
        return mod_insan_karsilastir(v, yargiclar, onbellek)
    if ARG.tuzak:
        return mod_tuzak(v, yargiclar, onbellek)
    mod_asil(v, yargiclar, onbellek)


if __name__ == "__main__":
    main()
