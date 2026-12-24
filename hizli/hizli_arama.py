import json
import re
import sys
import collections
import numpy as np, pandas as pd, spacy

DOSYA = sys.argv[1]
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
AYLAR = {
    m: i + 1
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]
    )
}
STOP = nlp.Defaults.stop_words


def kel(m):
    return re.findall(r"\w+", m.lower())


class BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        kk = [kel(d) for d in belgeler]
        self.uz = np.array([len(x) for x in kk], float)
        self.ort = max(1.0, self.uz.mean())
        self.ters = {}
        for i, x in enumerate(kk):
            for w, f in collections.Counter(x).items():
                self.ters.setdefault(w, []).append((i, f))
        N = len(belgeler)
        self.idf = {w: np.log(1 + (N - len(v) + 0.5) / (len(v) + 0.5)) for w, v in self.ters.items()}
        self.k1, self.b, self.N = k1, b, N

    def __call__(self, sorgu, agirlik=None):
        s = np.zeros(self.N)
        for w in set(kel(sorgu)):
            a = 1.0 if agirlik is None else agirlik.get(w, 1.0)
            for i, f in self.ters.get(w, ()):
                s[i] += (
                    a
                    * self.idf[w]
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * self.uz[i] / self.ort))
                )
        return s


ONAY = re.compile(
    r"^(thanks?|thank you|wow|cool|awesome|great|nice|sounds|that's|that is|yeah|yes|haha|lol|"
    r"aw+|oh|omg|congrats|congratulations|good luck|bye|see you|take care|glad|sure|ok|okay|"
    r"hey|hi|hello|totally|definitely|absolutely|so true|me too|same|agreed)\b",
    re.I,
)


def onay_mi(metin, doc):
    icerik = [t for t in doc if t.pos_ in ("NOUN", "PROPN", "NUM") and t.text.lower() not in STOP]
    return bool(ONAY.match(metin.strip())) and len(icerik) <= 1 and len(doc) <= 14


def yonlendir(soru, konusmacilar):
    s = soru.lower()
    adlar = [k.split()[0] for k in konusmacilar if k.split()[0].lower() in s]
    if re.match(
        r"^(when|how long|how many (days|weeks|months|years)|what (year|month|date|day|time))", s
    ) or re.search(r"\b(when did|when was|when is|what date|which year|which month)\b", s):
        return "kat2"
    if re.match(r"^(would|could|might|is it likely|what might|what would|does .* likely)", s) or re.search(
        r"\b(likely|probably|might|would .* if|considered)\b", s
    ):
        return "kat3"
    doc = nlp(soru)
    cogul = any(t.tag_ in ("NNS", "NNPS") for t in doc if t.pos_ == "NOUN")
    if (
        len(adlar) >= 2
        or re.search(r"\b(both|in common|together|and her|and his)\b", s)
        or (re.match(r"^(what|which)\b", s) and cogul and re.search(r"\b(has|have|does|do)\b", s))
    ):
        return "kat1"
    return "kat4"


def oku():
    d = json.load(open(DOSYA, encoding="utf-8"))
    for x in d:
        cv = x["conversation"]
        nums = sorted(int(k.split("_")[1]) for k in cv if re.fullmatch(r"session_\d+", k))
        msj, kon = [], set()
        for s in nums:
            tm = cv.get(f"session_{s}_date_time", "")
            for t in cv[f"session_{s}"]:
                metin = f"{t['speaker']}: {t['text']}" + (
                    f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else ""
                )
                msj.append(
                    dict(id=t["dia_id"], metin=metin, oturum=s, tarih=tm, kon=t["speaker"], ham=t["text"])
                )
                kon.add(t["speaker"])
        qa = [q for q in x["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("evidence")]
        yield x["sample_id"], msj, sorted(kon), qa


def main():
    satir, yonl = [], []
    for sid, msj, kon, qa in oku():
        M = len(msj)
        idx = {m["id"]: i for i, m in enumerate(msj)}
        docs = list(nlp.pipe([m["ham"] for m in msj], batch_size=64))
        duz = [m["metin"] for m in msj]
        cok = [
            f"[{m['tarih']}] "
            + (msj[i - 1]["metin"] if i > 0 and msj[i - 1]["oturum"] == m["oturum"] else "")
            + " || "
            + m["metin"]
            for i, m in enumerate(msj)
        ]
        onay = np.array([onay_mi(m["ham"], dc) for m, dc in zip(msj, docs)])
        lemma = [
            set(
                t.lemma_.lower()
                for t in dc
                if t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ") and t.text.lower() not in STOP
            )
            for dc in docs
        ]
        b_duz, b_cok = BM25(duz), BM25(cok)
        b_cok_f = BM25([c if not o else "" for c, o in zip(cok, onay)])
        for q in qa:
            kanit = {idx[e.strip()] for e in q["evidence"] for e in re.split(r"[;,]", e) if e.strip() in idx}
            if not kanit:
                continue
            tur = f"kat{q['category']}"
            y = yonlendir(q["question"], kon)
            yonl.append((tur, y))
            soru = q["question"]
            sd, sc, sf = b_duz(soru), b_cok(soru), b_cok_f(soru)

            def ilk(p, k, maske=None):
                p = p.copy()
                if maske is not None:
                    p[~maske] = -1e9
                return list(np.argsort(-p, kind="stable")[:k])

            def komsulu(lst, butce):
                out = []
                for m in lst:
                    for j in (m, m - 1, m + 1):
                        if 0 <= j < M and j not in out:
                            out.append(j)
                return out[:butce]

            qdoc = nlp(soru)
            qlem = {
                t.lemma_.lower()
                for t in qdoc
                if t.pos_ in ("NOUN", "VERB", "ADJ") and t.text.lower() not in STOP
            }
            adlar = {k for k in kon if k.split()[0].lower() in soru.lower()}

            def varlik(k):
                puan = sc.copy()
                for i in range(M):
                    if msj[i]["kon"] in adlar:
                        puan[i] += 1.0
                    puan[i] += 2.0 * len(qlem & lemma[i])
                return ilk(puan, k)

            def iki_adim(k):
                ilk3 = ilk(sc, 3)
                ek = collections.Counter(w for i in ilk3 for w in lemma[i] if w not in qlem)
                genis = soru + " " + " ".join(w for w, _ in ek.most_common(6))
                return ilk(b_cok(genis), k)

            kosullar = {
                "duz_10": ilk(sd, 10),
                "cok_10": ilk(sc, 10),
                "cok_onayfiltre_10": ilk(sf, 10),
                "cok_5": ilk(sc, 5),
                "cok_15": ilk(sc, 15),
                "cok_5_komsu_15": komsulu(ilk(sc, 5), 15),
                "cok_varlik_10": varlik(10),
                "cok_iki_adim_10": iki_adim(10),
                "yonlendirici_10": varlik(10) if y == "kat1" else ilk(sc, 10),
                "kahin_yonlendirici_10": varlik(10) if tur == "kat1" else ilk(sc, 10),
            }
            for ad, lst in kosullar.items():
                bulunan = len(kanit & set(lst))
                satir.append(
                    dict(
                        sohbet=sid,
                        tur=tur,
                        yon=y,
                        kosul=ad,
                        isabet=bulunan / len(kanit),
                        hepsi=float(bulunan == len(kanit)),
                        n=len(lst),
                    )
                )
        satir.append(
            dict(sohbet=sid, tur="_", yon="_", kosul="_onay_orani", isabet=onay.mean(), hepsi=np.nan, n=M)
        )
        kanit_tum = {
            idx[e.strip()]
            for q in qa
            for e in q["evidence"]
            for e in re.split(r"[;,]", e)
            if e.strip() in idx
        }
        satir.append(
            dict(
                sohbet=sid,
                tur="_",
                yon="_",
                kosul="_kanit_filtrede",
                isabet=np.mean([onay[i] for i in kanit_tum]),
                hepsi=np.nan,
                n=len(kanit_tum),
            )
        )
        print(sid, M, "mesaj", len(qa), "soru", "onay %.2f" % onay.mean(), flush=True)
    df = pd.DataFrame(satir)
    df.to_csv("hizli_arama.csv", index=False)
    y = pd.DataFrame(yonl, columns=["gercek", "tahmin"])
    y.to_csv("yonlendirici.csv", index=False)


if __name__ == "__main__":
    main()
