import calendar
import datetime
import re

AY = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
GUNLER = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SAYI = {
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
    "eleven": 11,
    "twelve": 12,
    "a couple of": 2,
    "couple of": 2,
    "a couple": 2,
}


def gun(d):
    return f"{d.day} {AY[d.month - 1]} {d.year}"


def ay(y, m):
    return f"{AY[m - 1]} {y}"


def ay_kaydir(d, n):
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    return datetime.date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def hafta_basi(d):
    return d - datetime.timedelta(days=d.weekday())


_SAYI_RE = r"(\d+|a couple of|a couple|couple of|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
KURALLAR = []


def kural(desen):
    def sar(f):
        KURALLAR.append((re.compile(desen, re.I), f))
        return f

    return sar


@kural(r"\bthe day before yesterday\b")
def _(m, d):
    return gun(d - datetime.timedelta(days=2))


@kural(r"\b(yesterday|last night)\b")
def _(m, d):
    return gun(d - datetime.timedelta(days=1))


@kural(r"\b(today|tonight|this morning|this afternoon|this evening)\b")
def _(m, d):
    return gun(d)


@kural(r"\btomorrow\b")
def _(m, d):
    return gun(d + datetime.timedelta(days=1))


@kural(_SAYI_RE + r"\s+(day|week|month|year)s?\s+ago\b")
def _(m, d):
    s = m.group(1).lower()
    n = int(s) if s.isdigit() else SAYI.get(s)
    if not n:
        return None
    birim = m.group(2).lower()
    if birim == "day":
        return gun(d - datetime.timedelta(days=n))
    if birim == "week":
        return gun(d - datetime.timedelta(weeks=n))
    if birim == "month":
        x = ay_kaydir(d, -n)
        return ay(x.year, x.month)
    return str(d.year - n)


@kural(r"\b(in|after)\s+" + _SAYI_RE + r"\s+(day|week|month)s?\b")
def _(m, d):
    s = m.group(2).lower()
    n = int(s) if s.isdigit() else SAYI.get(s)
    if not n:
        return None
    birim = m.group(3).lower()
    if birim == "day":
        return gun(d + datetime.timedelta(days=n))
    if birim == "week":
        return gun(d + datetime.timedelta(weeks=n))
    x = ay_kaydir(d, n)
    return ay(x.year, x.month)


@kural(r"\blast\s+(week|weekend|month|year)\b")
def _(m, d):
    b = m.group(1).lower()
    if b == "week":
        return "the week of " + gun(hafta_basi(d) - datetime.timedelta(weeks=1))
    if b == "weekend":
        cmt = d - datetime.timedelta(days=(d.weekday() - 5) % 7 or 7)
        return "the weekend of " + gun(cmt)
    if b == "month":
        x = ay_kaydir(d, -1)
        return ay(x.year, x.month)
    return str(d.year - 1)


@kural(r"\bnext\s+(week|weekend|month|year)\b")
def _(m, d):
    b = m.group(1).lower()
    if b == "week":
        return "the week of " + gun(hafta_basi(d) + datetime.timedelta(weeks=1))
    if b == "weekend":
        cmt = d + datetime.timedelta(days=(5 - d.weekday()) % 7 or 7)
        return "the weekend of " + gun(cmt)
    if b == "month":
        x = ay_kaydir(d, 1)
        return ay(x.year, x.month)
    return str(d.year + 1)


@kural(r"\bthis\s+(week|weekend|month|year)\b")
def _(m, d):
    b = m.group(1).lower()
    if b == "week":
        return "the week of " + gun(hafta_basi(d))
    if b == "weekend":
        cmt = d + datetime.timedelta(days=(5 - d.weekday()) % 7)
        return "the weekend of " + gun(cmt)
    if b == "month":
        return ay(d.year, d.month)
    return str(d.year)


@kural(r"\b(last|this past|past)\s+(" + "|".join(GUNLER) + r")\b")
def _(m, d):
    g = GUNLER.index(m.group(2).lower())
    fark = (d.weekday() - g) % 7 or 7
    return gun(d - datetime.timedelta(days=fark))


@kural(r"\bnext\s+(" + "|".join(GUNLER) + r")\b")
def _(m, d):
    g = GUNLER.index(m.group(1).lower())
    fark = (g - d.weekday()) % 7 or 7
    return gun(d + datetime.timedelta(days=fark))


@kural(r"\bon\s+(" + "|".join(GUNLER) + r")\b")
def _(m, d):
    g = GUNLER.index(m.group(1).lower())
    fark = (d.weekday() - g) % 7
    return gun(d - datetime.timedelta(days=fark)) if fark else gun(d)


def normalize(metin, d):
    if d is None or not metin:
        return metin, 0
    eklemeler = []
    dolu = []
    for desen, f in KURALLAR:
        for m in desen.finditer(metin):
            if any(m.start() < b and a < m.end() for a, b in dolu):
                continue
            try:
                ek = f(m, d)
            except (ValueError, OverflowError):
                ek = None
            if ek:
                eklemeler.append((m.end(), f" (≈ {ek})"))
                dolu.append((m.start(), m.end()))
    for konum, ek in sorted(eklemeler, reverse=True):
        metin = metin[:konum] + ek + metin[konum:]
    return metin, len(eklemeler)


if __name__ == "__main__":
    d = datetime.date(2023, 5, 8)
    for s in [
        "I adopted a puppy two weeks ago!",
        "We went hiking last Friday.",
        "Yesterday was great",
        "I started 3 months ago",
        "last weekend we camped",
        "I'll go next month",
        "a few days ago",
        "I ran a race last year",
        "on Saturday I painted",
    ]:
        print(f"{s!r:40} → {normalize(s, d)[0]}")
