import os
import tkinter as tk
from tkinter import messagebox

import openpyxl

YOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar", "yargic", "insan_ornek.xlsx")
wb = openpyxl.load_workbook(YOL)
ws = wb.worksheets[0]
SUT = {h.value: h.column for h in ws[1]}
E = SUT["insan_etiket"]


def deger(r, ad):
    v = ws.cell(r, SUT[ad]).value
    return "" if v is None else str(v)


def bos(r):
    return deger(r, "insan_etiket").strip() == ""


satirlar = [r for r in range(2, ws.max_row + 1) if deger(r, "id")]
is_listesi = [r for r in satirlar if bos(r)]
konum = 0

pen = tk.Tk()
pen.title("İnsan etiketleme")
pen.geometry("900x620")
pen.configure(bg="white", padx=30, pady=20)
ust = tk.Label(pen, bg="white", fg="#666", font=("Segoe UI", 11), anchor="w")
ust.pack(fill="x")
alan = {}
for ad, baslik, renk in [
    ("soru", "SORU", "#111"),
    ("dogru_cevap", "DOĞRU CEVAP", "#00704a"),
    ("model_cevabi", "MODELİN CEVABI", "#0050a0"),
]:
    tk.Label(pen, text=baslik, bg="white", fg="#888", font=("Segoe UI", 10, "bold"), anchor="w").pack(
        fill="x", pady=(18, 2)
    )
    alan[ad] = tk.Label(
        pen, bg="white", fg=renk, font=("Segoe UI", 16), anchor="w", justify="left", wraplength=830
    )
    alan[ad].pack(fill="x")
durum = tk.Label(
    pen,
    bg="white",
    fg="#666",
    font=("Segoe UI", 11),
    anchor="w",
    justify="left",
    wraplength=830,
    text="1 = aynı bilgiyi veriyor (farklı kelime, ek açıklama, farklı tarih biçimi olabilir)\n"
    "0 = yanlış, ana bilgiyi kaçırıyor, \"bilmiyorum\" ya da boş\n"
    "Boşluk = atla     Geri tuşu (Backspace) = önceki",
)
durum.pack(side="bottom", fill="x")
dugme = tk.Frame(pen, bg="white")
dugme.pack(side="bottom", pady=16)


def goster():
    kalan = sum(bos(r) for r in satirlar)
    if konum >= len(is_listesi):
        ust.config(text=f"Liste bitti. Boş kalan: {kalan}. Pencereyi kapatabilirsin.")
        for a in alan.values():
            a.config(text="")
        return
    r = is_listesi[konum]
    e = deger(r, "insan_etiket")
    ust.config(
        text=f"Satır {deger(r, 'id')}   |   {deger(r, 'kategori')}   |   kalan {kalan}"
        + (f"   |   verdiğin: {e}" if e else "")
    )
    for ad, a in alan.items():
        a.config(text=deger(r, ad) or "(boş)")


def ver(v):
    global konum
    if konum >= len(is_listesi):
        return
    h = ws.cell(is_listesi[konum], E)
    eski = h.value
    h.value = v
    try:
        wb.save(YOL)
    except OSError as x:
        h.value = eski
        messagebox.showerror("Kaydedilemedi", f"Dosya başka programda açık olabilir.\n{x}")
        return
    konum += 1
    goster()


def git(d):
    global konum
    konum = max(0, min(len(is_listesi), konum + d))
    goster()


tk.Button(dugme, text="1  Doğru", width=16, font=("Segoe UI", 13), takefocus=0, command=lambda: ver(1)).pack(
    side="left", padx=10
)
tk.Button(dugme, text="0  Yanlış", width=16, font=("Segoe UI", 13), takefocus=0, command=lambda: ver(0)).pack(
    side="left", padx=10
)
pen.bind("1", lambda _: ver(1))
pen.bind("0", lambda _: ver(0))
pen.bind("<space>", lambda _: git(1))
pen.bind("<BackSpace>", lambda _: git(-1))
goster()
pen.lift()
pen.focus_force()
pen.mainloop()
