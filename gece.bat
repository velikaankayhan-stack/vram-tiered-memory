@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo [1/3] Bolum A, RAM 200 MB basladi: %date% %time%
python -u 07_fiziksel_bellek.py --bolum A --ram_sinir_mb 200 > sonuclar\gece_A_ram200.txt 2>&1
echo [2/3] Bolum B, tavansiz, 150 soru basladi: %date% %time%
python -u 07_fiziksel_bellek.py --bolum B --soru_B 150 --noktalar 20000,40000,60000,80000,100000,120000,140000,160000,180000,200000 --en_uzun 200000 > sonuclar\gece_B_tavansiz.txt 2>&1
echo [3/3] Bolum B, VRAM tavanli, 150 soru basladi: %date% %time%
python -u 07_fiziksel_bellek.py --bolum B --soru_B 150 --noktalar 20000,40000,60000,80000,100000,120000,140000,160000,180000,200000 --en_uzun 200000 --tam_atla --vram_kv_tavan_tok 18286 > sonuclar\gece_B_tavan.txt 2>&1
echo HEPSI BITTI: %date% %time%
pause
