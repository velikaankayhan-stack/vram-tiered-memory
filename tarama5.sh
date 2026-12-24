#!/bin/bash
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$(awk '{if($1!="max") printf "%d", $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} MKL_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} TOKENIZERS_PARALLELISM=false

MODEL=Qwen/Qwen2.5-7B
SINIR=18
TAVAN=1000
NOKTALAR=20000,40000,60000,80000,100000,120000,140000,160000,180000,200000,220000,240000,260000

durdur() {
  if [ "${OTOMATIK_DURDUR:-1}" = "1" ] && [ -n "$CONTAINER_ID" ]; then
    echo "Makine durduruluyor (instance $CONTAINER_ID): $(date)"
    pip install -q vastai >/dev/null 2>&1
    mkdir -p ~/.config/vastai
    [ -n "$CONTAINER_API_KEY" ] && printf '%s' "$CONTAINER_API_KEY" > ~/.config/vastai/vast_api_key
    vastai stop instance "$CONTAINER_ID" || echo "UYARI: otomatik durdurma başarısız, ELLE DURDUR"
  fi
}
trap durdur EXIT

echo "===== 0) Donanım kontrolü: $(date) ====="
python - <<'PY' || { echo "HATA: donanım yetersiz, durduruluyor"; exit 1; }
import shutil, os
try:
    import torch
    g = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    ad = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "yok"
except Exception:
    g, ad = 0, "yok"
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
disk = shutil.disk_usage(".").free / 2**30
print(f"GPU {ad} {g:.1f} GB | RAM {ram:.0f} GB | boş disk {disk:.0f} GB")
sorun = []
if g < 38:    sorun.append("GPU belleği < 38 GB")
if ram < 48:  sorun.append("RAM < 48 GB (260K tokende RAM'deki KV ~15 GB + model + arşiv)")
if disk < 35: sorun.append("boş disk < 35 GB (7B ~15 GB + e5 + kütüphaneler)")
if sorun:
    print("YETERSİZ:", "; ".join(sorun)); raise SystemExit(1)
PY

echo "===== 1) Kurulum ====="
pip install -q "transformers==5.20.1" accelerate pandas psutil || { echo "HATA: pip"; exit 1; }
python -c "import sys, torch, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"

echo "===== 2) Dosya ve veri kontrolü ====="
for f in 07_fiziksel_bellek.py arsiv_sql.py ortak.py; do [ -f "$f" ] || { echo "HATA: $f yok"; exit 1; }; done
grep -q "vram_kv_tavan_mb" 07_fiziksel_bellek.py || { echo "HATA: 07 eski sürüm (tavan yok)"; exit 1; }
mkdir -p veri sonuclar/csv kayit onkontrol5
[ -f veri/locomo10.json ] || wget -q -O veri/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
MD5=$(md5sum veri/locomo10.json | cut -d' ' -f1)
[ "$MD5" = "03e2a21d45726cd5ad29602c4f9998e0" ] || { echo "HATA: locomo10.json farklı ($MD5)"; exit 1; }
echo "locomo10.json doğru"
df -h . | tail -1

echo "===== 3) Ön kontrol (~5–10 dk): 7B, 2 nokta, 3 soru, KÜÇÜK tavan (100 MB) ki tavan gerçekten devreye girsin ====="
if [ ! -f onkontrol5/TAMAM ]; then
  python -u 07_fiziksel_bellek.py --model "$MODEL" --tur bf16 --bolum B --vram_sinir_gb $SINIR \
    --tam_atla --vram_kv_tavan_mb 100 --hizli > kayit/onkontrol5.txt 2>&1 \
    || { echo "HATA: ön kontrol başarısız, kayit/onkontrol5.txt:"; tail -n 40 kayit/onkontrol5.txt; exit 1; }
  grep -vE "Warn|warn|Loading" kayit/onkontrol5.txt | tail -n 15
  python - <<'PY' || { echo "HATA: tavan devreye girmedi, asıl koşu başlatılmadı"; exit 1; }
import glob, pandas as pd
f = sorted(glob.glob("sonuclar/csv/fiziksel_B_*tavan100MB*.csv"))[-1]
d = pd.read_csv(f); d = d[(d["mod"] == "bizim") & (d["coktu"] != True)]
kv = d.groupby("uzunluk")["kv_vram_mb"].first()
print("ön kontrol, VRAM'deki KV (MB):", kv.round(0).to_dict())
assert kv.max() < 150, f"KV {kv.max():.0f} MB > 150 MB"
PY
  mv sonuclar/csv/fiziksel_B_*tavan100MB*.csv onkontrol5/ 2>/dev/null
  touch onkontrol5/TAMAM
fi
echo "ön kontrol geçti"

echo "===== 4) Asıl koşu: 7B, ${SINIR} GB, tavan ${TAVAN} MB, 20K → 260K: $(date) ====="
python -u 07_fiziksel_bellek.py --model "$MODEL" --tur bf16 --bolum B --vram_sinir_gb $SINIR \
  --vram_kv_tavan_mb $TAVAN --noktalar $NOKTALAR --en_uzun 260000 \
  > "kayit/07B_7B_${SINIR}GB_tavan${TAVAN}.txt" 2>&1 || echo "!!!!! 07 HATA verdi, kayit/07B_7B_${SINIR}GB_tavan${TAVAN}.txt'e bak"
grep -vE "Warn|warn|Loading" "kayit/07B_7B_${SINIR}GB_tavan${TAVAN}.txt" | tail -n 40
echo "HER ŞEY BİTTİ: $(date)"
ls -la sonuclar/csv kayit
