#!/bin/bash
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$(awk '{if($1!="max") printf "%d", $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null); export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} MKL_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-"Qwen/Qwen2.5-32B"}
AD=$(basename "$MODEL")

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

python - <<'PY' || { echo "HATA: donanım yetersiz, durduruluyor"; exit 1; }
import shutil, os
try:
    import torch
    g = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
except Exception:
    g = 0
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
disk = shutil.disk_usage(".").free / 2**30
print(f"GPU {g:.1f} GB | RAM {ram:.0f} GB | boş disk {disk:.0f} GB")
sorun = []
if g < 75:   sorun.append("GPU belleği < 75 GB (32B bf16 ~65 GB + KV)")
if ram < 60: sorun.append("RAM < 60 GB (07'de RAM'e taşınan KV ~40 GB)")
if disk < 90: sorun.append("boş disk < 90 GB (model ~65 GB)")
if sorun:
    print("YETERSİZ:", "; ".join(sorun)); raise SystemExit(1)
PY

OTOMATIK_DURDUR=0 MODELLER="$MODEL" \
EK_ARGS="--parca 1024 --kosullar tam,hafizasiz,streaming,vram_sas,en_iyi_04,kontrol_kahin" \
  bash tarama.sh
echo "F1 testi çıkış kodu: $?"
ls sonuclar/csv/f1_locomo_${AD}_kisa_*.csv >/dev/null 2>&1 || echo "!!!!! 32B F1 CSV'si YOK — kayit/${AD}.txt'e bak"

echo "===== 07 Bölüm B, ${AD}, tüm kart başladı: $(date) ====="
python -u 07_fiziksel_bellek.py --model "$MODEL" --tur bf16 --bolum B \
  --noktalar 20000,40000,60000,80000,100000,120000,140000,160000,200000 --en_uzun 200000 \
  > "kayit/07B_${AD}.txt" 2>&1 || echo "!!!!! 07 HATA verdi, kayit/07B_${AD}.txt'e bak"
grep -vE "Warn|warn|Loading" "kayit/07B_${AD}.txt" | tail -n 30
echo "===== 07 Bölüm B bitti: $(date) ====="
echo "HER ŞEY BİTTİ: $(date)"
ls -la sonuclar/csv kayit
