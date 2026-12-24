#!/bin/bash
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$(awk '{if($1!="max") printf "%d", $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null); export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} MKL_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} TOKENIZERS_PARALLELISM=false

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
if disk < 72: sorun.append("boş disk < 72 GB (32B ~62 GB; modeller tek tek silinir)")
if sorun:
    print("YETERSİZ:", "; ".join(sorun)); raise SystemExit(1)
PY

for f in tarih_norm.py ortak.py arsiv_sql.py; do [ -f "$f" ] || { echo "HATA: $f yok"; exit 1; }; done
kredi() {
  pip install -q vastai >/dev/null 2>&1
  mkdir -p ~/.config/vastai; [ -n "$CONTAINER_API_KEY" ] && printf '%s' "$CONTAINER_API_KEY" > ~/.config/vastai/vast_api_key
  vastai show user --raw 2>/dev/null | python -c "import sys,json; print(json.load(sys.stdin).get('credit', 999))" 2>/dev/null || echo 999
}
rm -rf "$HF_HOME/xet" ~/.cache/huggingface/xet
for M in ${MODELLER:-Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B Qwen/Qwen2.5-32B}; do
  K=$(kredi); echo "Kalan kredi: \$$K"
  if python -c "import sys; sys.exit(0 if float('$K') < float('${KREDI_ALT:-0.8}') else 1)"; then
    echo "!!!!! Kredi az (\$$K) — $M başlatılmadı, makine durduruluyor (bitenler diskte kalır)"; break
  fi
  OTOMATIK_DURDUR=0 MODELLER="$M" EK_ARGS="--tarih_norm --parca 1024 --kosullar tam,en_iyi_04" bash tarama.sh
  echo "$M çıkış kodu: $?"
  rm -rf "$HF_HOME/hub/models--$(echo "$M" | sed 's#/#--#')"
  rm -rf "$HF_HOME/xet" ~/.cache/huggingface/xet
  df -h . | tail -1
done
echo "HER ŞEY BİTTİ: $(date)"
ls -la sonuclar/csv kayit
