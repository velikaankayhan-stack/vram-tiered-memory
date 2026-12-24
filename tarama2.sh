#!/bin/bash
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OTOMATIK_DURDUR=0 MODELLER="Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B" \
EK_ARGS="--kart_ek 2,5,10 --kosullar tam,en_iyi_04,en_iyi_kart_2,en_iyi_kart_5,en_iyi_kart_10,kontrol_kahin" \
  bash tarama.sh
echo "F1 testi çıkış kodu: $?"

durdur() {
  if [ "${OTOMATIK_DURDUR:-1}" = "1" ] && [ -n "$CONTAINER_ID" ]; then
    echo "Makine durduruluyor (instance $CONTAINER_ID): $(date)"
    pip install -q vastai >/dev/null 2>&1; vastai stop instance "$CONTAINER_ID" || echo "UYARI: otomatik durdurma başarısız, elle durdur"
  fi
}
trap durdur EXIT

for SINIR in 24 18; do
  echo "===== 07 Bölüm B, Qwen2.5-7B, ${SINIR} GB başladı: $(date) ====="
  python -u 07_fiziksel_bellek.py --model Qwen/Qwen2.5-7B --tur bf16 --bolum B --vram_sinir_gb $SINIR \
    --noktalar 20000,40000,60000,80000,100000,120000,140000,160000,200000 --en_uzun 200000 \
    > "kayit/07B_7B_${SINIR}GB.txt" 2>&1 || echo "!!!!! 07 (${SINIR} GB) HATA verdi"
  grep -vE "Warn|warn|Loading" "kayit/07B_7B_${SINIR}GB.txt" | tail -n 30
  echo "===== 07 Bölüm B, ${SINIR} GB bitti: $(date) ====="
done
echo "HER ŞEY BİTTİ: $(date)"
ls -la sonuclar/csv
