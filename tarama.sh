#!/bin/bash
set -e
trap 'echo "BETİK HATAYLA DURDU (satır $LINENO): $(date)"' ERR

durdur() {
  if [ "${OTOMATIK_DURDUR:-1}" = "1" ] && [ -n "$CONTAINER_ID" ]; then
    echo "Makine durduruluyor (instance $CONTAINER_ID): $(date)"
    pip install -q vastai >/dev/null 2>&1; vastai stop instance "$CONTAINER_ID" || echo "UYARI: otomatik durdurma başarısız, elle durdur"
  fi
}
trap durdur EXIT
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$(awk '{if($1!="max") printf "%d", $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null); export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} MKL_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} TOKENIZERS_PARALLELISM=false
MODELLER=${MODELLER:-"Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B"}
EK_ARGS=${EK_ARGS:-""}

echo "===== 1) Kurulum: $(date) ====="
pip install -q "transformers==5.20.1" accelerate pandas nltk spacy psutil
python -m spacy download en_core_web_sm -q || python -m spacy download en_core_web_sm
python -c "import sys, torch, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
python -c "import torch; assert torch.cuda.is_available(), 'GPU görünmüyor'; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), 'GB')"

echo "===== 2) Veri kontrolü ====="
mkdir -p veri sonuclar/csv kayit onkontrol
[ -f veri/locomo10.json ] || wget -q -O veri/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
MD5=$(md5sum veri/locomo10.json | cut -d' ' -f1)
if [ "$MD5" != "03e2a21d45726cd5ad29602c4f9998e0" ]; then echo "HATA: locomo10.json farklı ($MD5)"; exit 1; fi
echo "locomo10.json doğru"
ls sonuclar/csv/iyilestirme_locomo_*.csv || { echo "HATA: 04'ün CSV'si sonuclar/csv/ içinde yok"; exit 1; }
df -h . | tail -1

echo "===== 3) Ön kontrol: 1.5B, 1 sohbet, 6 soru (~3 dk) ====="
if [ ! -f onkontrol/TAMAM ]; then
  python -u 06_f1_dogrulama.py --model Qwen/Qwen2.5-1.5B --istem kisa --tur bf16 --hizli $EK_ARGS > kayit/onkontrol.txt 2>&1 \
    || { echo "HATA: ön kontrol başarısız, kayit/onkontrol.txt:"; tail -n 40 kayit/onkontrol.txt; exit 1; }
  tail -n 15 kayit/onkontrol.txt
  mv sonuclar/csv/f1_*_kisa_*.csv onkontrol/ 2>/dev/null || true
  touch onkontrol/TAMAM
fi
echo "ön kontrol geçti"

echo "===== 4) Tarama: $MODELLER ====="
for M in $MODELLER; do
  AD=$(basename "$M")
  if ls sonuclar/csv/f1_locomo_${AD}_kisa_*.csv >/dev/null 2>&1; then echo "$AD zaten bitmiş, atlandı"; continue; fi
  echo "===== $AD başladı: $(date) ====="
  python -u 06_f1_dogrulama.py --model "$M" --istem kisa --tur bf16 $EK_ARGS > "kayit/$AD.txt" 2>&1 \
    || echo "!!!!! $AD HATA verdi, kayit/$AD.txt'e bak"
  tail -n 30 "kayit/$AD.txt"
  echo "===== $AD bitti: $(date) ====="
done
echo "TAMAMI BİTTİ: $(date)"
ls -la sonuclar/csv

