#!/bin/bash
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-$PWD/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$(awk '{if($1!="max") printf "%d", $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} MKL_NUM_THREADS=${OMP_NUM_THREADS:-${Q:-8}} TOKENIZERS_PARALLELISM=false

TAVAN_TOK=18286
NOKTALAR=20000,40000,60000,80000,100000,120000,140000,160000,180000,200000
ORTAK="--tur bf16 --bolum B --noktalar $NOKTALAR --en_uzun 200000"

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

kredi() {
  pip install -q vastai >/dev/null 2>&1
  mkdir -p ~/.config/vastai; [ -n "$CONTAINER_API_KEY" ] && printf '%s' "$CONTAINER_API_KEY" > ~/.config/vastai/vast_api_key
  vastai show user --raw 2>/dev/null | python -c "import sys,json; print(json.load(sys.stdin).get('credit', 999))" 2>/dev/null || echo 999
}
kredi_yeter() {
  K=$(kredi)
  if [ "$K" = "999" ]; then echo "UYARI: kredi OKUNAMADI (kontrol çalışmıyor) — krediyi vast.ai panelinden kendin izle"; else echo "Kalan kredi: \$$K"; fi
  python -c "import sys; sys.exit(0 if float('$K') >= float('${KREDI_ALT:-0.8}') else 1)"
}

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
if g < 75:    sorun.append("GPU belleği < 75 GB (32B bf16 ~65 GB)")
if ram < 110: sorun.append("RAM < 110 GB (32B'de 200K tokende RAM'deki KV ~52 GB + model yükleme)")
if disk < 90: sorun.append("boş disk < 90 GB (32B ~65 GB; modeller sırayla silinir)")
if sorun:
    print("YETERSİZ:", "; ".join(sorun)); raise SystemExit(1)
PY

echo "===== 1) Kurulum ====="
pip install -q "transformers==5.20.1" accelerate pandas psutil || { echo "HATA: pip"; exit 1; }
python -c "import sys, torch, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"

echo "===== 2) Dosya ve veri kontrolü ====="
for f in 07_fiziksel_bellek.py arsiv_sql.py ortak.py; do [ -f "$f" ] || { echo "HATA: $f yok"; exit 1; }; done
grep -q "vram_kv_tavan_tok" 07_fiziksel_bellek.py || { echo "HATA: 07 eski sürüm (tavan_tok yok)"; exit 1; }
mkdir -p veri sonuclar/csv kayit onkontrol6
[ -f veri/locomo10.json ] || wget -q -O veri/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
MD5=$(md5sum veri/locomo10.json | cut -d' ' -f1)
[ "$MD5" = "03e2a21d45726cd5ad29602c4f9998e0" ] || { echo "HATA: locomo10.json farklı ($MD5)"; exit 1; }
echo "locomo10.json doğru"; df -h . | tail -1

echo "===== 3) Ön kontrol (~3 dk): 1.5B, 2 nokta, KÜÇÜK tavan (2000 token) ====="
if [ ! -f onkontrol6/TAMAM ]; then
  python -u 07_fiziksel_bellek.py --model Qwen/Qwen2.5-1.5B --tur bf16 --bolum B --vram_sinir_gb 6 \
    --tam_atla --vram_kv_tavan_tok 2000 --hizli > kayit/onkontrol6.txt 2>&1 \
    || { echo "HATA: ön kontrol başarısız, kayit/onkontrol6.txt:"; tail -n 40 kayit/onkontrol6.txt; exit 1; }
  python - <<'PY' || { echo "HATA: tavan devreye girmedi, asıl koşu başlatılmadı"; exit 1; }
import glob, pandas as pd
f = sorted(glob.glob("sonuclar/csv/fiziksel_B_*tavan2000tok*.csv"))[-1]
d = pd.read_csv(f); d = d[(d["mod"] == "bizim") & (d["coktu"] != True)]
kv = d.groupby("uzunluk")["kv_vram_mb"].first()
print("ön kontrol, VRAM'deki KV (MB):", kv.round(1).to_dict(), "(beklenen ~55 MB)")
assert kv.max() < 80, f"KV {kv.max():.0f} MB > 80 MB"
PY
  mv sonuclar/csv/fiziksel_B_*tavan2000tok*.csv onkontrol6/ 2>/dev/null
  touch onkontrol6/TAMAM
fi
echo "ön kontrol geçti"

kos() {
  ET=$1; M=$2; shift 2
  if [ -f "kayit/BITTI_$ET" ]; then echo "$ET zaten bitmiş, atlandı"; return; fi
  kredi_yeter || { echo "!!!!! Kredi az — $ET başlatılmadı, makine durduruluyor"; exit 0; }
  echo "===== $ET başladı: $(date) ====="
  if python -u 07_fiziksel_bellek.py --model "$M" $ORTAK "$@" > "kayit/07B_$ET.txt" 2>&1; then
    touch "kayit/BITTI_$ET"
  else
    echo "!!!!! $ET HATA verdi, kayit/07B_$ET.txt'e bak"
  fi
  grep -vE "Warn|warn|Loading" "kayit/07B_$ET.txt" | grep -E "token:|ÇÖKTÜ|CSV" | tail -n 25
  echo "===== $ET bitti: $(date) ====="
}
sil_model() { rm -rf "$HF_HOME/hub/models--$(echo "$1" | sed 's#/#--#')" "$HF_HOME/xet" ~/.cache/huggingface/xet; df -h . | tail -1; }

kos 15B_6GB_tavansiz Qwen/Qwen2.5-1.5B --vram_sinir_gb 6
kos 15B_6GB_tavan    Qwen/Qwen2.5-1.5B --vram_sinir_gb 6 --tam_atla --vram_kv_tavan_tok $TAVAN_TOK
sil_model Qwen/Qwen2.5-1.5B
kos 32B_tavan        Qwen/Qwen2.5-32B --tam_atla --vram_kv_tavan_tok $TAVAN_TOK
sil_model Qwen/Qwen2.5-32B
kos 14B_40GB_tavansiz Qwen/Qwen2.5-14B --vram_sinir_gb 40
kos 14B_40GB_tavan    Qwen/Qwen2.5-14B --vram_sinir_gb 40 --tam_atla --vram_kv_tavan_tok $TAVAN_TOK

echo "HER ŞEY BİTTİ: $(date)"
ls -la sonuclar/csv kayit
