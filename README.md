# Dil Modellerinde Kademeli Bellek

Uzun sohbetlerde KV önbelleğinin en önemli %25'ini VRAM'de, kalanını RAM'de, mesaj metinlerini SSD'de (SQLite) tutan ve gerekli mesajları soru geldiğinde geri getiren sistemin deney kodları.

TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması için hazırlanmıştır.

## Sistem

1. **Seçme:** Şaşkınlığı (−log P) en yüksek kelimeler ve iki yanlarındaki ikişer kelime VRAM'de kalır.
2. **Bellekleme:** Kalan KV'ler RAM'e taşınır, bütün mesajlar tarihiyle SQLite'a yazılır.
3. **Geri getirme:** BM25 ve e5 ile bulunan mesajlar ve komşuları VRAM'e kopyalanır. KV'si RAM'den silinmişse metinden yeniden hesaplanır.

## Sonuçlar

| Ölçüt | Tam bağlam | Bu sistem |
|---|---|---|
| F1 (Qwen2.5-1.5B, 400 soru, ort. 21 bin token) | 0,202 | 0,207 (fark anlamlı değil) |
| Üretim hızı (RTX 3050 6 GB) | 3,5 token/sn | 9,3 token/sn |
| Bellek duvarı (A100, dört model) | 50–76 bin tokende çöktü | 200 bin tokende çökmedi (VRAM tavanı ile) |

**Sınır:** Bellek sabit kalsa da doğruluk sohbet uzadıkça düşer. 1.5B modelde F1, 20 bin tokende 0,218 iken 200 bin tokende 0,013'tür. Sistem sade bir RAG ile karşılaştırılmamıştır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `00_veri_indir.py` | Veri setlerini indirir |
| `01_pilot_onem.py` | Seçme yöntemleri, yapay metin |
| `02_sohbet_onem.py` | Seçme yöntemleri, LoCoMo ve LongMemEval |
| `03_arsiv_tetik.py` | İlk arama denemesi ve arama tetikleyicileri |
| `04_arsiv_iyilestirme.py` | Arama ayarlarının karşılaştırılması |
| `05_olay_karti.py` | Olay kartları (sisteme alınmadı) |
| `06_f1_dogrulama.py` | Cevap üretme ve F1 |
| `07_fiziksel_bellek.py` | Gerçek bellek testi ve bellek duvarı |
| `08_davidson_arama.py` | Davidson kartları (sisteme alınmadı) |
| `09_yargic.py` | LLM yargıç ve insan uyumu |
| `insan_etiketle.py` | 160 cevabı elle etiketleme arayüzü |
| `ortak.py` | Betiklerin paylaştığı fonksiyonlar |
| `arsiv_sql.py` | SQLite arşivi |
| `tarih_norm.py` | Göreli tarihleri kesin tarihe çevirme |
| `veri.py` | WikiText-2 metnini yükleme |
| `hizli/` | Ekran kartı gerektirmeyen arama denemeleri |
| `tarama*.sh`, `gece.bat` | Uzun koşular (kiralık A100 / dizüstü) |
| `sonuclar/` | Ham sonuçlar, şekiller ve yargıç kararları |

## Kurulum

```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python 00_veri_indir.py --sadece locomo
```

CUDA'lı PyTorch için [pytorch.org](https://pytorch.org/get-started/locally/) adresindeki komutu kullanın.

## Çalıştırma

Betikler proje klasöründen çalıştırılır. `--hizli` kısa bir kod denemesi yapar.

```
python 04_arsiv_iyilestirme.py --hizli
python 04_arsiv_iyilestirme.py
python 06_f1_dogrulama.py
python 07_fiziksel_bellek.py --bolum A --ram_sinir_mb 200
```

`06` ve `07`, daha önce kullanılan soruları ayırmak için `04`'ün `sonuclar/csv/` içindeki çıktısını okur. `09` için API anahtarı `EVREN_API_KEY` ortam değişkeninden ya da `evren_anahtar.txt` dosyasından alınır; bu dosya depoya eklenmez.

## Veri

[LoCoMo](https://github.com/snap-research/locomo) (Maharana ve ark., 2024), LongMemEval (Wu ve ark., 2025) ve WikiText-2 (Merity ve ark., 2016). Veri setleri depoda yoktur; sonuç dosyaları LoCoMo soru ve cevaplarından alıntı içerir.

## Yapay zekâ kullanımı

Kodların büyük bölümü Claude ile yazılmıştır. Ayrıntılar proje raporundaki beyandadır.
