# Veri Setleri ve Etiketleme Protokolü
#dataset #driveguard

## Veri Setlerine Göre Modalite ve Sensör Kapsamı
#dataset #modalities #missing-sensor

M1 modeli (`MambaVision-T + ContextEncoder`) her zaman **ön kamera RGB görüntüsü + 3 yardımcı sensör alanı (`weather`, `timeofday`, `scene`)** alır. Eksik sensör alanları için tüm kategorik sözlüklerde indeks `0` açıkça `MISSING` token'ına ayrılmıştır (`r4driveguard/models/context_encoder.py`, `encode_sensor_context`). Eğitimdeki `%40` **Modality Dropout** sayesinde model kısmi eksik sensörlerde (`ACDC`, `DAWN`) kameraya dayanarak çalışmaya devam eder.

| Veri Seti | Görüntü | `weather` | `timeofday` | `scene` | Ham Anotasyon Formatı | Kod Kaynağı |
|---|---|---|---|---|---|---|
| **BDD100K** | Var (`1280×720`) | Var (JSON `attributes`) | Var (JSON `attributes`) | Var (JSON `attributes`) | 2D Bounding Box JSON (`box2d`) | `prepare_bdd100k.py` (`parse_bdd100k_item`) |
| **ACDC** | Var | `fog/rain/snow` klasöründe dolu; `night` klasöründe `MISSING` | Sadece `night` klasöründe `"night"`; diğerlerinde `MISSING` | Her zaman `MISSING` | Semantik Segmentasyon Maskesi (`trainId`) | `prepare_adverse.py` (`parse_acdc_mask`) |
| **DAWN** | Var | Var — dosya adı öneki veya klasör adından (`foggy/haze/mist/rain/snow/sand/dusttornado`) türetilir | Her zaman `MISSING` | Her zaman `MISSING` | YOLO `.txt` (COCO 1-indeks) veya Pascal VOC `.xml` | `prepare_adverse.py` (`parse_dawn_yolo_txt`, `parse_dawn_voc_xml`) |

## BDD100K Alt Kümesi
#dataset #bdd100k #in-domain

- **Özet:** 70.000 eğitim görüntüsü arasından ortak deterministik risk formülü ile 3 sınıf (`LOW`, `MEDIUM`, `HIGH`) dengeli olarak seçilen **4.500 görsel** (`%70 train / %15 val / %15 test`) ana eğitim ve test kümesidir.
- **Modaliteler:** Ön kamera RGB görüntüsü + gerçek JSON sensör meta verisi (`weather`, `timeofday`, `scene`).
- **Kilitli Bölünme Kuralı:** `bdd100k_train.jsonl`, `bdd100k_val.jsonl` ve `bdd100k_test.jsonl` sabit `seed=42` ile üretilir; tüm hiperparametre ve emniyet kilidi eşikleri yalnızca `val` üzerinde ayarlanır.
- **Kod Atfı:** `r4driveguard/data/prepare_bdd100k.py` (`build_bdd100k_manifests`)

## DAWN / ACDC Olumsuz Hava Kümesi
#dataset #domain-shift #adverse-weather

- **Özet:** Eğitimde hiç görülmemiş gerçek sis, yağmur, kar ve kum/toz fırtınası görüntülerinden oluşan sıfır-atış (*zero-shot domain shift*) test kümesidir. `DAWN` (`shuvoalok/dawn-dataset`, 1.027 görsel) YOLO `.txt` (COCO 1-indeksli sınıf ID'leri) ve Pascal VOC `.xml` formatlarında, `ACDC` ise semantik piksel maskesi formatında desteklenir.
- **Kısmi Eksik Sensör Özelliği:** `DAWN` için `weather` dosya öneklerinden (`foggy/haze/mist/rain/snow/sand/dusttornado` → `foggy/rainy/snowy`) türetilirken `timeofday=MISSING` ve `scene=MISSING` atanır; `ACDC`'de ise `fog/rain/snow` için `weather` dolu + `timeofday=MISSING`, `night` için `weather=MISSING` + `timeofday="night"` atanır (`scene=MISSING`). Bu yapı gerçekçi kısmi eksik sensör testi sağlar.
- **Kod Atfı:** `r4driveguard/data/prepare_adverse.py` (`build_dawn_manifest`, `build_acdc_manifest`)

## Ortak Deterministik Risk Formülü
#dataset #labeling #leakage-free

Ham veri setlerinin hiçbirinde doğrudan `LOW / MEDIUM / HIGH` (veya Yeşil / Sarı / Kırmızı) risk etiketi yoktur. Bu nedenle `BDD100K`, `ACDC` ve `DAWN` arasında birebir tutarlı çalışan iki katmanlı deterministik etiketleme kullanılır:
1. **M1 Katmanı (`LOW` / `MEDIUM` / `HIGH`):** Görsel yol kullanıcıları ve ortam bilgisinden `compute_deterministic_risk` ile üretilir.
2. **M2 Katmanı (`KEEP_ACTIVE` / `CAUTION_HANDS_ON` / `DISENGAGE_TAKEOVER`):** M1 çıktısı + araç/sürücü profili + V2X metni + zamansal `flicker_flag` sinyallerinden `derive_deterministic_m2_target` kurallarıyla türetilir.

### 1. Görsel Birincil Skorlama (`visual_score`)
`DAWN`'da trafik ışığı bulunmadığı için trafik ışığı zorunlu bileşenden çıkarılmıştır. Bağlam sızıntısını (*context leakage*) önlemek için ana ağırlık görseldeki **Hassas Yol Kullanıcıları (VRU)** ve **Motorlu Araçlar** üzerinden hesaplanır:
- **VRU sınıfları:** `person`, `pedestrian`, `rider`, `bike`, `bicycle`, `motor`, `motorcycle`
- **Motorlu araç sınıfları:** `car`, `truck`, `bus`, `train`, `van`, `vehicle`

$$\text{visual\_score} = \min(n_{\text{vru}} \cdot 0.18,\; 0.45) + \min(a_{\text{vru}} \cdot 4.50,\; 0.65) + \min(n_{\text{veh}} \cdot 0.04,\; 0.30) + \min(a_{\text{veh}} \cdot 1.40,\; 0.45)$$

| Bileşen | Değişken | Ağırlık (`weight`) | Tavan Sınırı (`cap`) | Rolü |
|---|---|---|---|---|
| VRU Sayısı | $n_{\text{vru}}$ (`vru_count`) | `0.18` | `0.45` | Sahnedeki yaya/bisiklet/motosiklet adedi |
| VRU Alan Oranı | $a_{\text{vru}}$ (`vru_area_ratio`) | `4.50` | `0.65` | Yakınlık vekili (yakın yaya büyük alan kaplar) |
| Araç Sayısı | $n_{\text{veh}}$ (`vehicle_count`) | `0.04` | `0.30` | Trafik yoğunluğu |
| Araç Alan Oranı | $a_{\text{veh}}$ (`vehicle_area_ratio`) | `1.40` | `0.45` | Yakın araç / tampon-tampona sürüş vekili |

### 2. Ortam Çarpanları (`env_mult`)
Hava durumu ve gün saati tek başına risk üretmez; yalnızca mevcut görsel karmaşıklığı sınırlı ölçüde büyüten ikincil bir çarpan ($m_{\text{env}} = m_{\text{weather}} \times m_{\text{timeofday}}$) olarak uygulanır. Eksik (`MISSING`) veya belirsiz (`undefined`) sensör alanları kesinlikle nötr `1.00` çarpanı alır.

| `weather` Değeri | Çarpan ($m_{\text{weather}}$) | `timeofday` Değeri | Çarpan ($m_{\text{timeofday}}$) |
|---|---|---|---|
| `MISSING` / `undefined` | `1.00` (nötr) | `MISSING` / `undefined` | `1.00` (nötr) |
| `clear` / `partly cloudy` | `1.00` | `daytime` | `1.00` |
| `overcast` | `1.03` | `dawn/dusk` | `1.06` |
| `rainy` | `1.15` | `night` | `1.15` |
| `snowy` | `1.20` | — | — |
| `foggy` | `1.25` | — | — |

- **Sızıntı Önleme Garantisi:** Görselde hiç yol kullanıcısı yoksa ($\text{visual\_score} = 0$), sisli gecede bile $0 \times 1.25 \times 1.15 = 0$ olur ve örnek `LOW` kalır. Böylece `Aux-only < Camera-only < Multimodal` sıralaması doğal olarak korunur.

### 3. Birleşik Skor ve Sınır Eşikleri (`RISK_THRESHOLDS`)
$$\text{combined\_score} = \mathrm{clip}\!\left(\text{visual\_score} \times m_{\text{weather}} \times m_{\text{timeofday}},\; 0.0,\; 1.0\right)$$

| `combined_score` Aralığı | M1 Risk Sınıfı | Açıklama |
|---|---|---|
| `< 0.28` | **`LOW`** | Düşük trafik yoğunluğu / sakin sahne |
| `0.28 <= skor < 0.60` | **`MEDIUM`** | Orta düzey araç yoğunluğu veya uzak/tekil VRU |
| `>= 0.60` | **`HIGH`** | Yakın VRU, yoğun/yakın trafik veya olumsuz hava ile büyüyen kritik karmaşıklık |

### 4. Veri Seti Bazında `RiskSignals` Dönüşümü
Her veri setinin ham anotasyonu ortak `RiskSignals(vru_count, vru_area_ratio, vehicle_count, vehicle_area_ratio, weather, timeofday)` yapısına şu kurallarla dönüştürülür:
- **BDD100K (`parse_bdd100k_item`):** Detection JSON'undaki `box2d` kutularının piksel alanları sabit `1280 × 720` görüntü alanına bölünerek `vru_area_ratio` ve `vehicle_area_ratio` toplanır; eşleşen kutu adetleri `vru_count` ve `vehicle_count` olur. `weather` ve `timeofday` JSON `attributes` içinden okunur.
- **ACDC (`parse_acdc_mask`):** Semantik segmentasyon `trainId` maskelerinde Cityscapes ID'leri sayılır (`VRU`: `{11, 12, 17, 18}` = person/rider/motorcycle/bicycle; `Vehicle`: `{13, 14, 15, 16}` = car/truck/bus/train). Toplam piksel oranı `area_ratio` olur; örnek (*instance*) ayrımı bulunmadığı için ikili varlık eşiği uygulanır: `vru_count = int(vru_area_ratio > 0.001)` ve `vehicle_count = int(veh_area_ratio > 0.005)`.
- **DAWN (`parse_dawn_yolo_txt` & `parse_dawn_voc_xml`):**
  - *YOLO `.txt` (aktif Kaggle sürümü):* Normalize genişlik ve yükseklikten (`w * h`) alan oranı, COCO 1-indeksli sınıf ID'lerinden (`VRU`: `{1, 2, 4}`; `Vehicle`: `{3, 6, 7, 8}`) nesne sayıları toplanır.
  - *Pascal VOC `.xml`:* `bndbox` alanları XML `size` bilgisine bölünür ve `object/name` etiketleri eşlenir.
  - Her iki formatta da `weather` dosya/klasör adından eşlenir, `timeofday = MISSING` atanır.

- **Kod Atfı:** `r4driveguard/data/risk_labeler.py` (`compute_deterministic_risk`), `r4driveguard/data/constants.py` (`RISK_FORMULA_WEIGHTS`, `WEATHER_MULTIPLIERS`, `TIMEOFDAY_MULTIPLIERS`, `RISK_THRESHOLDS`)

## M2 Türkçe Bağlamsal Karar Veri Seti ve V2X Paraphrase Havuzları
#dataset #llm #turkish #paraphrase-split

- **Özet:** Kalibre edilmiş gerçek `M1Output` kayıtlarının araç/sürücü profili (`vehicle_type`, `tire_condition`, `driver_mode`), ayrık Türkçe V2X paraphrase havuzları ve kontrollü [[theory#3 Karelik Sentetik Flicker Sekansı ve Anti-Flicker Kuralları|3 karelik sentetik flicker sekanslarıyla]] birleştirilmesiyle üretilir (`train ~1.100`, `val ~250`, `test ~400`, `adverse_test ~300`).
- **Ayrık V2X Paraphrase Havuzları (`TRAIN` vs. `TEST`):** LoRA eğitimi sırasında şablon ezberlemeyi (*template leakage*) engellemek için `critical` ve `moderate` Türkçe V2X uyarıları eğitim (`V2X_*_TRAIN`) ve test (`V2X_*_TEST`) için tamamen farklı eş anlamlı cümlelerden seçilir (`get_v2x_pool`).
- **Halüsinasyon Önlemi:** M2 karar etiketleri (`KEEP_ACTIVE` / `CAUTION_HANDS_ON` / `DISENGAGE_TAKEOVER`) başka bir LLM'e uydurtulmaz, deterministik güvenlik politikasıyla üretilir (`derive_deterministic_m2_target`); ek olarak test setinden 50 örnek insan denetimi (*Human Audit*) için dışa aktarılır.
- **Kod Atfı:** `r4driveguard/data/m2_dataset.py`, `r4driveguard/data/constants.py`, `scripts/build_m2_dataset.py`
