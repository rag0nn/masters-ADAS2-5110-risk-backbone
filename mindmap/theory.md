# Teori, Denklemler ve Güvenlik İlkeleri
#theory #driveguard

## Tek Yönlü Güvenlik Kaskadı (Monotonic Safety Escalation)
#theory #fail-safe #adas

- **İlke:** Seviye-2 otonom direksiyon sisteminde alt algı katmanı (M1) ile üst bağlamsal karar katmanı (M2) arasındaki güvenlik yetkisi asimetrik ve tek yönlüdür:
  $$\mathrm{sev}(\text{Final}) \ge \mathrm{sev}(\text{M1 Gate})$$
- **Çalışma Kuralı:** M1 `HARD_DISENGAGE` ürettiğinde (kamera bozuk, görsel entropi yüksek veya $P(\text{HIGH}) > 0.70$) direksiyon anında kilitlenir; M2 yalnızca Türkçe sürücü açıklaması üretir ve **Post-LLM Safety Clamp** nedeniyle kararı asla `CAUTION_HANDS_ON` veya `KEEP_ACTIVE` düzeyine yumuşatamaz. M1 `PASS` verdiğinde ise M2, V2X veya araç/sürücü profiline göre kararı yukarı taşıyabilir (Yeşil $\rightarrow$ Sarı $\rightarrow$ Kırmızı).
- **İlişkili Kavramlar:** [[models#M1 Sert Emniyet Kilidi (`M1SafetyLock`)]], [[models#M2 Türkçe Bağlamsal Karar LLM'i (`M2LLMAdvisor`)]]

## Modality Dropout ile Kademeli Bozulma (Graceful Degradation)
#theory #multimodal #robustness

- **İlke:** Standart `Concat + MLP` füzyon modelleri eğitimde tüm modalitelerin her zaman eksiksiz olduğunu varsayar; testte yardımcı sensörler kesildiğinde (`MISSING`) performansları sert düşer. Eğitimde `%40` olasılıkla yardımcı sensörlerin kısmen veya tamamen `MISSING` (indeks `0`) ile maskelenmesi, modelin kamera temsiline dayanıklı biçimde tutunmasını sağlar.
- **İlişkili Kavramlar:** [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]], [[metrics#Ortak Çoklu Başlık Kaybı (Joint Multi-Head Loss)]]

## Seçici Durum Uzayı (Selective Scan / SSM)
#theory #state-space #vision-mamba

- **Matematiksel Formülasyon:** Vision Mamba bloklarındaki ayrıklaştırılmış durum uzayı yinelemesi girişe bağlı (selective) $\Delta_t, B_t, C_t$ parametreleriyle doğrusal zaman karmaşıklığında $O(L)$ çalışır:
  $$h_t = \bar{A}_t h_{t-1} + \bar{B}_t u_t, \qquad y_t = C_t h_t + D u_t$$
  burada $\bar{A}_t = \exp(\Delta_t A)$ ve $\bar{B}_t = \Delta_t B_t$'dir.
- **Uygulama Notu:** `r4driveguard/models/mambavision.py` içindeki `_selective_scan_ref` fonksiyonu bu denklemi saf PyTorch ile birebir hesaplayarak `mamba_ssm` CUDA uzantısı olmayan ortamlarda da aynı matematiksel çıktıyı üretir.
- **İlişkili Kavramlar:** [[mamba|Mamba, Durum Uzayı Modelleri (SSM) ve MambaVision-T]], [[models#MambaVision-T (`MambaVisionBackbone`)]]

## Temperature Scaling Kalibrasyonu
#theory #calibration #uncertainty #nll

- **Matematiksel Formülasyon:** Model eğitimi bittikten sonra ağırlıklar dondurulur; yalnızca doğrulama (`val`) kümesindeki ham logitler ($z$) üzerinde **Negatif Log-Olabilirliği (NLL = Cross-Entropy)** en küçükleyen tek bir skaler sıcaklık $T \in [0.2, 5.0]$ parametresi (`scipy.optimize.minimize_scalar`) ile Softmax olasılıkları yeniden ölçeklenir:
  $$\hat{p} = \mathrm{Softmax}\!\left(\frac{z}{T}\right), \qquad \mathrm{NLL} = -\frac{1}{N}\sum_{i=1}^{N} \log \hat{p}_i(y_i)$$
- **Neden ECE Yerine NLL Minimize Edilir?** ECE kutucuklu (türevlenemeyen/zıplamalı) bir metriktir; NLL ise düzgün bir *proper scoring rule* olarak özellikle yanlış sınıfa aşırı özgüvenli (%99) olasılık veren tahminleri sert cezalandırır.
- **Neden Temperature Kalibrasyonuna Gerek Vardır?** Modern derin ağlar (`MambaVision`, `ViT`, `ResNet`) eğitim sonunda aşırı özgüvenli (*overconfident*) olur. Bizim ADAS sisteminde ise olasılıkların kendisi doğrudan güvenlik eşiklerine girer (`P(HIGH) > 0.70`, `visual_entropy > tau_entropy`, `JS-Divergence`). Kalibrasyon olmadan entropi yapay olarak sıfıra çöker ve model yanılırken bile emin görünür. `temperature_fusion` ve `temperature_camera` ayrı ayrı `val` üzerinde fit edilir; bu işlem argmax sınıf tahminini (Accuracy / Macro-F1) **hiç değiştirmeden** olasılıkları gerçekçi kılar.
- **İlişkili Kavramlar:** [[metrics#Beklenen Kalibrasyon Hatası (ECE)]], [[annotations|Notasyonlar ve Semboller Sözlüğü]], `r4driveguard/training/calibrate_m1.py` (`fit_temperature_scaling`)

## Tek-Geçişli Belirsizlik Tespiti (Shannon Entropisi)
#theory #uncertainty #fail-safe

- **Tasarım Tercihi:** Bu projede heteroskedastik regresyon başlığı ($\mu, \sigma^2$), MC Dropout veya Deep Ensemble dağılım tahmini **kullanılmaz**. Bunun yerine 3 sınıflı kalibre edilmiş Softmax olasılık vektörü üzerinden **tek ileri beslemeli (*single-pass*) bilgi-kuramsal belirsizlik** ölçülür:
  $$H(p) = -\sum_{c \in \{\text{LOW, MEDIUM, HIGH}\}} p_c \ln p_c \in [0,\; \ln 3 \approx 1.0986]$$
- **Neden Bu Yöntem?** Heteroskedastik başlık sürekli regresyon içindir; MC Dropout veya Ensemble ise çoklu forward pass ile gecikme ve VRAM'i katlar. ADAS refleks katmanı M1 için tek-geçişli kalibre Softmax + Shannon entropisi hem çok hızlıdır hem de RTX 3050 bütçesine uygundur.
- **Eşik Kalibrasyonu:** Çalışma zamanında `M1SafetyLock`, `camera_only_probs` üzerindeki entropiyi hesaplar; doğrulama setindeki doğru tahminlerin `%95`'lik entropi yüzdeliğinden (`calibrate_entropy_threshold`) elde edilen $\tau_{\text{entropy}}$ aşılırsa `HARD_DISENGAGE` kilitlenir. `YZM5120` AURC/AUROC değerlendirmesinde ise belirsizlik vekili olarak `1 - max(probs)` veya $H(p)$ kullanılır.
- **Kod Atfı:** `r4driveguard/models/safety_lock.py` (`compute_shannon_entropy`), `r4driveguard/training/calibrate_m1.py` (`calibrate_entropy_threshold`), `r4driveguard/tools/metrics.py` (`compute_aurc`)

## 3 Karelik Sentetik Flicker Sekansı ve Anti-Flicker Kuralları
#theory #temporal #anti-flicker #robustness

- **Amaç ve Veri Kısıtı (Görüntü Değil Risk Skoru Simülasyonu):** `BDD100K` ve `DAWN` video değil birbirinden bağımsız tekil fotoğraflardan oluştuğu için $t-2$ ve $t-1$ anlarına ait ardışık gerçek görüntüler yoktur. Bu nedenle M1'e 3 ayrı görüntü beslenmez; M1 tek kareden mevcut beklenen risk skorunu (`expected_score = 0.5 * P(MEDIUM) + 1.0 * P(HIGH)`) üretir ve `simulate_temporal_window` bu skor etrafında önceki 2 karenin **risk skorlarını sentetik olarak kurgulayarak** M2'ye 3 karelik (`t-2`, `t-1`, `t`) zamansal pencere sunar.
- **Sekans Üretim Modları (`simulate_temporal_window`):** Mevcut karenin kırpılmış risk skoru $s_t = \mathrm{clip}(\text{current\_risk\_score}, 0, 1)$ olmak üzere 3 senaryo oluşturulur:

| Mod | $s_{t-2}$ | $s_{t-1}$ | $s_t$ | Senaryo Anlamı |
|---|---|---|---|---|
| `stable` | $\mathrm{clip}(s_t - 0.02, 0, 1)$ | $\mathrm{clip}(s_t - 0.01, 0, 1)$ | $s_t$ | Sabit ve tutarlı sürüş geçmişi |
| `gradual_rise` | $\mathrm{clip}(s_t - 0.24, 0, 1)$ | $\mathrm{clip}(s_t - 0.12, 0, 1)$ | $s_t$ | Gerçek tehlikenin kademeli olarak artması |
| `single_frame_flicker` | `0.14` (`LOW`) | `0.16` (`LOW`) | $\max(s_t, 0.58)$ | İki sakin karenin ardından tek karelik ani sıçrama (ör. far parlaması, anlık bulanıklık) |

- **Sınıf Dönüşümü (`_score_to_class`):** Her kare skoru ortak risk eşikleriyle (`< 0.28` → `LOW`, `0.28 – 0.60` → `MEDIUM`, `>= 0.60` → `HIGH`) etiketlenerek `TemporalFrame` listesi oluşturulur ve son adım farkı $\Delta_{\text{risk}} = s_t - s_{t-1}$ hesaplanır.
- **Flicker Tespit Kuralı (`flicker_flag`):** Varsayılan $\tau_{\text{flicker}} = 0.35$ eşiğiyle:
  $$\text{flicker\_flag} = \left(s_t - s_{t-1} \ge 0.35\right) \;\land\; \left(\left|s_{t-1} - s_{t-2}\right| < 0.10\right)$$
  Yani önceki iki kare kendi içinde sakin/stabilken son karede keskin bir sıçrama varsa tek karelik dalgalanma (*flicker*) işaretlenir.
- **M2 Karar Kuralı (Anti-Flicker Politikası):**
  1. Eğer M1 sert emniyet kilidi (`HARD_DISENGAGE`) tetiklendiyse tek yönlü güvenlik kaskadı geçerlidir → karar her zaman `DISENGAGE_TAKEOVER` olur.
  2. M1 `PASS` verdiyse ve `flicker_flag == True` ise M2, tek karelik ani dalgalanmada panik yapıp otonom direksiyonu doğrudan kırmızıya (`DISENGAGE_TAKEOVER`) düşürmek yerine sarı dikkat moduna (`CAUTION_HANDS_ON`) alır ve sürücüye *"Anlık görsel dalgalanma algılandı; ellerinizi direksiyonda hazır tutun."* uyarısını üretir.
- **İlişkili Kavramlar:** [[datasets#M2 Türkçe Bağlamsal Karar Veri Seti ve V2X Paraphrase Havuzları]], [[theory#Tek Yönlü Güvenlik Kaskadı (Monotonic Safety Escalation)]]
- **Kod Atfı:** `r4driveguard/data/corruptions.py` (`simulate_temporal_window`), `r4driveguard/data/m2_dataset.py` (`derive_deterministic_m2_target`)
