# Notasyonlar ve Semboller Sözlüğü (`annotations`)
#annotations #notation #glossary #driveguard

Bu dosya, `r4driveguard` bilgi ağında (`datasets`, `models`, `metrics`, `theory`, `mamba`) geçen tüm matematiksel sembollerin, parametrelerin ve değişkenlerin ne anlama geldiğini tek bir referans tablosunda toplar.

---

## 1. Veri ve Deterministik Risk Formülü Notasyonları

| Notasyon / Sembol | Anlamı ve Rolü | Değer / Aralık | İlgili Not |
|---|---|---|---|
| $n_{\text{vru}}$ (`vru_count`) | Sahnedeki Hassas Yol Kullanıcısı (yaya, bisikletli, motosikletli) adedi (`ACDC`'de 0/1 varlık) | $\mathbb{Z}_{\ge 0}$ (ağırlık `0.18`, tavan `0.45`) | [[datasets#Ortak Deterministik Risk Formülü]] |
| $a_{\text{vru}}$ (`vru_area_ratio`) | VRU nesnelerinin toplam görüntü alanına oranı (yakınlık vekili) | $[0, 1]$ (ağırlık `4.50`, tavan `0.65`) | [[datasets#Ortak Deterministik Risk Formülü]] |
| $n_{\text{veh}}$ (`vehicle_count`) | Sahnedeki motorlu araç (araba, kamyon, otobüs vb.) adedi (`ACDC`'de 0/1 varlık) | $\mathbb{Z}_{\ge 0}$ (ağırlık `0.04`, tavan `0.30`) | [[datasets#Ortak Deterministik Risk Formülü]] |
| $a_{\text{veh}}$ (`vehicle_area_ratio`) | Motorlu araçların toplam görüntü alanına oranı | $[0, 1]$ (ağırlık `1.40`, tavan `0.45`) | [[datasets#Ortak Deterministik Risk Formülü]] |
| $\text{visual\_score}$ | Görsel yol kullanıcılarından gelen birincil risk skoru | $\ge 0$ (tavan toplamı `1.85`) | [[datasets#1. Görsel Birincil Skorlama (`visual_score`)]] |
| $m_{\text{weather}}$ | Hava durumu ortam çarpanı (`MISSING`/`clear`=1.00, `foggy`=1.25) | $[1.00, 1.25]$ | [[datasets#2. Ortam Çarpanları (`env_mult`)]] |
| $m_{\text{timeofday}}$ | Gün saati ortam çarpanı (`MISSING`/`daytime`=1.00, `night`=1.15) | $[1.00, 1.15]$ | [[datasets#2. Ortam Çarpanları (`env_mult`)]] |
| $m_{\text{env}}$ | Birleşik ortam çarpanı ($m_{\text{weather}} \times m_{\text{timeofday}}$) | $[1.00, 1.4375]$ | [[datasets#2. Ortam Çarpanları (`env_mult`)]] |
| $\text{combined\_score}$ | Kırpılmış nihai risk skoru (`<0.28` LOW, `0.28–0.60` MEDIUM, `>=0.60` HIGH) | $[0, 1]$ | [[datasets#3. Birleşik Skor ve Sınır Eşikleri (`RISK_THRESHOLDS`)]] |

---

## 2. M1 Multimodal Mimari ve Kayıp Fonksiyonu Notasyonları

| Notasyon / Sembol | Anlamı ve Rolü | Değer / Aralık | İlgili Not |
|---|---|---|---|
| $v_{\text{img}}$ | Görsel omurgadan (`MambaVision-T`) çıkan görüntü öznitelik vektörü | $\mathbb{R}^{640}$ | [[models#MambaVision-T (`MambaVisionBackbone`)]] |
| $v_{\text{aux}}$ | `ContextEncoder` MLP'den çıkan yardımcı sensör öznitelik vektörü | $\mathbb{R}^{64}$ | [[models#Yardımcı Sensör Kodlayıcı (`ContextEncoder`)]] |
| $z$ | Softmax öncesi ham sınıf logit vektörü (`fusion`, `camera_only`, `aux_only`) | $\mathbb{R}^{3}$ | [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]] |
| $\hat{p}$ (`risk_probs`) | Kalibre edilmiş 3 sınıflı Softmax olasılık vektörü $[P(\text{LOW}), P(\text{MED}), P(\text{HIGH})]$ | $\Delta^2$ ($\sum \hat{p}_c = 1$) | [[theory#Temperature Scaling Kalibrasyonu]] |
| $L_{\text{fusion}}, L_{\text{cam}}, L_{\text{aux}}$ | Sırasıyla füzyon, tekil kamera ve tekil yardımcı başlık çapraz entropi kayıpları | $\mathbb{R}_{\ge 0}$ | [[metrics#Ortak Çoklu Başlık Kaybı (Joint Multi-Head Loss)]] |
| $L_{\text{total}}$ | Ortak çoklu başlık kaybı: $L_{\text{fusion}} + \lambda_{\text{vis}} L_{\text{cam}} + \lambda_{\text{aux}} L_{\text{aux}}$ | $\mathbb{R}_{\ge 0}$ | [[metrics#Ortak Çoklu Başlık Kaybı (Joint Multi-Head Loss)]] |
| $\lambda_{\text{vis}}, \lambda_{\text{aux}}$ | Tekil kamera ve yardımcı başlık kayıp ağırlıkları | $\lambda_{\text{vis}} = 0.5,\; \lambda_{\text{aux}} = 0.3$ | [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]] |

---

## 3. Mamba / Seçici Durum Uzayı (SSM) Notasyonları

| Notasyon / Sembol | Anlamı ve Rolü | Değer / Aralık | İlgili Not |
|---|---|---|---|
| $L$ | Dizi / görüntü yama (token) uzunluğu | Örn. $196$ (`14×14` yama) | [[mamba#1. Mamba ve SSM Bloklarının Alametifarikası Nedir?]] |
| $d_{\text{state}}$ ($N$) | SSM gizli durum vektörünün boyutu | `8` (`configs/m1_base.yaml`) | [[mamba#4. `MambaVision-T` Hibrit Mimarisi ve Projedeki Tensör Akışı]] |
| $d_{\text{conv}}$ | Mamba bloğundaki yerel 1B konvolüsyon çekirdek genişliği | `3` (`configs/m1_base.yaml`) | [[mamba#4. `MambaVision-T` Hibrit Mimarisi ve Projedeki Tensör Akışı]] |
| $u_t$ | $t$ adımındaki girdi token/yama sinyali | $\mathbb{R}^{D}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $h_t$ | $t$ adımındaki sıkıştırılmış gizli durum (bellek) vektörü | $\mathbb{R}^{D \times d_{\text{state}}}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $y_t$ | $t$ adımındaki SSM çıkış sinyali ($C_t^\top h_t + D u_t$) | $\mathbb{R}^{D}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $A$ | Sürekli zamanlı durum geçiş (üstel unutma) matrisi (negatif değerli) | $\mathbb{R}^{D \times d_{\text{state}}}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $\Delta_t$ | Girdiye bağlı (seçici) ayrıklaştırma adım büyüklüğü / unutma-yazma kapısı | $> 0$ (`softplus`) | [[mamba#2.2. Seçicilik Kapısı Olarak $\Delta_t$'nin Sezgisel Anlamı]] |
| $B_t, C_t$ | Girdiye bağlı (seçici) giriş-yazma ($B_t$) ve durum-okuma ($C_t$) projeksiyonları | $\mathbb{R}^{d_{\text{state}}}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $\bar{A}_t, \bar{B}_t$ | Ayrıklaştırılmış geçiş matrisleri: $\bar{A}_t = \exp(\Delta_t A),\; \bar{B}_t = \Delta_t B_t$ | $\bar{A}_t \in (0, 1]$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $D$ | Doğrudan artık bağlantı (*skip connection*) katsayısı | $\mathbb{R}^{D}$ | [[mamba#2. Matematiksel Çalışma Mekanizması]] |
| $z_t$ | SiLU kapılı (*gating*) yan dal sinyali ($y_{\text{out},t} = y_t \cdot \mathrm{SiLU}(z_t)$) | $\mathbb{R}^{D}$ | [[mamba#2.3. Paralel Önek Taraması (Hillis-Steele Parallel Scan — Kodumuzdaki Yedek Yol)]] |

---

## 4. Kalibrasyon, Belirsizlik ve Çelişki Notasyonları

| Notasyon / Sembol | Anlamı ve Rolü | Değer / Aralık | İlgili Not |
|---|---|---|---|
| $T$ | Temperature Scaling skaler sıcaklık parametresi (`val` NLL ile fit edilir) | $T \in [0.2, 5.0]$ | [[theory#Temperature Scaling Kalibrasyonu]] |
| $\mathrm{NLL}$ | Negatif Log-Olabilirlik (Cross-Entropy kaybı; kalibrasyon amaç fonksiyonu) | $\ge 0$ (düşük daha iyi) | [[theory#Temperature Scaling Kalibrasyonu]] |
| $\mathrm{ECE}$ | Beklenen Kalibrasyon Hatası ($M=15$ olasılık kutucuğu $B_m$ üzerinden) | $[0, 1]$ (0 ideal) | [[metrics#Beklenen Kalibrasyon Hatası (ECE)]] |
| $\mathrm{AURC}$ | Risk–Kapsama Eğrisi Altındaki Alan (*selective classification* hatası) | $[0, 1]$ (düşük daha iyi) | [[metrics#Risk-Kapsama Alanı (AURC)]] |
| $H(p)$ (`visual_entropy`) | `camera_only_probs` üzerindeki Shannon entropisi ($-\sum p_c \ln p_c$) | $[0,\; \ln 3 \approx 1.0986]$ | [[theory#Tek-Geçişli Belirsizlik Tespiti (Shannon Entropisi)]] |
| $\tau_{\text{entropy}}$ | `val` doğru tahminlerinin `%95` yüzdeliğinden kalibre edilen entropi eşiği | $[0.75, 1.05]$ | [[theory#Tek-Geçişli Belirsizlik Tespiti (Shannon Entropisi)]] |
| $\mathrm{JSD}(P \,\|\, Q)$ | `camera_only_probs` ($P$) ile `aux_only_probs` ($Q$) arası Jensen-Shannon ayrışması; $M = \frac{1}{2}(P+Q)$ | $[0, 1]$ (0 uyum, 1 çelişki) | [[metrics#Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)]] |
| $C_{\text{phys}}(I, s_{\text{aux}})$ | Görüntü üst yarı parlaklık/kontrastı ile sensör iddiası arası fiziksel çelişki skoru | $[0, 1]$ | [[metrics#Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)]] |
| $C_{\text{dual}}$ (`modality_conflict_score`) | Çift kanallı birleşik çelişki skoru ($\max(\mathrm{JSD}, C_{\text{phys}}, w_{\text{js}}\mathrm{JSD} + w_{\text{phys}}C_{\text{phys}})$) | $[0, 1]$ (eşik `0.45`) | [[metrics#Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)]] |
| $w_{\text{js}}, w_{\text{phys}}$ | Çift kanallı çelişki ağırlıkları | $w_{\text{js}} = 0.60,\; w_{\text{phys}} = 0.40$ | [[metrics#Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)]] |

---

## 5. Zamansal Flicker ve Güvenlik Kaskadı Notasyonları

| Notasyon / Sembol | Anlamı ve Rolü | Değer / Aralık | İlgili Not |
|---|---|---|---|
| $s_{t-2}, s_{t-1}, s_t$ | 3 karelik sentetik zamansal penceredeki ardışık beklenen risk skorları | $[0, 1]$ | [[theory#3 Karelik Sentetik Flicker Sekansı ve Anti-Flicker Kuralları]] |
| $\Delta_{\text{risk}}$ (`risk_delta`) | Son iki kare arası risk skoru değişimi ($s_t - s_{t-1}$) | $[-1, 1]$ | [[theory#3 Karelik Sentetik Flicker Sekansı ve Anti-Flicker Kuralları]] |
| $\tau_{\text{flicker}}$ | Tek karelik ani sıçrama (*flicker*) tespit eşiği | `0.35` (`|s_{t-1}-s_{t-2}| < 0.10` ile) | [[theory#3 Karelik Sentetik Flicker Sekansı ve Anti-Flicker Kuralları]] |
| $\mathrm{sev}(\cdot)$ | Direksiyon kararının şiddet sırası (`KEEP_ACTIVE=0 < CAUTION_HANDS_ON=1 < DISENGAGE_TAKEOVER=2`) | $\{0, 1, 2\}$ | [[theory#Tek Yönlü Güvenlik Kaskadı (Monotonic Safety Escalation)]] |
