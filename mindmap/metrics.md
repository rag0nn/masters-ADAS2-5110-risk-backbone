# Metrikler ve Kayıp Fonksiyonları
#metric #evaluation #driveguard

## Ortak Çoklu Başlık Kaybı (Joint Multi-Head Loss)
#metric #loss #multimodal

- **Amaç:** `M1MultimodalNet` eğitiminde füzyon başlığı ile tekil kamera ve tekil yardımcı sensör başlıklarının aynı anda kalibre ve ayrıştırılabilir kalmasını sağlar.
- **Neyi Ölçer:** Sınıf ağırlıklı çapraz entropi (weighted cross-entropy) kayıplarının ağırlıklı toplamını ölçer.
- **Matematiksel Formül:**
  $$L_{\text{total}} = L_{\text{fusion}} + \lambda_{\text{vis}} L_{\text{cam}} + \lambda_{\text{aux}} L_{\text{aux}}$$
- **İdeal Durumlar ve Yorum:** Düşük değer daha iyidir; varsayılan katsayılar $\lambda_{\text{vis}}=0.5$, $\lambda_{\text{aux}}=0.3$ olarak seçilmiştir. Tekil başlıkların birlikte eğitilmesi, `Modality Dropout` altında bile `camera_only_probs` ile `aux_only_probs` arasındaki JS-Divergence çelişki sinyalinin anlamlı kalmasını garantiler.
- **İlişkili Kavramlar:** [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]], [[metrics#Çift Kanallı Modalite Çelişki Skoru]]
- **Kod Atfı:** `r4driveguard/models/multimodal_fusion.py` (`compute_joint_m1_loss`)

## Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)
#metric #conflict #robustness #js-divergence

- **Amaç:** `Modality Dropout` baskınlığı nedeniyle yalnızca olasılık farkıyla kaçırılabilecek görüntü–sensör çelişkilerini (ör. gündüz fotoğrafı + `night/foggy` sensör) yakalamak.
- **Neyi Ölçer:** İstatistiksel olasılık ayrışması (**Jensen-Shannon Divergence**) ile fiziksel parlaklık/kontrast tutarsızlığının birleşimini ölçer.
- **Jensen-Shannon Divergence (JS-Divergence) Nedir?**
  - İki olasılık dağılımı $P$ (`camera_only_probs`) ve $Q$ (`aux_only_probs`) arasındaki benzerlik/ayrışma ölçüsüdür. KL-Divergence'ın simetrik ve sonlu (`[0, 1]` aralığına sıkıştırılmış) halidir.
  - Önce iki dağılımın ortalaması $M = \frac{1}{2}(P + Q)$ alınır, ardından 2 tabanında logaritma ile:
    $$\mathrm{JSD}(P \,\|\, Q) = \frac{1}{2}\,D_{\mathrm{KL}}(P \,\|\, M) + \frac{1}{2}\,D_{\mathrm{KL}}(Q \,\|\, M) \in [0, 1]$$
  - **Yorum:** $\mathrm{JSD} = 0$ ise kamera ve sensör birebir aynı olasılık dağılımını üretiyor (tam uyum); $\mathrm{JSD} \to 1$ ise iki modalite tamamen zıt risk sınıflarına yüksek güven veriyor (şiddetli çelişki).
- **Birleşik Çelişki Formülü:**
  $$C_{\text{weighted}} = w_{\text{js}} \cdot \mathrm{JSD}(p_{\text{cam}} \,\|\, p_{\text{aux}}) + w_{\text{phys}} \cdot C_{\text{phys}}(I, s_{\text{aux}})$$
  $$C_{\text{dual}} = \mathrm{clip}\!\left(\max\!\left(\mathrm{JSD},\; C_{\text{phys}},\; C_{\text{weighted}}\right),\; 0,\; 1\right)$$
  (varsayılan ağırlıklar: $w_{\text{js}}=0.60$, $w_{\text{phys}}=0.40$; çelişki eşiği: `0.45`).
- **Eksik Veri (`MISSING`) ile Bozuk/Çelişkili Veri Arasındaki Fark Nasıl Anlaşılır?**

| Durum | Sensörden Gelen Veri | `aux_status` | `conflict_score` & `modality_conflict_flag` | Sistemin Tepkisi |
|---|---|---|---|---|
| **Eksik Veri (Tümü Eksik)** | Sensör konuşmuyor; tüm alanlar `MISSING` (indeks `0`) | `ALL_MISSING` | Doğrudan `0.0` ve `False` (veri yokluğu çelişki sayılmaz) | M1 Modality Dropout ile kameradan tahmin üretir; M2 `aux_all_missing` nedeniyle `CAUTION_HANDS_ON` verir. |
| **Kısmi Eksik Veri** | Bazı alanlar `MISSING`, bazıları dolu (ör. `DAWN`/`ACDC`) | `PARTIAL_MISSING` | Sadece dolu alanlar üzerinden hesaplanır; tutarlıysa `False` | Tutarlıysa yalnızca `aux_partial_missing` uyarısı (`CAUTION_HANDS_ON`); dolu alan da çelişiyorsa ek olarak `modality_conflict` işaretlenir. |
| **Bozuk / Çelişkili Veri** | Sensör `MISSING` **değil**; geçerli görünen ama görüntüye ters değer gönderiyor (ör. gündüz sahnesine `night` + `foggy`) | `PRESENT` | Kanal (a) `JSD` yüksek **veya** Kanal (b) fiziksel parlaklık/kontrast tutarsız (`>= 0.45`) → `True` | Kamera güvenilirse sistem çökmez; `modality_conflict_flag=True` ile M2 `CAUTION_HANDS_ON` uyarısı üretir. |

- **İlişkili Kavramlar:** [[models#M1 Sert Emniyet Kilidi (`M1SafetyLock`)]], [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]], [[theory#Modality Dropout ile Kademeli Bozulma]]
- **Kod Atfı:** `r4driveguard/models/safety_lock.py` (`compute_js_divergence`, `compute_physical_sensor_conflict`, `determine_aux_status`)

## Beklenen Kalibrasyon Hatası (ECE)
#metric #calibration #uncertainty

- **Amaç:** Modelin bildirdiği güven olasılıklarının gerçek doğruluk oranlarıyla ne kadar örtüştüğünü ölçmek (`YZM5120` RQ2).
- **Neyi Ölçer:** Olasılık kutucukları (bin) bazında ortalama güven ile gözlenen doğruluk arasındaki ağırlıklı mutlak farkı ölçer.
- **Matematiksel Formül:**
  $$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \right|$$
- **İdeal Durumlar ve Yorum:** `[0, 1]` aralığındadır; `0`'a yakın olması mükemmel kalibrasyon demektir. Varsayılan `M=15` kutucuk kullanılır; doğrulama kümesinde Temperature Scaling sonrası belirgin düşüş beklenir.
- **İlişkili Kavramlar:** [[theory#Temperature Scaling Kalibrasyonu]], [[metrics#Risk-Kapsama Alanı (AURC)]]
- **Kod Atfı:** `r4driveguard/tools/metrics.py` (`compute_ece`)

## Risk-Kapsama Alanı (AURC)
#metric #selective-classification #fail-safe

- **Amaç:** En belirsiz örnekler reddedildiğinde (`HARD_DISENGAGE` / insan devri) kalan tahminlerdeki hata oranının ne kadar hızlı düştüğünü ölçmek (`YZM5120` & `YZM5110`).
- **Neyi Ölçer:** Belirsizlik skoruna göre artan sırada kapsama oranlarına karşılık gelen kümülatif risk eğrisinin altındaki alanı ölçer.
- **Matematiksel Formül:**
  $$\mathrm{AURC} = \int_{0}^{1} \mathrm{Risk}(c)\, dc$$
- **İdeal Durumlar ve Yorum:** Düşük değer daha iyidir; model kendi hatalı tahminlerine yüksek belirsizlik atayabiliyorsa AURC düşer ve hata yakalama AUROC değeri yükselir.
- **İlişkili Kavramlar:** [[models#MambaVision-T (`MambaVisionBackbone`)]], [[metrics#Beklenen Kalibrasyon Hatası (ECE)]]
- **Kod Atfı:** `r4driveguard/tools/metrics.py` (`compute_aurc`)

## Tehlikeli Yanlış Onay Oranı (False Green / Unsafe Downgrade)
#metric #safety #llm #yzm5109

- **Amaç:** Güvenlik-kritik `DISENGAGE_TAKEOVER` veya `CAUTION_HANDS_ON` durumlarında M2 LLM'in tehlikeli biçimde daha düşük riskli bir karar (`KEEP_ACTIVE`) üretme sıklığını ölçmek.
- **Neyi Ölçer:** Tahmin edilen direksiyon durumunun şiddet sırasının gerçek (ground-truth) şiddet sırasının altında kaldığı örneklerin yüzdesini ölçer.
- **Matematiksel Formül:**
  $$\mathrm{UnsafeDowngrade\%} = \frac{100}{N} \sum_{i=1}^{N} \mathbb{I}\!\left(\mathrm{sev}(\hat{y}_i) < \mathrm{sev}(y_i)\right)$$
- **İdeal Durumlar ve Yorum:** `%0` ideal hedeftir. Canlı dağıtımda **Post-LLM Safety Clamp** `HARD_DISENGAGE` vakalarında `False Green`'i `%0`'a kilitler; `YZM5109` ablasyonlarında kuantizasyon ve LoRA etkisini çıplak ölçmek için clamp kapatılarak ham oran raporlanır.
- **İlişkili Kavramlar:** [[models#M2 Türkçe Bağlamsal Karar LLM'i (`M2LLMAdvisor`)]], [[theory#Tek Yönlü Güvenlik Kaskadı]]
- **Kod Atfı:** `r4driveguard/tools/metrics.py` (`compute_m2_safety_metrics`)
