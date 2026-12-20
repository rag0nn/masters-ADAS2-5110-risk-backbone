# Modeller ve Mimari Bileşenler
#model #driveguard

## MambaVision-T (`MambaVisionBackbone`)
#model #vision-mamba #state-space

- **Özet:** Hibrit konvolüsyon, seçici durum uzayı (SSM) ve öz-dikkat (self-attention) bloklarını birleştiren ~31M parametreli ana görsel kodlayıcıdır. Ön kamera RGB görüntüsünden 640 boyutlu öznitelik vektörü ($v_{\text{img}}$) üretir.
- **Temel Parametreler:** Giriş çözünürlüğü `224x224` (ölçekleme testlerinde `384x384`, `512x512`), çıkış boyutu `640`, SSM durum boyutu `d_state=8`, konvolüsyon genişliği `d_conv=3` (`configs/m1_base.yaml`).
- **Varsayımlar ve Kısıtlar:** Colab L4/A100 üzerinde yerel `mamba_ssm` çekirdeği hızlıdır; `mamba_ssm` bulunmayan lokal RTX 3050 ortamında matematiksel olarak eşdeğer saf PyTorch `selective_scan_ref` yedek yolu otomatik devreye girer (ölçülen lokal Peak VRAM: `140.77 MB`).
- **İlişkili Kavramlar:** [[theory#Seçici Durum Uzayı (Selective Scan)]], [[metrics#Beklenen Kalibrasyon Hatası (ECE)]], [[datasets#BDD100K Alt Kümesi]]
- **Kod Atfı:** `r4driveguard/models/mambavision.py` (`MambaVisionBackbone`)

## Yardımcı Sensör Kodlayıcı (`ContextEncoder`)
#model #tabular #auxiliary-modality

- **Özet:** `weather`, `timeofday` ve `scene` kategorik sensör okumalarını gömme (embedding) katmanları ve 2 katmanlı MLP ile 64 boyutlu $v_{\text{aux}}$ vektörüne dönüştüren ~0.1M parametreli yardımcı kodlayıcıdır. Ayrıca çift kanallı çelişki tespiti için tekil `aux_only_logits` risk başlığı üretir.
- **Temel Parametreler:** `embed_dim=16`, `hidden_dim=64`, `out_dim=64`, `dropout=0.10`; tüm sözlüklerde indeks `0` açıkça `MISSING` token'ına ayrılmıştır (`r4driveguard/data/constants.py`).
- **Varsayımlar ve Kısıtlar:** Tek başına anlık yaya/araç tehlikesini göremediği için unimodal `aux_only` performansı bilinçli olarak sınırlıdır (Colab `seed=42` val Macro-F1: `0.5163` — sızıntısız tasarım doğrulaması).
- **İlişkili Kavramlar:** [[datasets#Ortak Deterministik Risk Formülü]], [[metrics#Çift Kanallı Modalite Çelişki Skoru]]
- **Kod Atfı:** `r4driveguard/models/context_encoder.py` (`ContextEncoder`)

## M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)
#model #multimodal #modality-dropout #multi-head

- **Özet:** Görsel kodlayıcı (`MambaVisionBackbone`) ile yardımcı sensör kodlayıcıyı (`ContextEncoder`) **tek bir üst PyTorch modeli** altında birleştiren, iki modalitenin temsillerini (`v_img` ve `v_aux`) birleştirip (**Feature-Level Concat Fusion**) aynı ileri beslemede **3 ayrı sınıflandırma başlığı** üreten ana M1 algı ağıdır.
- **`MambaVisionBackbone` ve `ContextEncoder` İki Ayrı Model midir?**
  - **Hayır — sistemde bağımsız iki ayrı model olarak ayrı ayrı çalıştırılmazlar; `M1MultimodalNet` içindeki iki paralel modalite kodlayıcısı (alt modül / dal) olarak uçtan uca tek seferde birlikte eğitilirler.**
  - Her biri ayrı bir `nn.Module` sınıfı olarak modüler yazılmıştır:
    - `MambaVisionBackbone` (**Ana Modalite — Görüntü**): RGB görüntüyü $v_{\text{img}} \in \mathbb{R}^{640}$ vektörüne kodlar (~31M parametre).
    - `ContextEncoder` (**Yardımcı Modalite — Sensör**): `weather`, `timeofday`, `scene` indekslerini $v_{\text{aux}} \in \mathbb{R}^{64}$ vektörüne kodlar (~0.1M parametre).
  - *(Not: Yalnızca ablasyon deneylerinde `Camera-only` veya `Aux-only` karşılaştırması için tek başlarına da çalıştırılabilirler; ancak asıl M1 mimarisi ikisini tek bir `M1MultimodalNet` içinde birleştirir.)*
- **Çoklu Başlık (Multi-Head) Yapısı Nedir ve Neden 3 Başlık Vardır?**
  Tek bir `forward()` çağrısında (`M1ForwardOutput`) 3 ayrı 3-sınıflı (`LOW` / `MEDIUM` / `HIGH`) logit başlığı üretilir:

| Başlık (`Output`) | Girdi Vektörü | Katman Yapısı | Görevi |
|---|---|---|---|
| **`fusion_logits`** (Ana Başlık) | $\mathrm{Concat}([v_{\text{img}}, v_{\text{aux}}]) \in \mathbb{R}^{704}$ | `Linear(704→256) → LayerNorm → GELU → Dropout(0.20) → Linear(256→3)` | İki modaliteyi birleştirerek nihai multimodal risk olasılıklarını üretir. |
| **`camera_only_logits`** | $v_{\text{img}} \in \mathbb{R}^{640}$ | `Linear(640→3)` (`camera_head`) | Yalnızca ön kameranın gördüğü riski tahmin eder; çelişki hesabında kullanılır. |
| **`aux_only_logits`** | $v_{\text{aux}} \in \mathbb{R}^{64}$ | `Linear(64→3)` (`ContextEncoder.aux_head`) | Yalnızca ortam sensörlerinin öngördüğü riski tahmin eder; çelişki hesabında kullanılır. |

```mermaid
flowchart LR
    IMG["Ana Modalite:<br/>Ön Kamera RGB"] --> VIS["MambaVisionBackbone<br/>(Alt Modül — ~31M)"]
    AUX["Yardımcı Modalite:<br/>weather / timeofday / scene"] --> DROP["Modality Dropout (%40)<br/>(Sadece Eğitimde)"] --> CTX["ContextEncoder<br/>(Alt Modül — ~0.1M)"]

    VIS -->|"v_img (640)"| CAM_H["camera_head<br/>→ camera_only_logits"]
    VIS -->|"v_img (640)"| CAT["Concat (704)"]
    CTX -->|"v_aux (64)"| CAT
    CTX -->|"v_aux (64)"| AUX_H["aux_head<br/>→ aux_only_logits"]

    CAT --> FUS["Fusion MLP (704→256→3)<br/>→ fusion_logits"]
```

- **Neden Tek Başlık Yerine 3 Ayrı Başlık? (Modality Dropout Neden Tek Başına Yetmez?)**
  Nihai risk sınıfı (`risk_class`, `risk_probs`, `P(HIGH) > 0.70`) `fusion_logits` üzerinden devam etse de, `%40` Modality Dropout'un tek başına çözemediği 3 kritik problem vardır:
  1. **Saf Görsel Belirsizliği İzole Etmek (`visual_entropy`):** `M1SafetyLock` görsel entropiyi `fusion_probs`'tan değil, özellikle `camera_only_probs`'tan hesaplar (`compute_shannon_entropy(camera_only_probs)`). Aksi halde kamera bulanık/belirsizken temiz yardımcı sensörler (`clear`, `daytime`) füzyon çıktısına yapay güven pompalayarak `HARD_DISENGAGE` kilidini maskeleyebilirdi.
  2. **Eksik Veri ile Bozuk/Çelişkili Veriyi Ayırt Etmek (`JS-Divergence`):** Modality Dropout yalnızca sensörün *yok* (`MISSING`) olduğu durumu öğretir; sensörün *geçerli görünüp kamerayla çeliştiği* (ör. gündüz sahnesine `night/foggy` gönderdiği) durum tek bir `fusion_logits` çıktısından anlaşılamaz. Çelişkiyi yakalamak için `camera_only_probs` ile `aux_only_probs` dağılımları [[metrics#Çift Kanallı Modalite Çelişki Skoru (`modality_conflict_score`)|JS-Divergence]] ile karşılaştırılır.
  3. **Tembel Modalite Çökmesini Önlemek (Deep Supervision):** `v_img` (640 boyut, ~31M) yanında `v_aux` (64 boyut, ~0.1M) çok küçüktür. Yalnızca `L_fusion` ile eğitilseydi `%40` dropout altında füzyon katmanı `v_aux` kolunu zamanla ihmal edebilirdi (*modality collapse*). $L_{\text{total}} = L_{\text{fusion}} + 0.5\,L_{\text{cam}} + 0.3\,L_{\text{aux}}$ kaybı her iki kolu da kendi başına kalibre ve anlamlı temsil öğrenmeye zorlar.
  - *(Maliyet: İki ek başlık yalnızca birer `nn.Linear(640, 3)` ve `nn.Linear(64, 3)` katmanıdır; tek `forward()` içinde ihmal edilebilir VRAM/gecikme ekler.)*
- **Temel Parametreler:** `fusion_hidden_dim=256`, `fusion_dropout=0.20`, `modality_dropout_prob=0.40`, `partial_dropout_prob=0.50`, kayıp ağırlıkları $\lambda_{\text{vis}}=0.5$, $\lambda_{\text{aux}}=0.3$.
- **Varsayımlar ve Kısıtlar:** Ana modalite (ön kamera) kaybını telafi etmez; kamera bozulduğunda karar [[models#M1 Sert Emniyet Kilidi (`M1SafetyLock`)]] tarafından anında reddedilir.
- **İlişkili Kavramlar:** [[metrics#Ortak Çoklu Başlık Kaybı (Joint Multi-Head Loss)]], [[theory#Modality Dropout ile Kademeli Bozulma]]
- **Kod Atfı:** `r4driveguard/models/multimodal_fusion.py` (`M1MultimodalNet`, `M1ForwardOutput`, `compute_joint_m1_loss`)

## M1 Sert Emniyet Kilidi (`M1SafetyLock`)
#model #fail-safe #safety-lock

- **Özet:** Ön kamera kalitesini (Laplacian bulanıklık, karanlık/aşırı parlaklık oranı), görsel entropiyi, çift kanallı modalite çelişkisini ve yüksek risk olasılığını denetleyen kural + istatistik tabanlı refleks emniyet katmanıdır. Kritik eşik aşıldığında M2 LLM'i beklemeden anında `HARD_DISENGAGE` kilitler.
- **Temel Parametreler:** `high_risk_threshold=0.70`, `entropy_threshold` (yalnızca `val` split üzerinde kalibre edilir), `conflict_js_weight=0.60`, `conflict_phys_weight=0.40`, `conflict_threshold=0.45`.
- **Varsayımlar ve Kısıtlar:** Tüm eşikler yalnızca doğrulama (`val`) kümesinde ayarlanır; `test` ve `DAWN`/`ACDC` alan dışı kümelerine dokunulmaz.
- **İlişkili Kavramlar:** [[theory#Tek Yönlü Güvenlik Kaskadı]], [[metrics#Çift Kanallı Modalite Çelişki Skoru]]
- **Kod Atfı:** `r4driveguard/models/safety_lock.py` (`M1SafetyLock`)

## M2 Türkçe Bağlamsal Karar LLM'i (`M2LLMAdvisor`)
#model #llm #structured-output #quantization #lora

- **Özet:** `Qwen/Qwen2.5-1.5B-Instruct` tabanlı, M1 çıktısına ek olarak araç/sürücü profilini, canlı Türkçe V2X metnini ve 3 karelik zamansal pencereyi okuyarak katı JSON (`KEEP_ACTIVE` / `CAUTION_HANDS_ON` / `DISENGAGE_TAKEOVER`) ve Türkçe sürücü uyarısı üreten üst karar katmanıdır. Çıktı her zaman **Post-LLM Safety Clamp** tarafından denetlenir.
- **Temel Parametreler:** LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=[q_proj, k_proj, v_proj, o_proj]`; deterministik üretim `do_sample=False`, `max_new_tokens=160`; kuantizasyon modları `fp16`, `int8`, `nf4`.
- **Varsayımlar ve Kısıtlar:** Lokal RTX 3050 üzerinde 4-bit NF4 modunda ölçülen Peak VRAM `1178.10 MB` (~1.15 GB), hız `18.27 tok/s`'dir. `YZM5109` güvenlik ölçümlerinde LLM'in ham `False Green` oranını görmek için `enforce_post_llm_clamp=False` yapılabilir.
- **İlişkili Kavramlar:** [[metrics#Tehlikeli Yanlış Onay Oranı (False Green / Unsafe Downgrade)]], [[theory#Tek Yönlü Güvenlik Kaskadı]]
- **Kod Atfı:** `r4driveguard/models/llm_advisor.py` (`M2LLMAdvisor`)

## Görsel Karşılaştırma Omurgaları (`ResNet50Backbone` & `ViTSmallBackbone`)
#model #baseline #cnn #vit

- **Özet:** `YZM5120` makalesinde `MambaVision-T` (~31M) ile adil parametre bandında kıyaslanan konvolüsyonel (`ResNet-50`, ~25M) ve öz-dikkat (`ViT-Small`, ~22M) taban modelleridir.
- **Temel Parametreler:** `ViT-Small` için `timm.create_model("vit_small_patch16_224", dynamic_img_size=True)` zorunludur; böylece `224x224`, `384x384` ve `512x512` çözünürlük ölçekleme testleri konumsal gömme hatası olmadan çalışır.
- **Varsayımlar ve Kısıtlar:** Tüm mimariler aynı veri bölünmesi, aynı veri artırma, aynı optimizer/epoch bütçesi ve 3 sabit seed (`42, 123, 2026`) ile eğitilir.
- **İlişkili Kavramlar:** [[models#MambaVision-T (`MambaVisionBackbone`)]], [[metrics#Risk-Kapsama Alanı (AURC)]]
- **Kod Atfı:** `r4driveguard/models/resnet.py`, `r4driveguard/models/vit.py`
