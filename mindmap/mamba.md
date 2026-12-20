# 0'dan Mamba, Durum Uzayı Modelleri (SSM) ve MambaVision-T
#mamba #ssm #vision-mamba #state-space #driveguard

Bu rehber, **SSM** veya **Mamba** kavramlarını daha önce hiç duymamış biri için sıfırdan başlayarak, önce temel sezgileri ve günlük hayat analojilerini, ardından matematiği, adım adım sayısal hesaplamayı ve son olarak projemizdeki (`r4driveguard`) `MambaVision-T` kullanımını anlatır.

---

## 1. En Baştan: Bir Görüntü Nasıl "Dizi (Sequence)" Haline Gelir?

Bir yapay zeka modeli için metin, kelimelerden oluşan bir **dizidir** (*sequence*). Peki bir sürüş kamerası fotoğrafı nasıl dizi olur?
- `224 × 224` piksellik bir görüntü küçük karelere (**yama / patch**) bölünür (örneğin her biri `16 × 16` piksel olan `14 × 14 = 196` adet yama).
- Bu 196 yama, tıpkı bir kitaptaki 196 kelime gibi sıraya dizilir: $u_1, u_2, u_3, \dots, u_{196}$.
- Modelin görevi, bu 196 yamanın tamamını okuyup tek bir sahne özeti çıkarmaktır: *"Sol şeritte araç var, sağ kaldırımda yaya yola adım atıyor, hava sisli → Risk YÜKSEK."*

---

## 2. Mamba'dan Önce Ne Vardı? (Neden Yeni Bir Mimariye İhtiyaç Duyuldu?)

196 (veya yüksek çözünürlükte `512 × 512` görüntüde 1.024) yamayı anlamak için bugüne kadar 3 ana yaklaşım kullanıldı:

1. **CNN (Örn. `ResNet-50`) — "Küçük Büyüteç":**
   - Görüntünün üstünde `3 × 3` gibi küçük bir büyüteç gezdirir.
   - **Artısı:** Çok hızlıdır, bellek tüketimi doğrusal artar ($O(L)$).
   - **Eksisi:** Büyüteç küçük olduğu için görüntünün sol üstündeki bir tehlike ile sağ altındaki bir aracı aynı anda ilişkilendirmesi zordur.
2. **Transformer / ViT (Örn. `ViT-Small`) — "Herkes Herkesle Konuşuyor":**
   - **Self-Attention** mekanizmasıyla her yama, diğer tüm yamalarla tek tek kıyaslanır.
   - **Artısı:** Çok zekidir; hangi yamanın önemli olduğunu içeriğe bakarak anlar ve görüntünün en uzak iki köşesini tek adımda bağlar.
   - **Eksisi:** Yama sayısı $L$ iken $L \times L$ kıyaslama yapar (**$O(L^2)$ karesel patlama**). Görüntü çözünürlüğü 2 katına çıkınca hesaplama ve VRAM ihtiyacı hızla büyür.
3. **RNN / LSTM — "Tek Defterli Öğrenci":**
   - Yamaları baştan sona sırayla okur ve aklında tek bir **özet defter** (*gizli durum*, $h_t$) tutar.
   - **Artısı:** Çok az bellek harcar ($O(L)$).
   - **Eksisi:** Uzun dizilerde başlangıçta gördüklerini unutur ve her adım bir öncekini beklediği için GPU'da paralel eğitilmesi çok yavaştır.

> **Mamba'nın Çözdüğü Büyük Soru:**
> *"Hem **RNN** gibi tek bir özet defter tutarak az bellek harcayan ($O(L)$), hem **Transformer** gibi hangi bilginin önemli hangisinin gürültü olduğunu seçebilen, hem de GPU'da **paralel** eğitilebilen bir mimari kurabilir miyiz?"*
>
> Cevap: **Evet — Seçici Durum Uzayı Modeli (Mamba).**

---

## 3. Durum Uzayı Modeli (SSM — State Space Model) 0'dan Nedir?

### 3.1. Günlük Hayat Analojisi: "Akıllı Özet Defter"
Bir arabanın ön kamerasından gelen görüntü yamalarını tek tek incelediğinizi ve elinizde sabit büyüklükte bir **Özet Defter ($h_t$)** olduğunu hayal edin.

Her yeni yama ($u_t$) geldiğinde defteri güncellemek ve bir karar/çıktı ($y_t$) üretmek için yalnızca **4 basit işlem** yaparsınız:

| Sembol | Türkçe Karşılığı | Ne İşe Yarar? |
|---|---|---|
| **$h_t$** | **Gizli Durum (Hafıza Defteri)** | Modelin şu ana kadar gördüğü yamaların sıkıştırılmış özeti. |
| **$u_t$** | **Girdi** | Şu an bakılan yeni yama (token). |
| **$A$** | **Koruma / Unutma Katsayısı** | Bir önceki adımdaki hafızamın ($h_{t-1}$) ne kadarını saklayayım, ne kadarını sileyim? |
| **$B$** | **Yazma Katsayısı** | Yeni gelen yamanın ($u_t$) ne kadarını hafıza defterine yazayım? |
| **$C$** | **Okuma Katsayısı** | Defterdeki hafızamdan ($h_t$) çıktı üretirken hangi satırlara odaklanayım? |
| **$D$** | **Kısayol (Skip Connection)** | Girdinin ($u_t$) küçük bir parçasını deftere sokmadan doğrudan çıktıya ekle. |

Bunu düz Türkçe ile formüle dökersek:
$$\text{Yeni Hafıza} = (\text{Koruma} \times \text{Eski Hafıza}) + (\text{Yazma} \times \text{Yeni Girdi})$$
$$\text{Çıktı} = (\text{Okuma} \times \text{Yeni Hafıza}) + (\text{Kısayol} \times \text{Yeni Girdi})$$

### 3.2. Matematiksel Formül ve $\Delta$ (Adım Büyüklüğü) Nereden Geliyor?
SSM aslında kontrol mühendisliğinden (roket/araç dinamiği) gelir. Fizikte zaman kesintisiz aktığı için orijinal denklem türevlidir (sürekli zaman):
$$h'(t) = A h(t) + B u(t), \qquad y(t) = C h(t) + D u(t)$$

Bilgisayarda ise görüntüler/kelimeler kesintisiz değil **adım adım** (`t = 1, 2, 3...`) gelir. Sürekli denklemi adım adım hale çevirmeye **ayrıklaştırma (*discretization*)** denir. Bu dönüşümde bir **adım büyüklüğü $\Delta > 0$** (*"Bu girdinin üzerinde ne kadar uzun süre durayım?"*) devreye girer ve matrisler şu hali alır:

$$\bar{A} = \exp(\Delta A), \qquad \bar{B} = \Delta B$$

$$h_t = \bar{A}\, h_{t-1} + \bar{B}\, u_t, \qquad y_t = C\, h_t + D\, u_t$$

*(Burada $A$ negatif sayılardan oluşur; bu yüzden $\bar{A} = e^{\Delta A}$ her zaman `0` ile `1` arasında bir "hafıza koruma yüzdesi" verir!)*

### 3.3. Klasik SSM'in (S4) Eksikliği Neydi?
Mamba'dan önceki klasik SSM modellerinde ($S4$ gibi), $\Delta, B, C$ değerleri eğitimden sonra **sabit** kalırdı. Yani model:
- Boş asfalt yamasına da,
- Yola fırlayan yayaya da,
- Sisli gürültülü yamaya da

**birebir aynı unutma ve yazma oranını** uyguluyordu! İçeriğe bakıp *"Bu çok önemli, bunu kesin hafızaya yaz; şu sis gürültüsü, bunu atla"* diyemiyordu.

---

## 4. Mamba'nın Alametifarikası: "Seçici (Selective)" SSM (S6)

Mamba (Gu & Dao, 2023), klasik SSM'e tek ama her şeyi değiştiren bir yenilik getirdi:

> **$\Delta_t$, $B_t$ ve $C_t$ artık sabit değil — o anki girdi yamasına ($u_t$) bakılarak anlık hesaplanır!**

$$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = \Delta_t B_t$$
$$h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t u_t, \qquad y_t = C_t^\top h_t + D u_t$$

### $\Delta_t$ Bir "Dikkat / Filtre Kapısı" Gibi Nasıl Çalışır?
$A$ negatif olduğu için ($\text{ör. } A = -1$), $\Delta_t$'nin büyüklüğü doğrudan hafıza davranışını belirler:

- **Durum 1 — Kritik bir yama geldi (Örn. Yola çıkan yaya):**
  - Model **büyük bir $\Delta_t$** üretir (ör. $\Delta_t = 1.0$).
  - $\bar{A}_t = e^{-1.0} \approx 0.37$ küçülür → eski önemsiz asfalt hafızası bastırılır.
  - $\bar{B}_t = 1.0 \cdot B_t$ büyür → **yaya bilgisi hafıza defterine kalın harflerle yazılır!**
- **Durum 2 — Gürültülü / önemsiz yama geldi (Örn. Sis veya boş gökyüzü):**
  - Model **çok küçük bir $\Delta_t$** üretir (ör. $\Delta_t = 0.05$).
  - $\bar{A}_t = e^{-0.05} \approx 0.95$ olur → **eski yaya hafızası %95 oranında aynen korunur!**
  - $\bar{B}_t = 0.05 \cdot B_t \approx 0$ olur → **sis gürültüsü hafıza defterine neredeyse hiç yazılmaz!**

### Peki RNN Gibi Yavaş Değil mi? (Paralel Önek Taraması — Hillis-Steele)
İlk bakışta $h_t$'nin $h_{t-1}$'e bağlı olması yüzünden sırayla hesaplanmak zorundaymış gibi görünür. Ancak $h_t = \bar{A}_t h_{t-1} + \bar{B}_t u_t$ doğrusal ve **birleşmeli (*associative*)** bir işlemdir.
- Tıpkı 16 sayıyı sırayla 15 adımda toplamak yerine, ikişer ikişer eşleyip paralel 4 adımda toplamak gibi, GPU tüm diziyi **Paralel Önek Taraması (*Parallel Prefix Scan*)** ile $L$ adım yerine yalnızca **$\lceil \log_2 L \rceil$ adımda** hesaplar (`196` yama için 196 adım yerine sadece **8 GPU adımı**!).
- Projemizdeki `r4driveguard/models/mambavision.py` içindeki `_selective_scan_ref` fonksiyonu tam olarak bu **Hillis-Steele paralel taramasını** saf PyTorch ile gerçekleştirir.

### Mimari Karşılaştırma Özeti

| Mimari | Global Bağlam | Bellek / Hız Karmaşıklığı | İçeriğe Göre Seçicilik | Paralel Eğitim |
|---|---|---|---|---|
| **CNN (`ResNet-50`)** | Zayıf (yerel çekirdek) | $O(L)$ | Yok (statik filtre) | Evet |
| **Transformer (`ViT-Small`)** | Tam | $O(L^2)$ *(çözünürlükte patlar)* | Çok güçlü | Evet |
| **RNN / LSTM** | Zayıf (uzunda unutur) | $O(L)$ | Var (kapılar) | Hayır (yavaş) |
| **Klasik SSM (S4)** | Tam | $O(L)$ | Yok (sabit $\Delta, B, C$) | Evet |
| **Mamba (Seçici SSM)** | **Tam** | **$O(L)$** | **Güçlü ($\Delta_t, B_t, C_t$ girdiye bağlı)** | **Evet ($O(\log_2 L)$ tarama)** |

---

## 5. Girdi & Çıktı Örnekli Adım Adım Sayısal Hesaplama Sekansı

Şimdi bunu elimizle hesap makinesiyle bile doğrulayabileceğimiz **3 yamalık ($L=3$)** küçük bir sürüş sahnesinde izleyelim.
- Hafıza defterimizde 2 satır olsun ($d_{\text{state}} = 2$): 1. satır **uzun bellek**, 2. satır **kısa bellek**.
- Sabit öğrenilmiş parametreler: $A = [-1.0,\; -2.0]$, kısayol $D = 0.1$, başlangıç hafızası boş: $h_0 = [0.0,\; 0.0]$.

### Girdi Dizisi (3 Yama)
1. **$t=1$ (Boş asfalt — önemsiz):** $u_1 = 0.2$ → Model küçük adım seçer: $\Delta_1 = 0.10$, $B_1 = [0.5,\; 0.5]$, $C_1 = [1.0,\; 0.5]$
2. **$t=2$ (Yola çıkan yaya — kritik!):** $u_2 = 1.0$ → Model **büyük adım** seçer: $\Delta_2 = 1.00$, $B_2 = [1.0,\; 0.8]$, $C_2 = [1.0,\; 0.5]$
3. **$t=3$ (Sisli kenar — gürültü):** $u_3 = 0.5$ → Model **çok küçük adım** seçer: $\Delta_3 = 0.05$, $B_3 = [0.2,\; 0.2]$, $C_3 = [1.0,\; 0.5]$

### Adım 1 ($t=1$, Asfalt, $u_1 = 0.2$, $\Delta_1 = 0.10$)
- **Koruma:** $\bar{A}_1 = [e^{-0.10 \times 1.0},\; e^{-0.10 \times 2.0}] = [0.9048,\; 0.8187]$
- **Yazma:** $\bar{B}_1 u_1 = [0.10 \times 0.5 \times 0.2,\; 0.10 \times 0.5 \times 0.2] = [0.0100,\; 0.0100]$
- **Yeni Hafıza:** $h_1 = [0.9048 \times 0 + 0.0100,\; 0.8187 \times 0 + 0.0100] = \mathbf{[0.0100,\; 0.0100]}$
- **Çıktı:** $y_1 = (1.0 \times 0.0100 + 0.5 \times 0.0100) + (0.1 \times 0.2) = 0.0150 + 0.0200 = \mathbf{0.0350}$ *(Düşük sinyal)*

### Adım 2 ($t=2$, Yaya!, $u_2 = 1.0$, $\Delta_2 = 1.00$)
- **Koruma:** $\bar{A}_2 = [e^{-1.0},\; e^{-2.0}] = [0.3679,\; 0.1353]$ *(Eski asfalt hafızası bastırılıyor)*
- **Yazma:** $\bar{B}_2 u_2 = [1.0 \times 1.0 \times 1.0,\; 1.0 \times 0.8 \times 1.0] = \mathbf{[1.0000,\; 0.8000]}$ *(Yaya güçlü yazılıyor!)*
- **Yeni Hafıza:** $h_2 = [0.3679 \times 0.0100 + 1.0000,\; 0.1353 \times 0.0100 + 0.8000] = \mathbf{[1.0037,\; 0.8014]}$
- **Çıktı:** $y_2 = (1.0 \times 1.0037 + 0.5 \times 0.8014) + (0.1 \times 1.0) = 1.4044 + 0.1000 = \mathbf{1.5044}$ *(Güçlü yaya alarmı!)*

### Adım 3 ($t=3$, Sisli Gürültü, $u_3 = 0.5$, $\Delta_3 = 0.05$)
- **Koruma:** $\bar{A}_3 = [e^{-0.05},\; e^{-0.10}] = \mathbf{[0.9512,\; 0.9048]}$ *(Eski yaya hafızasının %95 ve %90'ı korunuyor!)*
- **Yazma:** $\bar{B}_3 u_3 = [0.05 \times 0.2 \times 0.5,\; 0.05 \times 0.2 \times 0.5] = [0.0050,\; 0.0050]$ *(Sis gürültüsü kapıdan giremiyor!)*
- **Yeni Hafıza:** $h_3 = [0.9512 \times 1.0037 + 0.0050,\; 0.9048 \times 0.8014 + 0.0050] = \mathbf{[0.9597,\; 0.7301]}$
- **Çıktı:** $y_3 = (1.0 \times 0.9597 + 0.5 \times 0.7301) + (0.1 \times 0.5) = 1.3248 + 0.0500 = \mathbf{1.3748}$

### Özet Tablo

| Adım ($t$) | Yama | Girdi ($u_t$) | Seçici Adım ($\Delta_t$) | Koruma ($\bar{A}_t$) | Yazma ($\bar{B}_t u_t$) | Hafıza ($h_t$) | Çıktı ($y_t$) |
|---|---|---|---|---|---|---|---|
| **$t=1$** | Asfalt | `0.2` | `0.10` | `[0.9048, 0.8187]` | `[0.0100, 0.0100]` | `[0.0100, 0.0100]` | `0.0350` |
| **$t=2$** | **Yaya!** | `1.0` | **`1.00`** | `[0.3679, 0.1353]` | **`[1.0000, 0.8000]`** | **`[1.0037, 0.8014]`** | **`1.5044`** |
| **$t=3$** | Sis | `0.5` | **`0.05`** | **`[0.9512, 0.9048]`** | `[0.0050, 0.0050]` | **`[0.9597, 0.7301]`** | **`1.3748`** |

> **Ana Ders:** $t=3$'te sisli gürültü gelmesine rağmen model $\Delta_3$'ü küçülterek kapıyı kapattı; böylece $t=2$'de tespit ettiği yaya hafızasını korudu ve yüksek risk sinyalini ($1.3748$) kaybetmedi!

---

## 6. Bir Mamba Bloğunun İçindeki Yardımcı Parçalar (`configs/m1_base.yaml`)

Gerçek bir Mamba bloğunda Seçici SSM tek başına durmaz; etrafında 3 önemli parça vardır:
1. **Yerel 1B Konvolüsyon (`d_conv = 3`):** SSM'e girmeden önce hemen komşu 3 yamayı hafifçe harmanlayarak yerel kenar/doku geçişlerini yumuşatır.
2. **Hafıza Boyutu (`d_state = 8`):** Yukarıdaki örnekte 2 satır yaptığımız hafıza defteri, gerçek `MambaVision-T` modelinde her kanal için **8 satırlıdır** (8 farklı zaman/uzay ölçeğinde bilgi saklayabilir).
3. **SiLU Kapılı Yan Dal ($z_t$):** SSM'den çıkan $y_t$ sinyali, son olarak paralel bir yan dalın $\mathrm{SiLU}(z_t)$ aktivasyonuyla çarpılarak ($y_{\text{out},t} = y_t \cdot \mathrm{SiLU}(z_t)$) bir kez daha süzülür.

---

## 7. `MambaVision-T` Neden Saf Mamba Değil de Hibrit? (Projemizdeki Tensör Akışı)

Saf Mamba metin için harikadır çünkü metin tek yönlüdür (soldan sağa okunur). Oysa bir **sürüş fotoğrafı 2 boyutludur** — bir yayanın üstündeki trafik levhası veya sağındaki araç aynı derecede önemlidir.

NVIDIA'nın `MambaVision-T-1K` (~31M parametre) mimarisi bunu **4 aşamalı hibrit bir yapı** ile çözer:

```mermaid
flowchart LR
    IN["Girdi RGB Görüntü<br/>(B, 3, 224, 224)"] --> STEM["Stage 1–2: Hızlı CNN<br/>(Yüksek çözünürlükte<br/>kenar, şerit, doku)"]
    STEM --> S3["Stage 3–4 İlk Yarı:<br/>MambaVision Mixer<br/>(SSM + Simetrik Non-Causal Conv)<br/>d_state=8, d_conv=3"]
    S3 --> S4["Stage 3–4 İkinci Yarı:<br/>Self-Attention<br/>(Küçük haritada son global<br/>yaya-araç ilişkileri)"]
    S4 --> POOL["Global Average Pool<br/>(B, 640)"]
    POOL --> VIMG["v_img (640 boyut)<br/>→ M1MultimodalNet"]
```

- **Stage 1–2 (CNN):** Başlangıçta piksel sayısı çok yüksek olduğu için en hızlı yöntem olan konvolüsyonlarla temel görsel dokular çıkarılır.
- **Stage 3–4 İlk Yarı (MambaVision Mixer):** Standart tek-yönlü Mamba kolunun yanına **iki-yönlü (simetrik) bir konvolüsyon dalı** eklenir; böylece hem $O(L)$ hızında global tarama yapılır hem de 2B görüntüde yön kaybı yaşanmaz.
- **Stage 3–4 İkinci Yarı (Self-Attention):** Son aşamada uzamsal harita çok küçüldüğü için (`7 × 7` gibi) artık ucuz olan Self-Attention eklenip en ince global sahne ilişkileri yakalanır.
- **Çıktı:** `Global Average Pooling` sonrası her görüntü için sabit **640 boyutlu $v_{\text{img}}$** vektörü üretilir ve [[models#M1 Çoklu Başlıklı Füzyon Ağı (`M1MultimodalNet`)]] içine aktarılır.

---

## 8. İlişkili Kavramlar ve Kod Atıfları

- **Kod Atfı:** `r4driveguard/models/mambavision.py` (`_selective_scan_ref`, `_ensure_mamba_ssm_available`, `MambaVisionBackbone`), `configs/m1_base.yaml` (`d_state=8`, `d_conv=3`).
- **İlişkili Notlar:** [[annotations|Notasyonlar ve Semboller Sözlüğü]], [[models#MambaVision-T (`MambaVisionBackbone`)]], [[models#Görsel Karşılaştırma Omurgaları (`ResNet50Backbone` & `ViTSmallBackbone`)]], [[theory#Seçici Durum Uzayı (Selective Scan / SSM)]].
