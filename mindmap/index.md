# DriveGuard (`r4driveguard`) — Kavramsal Bilgi Ağı İndeksi
#index #driveguard #adas #multimodal #vision-mamba #llm

Bu dizin, `YZM5110` (Multimodal Practical Project), `YZM5120` (Vision Mamba — 2. Vize) ve `YZM5109` (Yapılandırılmış Çıktı LLM — Final) derslerinin ortak çekirdeği olan **Seviye-2 Otonom Direksiyon ADAS Uyarı Sistemi (M1 + M2)** için dikey olarak ayrıştırılmış kavramsal bilgi ağıdır.

## Dikey Bilgi Alanları
- [[models|Modeller ve Mimari Bileşenler]] — `MambaVision-T`, `ContextEncoder`, `M1MultimodalNet`, `M1SafetyLock`, `M2LLMAdvisor` (`Qwen2.5-1.5B`) ve `YZM5120` karşılaştırma omurgaları (`ResNet-50`, `ViT-Small`).
- [[metrics|Metrikler ve Kayıp Fonksiyonları]] — Joint Multi-Head Loss, Macro-F1, ECE, NLL, AURC, Çift Kanallı Çelişki Skoru, JSON Şema Geçerliliği ve `Unsafe Downgrade / False Green` oranı.
- [[datasets|Veri Setleri ve Etiketleme Protokolü]] — `BDD100K` (4.500 stratified), `DAWN` / `ACDC` alan kayması setleri, trafik ışıksız deterministik risk formülü ve M2 Türkçe V2X paraphrase bölünmesi.
- [[theory|Teori, Denklemler ve Güvenlik İlkeleri]] — Tek Yönlü Güvenlik Kaskadı (Monotonic Safety Escalation), Modality Dropout, Seçici Tarama (Selective Scan / SSM), Temperature Scaling ve Anti-Flicker.
- [[mamba|Mamba, Durum Uzayı Modelleri (SSM) ve MambaVision-T]] — Mamba/SSM alametifarikası (içeriğe bağlı seçicilik, $O(L)$ karmaşıklık, Hillis-Steele paralel tarama), adım adım sayısal girdi–çıktı örneği ve `MambaVision-T` hibrit tensör akışı.
- [[annotations|Notasyonlar ve Semboller Sözlüğü]] — Proje genelinde geçen tüm matematiksel semboller, ağırlıklar, eşikler ve değişkenler için hızlı referans tablosu.
