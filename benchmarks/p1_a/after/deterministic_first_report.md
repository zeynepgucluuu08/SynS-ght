# Deterministik öncelikli keşif karşılaştırması

Aynı seed (20261217), 1.000 satırlık kurgusal P1-A fixture'ları ve 2 ms sabit gecikmeli, ağsız mock kullanıldı. Önce değerleri `mock_results.json` içindeki concurrency=1, batch=10 tam inceleme kayıtlarından; sonra değerleri deterministik özet keşif koşusundan alır. Ayrıntılar `discovery_scope_comparison.json` içindedir.

| Fixture | Tam inceleme: çağrı / toplam / metin hücresi | Yeni özet: çağrı / toplam / metin hücresi | Özet aşaması farkı |
|---|---:|---:|---|
| Repetitive 1k | 5 / 280.4 ms / 1.000 | 1 / 229.0 ms / 0 | Çağrılar −80%; mock toplam süre −18.3% |
| Diverse 1k | 101 / 852.5 ms / 1.000 | 1 / 135.0 ms / 0 | Çağrılar −99%; mock toplam süre −84.2% |

**Kapsam notu:** İlk yerel profilin tümünde 7.000 metin hücresi için deterministik pattern taraması sürer. Yeni özet aşamasında F5 ayrıntılı LLM metin incelemesi çalıştırılmamıştır; bu nedenle `llm_content_scan_status=not_started`, `llm_text_cells_processed=0` ve genel `coverage.status=partial` olarak kaydedilir. Daha düşük çağrı ve süre, eş kapsamlı performans kazanımı değil; pahalı serbest metin sınıflandırmasının işlem seçimine ertelenmesidir. Anonimleştirmede kullanıcı ayrıca ayrıntılı incelemeyi başlatır. Sentezlemede kaynak serbest metin SDV eğitiminden ve çıktıya taşımadan dışlanır.

Deterministik profil süreleri bu koşulda sırasıyla 108.6 ms ve 90.4 ms ölçüldü (önceki kayıtlar 86.4 ms ve 83.6 ms). Dolayısıyla yerel hesaplamanın hızlandığı iddia edilmez; ana azalma çağrı ve F5 aşamasının ertelenmesinden kaynaklanır. Tüm sayılar mock/sabit fixture ölçümüdür; gerçek Gateway/model performansı, ağ gecikmesi ve yerel-only sunucu kısıtları ölçülmemiş/doğrulanmamıştır.
