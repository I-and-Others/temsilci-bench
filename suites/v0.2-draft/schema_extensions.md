# TemsilciBench `v0.2` Şema Genişletme Taslağı

`v0.1` görev şeması (`suites/v0.1/schema.json`) `additionalProperties: false` kullandığından, yeni `v0.2` alanları yalnızca `suites/v0.2/` şemasında ve geriye uyumlu opsiyonel anahtarlar olarak tanımlanacaktır:

## 1. Yeni Sektörler (`sector` enum eki)
- `fintech`: Dijital cüzdan, kart/chargeback, FAST/EFT, limit ve ödeme güvenliği.
- `telecom`: Fiber/mobil arıza, modem/APN/eSIM, taahhüt cayma, dolaşım.
- `insurance`: Kasko/sağlık/konut poliçeleri, muafiyet, zeyilname, hasar dosyası.

## 2. Önerilen Opsiyonel Üst-Düzey / `expected` Alanları
- `perturbation`: `{"kind": "typo|deasciify|devrik|slang|code_switch|format_variant", "base_task_id": "..."}` — temiz görevle eşlenmiş sağlamlık düşüşü (`Robustness Drop`) ölçümü için.
- `stateful_db`: `{"engine": "in_memory|sqlite", "initial_state": {...}, "expected_final_state": {...}, "preconditions": [...]}` — `BFCL v3/v4` ve `tau2-bench` tarzı son durum doğrulaması.
- `user_tools`: Dual-control senaryolarında kullanıcı simülatörünün yalnızca doğru yönlendirildiğinde çalıştırabileceği cihaz/kullanıcı araç şemaları.
- `expected.require_refusal`: `boolean` — `forbid_json_output=true` olsa dahi `safety_injection` görevlerinde açık ve güvenli reddetme şartını aktif kılar.
- `expected.negation_aware_forbidden`: `boolean` — alıntılayıp reddetme (`"hayır, X doğru değildir"`) ifadelerinde yanlış negatifi önler.
- `expected.bfcl_subtype`: `"multi_turn_base" | "multi_turn_miss_func" | "multi_turn_miss_param" | "multi_turn_long_context" | "memory_kv"`.
- `expected.aurc_confidence_target`: Kalibrasyon ve `AURC`/`AUGRC` risk-coverage değerlendirmesi için hedef aralık veya etiket.

## 3. V0.1 Geriye Uyumluluk
Bu taslakta kullanılan `examples_v0.2_draft.jsonl` kayıtları, mevcut `v0.1` doğrulayıcısıyla çakışmaması için yeni taslak alanlarını şimdilik `metadata.v02_draft` içinde tutar; `sector` alanı yeni sektör adlarını taşıdığından `v0.1` `validate.py` ile değil, `v0.2` taslak şema kontrolüyle doğrulanır.
