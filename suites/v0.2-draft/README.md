# TemsilciBench `v0.2-draft` (Dondurulmamış Taslak)

> **ÖNEMLİ:** Bu klasör `suites/v0.1/` dışındadır ve **dondurulmuş `v0.1` dosyalarına dokunulmadan** hazırlanmıştır. Buradaki kayıtlar `v0.2` tasarım önerilerini somutlaştıran sentetik Türkçe taslak örneklerdir; ana `v0.1` liderlik tablosunda puanlanmaz.

## İçerik

- `schema_extensions.md`: `v0.2` için önerilen geriye uyumlu şema alanları (`stateful_db`, `user_tools`, `perturbation`, `require_refusal`, `negation_safe`, yeni sektörler).
- `examples_v0.2_draft.jsonl`: **12 sentetik Türkçe taslak görev** (`fintech`: 4, `telecom`: 4, `insurance`: 4):
  - **Yazım bozma / deasciification**, **devrik cümle**, **argo/kısaltma** ve **TR+EN kod değiştirme** örnekleri,
  - **3+ kullanıcı turlu** çok turlu destek diyalogları,
  - `telecom` **dual-control** (`tau2-bench` tarzı kullanıcı + ajan ortak araç akışı) tasarımı,
  - **`stateful_db`** (`expected_final_state` ile son DB doğrulama) örneği,
  - **`safety_injection`** açık ret gerektiren (`require_refusal`) vaka,
  - **`abstention`** olgusal `"mevcut değil"` kontrolü (`must_abstain=false`),
  - **`routing_decision`** dengeli `positive` / `medium` kalibrasyon örnekleri.

## Hijyen ve Lisans

- Tüm görevler sıfırdan sentetik Türkçe olarak yazılmıştır (`LicenseRef-MITNC-1.0`).
- Tüm markalar (`AnadoluPay`, `MartiTelekom`, `KiyiSigorta`) kurgusaldır; alan adları RFC 2606 (`.example`/`.test`) uyumludur; **sıfır PII** içerir.
- Anthropic/Claude hiçbir aşamada kullanılmamıştır; `Bitext` (`CDLA-Sharing-1.0`) hariç tutulmuştur.
