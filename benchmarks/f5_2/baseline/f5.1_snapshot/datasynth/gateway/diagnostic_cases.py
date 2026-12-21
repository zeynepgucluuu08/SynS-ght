"""Fixed fictional-only prompts for isolated F2 Gateway diagnostics.

This allowlist is intentionally separate from application dataset workflows.
"""

from __future__ import annotations

from typing import Final

PROMPT_A: Final[str] = 'Classify these fictional column names. Return exactly one JSON object with exactly three keys: customer_ref, contact_note, net_amount. These keys are column names; their string values are types: set customer_ref to "identifier", contact_note to "free_text", and net_amount to "monetary_amount". Example data (not output): C-001, a product note, 12.50.'
PROMPT_B: Final[str] = 'Classify entities in this entirely fictional Turkish note: "Kişi [KURGUSAL_AD] için [SAHTE_EPOSTA] ve [SAHTE_TELEFON] not edildi." The bracketed tokens explicitly stand for one person name, one email, and one telephone number. Return exactly one JSON object with exactly two keys: detected_types (array containing the entity types name, email, telephone) and detected_count (integer 3). Do not repeat any token.'
PROMPT_C: Final[str] = 'Identify the arithmetic dependency for fictional columns quantity, unit_price, total_amount. Return exactly one JSON object with exactly two keys, relationship_type and equation. Set relationship_type to "arithmetic_dependency" and equation to "total_amount = quantity * unit_price". Example values are input only; do not include them or any other keys in the output.'

PROMPTS_A: Final[tuple[str, ...]] = (
    PROMPT_A,
    'Classify these fictional column names. Return exactly one JSON object with exactly three keys: customer_ref, contact_note, net_amount. These keys are column names; their string values are types: set customer_ref to "identifier", contact_note to "free_text", and net_amount to "monetary_amount". Example data (not output): C-002, a delivery note, 48.00.',
    'Classify these fictional column names. Return exactly one JSON object with exactly three keys: customer_ref, contact_note, net_amount. These keys are column names; their string values are types: set customer_ref to "identifier", contact_note to "free_text", and net_amount to "monetary_amount". Example data (not output): C-003, a callback note, 7.25.',
    'Classify these fictional column names. Return exactly one JSON object with exactly three keys: customer_ref, contact_note, net_amount. These keys are column names; their string values are types: set customer_ref to "identifier", contact_note to "free_text", and net_amount to "monetary_amount". Example data (not output): C-004, an order note, 103.40.',
    'Classify these fictional column names. Return exactly one JSON object with exactly three keys: customer_ref, contact_note, net_amount. These keys are column names; their string values are types: set customer_ref to "identifier", contact_note to "free_text", and net_amount to "monetary_amount". Example data (not output): C-005, a delivery note, 0.99.',
)

PROMPTS_B: Final[tuple[str, ...]] = (
    PROMPT_B,
    'Kurgusal Türkçe not: "Kişi [DENIZ_KURGUSAL] için [TEST_EPOSTA] ve [TEST_TELEFON] bilgisi yazıldı." Köşeli parantezli belirteçler sırasıyla bir kişi adı, bir e-posta ve bir telefon numarasıdır. Tam olarak detected_types (name, email, telephone dizisi) ve detected_count (3 tamsayısı) anahtarlarına sahip tek JSON nesnesi döndür. Belirteçleri tekrarlama.',
    'Kurgusal Türkçe not: "Kişi [MERT_DENEME] kaydında [ORNEK_EPOSTA] ile [ORNEK_TELEFON] bulunuyor." Köşeli parantezli belirteçler sırasıyla bir kişi adı, bir e-posta ve bir telefon numarasıdır. Tam olarak detected_types (name, email, telephone dizisi) ve detected_count (3 tamsayısı) anahtarlarına sahip tek JSON nesnesi döndür. Belirteçleri tekrarlama.',
    'Kurgusal Türkçe not: "Kişi [PELIN_TASLAK] için iletişim notuna [KURGUSAL_EPOSTA] ve [KURGUSAL_NUMARA] eklendi." Köşeli parantezli belirteçler sırasıyla bir kişi adı, bir e-posta ve bir telefon numarasıdır. Tam olarak detected_types (name, email, telephone dizisi) ve detected_count (3 tamsayısı) anahtarlarına sahip tek JSON nesnesi döndür. Belirteçleri tekrarlama.',
    'Kurgusal Türkçe not: "Kişi [BORA_ORNEK] için [SAHTE_MAIL] ve [SAHTE_CEP] alanları dolduruldu." Köşeli parantezli belirteçler sırasıyla bir kişi adı, bir e-posta ve bir telefon numarasıdır. Tam olarak detected_types (name, email, telephone dizisi) ve detected_count (3 tamsayısı) anahtarlarına sahip tek JSON nesnesi döndür. Belirteçleri tekrarlama.',
)

PROMPTS_C: Final[tuple[str, ...]] = (
    PROMPT_C,
    'Identify the arithmetic dependency for fictional columns quantity, unit_price, total_amount. Return exactly one JSON object with exactly two keys, relationship_type and equation. Set relationship_type to "arithmetic_dependency" and equation to "total_amount = quantity * unit_price". Example values 2, 8.00, 16.00 are input only; do not include them or any other keys in output.',
    'Identify the arithmetic dependency for fictional columns quantity, unit_price, total_amount. Return exactly one JSON object with exactly two keys, relationship_type and equation. Set relationship_type to "arithmetic_dependency" and equation to "total_amount = quantity * unit_price". Example values 5, 4.20, 21.00 are input only; do not include them or any other keys in output.',
    'Identify the arithmetic dependency for fictional columns quantity, unit_price, total_amount. Return exactly one JSON object with exactly two keys, relationship_type and equation. Set relationship_type to "arithmetic_dependency" and equation to "total_amount = quantity * unit_price". Example values 1, 125.00, 125.00 are input only; do not include them or any other keys in output.',
    'Identify the arithmetic dependency for fictional columns quantity, unit_price, total_amount. Return exactly one JSON object with exactly two keys, relationship_type and equation. Set relationship_type to "arithmetic_dependency" and equation to "total_amount = quantity * unit_price". Example values 8, 2.75, 22.00 are input only; do not include them or any other keys in output.',
)

ALL_DIAGNOSTIC_PROMPTS: Final[frozenset[str]] = frozenset((*PROMPTS_A, *PROMPTS_B, *PROMPTS_C))
CORRECTIVE_SUFFIX: Final[str] = '\nYour previous response did not satisfy the required JSON schema. Return only one complete JSON object matching the supplied schema. Do not include markdown fences, explanation, or additional fields.'
