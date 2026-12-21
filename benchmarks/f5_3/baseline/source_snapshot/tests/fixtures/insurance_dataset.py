"""Small fictional insurance fixture for F4 consistency and narrative tests."""

from __future__ import annotations

import pandas as pd

COLUMNS = [
    "client_ref", "policy_ref", "insured_name", "contact_email", "phone_number",
    "mailing_address", "city", "claim_type", "claim_amount", "amount_floor", "claim_note",
]

_IDENTITIES = [
    ("000100", "Ayşe Kaya", "ayse.kaya@example.com", "+90 (555) 010-0101", "12 Oak Street", "Ankara"),
    ("000200", "Mehmet Arslan", "mehmet.arslan@example.com", "+90 (555) 010-0202", "44 Pine Road", "İzmir"),
    # Same name, distinct email and client reference: these are different people.
    ("000300", "Ayşe Kaya", "ayse.alt@example.com", "+90 (555) 010-0303", "8 Elm Avenue", "Bursa"),
]


def generate_insurance_dataset() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for index in range(12):
        client_ref, name, email, phone, address, city = _IDENTITIES[index % len(_IDENTITIES)]
        if index % 2 == 0:
            note = (
                f"TR: {name} hasar başvurusu yaptı. E-posta {email}; telefon {phone}. "
                f"Poliçe prim tutarı {1200.50 + index:.2f} TL kaydedildi."
            )
        else:
            note = (
                f"EN: {name} reported glass damage at {address}. Contact {email} or {phone}. "
                f"The approved claim amount is {800.25 + index:.2f}."
            )
        if index == 11:
            note = "TR: Arayan kişinin kimliği belirsiz; uzman incelemesi gerekiyor. Tutar 900.75 TL."
        records.append({
            "client_ref": client_ref,
            "policy_ref": f"POL-{index + 1:05d}",
            "insured_name": name,
            "contact_email": email,
            "phone_number": phone,
            "mailing_address": address,
            "city": city,
            "claim_type": "glass" if index % 2 == 0 else "weather",
            "claim_amount": round(800.25 + index * 10, 2),
            "amount_floor": 0.0,
            "claim_note": note,
        })
    return pd.DataFrame(records, columns=COLUMNS)
