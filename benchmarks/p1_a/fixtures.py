"""Fixed-seed fictional privacy and scheduler benchmark datasets."""

from __future__ import annotations

import random

import pandas as pd

_NAMES = (
    "Ayşe Yılmaz", "Işıl Öztürk", "Ömer Kaya", "Şule Demir",
    "Jane Doe", "Alex Morgan", "Élodie Martin", "José García",
)
_ADDRESSES = (
    "12 Oak Street", "77 Elm Road", "8 Çınar Sokak", "24 İzmir Caddesi",
    "5 Maple Avenue", "19 Güneş Mahallesi", "40 Cedar Lane", "3 Ankara Bulvarı",
)
_DEPARTMENTS = ("Claims", "Operations", "Satış", "Support", "Finance")
_REPETITIVE_NOTES = (
    "TR: {name} için {address} adresindeki hasar dosyası incelendi.",
    "EN: Follow-up requested for {name}; contact {email} about the claim.",
    "TR: {name} ile {phone} numarasından görüşüldü; işlem sürüyor.",
    "EN: Routine review at {address}; department is Claims.",
    "TR: TCKN {identifier} ve IBAN TR330006100519786457841326 kontrol edildi.",
)


def generate_benchmark_dataset(kind: str, rows: int = 1_000, seed: int = 20261217) -> pd.DataFrame:
    """Return reproducible fictional repetitive, diverse, or scaling data."""
    if kind not in {"repetitive", "diverse", "scaling"}:
        raise ValueError("kind must be repetitive, diverse, or scaling")
    rng = random.Random(seed)
    records = []
    for index in range(rows):
        identity = index % len(_NAMES)
        name = _NAMES[identity]
        email = f"fictional.person.{identity + 1:02d}@example.test"
        address = _ADDRESSES[identity]
        phone = f"+90 212 555 {identity:04d}"
        identifier = f"1000000000{identity + 1}"
        template = _REPETITIVE_NOTES[index % len(_REPETITIVE_NOTES)]
        if kind == "diverse":
            language = "TR" if index % 2 == 0 else "EN"
            suffix = "; " + ("işlem notu " * (1 + index % 7)) if language == "TR" else "; " + ("case update " * (1 + index % 7))
            note = f"{language}: {name} için {address}; {email} / {phone}; reference {index:04d}{suffix}"
            if index % 97 == 0:
                note += " Kart doğrulama 4111 1111 1111 1111; Unicode: I\u0307zmir, 😀."
        elif kind == "scaling":
            note = template.format(name=name, address=address, email=email, phone=phone, identifier=identifier)
        else:
            note = template.format(name=name, address=address, email=email, phone=phone, identifier=identifier)
        if index % 113 == 0:
            note += " rare: Jane Doe at 12 Oak Street; contact rare.person@example.test."
        records.append({
            "record_id": f"FIC-{seed % 10000:04d}-{index:06d}",
            "full_name": name,
            "email": email,
            "national_id": identifier,
            "mailing_address": address,
            "department": rng.choice(_DEPARTMENTS),
            "note": note,
        })
    return pd.DataFrame.from_records(records)
