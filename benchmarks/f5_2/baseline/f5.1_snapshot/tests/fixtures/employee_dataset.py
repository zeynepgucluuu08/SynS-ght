"""Deterministic generator for a fictional 1,000-row employee dataset."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

COLUMNS = [
    "employee_id",
    "full_name",
    "email",
    "phone",
    "department",
    "age",
    "salary",
    "hire_date",
    "termination_date",
    "employment_status",
    "city",
    "performance_score",
    "employee_note",
]

_FIRST_NAMES = [
    "Aylin", "Bora", "Cemre", "Deniz", "Ekin", "Işıl", "Kerem", "Lale",
    "Mert", "Nehir", "Ozan", "Pelin", "Rana", "Sarp", "Tuna", "Yasemin",
]
_LAST_NAMES = [
    "Aksoy", "Arman", "Demir", "Erdem", "Güneş", "Kaya", "Önder", "Yalçın",
    "Avery", "Bennett", "Hayes", "Morgan", "Reed", "Taylor", "Wells", "Young",
]
_DEPARTMENTS = ["Engineering", "Finance", "Human Resources", "Operations", "Sales"]
_CITIES = ["Ankara", "İstanbul", "İzmir", "Bursa", "Eskişehir", "Antalya"]
_REFERENCE_DATE = date(2025, 12, 31)

_NOTE_TEMPLATES = [
    "TR: Yapay veri kaydı; iletişim için fake.person.{number:04d}@example.com, {phone}.",
    "EN: Synthetic employee note; contact fake.person.{number:04d}@example.com at {phone}.",
    "TR: Ekip toplantısı ve eğitim planı takip edilecek.",
    "EN: Follow up on the team meeting and training plan.",
]


def generate_employee_dataset(seed: int = 42) -> pd.DataFrame:
    """Return the same fictional employee records for a given random seed."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    department_salary = {
        "Engineering": 82_000,
        "Finance": 72_000,
        "Human Resources": 61_000,
        "Operations": 58_000,
        "Sales": 65_000,
    }

    for index in range(1, 1001):
        department = str(rng.choice(_DEPARTMENTS))
        city = str(rng.choice(_CITIES))
        age = int(np.clip(round(rng.normal(39, 9)), 18, 65))
        max_tenure_days = max(0, min(20 * 365, (age - 18) * 365))
        tenure_days = int(rng.integers(0, max_tenure_days + 1)) if max_tenure_days else 0
        hire_date = _REFERENCE_DATE - timedelta(days=tenure_days)

        performance = float(np.clip(rng.normal(3.1 + min(tenure_days / 365, 10) * 0.035, 0.75), 1.0, 5.0))
        salary = int(
            max(
                30_000,
                department_salary[department]
                + (age - 35) * 520
                + (tenure_days / 365) * 1_050
                + (performance - 3) * 4_000
                + rng.normal(0, 8_000),
            )
        )

        if tenure_days == 0:
            employment_status = str(rng.choice(["active", "on_leave"], p=[0.96, 0.04]))
        else:
            employment_status = str(rng.choice(["active", "on_leave", "terminated"], p=[0.82, 0.06, 0.12]))
        termination_date = None
        if employment_status == "terminated":
            elapsed_days = int(rng.integers(1, tenure_days + 1))
            termination_date = hire_date + timedelta(days=elapsed_days)

        full_name = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
        fake_phone = f"+90 000 000 {index:04d}"
        note = str(rng.choice(_NOTE_TEMPLATES)).format(number=index, phone=fake_phone)
        rows.append(
            {
                "employee_id": f"EMP-{index:05d}",
                "full_name": full_name,
                "email": f"employee.{index:05d}@example.com",
                "phone": None if rng.random() < 0.10 else fake_phone,
                "department": department,
                "age": age,
                "salary": salary,
                "hire_date": hire_date.isoformat(),
                "termination_date": termination_date.isoformat() if termination_date else None,
                "employment_status": employment_status,
                "city": city,
                "performance_score": None if rng.random() < 0.05 else round(performance, 2),
                "employee_note": None if rng.random() < 0.12 else note,
            }
        )

    return pd.DataFrame(rows, columns=COLUMNS)
