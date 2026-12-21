"""Seeded, fictional order fixture to check domain-independent discovery."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def generate_order_dataset(seed: int = 73, rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "East", "West"]
    warehouses = {"North": "WH-A", "South": "WH-B", "East": "WH-C", "West": "WH-D"}
    products = ["tools", "books", "food", "garden"]
    base_prices = {"tools": 40.0, "books": 15.0, "food": 8.0, "garden": 25.0}
    records: list[dict[str, object]] = []

    for index in range(rows):
        region = str(rng.choice(regions))
        product = str(rng.choice(products))
        quantity = int(rng.integers(1, 11))
        price = base_prices[product] + float(rng.normal(0, 0.8))
        order_date = date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 300)))
        status = str(rng.choice(["shipped", "shipped", "shipped", "cancelled"]))
        shipped_date = None if status == "cancelled" else order_date + timedelta(days=int(rng.integers(1, 8)))
        note = "Routine fictional order."
        if index == 0:
            note = "Contact test.user@example.com; phone +1 202 555 0144."
        elif index == 1:
            note = "TR: TCKN 10000000146 and VKN 1234567899."
        elif index == 2:
            note = "IBAN TR330006100519786457841326; IP 192.168.1.1."
        elif index == 3:
            note = "Card 4111111111111111; invalid card 4111111111111112."
        elif index == 4:
            note = "Invalid TCKN 12345678901 and invalid IP 999.1.1.1."
        elif index == 5:
            note = "Contact Ayşe Yılmaz at 12 Oak Street; semantic review needed."
        elif index == 6:
            note = "IPv6 endpoint 2001:db8::1 was used by the fictional system."

        records.append(
            {
                "order_ref": f"000{index + 1:04d}",
                "area": region,
                "fulfillment_node": warehouses[region],
                "item_family": product,
                "units": quantity,
                "unit_cost": round(price, 2),
                "line_value": round(price * quantity, 2),
                "placed_on": order_date.isoformat(),
                "dispatched_on": shipped_date.isoformat() if shipped_date else None,
                "state": status,
                "campaign_code": None if status == "cancelled" else str(rng.choice(["CMP-X", "CMP-Y", "CMP-Z"])),
                "buyer_contact": f"buyer.{index + 1:04d}@example.com",
                "contact_note": note,
                "empty_field": None,
                "constant_flag": "fictional",
            }
        )
    return pd.DataFrame(records)
