"""Small fictional, schema-neutral fixture for type and identity edge cases."""

from __future__ import annotations

import pandas as pd


def generate_generic_tabular_dataset() -> pd.DataFrame:
    return pd.DataFrame({
        "reference_code": ["0007", "0012", "0041", "0098", "0103", "0117"],
        "numeric_measure": ["12.50", "24.75", pd.NA, "38.00", "41.20", "59.99"],
        "group_label": ["amber", "blue", "amber", "green", "blue", "green"],
        "comparison_value": ["10", "20", "30", "35", "40", "55"],
    })
