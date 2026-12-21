"""Independent fictional urban-tree maintenance fixture for F5.3 generalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_unseen_urban_forestry_dataset(seed: int = 1709, rows: int = 600) -> pd.DataFrame:
    """Generate a mixed operational table with nonlinear, missingness, and date patterns.

    Expected relationships are defined by the generator rather than fitted during the
    benchmark: canopy area and crew size jointly shape labor hours nonlinearly; a
    permit reference is present iff a permit is required; completion dates are present
    iff a work order is completed and never precede its start date. Soil and canopy
    condition share a partial observation process, while weather_index is independent.
    Rare district/species categories are intentional.
    """
    if rows < 1:
        raise ValueError("rows must be positive")
    rng = np.random.default_rng(seed)
    districts = np.array(["north", "east", "south", "west", "central", "heritage_reserve"])
    district = rng.choice(districts, size=rows, p=[0.22, 0.2, 0.2, 0.18, 0.185, 0.015])
    species = rng.choice(
        np.array(["maple", "oak", "pine", "plane", "ginkgo"]),
        size=rows,
        p=[0.30, 0.28, 0.22, 0.185, 0.015],
    )
    canopy_area = np.clip(rng.lognormal(mean=3.1, sigma=0.48, size=rows), 4, 95)
    crew_size = np.clip(1 + np.floor(canopy_area / 24 + rng.uniform(0, 1, rows)), 1, 6).astype(int)
    labor_hours = np.maximum(
        1.0,
        canopy_area**1.22 / (crew_size**0.62) + rng.normal(0, 1.8, rows),
    )
    pruning_intensity = np.clip(
        0.12 + 0.006 * canopy_area**0.82 + rng.normal(0, 0.07, rows),
        0.05,
        0.95,
    )
    requires_permit = (canopy_area > 38) | np.isin(district, ["heritage_reserve"])
    status = rng.choice(
        np.array(["queued", "active", "completed", "cancelled"]),
        size=rows,
        p=[0.16, 0.20, 0.57, 0.07],
    )
    start = np.datetime64("2025-01-01") + rng.integers(0, 330, size=rows).astype("timedelta64[D]")
    duration = np.ceil(1 + labor_hours / (crew_size * 7) + rng.uniform(0, 3, rows)).astype(int)
    completion = pd.Series(start + duration.astype("timedelta64[D]"))
    completion.loc[status != "completed"] = pd.NaT

    shared_missing = rng.random(rows) < 0.20
    soil_missing = shared_missing | (rng.random(rows) < 0.06)
    condition_missing = shared_missing | (rng.random(rows) < 0.04)
    soil_ph = np.clip(rng.normal(6.6, 0.55, rows), 4.8, 8.4)
    canopy_condition = np.clip(5.5 - pruning_intensity + rng.normal(0, 0.75, rows), 1, 5)
    soil_ph[soil_missing] = np.nan
    canopy_condition[condition_missing] = np.nan

    permit_reference = np.array([f"PER-{index:06d}" if required else None for index, required in enumerate(requires_permit)])
    depot_by_district = {
        "north": "Depot-A",
        "east": "Depot-B",
        "south": "Depot-C",
        "west": "Depot-A",
        "central": "Depot-B",
        "heritage_reserve": "Depot-H",
    }
    notes = np.array([f"Crew note {index}: routine tree-care observation." for index in range(rows)], dtype=object)
    return pd.DataFrame({
        "work_order_id": [f"TREE-{seed}-{index:06d}" for index in range(rows)],
        "district": district,
        "service_depot": [depot_by_district[value] for value in district],
        "tree_species": species,
        "canopy_area_m2": canopy_area.round(2),
        "crew_size": crew_size,
        "labor_hours": labor_hours.round(2),
        "pruning_intensity": pruning_intensity.round(3),
        "status": status,
        "start_date": pd.Series(start),
        "completion_date": completion,
        "requires_permit": requires_permit,
        "permit_reference": permit_reference,
        "soil_ph": soil_ph.round(2),
        "canopy_condition": canopy_condition.round(2),
        "weather_index": rng.normal(0, 1, rows).round(3),
        "crew_note": notes,
    })
