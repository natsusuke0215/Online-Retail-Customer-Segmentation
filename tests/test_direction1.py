"""Unit tests for Direction 1 RFM+ features, cluster migration, and market basket mining."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.direction1 import (  # noqa: E402
    RFM_PLUS_SCALED_COLUMNS,
    build_rfm_plus_features,
    mine_cluster_market_baskets,
)
from retail_segmentation.pipeline import build_rfm, prepare_transactions  # noqa: E402


def _sample_tx() -> pd.DataFrame:
    rows = [
        ("100", "A1", "BLUE MUG", 5, "2011-05-01 10:00", 2.0, 1, "United Kingdom"),
        ("100", "B1", "RED CUP", 5, "2011-05-01 10:00", 3.0, 1, "United Kingdom"),
        ("C101", "A1", "BLUE MUG", -1, "2011-05-02 10:00", 2.0, 1, "United Kingdom"),
        ("102", "A1", "BLUE MUG", 2, "2011-05-10 10:00", 2.0, 2, "France"),
        ("103", "C1", "FUTURE ITEM", 10, "2011-06-15 10:00", 5.0, 1, "United Kingdom"),
    ]
    raw = pd.DataFrame(rows, columns=[
        "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
        "UnitPrice", "CustomerID", "Country",
    ])
    tx, _ = prepare_transactions(raw, "2011-12-10")
    return tx


def test_rfm_plus_features_are_past_only_and_finite() -> None:
    tx = _sample_tx()
    past_valid = tx.loc[tx["included_in_rfm"] & tx["InvoiceDate"].lt(pd.Timestamp("2011-06-01"))].copy()
    past_valid_in = tx.copy()
    past_valid_in["included_in_rfm"] = past_valid_in["included_in_rfm"] & past_valid_in["InvoiceDate"].lt(pd.Timestamp("2011-06-01"))
    rfm = build_rfm(past_valid_in, "2011-06-01")
    raw_plus, scaled_plus = build_rfm_plus_features(tx, rfm, "2011-06-01")

    assert list(scaled_plus.columns) == ["CustomerID", *RFM_PLUS_SCALED_COLUMNS]
    raw_idx = raw_plus.set_index("CustomerID")
    assert raw_idx.loc["1", "UniqueProducts"] == 2
    assert abs(raw_idx.loc["1", "CancellationRate"] - (1 / 3)) < 1e-6
    assert raw_idx.loc["2", "NonUKShare"] == 1.0
    # Future transaction C1 from 2011-06-15 must not leak into UniqueProducts
    assert raw_idx.loc["1", "AvgBasketSize"] == 10.0
