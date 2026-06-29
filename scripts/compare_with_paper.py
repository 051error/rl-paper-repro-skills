#!/usr/bin/env python3
"""
Compare reproduction results with paper-reported results using statistical tests.

Usage:
    python compare_with_paper.py \
        --our-results results.csv \
        --paper-values paper_baseline.json \
        --output comparison_report.md

Inputs:
    --our-results: CSV file with per-seed per-environment results
    --paper-values: JSON file with paper-reported values and error bars

Output:
    Comparison report (Markdown) with statistical test results and reproduction verdict
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats


def load_our_results(csv_path: str) -> dict[str, np.ndarray]:
    """Load reproduction results CSV.

    Returns: {env_name: array_of_seed_results}
    """
    # TODO: implement
    pass


def load_paper_values(json_path: str) -> dict[str, dict[str, float]]:
    """Load paper-reported values.

    Returns: {env_name: {"mean": float, "std": float, "type": "std"/"stderr", "n_seeds": int}}
    """
    # TODO: implement
    pass


def compare_single_env(our_values: np.ndarray,
                       paper: dict[str, float]) -> dict[str, Any]:
    """Compare results for a single environment.

    Returns a dict with fields:
        - our_mean, our_std, n_seeds
        - paper_mean, paper_std
        - absolute_difference
        - sigma_ratio (difference / max(std))
        - t_statistic, p_value (Welch's t-test)
        - verdict: "success" / "partial" / "failed"
    """
    # TODO: implement statistical tests and verdict logic
    pass


def generate_report(comparisons: dict[str, dict[str, Any]],
                    output_path: str) -> None:
    """Generate a Markdown comparison report."""
    # TODO: implement report generation
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Compare reproduction results with paper-reported values"
    )
    parser.add_argument(
        "--our-results", required=True,
        help="Reproduction results CSV file"
    )
    parser.add_argument(
        "--paper-values", required=True,
        help="Paper-reported values JSON file"
    )
    parser.add_argument(
        "--output", default="comparison_report.md",
        help="Output report path"
    )
    parser.add_argument(
        "--sigma-threshold", type=float, default=2.0,
        help="Sigma threshold for reproduction success verdict (default: 2.0)"
    )
    args = parser.parse_args()

    # TODO: implement main flow
    # 1. load_our_results
    # 2. load_paper_values
    # 3. Run compare_single_env for each common environment
    # 4. generate_report

    print("compare_with_paper.py — not yet implemented")
    print("Please add the specific comparison and statistical testing logic")


if __name__ == "__main__":
    main()
