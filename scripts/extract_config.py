#!/usr/bin/env python3
"""
Generate training config YAML from structured paper information.

Usage:
    python extract_config.py --input paper_info.yaml --output config.yaml

Input: a YAML/JSON file containing extracted paper information
Output: a complete config.yaml ready for training

Design principles:
    - Label each config item with source confidence
      (paper_explicit / paper_inferred / our_guess / unknown)
    - Fill in reasonable defaults for unknown items, labeled as unknown
    - Never "correct" values from the paper (even if they seem unreasonable)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

# TODO: add `import yaml` if using YAML input/output


def load_paper_info(input_path: str) -> dict[str, Any]:
    """Load paper info file (supports JSON and YAML)."""
    # TODO: implement
    pass


def validate_paper_info(info: dict[str, Any]) -> list[str]:
    """Validate completeness of paper info, return list of missing required fields."""
    # TODO: implement
    pass


def generate_config(info: dict[str, Any]) -> dict[str, Any]:
    """Generate training config from paper info."""
    # TODO: implement config generation logic
    pass


def annotate_sources(config: dict[str, Any],
                     info: dict[str, Any]) -> dict[str, Any]:
    """Add source annotations to each config item
    (paper_explicit / paper_inferred / our_guess)."""
    # TODO: implement
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Generate training config YAML from paper information"
    )
    parser.add_argument(
        "--input", required=True,
        help="Paper information file (YAML/JSON)"
    )
    parser.add_argument(
        "--output", default="config.yaml",
        help="Output config file path"
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Only validate input information, do not generate config"
    )
    args = parser.parse_args()

    # TODO: implement main flow
    # 1. load_paper_info
    # 2. validate_paper_info
    # 3. generate_config
    # 4. annotate_sources
    # 5. write YAML output

    print("extract_config.py — not yet implemented")
    print("Please add the specific config generation logic")


if __name__ == "__main__":
    main()
