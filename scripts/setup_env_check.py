#!/usr/bin/env python3
"""
Verify that an RL environment matches the paper's description.

Usage:
    python setup_env_check.py --env HalfCheetah-v4 --config config.yaml
    python setup_env_check.py --env CartPole-v1 --config config.yaml --n-episodes 20

Checks:
    1. observation_space.shape and action_space.shape match expectations
    2. action_space bounds match expectations
    3. Random policy episode return baseline
    4. Observation value range is reasonable
    5. Reward magnitude is reasonable
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np

# TODO: add `import yaml` and `import gymnasium as gym`


def load_config(config_path: str) -> dict[str, Any]:
    """Load training config from YAML file."""
    # TODO: implement YAML loading
    pass


def get_env_info(env_name: str) -> dict[str, Any]:
    """Get environment specs using gymnasium.make()."""
    # TODO: implement
    pass


def run_random_baseline(env_name: str,
                        n_episodes: int = 10) -> dict[str, float]:
    """Run random policy to get baseline episode returns."""
    # TODO: implement
    pass


def check_consistency(env_info: dict[str, Any],
                      config: dict[str, Any]) -> list[dict]:
    """Compare actual environment parameters with config expectations.

    Returns a list of inconsistency entries.
    """
    # TODO: implement item-by-item comparison
    checks = []
    return checks


def main():
    parser = argparse.ArgumentParser(
        description="Verify RL environment consistency with paper config"
    )
    parser.add_argument(
        "--env", required=True,
        help="Environment name (e.g., HalfCheetah-v4)"
    )
    parser.add_argument(
        "--config", required=True,
        help="Config file path (YAML)"
    )
    parser.add_argument(
        "--n-episodes", type=int, default=10,
        help="Number of episodes for random baseline"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results in JSON format"
    )
    args = parser.parse_args()

    # TODO: implement main flow
    # 1. load_config
    # 2. get_env_info
    # 3. run_random_baseline
    # 4. check_consistency
    # 5. output report

    print("setup_env_check.py — not yet implemented")
    print("Please add the specific environment checking logic")


if __name__ == "__main__":
    main()
