# Copyright 2025 SuperX SLAM / AirLab, Carnegie Mellon University
# Copyright 2026 SuperMap fork contributors
#
# Licensed under the MIT License; see the LICENSE file at the repository root.
"""ament_flake8 over the package, with the style exceptions in setup.cfg [flake8]."""
from pathlib import Path
import subprocess
import sys

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.flake8
@pytest.mark.linter
def test_flake8():
    # Flake8 forks workers. Start it outside pytest's multithreaded ROS process.
    subprocess.run([sys.executable, '-m', 'ament_flake8.main', '--config', 'setup.cfg'],
                   cwd=PACKAGE_DIR, check=True)
