#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Supply PYTHON=/path/to/python3.12; never install into the invoking global Python.
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3.12}" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.prefix != sys.base_prefix; assert sys.version_info[:2] == (3,12)'
.venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install \
 'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl' \
 'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torchvision-0.24.0%2Brocm7.2.1.gitb919bd0c-cp312-cp312-linux_x86_64.whl' \
 'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/triton-3.5.1%2Brocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl'
.venv/bin/python -m pip install -c rocm/constraints.txt -r rocm/requirements.txt
.venv/bin/python -m pip check
.venv/bin/python rocm/check_gpu.py
