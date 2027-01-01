#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f QuadTools/CMakeLists.txt ]]; then
    echo 'Missing bundled QuadTools source directory' >&2
    exit 1
fi
"${CMAKE:-.venv/bin/cmake}" -S QuadTools -B QuadTools/build -DCMAKE_BUILD_TYPE=Release
"${CMAKE:-.venv/bin/cmake}" --build QuadTools/build --target QuadExtraction QuadQuality -j "${JOBS:-4}"
