#!/usr/bin/env bash
set -euo pipefail

mode="${1:-preview}"

if [[ "$mode" == "apply" ]]; then
  echo "[cleanup] applying: git clean -fdX"
  git clean -fdX
else
  echo "[cleanup] preview: git clean -ndX"
  git clean -ndX
fi
