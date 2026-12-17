#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash training/scripts/train.sh {S|R|G|GP} [extra training flags]" >&2
    exit 2
fi
view="$1"
shift
case "$view" in
    S|R|G|GP) ;;
    *) echo "Choose S, R, G or GP" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
exec "${PYTHON:-python}" -m training.train_sft --view "$view" --output "outputs/sft/$view" "$@"
