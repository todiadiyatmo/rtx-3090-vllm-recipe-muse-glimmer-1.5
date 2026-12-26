#!/usr/bin/env bash
# Ports the overlays to another vLLM image with a three-way merge per file.
#
#   tools/port.sh <new image> [output directory]
#
# base: the file in the image the overlay was made from (the recipe's)
# ours: the overlay file            theirs: the file in the new image
#
# Writes the merged overlays and their checksums to the output directory
# (default: tmp/port) and changes nothing else. Exits 1 if a file needs work:
#   same      upstream did not touch the file
#   merged    upstream changed it, no conflict
#   upstream  the new image already has every change: drop the file
#   CONFLICT  conflict markers are in the output
#   GONE      the new image no longer has the file: find where it moved
#   EXISTS    a file the overlay adds now exists upstream: compare them
set -euo pipefail
export LC_ALL=C

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
new=${1:?usage: tools/port.sh <new image> [output directory]}
out=${2:-$root/tmp/port}
old=$(sed -nE 's/^ *image: \$\{VLLM_IMAGE:-(.*)\}$/\1/p' "$root/recipe/muse-glimmer-1.5-30b-tp4-base-fp8.yml")
[ ! -e "$out" ] || { echo "$out exists, choose another directory" >&2; exit 2; }
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT

files=$(cd "$root/recipe" && find overlay-base overlay-offload overlay-int8 -type f -name '*.py' | sort)

# stock <image> <directory>: the image's copies of the overlay's files
stock() {
  mkdir -p "$2"
  cut -d/ -f2- <<<"$files" | sort -u |
    docker run --rm -i --network=none --pull=never --entrypoint python3 "$1" -c '
import importlib.util, pathlib, sys, tarfile
root = pathlib.Path(importlib.util.find_spec("vllm").origin).parents[1]
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
    for name in sys.stdin.read().split():
        if (root / name).is_file():
            tar.add(root / name, name)
' | tar -x -C "$2"
}
stock "$old" "$work/old"
stock "$new" "$work/new"

status=0
for file in $files; do
  overlay=${file%%/*} path=${file#*/}
  ours=$root/recipe/$file base=$work/old/$path theirs=$work/new/$path target=$out/$file
  mkdir -p "$(dirname "$target")"
  cp "$ours" "$target"
  if [ ! -e "$base" ]; then
    if [ -e "$theirs" ]; then result=EXISTS; else result=same; fi
  elif [ ! -e "$theirs" ]; then
    result=GONE
  elif cmp -s "$base" "$theirs"; then
    result=same
  elif git merge-file -L overlay -L old -L new "$target" "$base" "$theirs"; then
    if cmp -s "$target" "$theirs"; then result=upstream; else result=merged; fi
  else
    result=CONFLICT
  fi
  case $result in CONFLICT | GONE | EXISTS) status=1 ;; esac
  [ "$result" = same ] || printf '%-9s %s\n' "$result" "$file"
  if [ -e "$theirs" ]; then
    printf '%s  %s\n' "$(sha256sum <"$theirs" | cut -d' ' -f1)" "$path" >>"$out/$overlay/STOCK_SHA256SUMS"
  fi
done
for overlay in overlay-base overlay-offload overlay-int8; do
  (cd "$out/$overlay" && find vllm -name '*.py' | sort | xargs sha256sum >SHA256SUMS)
done
echo "$(wc -w <<<"$files") files in $out"
exit $status
