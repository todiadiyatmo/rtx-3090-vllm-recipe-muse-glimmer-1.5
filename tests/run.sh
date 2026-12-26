#!/usr/bin/env bash
# Runs the tests inside the pinned vLLM image.
#
#   tests/run.sh [pytest arguments]
#
# VLLM_IMAGE      image to test (default: the recipe's)
# MUSE_MODEL_DIR  checkpoint; tests that need it are skipped when unset
# MUSE_INT8_DIR   INT8 checkpoint; tests that need it are skipped when unset
# MUSE_DRAFT_DIR  drafter; tests that need it are skipped when unset
# OVERLAYS        overlays under recipe/ to mount, separated by colons (default:
#                 overlay-base:overlay-offload:overlay-int8); empty for an image that already contains them
# TEST_CPUS, TEST_MEMORY  container limits (default: 3 CPUs, 12g)
#
# Uses the runc runtime and no network, so no test can reach a GPU.
set -uo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
compose=$root/recipe/muse-glimmer-1.5-30b-tp4-base-fp8.yml
image=${VLLM_IMAGE:-$(sed -nE 's/^ *image: \$\{VLLM_IMAGE:-(.*)\}$/\1/p' "$compose")}
packages=/usr/local/lib/python3.14/dist-packages

checkpoints=()
for name in MUSE_MODEL_DIR MUSE_INT8_DIR MUSE_DRAFT_DIR; do
  [ -z "${!name:-}" ] || checkpoints+=(-v "$(realpath "${!name}"):/$name:ro" -e "$name=/$name")
done
overlays=${OVERLAYS-overlay-base:overlay-offload:overlay-int8}
overlay=(-e "OVERLAYS=$overlays")
declare -A mounts=() # a later overlay's copy of a file wins
while read -r file; do
  mounts[${file#*/}]=$root/recipe/$file
done < <([ -z "$overlays" ] || (cd "$root/recipe" && find ${overlays//:/ } -type f -name '*.py'))
for file in "${!mounts[@]}"; do
  overlay+=(-v "${mounts[$file]}:$packages/$file:ro")
done

# in_image <docker arguments> -- <pytest arguments>
in_image() {
  local docker_args=()
  while [ "$1" != -- ]; do docker_args+=("$1"); shift; done
  shift
  # The image's own libcuda lets the compiled ops load without a driver.
  nice docker run --rm --runtime=runc --network=none --pull=never \
    --cpus "${TEST_CPUS:-3}" --memory "${TEST_MEMORY:-12g}" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= \
    -e LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64 \
    -v "$root:/repo:ro" -w /repo ${docker_args[@]+"${docker_args[@]}"} --entrypoint python3 "$image" \
    -m pytest -q -rs -W ignore -p no:cacheprovider "$@"
}

status=0
skip=(--ignore=tests/unit/test_stock.py)
if [ -n "$overlays" ]; then
  echo "== image without the overlay"
  in_image -- tests/unit/test_stock.py "$@" || [ $? -eq 5 ] || status=1
  echo "== image with the overlay"
else
  skip+=(--ignore=tests/unit/test_overlay.py)
fi
in_image "${overlay[@]}" ${checkpoints[@]+"${checkpoints[@]}"} -- \
  tests/unit "${skip[@]}" "$@" || [ $? -eq 5 ] || status=1
[ "$status" -eq 0 ] && echo "OK: $image" || echo "FAILED: $image" >&2
exit "$status"
