#!/bin/sh
# Run on a networked Linux build host of the same architecture as the server.
set -eu
cd "$(dirname "$0")/.."
vllm_image=${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}
output=${1:-offline-stack.tar}
if [ -e "$output" ]; then echo "Refusing to overwrite $output" >&2; exit 1; fi
docker build --no-cache --target cpu -t llm-autorouter:cpu .
docker build --target gpu -t llm-autorouter:gpu .
if [ "$vllm_image" = vllm/vllm-openai:v0.35.0 ]; then
    source_image="$vllm_image@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
    docker pull "$source_image"
    docker tag "$(docker image inspect --format '{{.Id}}' "$source_image")" "$vllm_image"
else
    docker pull "$vllm_image"
fi
./scripts/scan-image.sh llm-autorouter:cpu llm-autorouter:gpu "$vllm_image"
mkdir -p models/multilingual
docker run --rm --user "$(id -u):$(id -g)" -e HF_HUB_OFFLINE=0 \
    -v "$PWD/models/multilingual:/checkpoint" llm-autorouter:gpu \
    python -m autorouter.prepare --output /checkpoint
docker run --rm --network none --read-only --tmpfs /tmp -e ROUTER_DEVICE=cpu -e ROUTER_BACKEND=learned \
    -v "$PWD/models/multilingual:/models/multilingual:ro" llm-autorouter:gpu \
    python -c 'from autorouter.routing import Router; print(Router().route("Explain DNS."))'
docker save -o "$output" llm-autorouter:cpu llm-autorouter:gpu "$vllm_image"
sha256sum "$output" > "$output.sha256"
echo "Transfer the image archive, checksum, repository and models directory separately."
