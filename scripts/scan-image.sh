#!/bin/sh
# Use on a connected build host with Trivy installed and preloaded local images.
set -eu
if [ "$#" -eq 0 ]; then
    echo "Usage: scripts/scan-image.sh IMAGE [IMAGE ...]" >&2
    exit 2
fi
mkdir -p reports
for image do
    id=$(docker image inspect --format '{{.Id}}' "$image")
    echo "Inspecting $image ($id)"
    trivy image --image-src docker --timeout 20m --scanners vuln --format cyclonedx \
        --output "reports/${id#sha256:}.cdx.json" "$id"
    trivy image --image-src docker --timeout 20m --scanners vuln --severity HIGH "$id"
    trivy image --image-src docker --timeout 20m --scanners vuln --severity CRITICAL --exit-code 1 "$id"
    trivy image --image-src docker --timeout 20m --scanners vuln --severity HIGH,CRITICAL \
        --ignore-unfixed --exit-code 1 "$id"
done
