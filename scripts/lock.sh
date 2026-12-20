#!/bin/sh
# Run with the uv version in requirements-security.txt. Reuse pins unless --upgrade is passed.
set -eu
cd "$(dirname "$0")/.."
mkdir -p locks
for profile in runtime dev gpu llama security; do
    input="requirements-$profile.txt"
    if [ "$profile" = runtime ]; then input=requirements.txt; fi
    uv pip compile --no-header --python-version 3.12 --python-platform x86_64-unknown-linux-gnu \
        --only-binary=:all: --generate-hashes "$@" "$input" -o "locks/$profile.txt" >/dev/null
done
