[Documentation](README.md)  /  [Project overview](../README.md)

# Security checks and incident response

[Report a vulnerability privately](https://github.com/FreakyLetsFail/LLM-AutoRouter/security/advisories/new) · [Security workflow](../.github/workflows/security.yml) · [Deployment](deployment.md)

## What runs and what blocks

The upstream repository requires an up-to-date pull request for `main`, resolved review threads and passing checks. Force pushes and branch deletion are blocked. Administrators can use a PR-only emergency override. Record the justification, owner and follow-up on any override without exposing credentials. Fork owners need to configure their own GitHub settings.

| Check | Coverage and failure policy |
| --- | --- |
| `test` | Lint, formatting, corpus reproducibility, tests with synthetic requests, routing evaluation, Compose validation and a network-disabled, read-only CPU container smoke test. |
| `dependency-review` | On pull requests, reject newly introduced dependencies with known vulnerabilities rated moderate or higher by GitHub. |
| `python-security` | Regenerate five dependency graphs. Reject drift, audit errors and known vulnerabilities in direct and transitive pins. Bandit blocks medium and high severity issues in application code, training and scripts. |
| `secrets` | Run Gitleaks over the checked-out Git history with redaction. The two exact allowlisted values are public tokenizer file hashes scoped to the integrity manifest. |
| `container-security` | Check Dockerfile configuration, the built CPU image and the GPU base image with Trivy. Block high and critical configuration findings, all critical package findings and high findings with a published fix. Report unfixed high findings for review. |
| CodeQL | GitHub extended analysis for Python and Actions. The branch rule blocks security alerts rated medium or higher and other error-level findings. |

The security workflow runs on PRs, pushes to `main`, daily at 04:19 UTC and on manual dispatch. The dependency review compares PRs only. Workflow artifacts contain CycloneDX component inventories for 14 days. They include dependency metadata. Keep application logs, prompts, model files and credentials out of artifacts. The upstream repository also uses GitHub secret scanning, push protection, Dependabot alerts and automated security update PRs. Dependabot changes still need review and updated locks.

## Reproduce the checks

On a connected Linux x86-64 build host with CPython 3.12, use a dedicated environment. Use the same architecture and package sources when preparing offline wheels. Review the changes before installing new pins. Audit commands contact public package services with package names and versions. Run them away from the offline serving environment.

```sh
python3.12 -m venv .venv/security
. .venv/security/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r locks/security.txt
python -m pip check
./scripts/lock.sh
git diff --exit-code -- locks
for lock in locks/*.txt; do
  pip-audit --strict --disable-pip --require-hashes -r "$lock" || exit 1
done
bandit -q -ll -r autorouter training scripts main.py classifier.py evaluation.py
gitleaks git --config .gitleaks.toml --log-opts="--all HEAD" --redact --no-banner .
trivy config --severity HIGH,CRITICAL --exit-code 1 Dockerfile
docker build --pull --no-cache --target cpu -t llm-autorouter:cpu .
./scripts/scan-image.sh llm-autorouter:cpu
```

Install Gitleaks and Trivy separately. The [workflow](../.github/workflows/security.yml) provides the exact Linux release checksums. Review those pins when upgrading. Two local-only Transformers loads have scoped Bandit B615 exceptions. They use local directories, disable remote code and force offline mode.

For Python upgrades, edit the applicable `requirements*.txt` and run `./scripts/lock.sh`. Use `./scripts/lock.sh --upgrade` to refresh transitive pins intentionally. Commit the reviewed inputs and lock changes together. Install each profile in a separate environment using `python -m pip install --only-binary=:all: --require-hashes -r locks/PROFILE.txt`, replacing `PROFILE` with `runtime`, `dev`, `gpu`, `llama` or `security`. Run `python -m pip check` after installation. Other platforms and custom PyTorch indexes need their own resolved and audited graphs.

The CPU container uses Alpine packages updated at build time. CUDA needs the separate glibc-based image. CI audits its Python pins and base. Scan the **complete** local images on the staging host with `scripts/scan-image.sh` before deployment. The [staging script](../scripts/stage.sh) does this for the router images and vLLM. Also scan the actual LiteLLM and Open WebUI images you intend to run. The scanner uses the local image ID and writes inventories to `reports/`. Check the NVIDIA host, drivers and container runtime separately. Rebuild and scan periodically even without source changes.

### GPU base image review

The initial scan of the pinned Debian 13 GPU base reported 51 high-severity package findings across 15 unique CVEs. The scanner listed no fixes or critical findings. Inspect the current [workflow results](https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/security.yml) and the SBOM before each deployment. The CPU build uses a different image. Counts change as advisory data is updated.

Treat the GPU profile as pending operator review. Run it unprivileged with dropped capabilities, a read-only filesystem, a private listener and restricted network access. The service does not need package installation, mounts or interactive shell access at runtime. Restrict access to the build host and Docker socket. Reassess the outstanding findings with each daily scan and when the pinned base changes. The workflow fails when a fix becomes available for an affected high-severity package.

## Request and model controls

- Send exactly one JSON Content-Type header, UTF-8 bytes and uncompressed content. The body limit is 1 MiB within 15 seconds. The parser rejects ambiguous framing, duplicate keys, invalid Unicode, non-finite numbers, nesting deeper than 64 and more than 16,384 JSON values. Keep proxy limits consistent.
- `ROUTER_MAX_INFLIGHT` bounds concurrent work per process. For example, `ROUTER_KEY_RPS=10` and `ROUTER_KEY_BURST=20` give each configured key a 20-request burst with ten requests per second replenishment. A depleted bucket returns HTTP 429. Only a balance and clock reading per key index remain in memory. Zero RPS disables this optional limit. Use a gateway for cluster-wide quotas and unauthenticated traffic.
- `ROUTER_MAX_OUTPUT_TOKENS=4096` rejects higher explicit completion limits and sets `max_tokens` when both limit fields are absent. Zero leaves the upstream default in effect. Check provider support before enabling. Enforce tool permissions and actual compute budgets in the tool executor and model server.
- See [upstream limits](upstream.md) for timeouts, streaming and destination restrictions. Validate the entire chain using fictional markers. Check proxy, gateway and provider retention separately.
- The [classifier manifest](../autorouter/model.py) checks all five files against SHA-256 at staging and neural startup. Use a dedicated snapshot directory without links or extra files. The bundled routing head is checked before it loads. With a custom `ROUTER_HEAD` set `ROUTER_HEAD_SHA256` to an independently approved lowercase digest. Mount assets read-only and protect the checkout. Checksums cannot establish trust if the manifest or build host is compromised.

## Respond to a finding

1. Stop promotion of the affected build. Identify affected revisions, images and components using the inventory. Check whether the component is deployed and reachable.
2. If a credential may have leaked, revoke and rotate it immediately. Replace the secret on every worker and restart. Review access using approved metadata. Removing a file or masking a log alone cannot revoke a credential.
3. For an integrity mismatch, isolate the artifact and restage from an approved revision. For a dependency alert, upgrade or remove the package, regenerate locks and verify the replacement. For an unfixed finding, record exposure, mitigations, owner and a review date. Keep the affected deployment offline if exposure cannot be contained.
4. Re-run checks on the exact candidate. Verify a known-good rollback and check that all workers use the intended digest. Share only synthetic examples through the private reporting channel.

---

[Deployment →](deployment.md) · [All guides](README.md)
