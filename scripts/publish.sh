#!/usr/bin/env bash
# publish.sh -- Publish all truck-craft crates to crates.io in dependency order.
#
# Usage:
#   ./scripts/publish.sh          # Dry-run (default)
#   ./scripts/publish.sh --exec   # Actually publish
#
# Crates are published in topological order so that each crate's
# dependencies are already available on crates.io when it's published.
#
# The script is resumable: a crate/version already present on crates.io is
# skipped, so re-running after a partial publish continues where it stopped.
# For brand-new crates, crates.io allows a burst of 5 new crates and then at
# most 1 new crate per 10 minutes; the script paces new-crate uploads and
# waits/retries on HTTP 429 as well.
set -euo pipefail

# Published workspace crates depend on sibling versions uploaded seconds ago;
# bypass the 7-day dependency cooldown for this controlled release sequence.
export CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE="${CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE:-allow}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$WORKSPACE_ROOT"
CRATES_DIR="crates"

DRY_RUN=true
if [[ "${1:-}" == "--exec" ]]; then
    DRY_RUN=false
fi

# Topological order (leaves first, dependents later). This includes internal
# normal and versioned dev-dependencies, so publishing each crate only needs
# crates already present in the list above it. Crates live under `crates/`.
CRATES=(
    truck-craft-core
    truck-craft-derive
    truck-craft-traits
    truck-craft-assembly
    truck-craft-gpu
    truck-craft-mesh
    truck-craft-geometry
    truck-craft-topology
    truck-craft-meshing
    truck-craft-fillet
    truck-craft-modeling
    truck-craft-healing
    truck-craft-solid
    truck-craft-io
    truck-craft-step
    truck-craft-wasm
    truck-craft
)

VERSION="${VERSION:-0.1.2}"
# Seconds to wait between publishes for crates.io index propagation.
WAIT="${WAIT:-30}"
# crates.io new-crate limit: 5 new crates in a burst, then 1 per 10 minutes.
# Leave a small margin over 600 s for the sliding window.
NEW_CRATE_BURST="${NEW_CRATE_BURST:-5}"
NEW_CRATE_WAIT="${NEW_CRATE_WAIT:-615}"
# Max retries on rate-limit (429) responses; a 10-minute wait can repeat.
MAX_RETRIES="${MAX_RETRIES:-12}"
USER_AGENT="truck-craft-publish-script"
NEW_CRATE_PUBLISHES=0

http_status() {
    local url="$1"
    if command -v curl >/dev/null 2>&1; then
        curl -sS -o /dev/null -w '%{http_code}' -A "$USER_AGENT" "$url" 2>/dev/null || true
    else
        printf '000'
    fi
}

is_version_published() {
    local crate="$1"
    local status
    status="$(http_status "https://crates.io/api/v1/crates/$crate/$VERSION")"
    [[ "$status" == "200" ]]
}

is_new_crate() {
    local crate="$1"
    local status
    status="$(http_status "https://crates.io/api/v1/crates/$crate")"
    [[ "$status" == "404" ]]
}

publish_crate() {
    local crate="$1"
    local attempt=1
    local log
    local is_new=false

    if is_version_published "$crate"; then
        echo "  $crate $VERSION is already published -- skipping."
        return 0
    fi
    if is_new_crate "$crate"; then
        is_new=true
        if (( NEW_CRATE_PUBLISHES >= NEW_CRATE_BURST )); then
            echo "  New-crate burst ($NEW_CRATE_BURST) reached; waiting ${NEW_CRATE_WAIT}s for crates.io rate limit..."
            sleep "$NEW_CRATE_WAIT"
        fi
    fi

    while (( attempt <= MAX_RETRIES )); do
        log=$(mktemp)
        if cargo publish -p "$crate" 2>&1 | tee "$log" >&2; then
            rm -f "$log"
            if [[ "$is_new" == "true" ]]; then
                NEW_CRATE_PUBLISHES=$((NEW_CRATE_PUBLISHES + 1))
            fi
            return 0
        fi

        if grep -qE "already (uploaded|exists on crates\.io)|crate version .* is already uploaded" "$log"; then
            echo "  $crate $VERSION already published at this version -- skipping."
            rm -f "$log"
            return 0
        elif grep -qiE "429|too many requests|rate.?limit" "$log"; then
            local retry_wait="$NEW_CRATE_WAIT"
            local header_wait
            header_wait="$(grep -iE '^retry-after[[:space:]]*:' "$log" | tail -n 1 | sed -E 's/^[^:]*:[[:space:]]*//; s/[[:space:]]*$//' || true)"
            if [[ "$header_wait" =~ ^[0-9]+$ ]] && (( header_wait > retry_wait )); then
                retry_wait="$header_wait"
            fi
            echo "  Rate limited (attempt $attempt/$MAX_RETRIES). Waiting ${retry_wait}s before retry..."
            attempt=$((attempt + 1))
            sleep "$retry_wait"
        elif grep -qE "no matching package named .* found|failed to select a version" "$log"; then
            echo "  Dependency index not ready for $crate; waiting ${WAIT}s before retry..."
            attempt=$((attempt + 1))
            sleep "$WAIT"
        else
            echo "  FAILED: $crate -- see error above."
            rm -f "$log"
            return 1
        fi
        rm -f "$log"
    done

    echo "  FAILED: $crate exceeded $MAX_RETRIES retries."
    return 1
}

for crate in "${CRATES[@]}"; do
    echo "=== Publishing $crate ==="
    if [[ ! -d "$CRATES_DIR/$crate" ]]; then
        echo "  FAILED: expected crate directory $CRATES_DIR/$crate does not exist."
        exit 1
    fi
    if $DRY_RUN; then
        cargo publish -p "$crate" --dry-run
    else
        publish_crate "$crate"
        # Wait for crates.io index to propagate before publishing dependents.
        if [[ "$crate" != "${CRATES[-1]}" ]]; then
            echo "  Waiting ${WAIT}s for crates.io index propagation..."
            sleep "$WAIT"
        fi
    fi
    echo ""
done

if $DRY_RUN; then
    echo "=== Dry run complete. Run with --exec to publish for real. ==="
else
    echo "=== All crates published (or already present)! ==="
fi
