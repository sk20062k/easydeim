#!/usr/bin/env bash
# Applies easydeim's patches to the pristine vendor/DEIM submodule checkout.
# Run once after `git submodule update --init --recursive` (idempotent: skips
# patches that are already applied).
#
# Known limitation: if two patches touch adjacent/overlapping lines in the
# same file (e.g. 0002 and 0004 both edit det_solver.py's fit()), re-running
# this script against an *already fully-patched* tree can spuriously report
# the earlier patch as "FAILED to apply" -- its own reverse-check no longer
# matches once the later patch has also shifted that context, even though
# both are genuinely applied. `easydeim._vendor.check_vendor_patches()` (used
# by `deim doctor`/`deim.check()`) checks the whole patch stack cumulatively
# instead and doesn't have this false-negative -- treat it as authoritative
# over a scary message from a re-run of this script.
set -euo pipefail
cd "$(dirname "$0")/../vendor/DEIM"
for patch in ../../vendor_patches/*.patch; do
    if git apply --check "$patch" 2>/dev/null; then
        git apply "$patch"
        echo "applied $patch"
    elif git apply --reverse --check "$patch" 2>/dev/null; then
        echo "already applied: $patch"
    else
        echo "FAILED to apply (and not already applied): $patch" >&2
        exit 1
    fi
done
