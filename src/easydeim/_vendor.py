"""Bootstraps the vendored upstream DEIM checkout onto sys.path."""

import subprocess
import sys
from pathlib import Path

_VENDOR_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "DEIM"
_PATCHES_DIR = Path(__file__).resolve().parents[2] / "vendor_patches"

_patched = False


def get_vendor_root() -> Path:
    if not _VENDOR_ROOT.is_dir():
        raise FileNotFoundError(
            f"vendor/DEIM not found at {_VENDOR_ROOT}. Run:\n"
            f"  git submodule update --init --recursive\n"
            f"  vendor_patches/apply.sh"
        )
    return _VENDOR_ROOT


def ensure_vendor_on_path() -> None:
    global _patched
    root = get_vendor_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if not _patched:
        unapplied = [r["patch"] for r in check_vendor_patches(root) if not r["applied"]]
        if unapplied:
            raise RuntimeError(
                f"vendor/DEIM is missing patch(es): {', '.join(unapplied)}. Run "
                f"vendor_patches/apply.sh against your vendor/DEIM checkout before using easydeim."
            )
        _patched = True


def _patch_touched_files(patch: Path) -> set[str]:
    """Extracts the `a/<path>` side of each `diff --git a/<path> b/<path>`
    header line -- the files a patch touches, without needing to actually
    apply it."""
    files = set()
    for line in patch.read_text().splitlines():
        if line.startswith("diff --git a/"):
            a_path = line[len("diff --git a/"):].split(" b/", 1)[0]
            files.add(a_path)
    return files


def check_vendor_patches(vendor_root: Path | None = None) -> list[dict]:
    """Report-only (non-raising) check of whether vendor_patches/*.patch are
    applied to `vendor_root`, checked *cumulatively in order* (the same order
    apply.sh uses) rather than each patch independently: two patches can
    touch adjacent lines in the same file (e.g. 0002 and 0004 both edit
    det_solver.py's fit()), and an independent per-patch reverse-check would
    then spuriously report the earlier one as "not applied" just because a
    later patch shifted its surrounding context. Simulates the patch stack
    from pristine (git HEAD) in a throwaway worktree and compares against the
    live tree for the exact files touched so far, so this stays correct
    regardless of how many patches overlap."""
    vendor_root = vendor_root or get_vendor_root()
    patches = sorted(_PATCHES_DIR.glob("*.patch"))
    results = [{"patch": p.name, "applied": False} for p in patches]
    if not patches:
        return results

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "scratch"
        setup = subprocess.run(
            ["git", "-C", str(vendor_root), "worktree", "add", "--detach", "-f", str(scratch), "HEAD"],
            capture_output=True,
        )
        if setup.returncode != 0:
            return results  # can't verify (e.g. not a git checkout) -- report all as unapplied

        try:
            applied_count = 0
            touched_files: set[str] = set()
            for patch in patches:
                proc = subprocess.run(["git", "-C", str(scratch), "apply", str(patch)], capture_output=True)
                if proc.returncode != 0:
                    break  # this and every later patch can't be verified from here
                applied_count += 1
                touched_files |= _patch_touched_files(patch)

            if applied_count:
                # Compare only the *final* cumulative state -- a file touched by
                # multiple patches (e.g. both 0002 and 0004 edit det_solver.py)
                # won't match the live tree at any intermediate step, only once
                # every patch touching it has been applied in scratch too.
                all_match = all(
                    (vendor_root / rel).is_file() and (scratch / rel).is_file()
                    and (vendor_root / rel).read_bytes() == (scratch / rel).read_bytes()
                    for rel in touched_files
                )
                if all_match:
                    for i in range(applied_count):
                        results[i]["applied"] = True
        finally:
            subprocess.run(["git", "-C", str(vendor_root), "worktree", "remove", "--force", str(scratch)],
                            capture_output=True)

    return results
