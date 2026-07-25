"""Maps short model names to their upstream config chain and pretrained checkpoint.

Model scale (n/s/m/l/x) is not a flippable flag in upstream DEIM -- backbone,
encoder and transformer dims co-vary per scale and only exist correctly
pre-combined in each per-scale config file. So this registry maps a short name
to *which whole file to include*, never to synthesized dims.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "dfine" | "rtdetrv2"
    config_rel_path: str
    gdrive_id: str
    reported_ap: float


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "deim-n": ModelSpec(
        "deim-n", "dfine",
        "configs/deim_dfine/deim_hgnetv2_n_coco.yml",
        "1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e", 43.0,
    ),
    "deim-s": ModelSpec(
        "deim-s", "dfine",
        "configs/deim_dfine/deim_hgnetv2_s_coco.yml",
        "1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC", 49.0,
    ),
    "deim-m": ModelSpec(
        "deim-m", "dfine",
        "configs/deim_dfine/deim_hgnetv2_m_coco.yml",
        "18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8", 52.7,
    ),
    "deim-l": ModelSpec(
        "deim-l", "dfine",
        "configs/deim_dfine/deim_hgnetv2_l_coco.yml",
        "1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr", 54.7,
    ),
    "deim-x": ModelSpec(
        "deim-x", "dfine",
        "configs/deim_dfine/deim_hgnetv2_x_coco.yml",
        "1dPtbgtGgq1Oa7k_LgH1GXPelg1IVeu0j", 56.5,
    ),
    "deim-rtdetrv2-r18": ModelSpec(
        "deim-rtdetrv2-r18", "rtdetrv2",
        "configs/deim_rtdetrv2/deim_r18vd_120e_coco.yml",
        "153_JKff6EpFgiLKaqkJsoDcLal_0ux_F", 49.0,
    ),
    "deim-rtdetrv2-r34": ModelSpec(
        "deim-rtdetrv2-r34", "rtdetrv2",
        "configs/deim_rtdetrv2/deim_r34vd_120e_coco.yml",
        "1O9RjZF6kdFWGv1Etn1Toml4r-YfdMDMM", 50.9,
    ),
    "deim-rtdetrv2-r50-m": ModelSpec(
        "deim-rtdetrv2-r50-m", "rtdetrv2",
        "configs/deim_rtdetrv2/deim_r50vd_m_60e_coco.yml",
        "10dLuqdBZ6H5ip9BbBiE6S7ZcmHkRbD0E", 53.2,
    ),
    "deim-rtdetrv2-r50": ModelSpec(
        "deim-rtdetrv2-r50", "rtdetrv2",
        "configs/deim_rtdetrv2/deim_r50vd_60e_coco.yml",
        "1mWknAXD5JYknUQ94WCEvPfXz13jcNOTI", 54.3,
    ),
    "deim-rtdetrv2-r101": ModelSpec(
        "deim-rtdetrv2-r101", "rtdetrv2",
        "configs/deim_rtdetrv2/deim_r101vd_60e_coco.yml",
        "1BIevZijOcBO17llTyDX32F_pYppBfnzu", 55.5,
    ),
}


# Short size-letter aliases for the RT-DETRv2 family, matching the upstream
# README's own S/M/M*/L/X row labels (D-FINE already uses n/s/m/l/x natively --
# these bring RT-DETRv2's backbone-coded names into the same selection scheme).
ALIASES: dict[str, str] = {
    "deim-rtdetrv2-s": "deim-rtdetrv2-r18",
    "deim-rtdetrv2-m": "deim-rtdetrv2-r34",
    "deim-rtdetrv2-m2": "deim-rtdetrv2-r50-m",
    "deim-rtdetrv2-l": "deim-rtdetrv2-r50",
    "deim-rtdetrv2-x": "deim-rtdetrv2-r101",
}


def resolve(name: str) -> ModelSpec:
    canonical = ALIASES.get(name, name)
    try:
        return MODEL_REGISTRY[canonical]
    except KeyError:
        available = ", ".join(sorted(set(MODEL_REGISTRY) | set(ALIASES)))
        raise ValueError(f"Unknown model '{name}'. Available: {available}") from None


def list_models(verbose: bool = True) -> list[ModelSpec]:
    """Returns the 10 canonical model specs; when verbose, also prints a table
    (name, family, reported COCO AP, config path, aliases)."""
    specs = list(MODEL_REGISTRY.values())
    if verbose:
        aliases_by_canonical: dict[str, list[str]] = {}
        for alias, canonical in ALIASES.items():
            aliases_by_canonical.setdefault(canonical, []).append(alias)
        rows = [
            (s.name, s.family, f"{s.reported_ap:.1f}", ", ".join(aliases_by_canonical.get(s.name, [])) or "-")
            for s in specs
        ]
        widths = [max(len(r[i]) for r in ([("name", "family", "AP", "aliases")] + rows)) for i in range(4)]
        header = ("name", "family", "AP", "aliases")
        print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
        print("  ".join("-" * w for w in widths))
        for r in rows:
            print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    return specs


def describe(name: str) -> dict:
    """Resolves `name` (canonical or alias) and returns its ModelSpec fields
    plus the list of aliases pointing at it."""
    spec = resolve(name)
    aliases = [alias for alias, canonical in ALIASES.items() if canonical == spec.name]
    return {
        "name": spec.name,
        "family": spec.family,
        "config_rel_path": spec.config_rel_path,
        "gdrive_id": spec.gdrive_id,
        "reported_ap": spec.reported_ap,
        "aliases": aliases,
    }
