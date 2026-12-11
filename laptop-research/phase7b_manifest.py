"""Freeze new shapes, primary development jobs, final references, and independent repeats."""

import random
from collections import defaultdict

from legion_power import read
from phase7a import DATA
from phase7a_manifest import DISCOVERY


SEED = 720506
MODEL_DIMS = (
    ("google-bert/bert-large-uncased", 1024, 4096, ((1, 39), (2, 71), (1, 193), (2, 256), (4, 256))),
    ("facebook/opt-2.7b", 2560, 10240, ((1, 2), (1, 8), (4, 8), (2, 96), (1, 384))),
    ("distilbert/distilbert-base-uncased", 768, 3072, ((1, 12), (1, 48), (2, 45), (1, 256), (4, 120))),
)


def dimensions(row):
    return row["m"], row["n"], row["k"]


def expand():
    archived = read(DATA / "manifest.json")
    occupied = {dimensions(s) for s in archived} | DISCOVERY
    rng = random.Random(SEED)
    strata = defaultdict(list)

    def add(category, stratum, dims, **meta):
        if dims in occupied:
            return False
        occupied.add(dims)
        m, n, k = dims
        strata[category, stratum].append(dict(
            shape_id=f"m{m}-n{n}-k{k}", m=m, n=n, k=k, category=category, stratum=stratum,
            estimated_device_bytes=2*m*k + 4*n*k + 42*m*n + 192*1024**2, **meta))
        return True

    for model, hidden, expansion, settings in MODEL_DIMS:
        for batch, tokens in settings:
            for layer, n, k in (("attention output", hidden, hidden), ("FFN expansion", expansion, hidden),
                                ("FFN contraction", hidden, expansion)):
                provenance = dict(model=model, layer=layer, hidden=hidden, intermediate=expansion,
                                  batch=batch, tokens=tokens,
                                  config=f"https://huggingface.co/{model}/raw/main/config.json")
                if not add("real", model, (batch*tokens, n, k), provenance=provenance):
                    raise ValueError(f"Duplicate model-derived workload {provenance}")
    for axis, base, centers in (
        (0, (0, 1280, 1536), (16, 32, 96, 192, 256)),
        (1, (80, 0, 640), (64, 256, 768, 1536, 2048)),
        (2, (144, 896, 0), (128, 256, 768, 1536, 2048)),
    ):
        for center in centers:
            for delta in (-1, 0, 1):
                dims = list(base)
                dims[axis] = center + delta
                if not add("systematic", "mnk"[axis], tuple(dims), center=center, delta=delta):
                    raise ValueError(f"Duplicate boundary workload {dims}")
    for regime, count, heights, widths in (
        ("decode", 15, (1, 2, 3, 4, 8, 16, 24, 32), (512, 768, 1024, 1536, 2048, 3072, 4096, 6144)),
        ("intermediate", 15, (48, 72, 96, 112, 144, 192, 256, 384), (256, 384, 640, 896, 1280, 1792, 2560)),
        ("large-M", 20, (512, 640, 768, 1024, 1280, 1536, 2048), (512, 768, 1024, 1280, 1536, 2048, 3072)),
    ):
        while len(strata["random", regime]) < count:
            m, n, k = rng.choice(heights), rng.choice(widths), rng.choice(widths)
            offset = rng.choice((-1, 1, 3))
            index = len(strata["random", regime])
            n += offset if index % 3 == 1 else 0
            k += offset if index % 3 == 2 else 0
            add("random", regime, (m, n, k))

    added, repeat = [], []
    category_validation = defaultdict(list)
    for (category, _), rows in strata.items():
        rng.shuffle(rows)
        n = len(rows) // 5
        for i, row in enumerate(rows):
            split = "test" if i < n else "validation" if i < 2*n else "train"
            row.update(split=split, broad=2*n <= i < 2*n + 2)
        repeat.append(rows[2*n + 2])
        category_validation[category].extend(rows[n:2*n])
        added.extend(rows)
    repeat.extend(rng.choice(rows) for rows in category_validation.values())
    rng.shuffle(added)
    rng.shuffle(repeat)
    if len(archived) != 60 or len(added) != 140:
        raise ValueError("Expected 60 archived and 140 added shapes")
    return archived, added, repeat


def cohorts():
    archived, added, repeat = expand()
    return dict(
        development=[s for s in added if s["split"] != "test"],
        final=[dict(s, broad=True) for s in archived + added if s["split"] == "test"],
        repeat=repeat,
    )
