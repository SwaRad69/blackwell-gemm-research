"""Frozen shape design for Phase 7A. All dimensions refer to X @ W.T."""
import random

SEED = 710506
KINDS = ("fp16", "bf16")
# Union of the Phase 6 factory-mode and LLT discovery cases (irrespective of dtype).
DISCOVERY = {(32, 4096, 4096), (128, 4096, 4096), (1536, 1536, 1536),
             (512, 3072, 1024), (3072, 3072, 3072)}


def manifest():
    rng = random.Random(SEED)
    groups = []
    models = [
        ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
         384, 1536, [(1, 16), (1, 128)]),
        ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
         768, 3072, [(1, 32), (1, 128)]),
        ("facebook/opt-1.3b", "e8c4fe5", 2048, 8192, [(1, 1), (1, 32)]),
        ("google/vit-base-patch16-224", "main", 768, 3072, [(1, 197), (2, 197)]),
    ]
    for model, rev, hidden, ff, inputs in models:
        group = []
        for batch, sequence in inputs:
            for layer, n, k in (("attention output", hidden, hidden), ("FFN expansion", ff, hidden),
                                ("FFN contraction", hidden, ff)):
                group.append(dict(category="real", stratum=model, m=batch * sequence, n=n, k=k,
                                  provenance=dict(model=model, layer=layer, batch=batch, tokens=sequence,
                                                  hidden=hidden, intermediate=ff,
                                                  config=f"https://huggingface.co/{model}/blob/{rev}/config.json")))
        groups.append(group)
    for axis, base, centers in (("m", (0, 1024, 1024), (64, 128)),
                                ("n", (96, 0, 768), (512, 1024)),
                                ("k", (192, 768, 0), (512, 1024))):
        group = []
        for center in centers:
            for delta in (-1, 0, 1):
                dims = dict(zip("mnk", base))
                dims[axis] = center + delta
                group.append(dict(category="systematic", stratum=axis, center=center, delta=delta, **dims))
        groups.append(group)
    used = {(s["m"], s["n"], s["k"]) for group in groups for s in group}
    for regime, heights, widths in (
        ("decode", [1, 2, 4, 8, 16, 32], [768, 1024, 1536, 2048, 3072, 4096]),
        ("intermediate", [48, 80, 112, 144, 192, 256], [384, 640, 896, 1280, 1792, 2560]),
        ("large-M", [512, 768, 1024, 1280, 1536], [512, 768, 1024, 1280, 1536, 2048]),
    ):
        group = []
        while len(group) < 6:
            dims = (rng.choice(heights), rng.choice(widths), rng.choice(widths))
            if dims in used or dims in DISCOVERY:
                continue
            used.add(dims)
            group.append(dict(category="random", stratum=regime, **dict(zip("mnk", dims))))
        groups.append(group)
    rows = []
    for index, group in enumerate(groups):
        rng.shuffle(group)
        nv, nt = 1 + (index in (0, 4)), 1 + (index in (1, 7))
        for j, s in enumerate(group):
            m, n, k = (s[a] for a in "mnk")
            s.update(shape_id=f"m{m}-n{n}-k{k}", split=(["validation"] * nv + ["test"] * nt +
                     ["train"] * (6 - nv - nt))[j], broad=j == 5 and index in (0, 2, 4, 5, 7, 9),
                     estimated_device_bytes=2*m*k + 4*n*k + 42*m*n + 192*1024**2)
            rows.append(s)
    assert len({s["shape_id"] for s in rows}) == len(rows) == 60
    assert all(s["split"] == "train" for s in rows if s["broad"])
    assert not any((s["m"], s["n"], s["k"]) in DISCOVERY for s in rows if s["split"] == "test")
    rng.shuffle(rows)
    return rows
