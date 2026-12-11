"""Public cuBLASLt descriptor construction and deterministic candidate selection."""
import ctypes as C
import hashlib
import random
from collections import defaultdict

from fused_gemm import checked
from lt_search import Algo, Result
from power_gemm import BUDGET, DTYPES

FIELDS = ("id", "tile", "split", "reduction", "swizzle", "custom", "stages", "inner", "cluster")
LIMITED, BROAD = 20, 60


def scalar(index):
    return C.c_uint16 if index in (7, 8) else C.c_uint32


def describe(dll, algo):
    result = {}
    for i, name in enumerate(FIELDS):
        item = scalar(i)()
        written = C.c_size_t()
        checked(dll.cublasLtMatmulAlgoConfigGetAttribute, C.byref(algo), i, C.byref(item),
                C.c_size_t(C.sizeof(item)), C.byref(written))
        if written.value != C.sizeof(item):
            raise ValueError(f"Unexpected width for {name}")
        result[name] = item.value
    return result


def signature(cfg):
    return ".".join(str(cfg[k]) for k in FIELDS)


def types(dtype):
    enum = DTYPES[dtype][1]
    return (68, 0, enum, enum, enum, enum)


def init(lt, dtype, ident):
    algo = Algo()
    rc = lt.dll.cublasLtMatmulAlgoInit(lt.handle, *types(dtype), ident, C.byref(algo))
    return algo, rc


def capabilities(dll, algo, key):
    fn = dll.cublasLtMatmulAlgoCapGetAttribute
    written = C.c_size_t()
    checked(fn, C.byref(algo), key, None, C.c_size_t(0), C.byref(written))
    if not written.value:
        return []
    values = (C.c_uint32 * (written.value // 4))()
    checked(fn, C.byref(algo), key, values, C.c_size_t(C.sizeof(values)), C.byref(written))
    return list(values)


def check(problem, algo):
    result = Result()
    rc = problem.lt.dll.cublasLtMatmulAlgoCheck(*problem.descriptors, C.byref(algo), C.byref(result))
    if rc or result.state:
        return dict(status="AlgoCheck", rc=rc, state=result.state)
    return dict(status="checked" if result.workspace <= BUDGET else "workspace",
                workspace=result.workspace, api_waves=float(result.waves))


def reconstruct(problem, dtype, cfg):
    lt = problem.lt
    algo, rc = init(lt, dtype, cfg["id"])
    if rc:
        return None, dict(status="AlgoInit", rc=rc)
    for i, name in enumerate(FIELDS[1:], 1):
        value = scalar(i)(cfg[name])
        rc = lt.dll.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), i, C.byref(value),
                                                         C.c_size_t(C.sizeof(value)))
        if rc:
            return None, dict(status="ConfigSet", field=name, rc=rc)
    actual = describe(lt.dll, algo)
    if cfg != actual:
        return None, dict(status="readback_mismatch", actual=actual)
    return algo, check(problem, algo)


def enumerate_variants(problem, dtype, rng):
    lt = problem.lt
    requested = 256
    ids = (C.c_int * requested)()
    count = C.c_int()
    checked(lt.dll.cublasLtMatmulAlgoGetIds, lt.handle, *types(dtype), requested, ids, C.byref(count))
    variants, catalog = [], []
    for ident in ids[:count.value]:
        algo, rc = init(lt, dtype, ident)
        entry = dict(id=ident, init_rc=rc)
        catalog.append(entry)
        if rc:
            continue
        base = describe(lt.dll, algo)
        tiles = capabilities(lt.dll, algo, 6) or [base["tile"]]
        stages = capabilities(lt.dll, algo, 13) or [base["stages"]]
        supports_split = capabilities(lt.dll, algo, 0)[0]
        mask = capabilities(lt.dll, algo, 1)[0]
        entry.update(tiles=tiles, stages=stages, split=supports_split, reduction_mask=mask)
        choices = [(1, 0)]
        if supports_split and mask & 2:
            choices.extend([(2, 2), (4, 2), (8, 2)])
        batch = [dict(base, tile=t, stages=s, split=num, reduction=red)
                 for t in tiles for s in stages for num, red in choices]
        rng.shuffle(batch)
        variants.append([base] + batch)
    # Cycle across algorithm IDs so large tile families cannot monopolize the search.
    ordered = (batch[j] for j in range(max(map(len, variants), default=0))
               for batch in variants if j < len(batch))
    return catalog, ordered


def heuristics(problem):
    # Keep the actual fresh top-1 call distinct from top-K.
    default = problem.recommend()
    pool = list(dict.fromkeys(default + problem.recommend(32) + problem.recommend(32, 0)))
    return default, [(describe(problem.lt.dll, Algo.from_buffer_copy(b)), b) for b in pool]


def collect_pool(p, peer, kind, prior, seed):
    rng = random.Random(seed)
    first, native = heuristics(p)
    _, foreign = heuristics(peer)
    records, valid = {}, {}
    priority = defaultdict(list)
    default = None

    def add(cfg, source):
        tag = signature(cfg)
        if tag not in records:
            algo, info = reconstruct(p, kind, cfg)
            records[tag] = dict(config=cfg, sources=[], **info)
            if info["status"] == "checked":
                valid[tag] = bytes(algo)
        if source not in records[tag]["sources"]:
            records[tag]["sources"].append(source)
        return tag

    for rank, (cfg, blob) in enumerate(native):
        tag = add(cfg, f"native:{rank}")
        if first and blob == first[0]:
            default = tag
            record = records[tag]
            # The actual library recommendation is the comparator even if the public
            # reconstruction has a different opaque representation on this stack.
            result = check(p, Algo.from_buffer_copy(blob))
            record.update(native_default=True, reconstructed_status=record["status"],
                          byte_exact_default=valid.get(tag) == blob, **result)
            if result["status"] == "checked":
                valid[tag] = blob
            priority["default"].append(tag)
    for name, cfg in prior:
        priority["prior"].append(add(cfg, "phase6:" + name))
    for rank, (cfg, _) in enumerate(foreign[:8]):
        priority["peer"].append(add(cfg, f"peer:{rank}"))
    catalog, variants = enumerate_variants(p, kind, rng)
    for index, cfg in enumerate(variants):
        if index >= 3072 or len(valid) >= 160:
            break
        add(cfg, "capabilities")

    # The primary contract permits FP32 intermediate split-K reduction. Keep the
    # native default as an additional comparator when it uses output-type reduction.
    eligible = [t for t in valid if t == default or strict(records[t]["config"])]
    selected = []
    for group, quota in (("default", 1), ("prior", 6), ("peer", 4)):
        added = 0
        for t in priority[group]:
            if t in eligible and t not in selected:
                selected.append(t)
                added += 1
                if added == quota:
                    break
    # Maximize minimum Hamming distance to selected public configurations, then
    # use proposal order to break ties (native heuristic rank precedes enumeration).
    fields = ("id", "tile", "stages", "split", "reduction", "swizzle", "custom", "inner", "cluster")
    vectors = {t: tuple(records[t]["config"][k] for k in fields) for t in eligible}
    distance = dict.fromkeys(eligible, len(fields))
    def update(tag):
        for other in distance:
            d = sum(a != b for a, b in zip(vectors[tag], vectors[other]))
            distance[other] = min(distance[other], d)
    for tag in selected:
        distance.pop(tag)
        update(tag)
    while distance:
        tag = max(distance, key=distance.get)
        del distance[tag]
        selected.append(tag)
        update(tag)
    return records, valid, selected, default, catalog


def strict(cfg):
    return cfg["split"] <= 1 or cfg["reduction"] == 2
