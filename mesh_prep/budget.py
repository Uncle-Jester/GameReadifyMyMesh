# Distances and errors use metres. Screen diameters use pixels.
import math
import random

TIERS = {
    "1": ("Very simple", 64, .40, 1.5, 1.15),
    "2": ("Simple", 48, .45, 1.5, .95),
    "3": ("Standard", 32, .50, 1., .75),
    "4": ("Detailed", 24, .60, .75, .55),
    "5": ("Intricate", 16, .65, .5, .4),
}


def voxel(a, p):
    lengths = [x for x in a["dimensions_m"] if x > 0]
    char = math.sqrt(a["area_m2"] / a["triangles"])
    # Bound sensitivity to tiny edges and sample even sparse, thin solids.
    edge = max(char * .25, min(a["edge_p10_m"], a["edge_median_m"]))
    guess = min(math.sqrt(edge * char), max(lengths)/48, min(lengths)/6) * p.factor
    requested = p.override_m or guess
    size = max(requested, p.minimum_m)
    def cells(step):
        return math.prod(math.ceil(x/step)+4 for x in a["dimensions_m"])
    if cells(size) > p.max_cells:
        lo, hi = size, max(lengths)
        for _ in range(40):
            mid = (lo + hi)/2
            if cells(mid) > p.max_cells:
                lo = mid
            else:
                hi = mid
        size = hi
    return dict(characteristic_m=char, requested_m=requested, size_m=size,
                limited=size > requested, estimated_cells=cells(size))


def focal(p):
    return p.height / (2 * math.tan(math.radians(p.fov)/2))


def density(n, p):
    return math.sqrt(n * p.visible * p.area_px / p.coverage)


def plan(a, p):
    if p.far_m <= p.near_m:
        raise ValueError("Far distance must exceed near distance")
    f = focal(p)
    scale = f * a["diameter_m"]
    budget = max(1, round(p.coverage * (scale/p.near_m)**2 / (p.visible*p.area_px)))
    base = a["triangles"]
    counts = [base]
    for i in range(1, p.levels):
        n = max(p.floor_tris, round(base * p.ratio**i))
        if n >= counts[-1]*.98 or scale/density(counts[-1], p) > p.far_m:
            break
        counts.append(n)
    return dict(focal_px=f, budget=budget, advisory_target=p.manual_tris or budget,
                proposed=counts, variation_factor=1+random.Random(p.seed).uniform(-p.variation,p.variation))


def tolerance(p):
    return p.error_px*p.near_m/focal(p)


def quad_target(a, p, probe=None):
    cap = max(p.min_quads, plan(a, p)["budget"]//2)
    if p.density == "MANUAL":
        return p.quads
    if p.density == "BUDGET":
        return min(cap, p.max_quads)
    if probe is None:
        return max(p.min_quads, min(800, cap, p.max_quads))
    # Error of a fitted surface falls with 1/quads. Noise near hard edges must not run away.
    want = probe["faces"]*min(12., max(.15, probe["p99_m"]/tolerance(p)))
    return int(max(p.min_quads, min(want, cap, p.max_quads)))


def thresholds(rows, diameter, p, multiplier):
    prev = float(p.height)
    for i, row in enumerate(rows):
        if i:
            raw = density(rows[i-1]["triangles"], p)
            limit = p.error_px * diameter / row["max_m"] if row["max_m"] > 0 else None
            px = min(raw*multiplier, prev*.999)
            if limit is not None:
                px = min(px, limit)
            row.update(density_px=raw, error_limit_px=limit,
                       error_conflict=limit is not None and limit < raw*.8)
        else:
            px = prev
        # LOD0 starts at the camera. Its 1.0 value is the engine convention.
        row.update(index=i, retained_pct=100*row["triangles"]/rows[0]["triangles"],
                   entry_m=focal(p)*diameter/px if i else 0., screen_size=px/p.height,
                   diameter_px=px, projected_error_px=row["max_m"]*px/diameter)
        prev = px


HEADERS = ("LOD", "Tris", "% LOD0", "Entry m", "Screen size", "Error px")


def values(r):
    size = r["screen_size"]
    return (str(r["index"]), str(r["triangles"]), f'{r["retained_pct"]:.2f}',
            f'{r["entry_m"]:.2f}', f"{size:.9f}" if size >= 1e-6 else f"{size:.9e}",
            f'{r["projected_error_px"]:.4f}')


def clipboard(rows):
    return "\n".join("\t".join(line) for line in [HEADERS, *map(values,rows)])
