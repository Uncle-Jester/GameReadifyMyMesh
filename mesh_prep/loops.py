# A chord follows opposite edges across a strip of quads. Editing the whole strip preserves quad topology.
import math

import numpy as np


def edge_table(F):
    e = np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2)
    E, inv, count = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    return E, inv.reshape(-1, 4), count


def groups(pairs, n):
    root = np.arange(n)
    a, b = pairs[:, 0], pairs[:, 1]
    while True:
        low = np.minimum(root[a], root[b])
        new = root.copy()
        np.minimum.at(new, root[a], low)
        np.minimum.at(new, root[b], low)
        new = new[new]
        if np.array_equal(new, root):
            return root
        root = new


def chords(F):
    E, fe, count = edge_table(F)
    root = groups(np.vstack([fe[:, [0, 2]], fe[:, [1, 3]]]), len(E))
    return E, fe, count, np.unique(root, return_inverse=True)[1].ravel()


def vertex_normals(V, F):
    n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]])
    out = np.zeros_like(V)
    for k in range(4):
        np.add.at(out, F[:, k], n)
    return out/np.maximum(np.linalg.norm(out, axis=1), 1e-30)[:, None]


def area(V, F):
    return float(np.linalg.norm(np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]]), axis=1).sum()/2)


def valences(E, n):
    return np.bincount(E.ravel(), minlength=n)


def rims(E, count, n):
    out = np.zeros(n, bool)
    out[E[count == 1].ravel()] = True
    return out


def irregular(F):
    E, _, count = edge_table(F)
    val, rim = valences(E, F.max()+1), rims(E, count, F.max()+1)
    return int(np.count_nonzero((val != 4) & (val > 0) & ~rim))


def undouble(V, F, tags):
    # Two consecutive shared edges indicate a loose interior vertex.
    while True:
        E, _, count = edge_table(F)
        val, rim = valences(E, len(V)), rims(E, count, len(V))
        gone, dead, new = set(), set(), []
        for v in np.flatnonzero((val == 2) & ~rim):
            pair = np.flatnonzero((F == v).any(1))
            if len(pair) != 2 or gone & set(pair):
                continue
            a, b = (np.roll(F[i], -int(np.flatnonzero(F[i] == v)[0])) for i in pair)
            if a[2] == b[2]:
                continue
            quad = np.array([b[2], a[1], a[2], a[3]])
            gone |= set(pair)
            dead.add(v)
            new.append(quad)
        if not new or len(F)-len(new) < 6:
            break
        F = np.vstack([np.delete(F, list(gone), 0), new])
    live = np.unique(F)
    index = np.full(len(V), -1)
    index[live] = np.arange(len(live))
    return V[live], index[F], tags[live]


def collapse(V, F, tags, table, k):
    E, fe, count, chord = table
    rung = E[chord == k]
    root = groups(rung, len(V))
    used = np.unique(rung)
    size = np.bincount(root[used], minlength=len(V))
    if size.max() > 4:
        return None
    crossed = (chord[fe] == k).any(1)
    keep = root[F[~crossed]]
    if len(keep) < 6:
        return None
    s = np.sort(keep, 1)
    if (s[:, 1:] == s[:, :-1]).any():
        return None
    E2, _, count2 = edge_table(keep)
    if count2.max() > 2 or np.count_nonzero(count2 == 1) > np.count_nonzero(count == 1):
        return None
    before = len(np.unique(F))-len(E)+len(F)
    live = np.unique(keep)
    if len(live)-len(E2)+len(keep) != before:
        return None
    directed = np.stack([keep, np.roll(keep, -1, 1)], 2).reshape(-1, 2)
    if len(np.unique(directed[:, 0]*len(V)+directed[:, 1])) != len(directed):
        return None
    val, rim = valences(E2, len(V)), rims(E2, count2, len(V))
    old = valences(E, len(V))
    # Defects that were there before must not veto every edit.
    if (val[live][~rim[live]] < 3).any() or np.count_nonzero(val > 7) > np.count_nonzero(old > 7):
        return None
    # A tagged vertex keeps its place. Otherwise use the middle.
    best = np.zeros(len(V), int)
    np.maximum.at(best, root, tags)
    w = (tags == best[root]).astype(float)
    total = np.bincount(root, w, len(V))
    P = np.stack([np.bincount(root, w*V[:, i], len(V)) for i in range(3)], 1)/np.maximum(total, 1)[:, None]
    index = np.full(len(V), -1)
    index[live] = np.arange(len(live))
    return P[live], index[keep], best[live]


def split(V, F, tags, table, ks):
    E, fe, _, chord = table
    cut = np.isin(chord, ks)
    ids = np.full(len(E), -1)
    ids[cut] = len(V)+np.arange(cut.sum())
    pair = E[cut]
    V2 = [V, V[pair].mean(1)]
    T2 = [tags, np.where((tags[pair] > 0).all(1), 1, 0)]
    m = ids[fe]
    a, b = m[:, 0] >= 0, m[:, 1] >= 0
    none, A, B, both = ~a & ~b, a & ~b, b & ~a, a & b
    out = [F[none]]
    f, x = F[A], m[A]
    out += [np.stack([f[:, 0], x[:, 0], x[:, 2], f[:, 3]], 1), np.stack([x[:, 0], f[:, 1], f[:, 2], x[:, 2]], 1)]
    f, x = F[B], m[B]
    out += [np.stack([f[:, 0], f[:, 1], x[:, 1], x[:, 3]], 1), np.stack([x[:, 3], x[:, 1], f[:, 2], f[:, 3]], 1)]
    f, x = F[both], m[both]
    c = len(V)+cut.sum()+np.arange(len(f))
    V2.append(V[f].mean(1))
    T2.append(np.zeros(len(f), int))
    out += [np.stack([f[:, i], x[:, i], c, x[:, i-1]], 1) for i in range(4)]
    return np.vstack(V2), np.vstack(out), np.concatenate(T2)


def bends(V, F, E, fe):
    n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    order = np.argsort(fe.ravel(), kind="stable")
    ids, face = fe.ravel()[order], order//4
    same = np.flatnonzero(ids[1:] == ids[:-1])
    angle = np.zeros(len(E))
    angle[ids[same]] = np.arccos(np.clip((n[face[same]]*n[face[same+1]]).sum(1), -1, 1))
    out = np.zeros(len(V))
    for k in range(2):
        np.maximum.at(out, E[:, k], angle)
    return out


def relax(V, F, tags, project, rounds=2, amount=.5):
    E, fe, count = edge_table(F)
    val = np.maximum(valences(E, len(V)), 1)
    free = (tags == 0) & ~rims(E, count, len(V))
    # Vertices on rounded edges and corners must not slide off them.
    amount = amount*np.exp(-(bends(V, F, E, fe)/math.radians(20))**2)[:, None]
    for _ in range(rounds):
        s = np.zeros_like(V)
        np.add.at(s, E[:, 0], V[E[:, 1]])
        np.add.at(s, E[:, 1], V[E[:, 0]])
        P = V+(s/val[:, None]-V)*amount
        V = np.where(free[:, None], project(P), V)
    return V


def figures(V, F, tags, table):
    E, fe, _, chord = table
    n = chord.max()+1
    d = V[E[:, 1]]-V[E[:, 0]]
    length = np.linalg.norm(d, axis=1)
    rungs = np.bincount(chord, minlength=n)
    width = np.bincount(chord, length, n)/rungs
    faces = np.bincount(chord[fe[:, 0]], minlength=n)+np.bincount(chord[fe[:, 1]], minlength=n)
    N = vertex_normals(V, F)
    turn = np.sqrt(np.maximum(0, 2-2*(N[E[:, 0]]*N[E[:, 1]]).sum(1)))
    # Dropping a strip that bends flattens the shape. A strip between two feature lines is a detail.
    held = (tags[E[:, 0]] > 0) & (tags[E[:, 1]] > 0)
    cost = np.bincount(chord, length*(1+3*turn+4*held), n)/rungs
    return width, faces, cost


def adapt(V, F, target, project, tags=None, log=None, limit=4000):
    V, F = np.asarray(V, float), np.asarray(F, int)
    tags = np.zeros(len(V), int) if tags is None else np.asarray(tags, int)
    start = dict(faces=len(F), irregular=irregular(F))
    V, F, tags = undouble(V, F, tags)
    removed = added = 0

    def drop(V, F, tags, allowed, order):
        table = chords(F)
        width, faces, cost = figures(V, F, tags, table)
        for k in order(width, faces, cost):
            if not allowed(width[k], faces[k], cost[k]):
                continue
            new = collapse(V, F, tags, table, k)
            if new is not None:
                return new
        return None

    def even(V, F, tags, h):
        nonlocal removed
        for _ in range(limit):
            new = drop(V, F, tags, lambda w, f, c: c < .3*h, lambda w, f, c: np.argsort(c))
            if new is None:
                break
            V, F, tags = new
            removed += 1
            if removed % 4 == 0:
                V = relax(V, F, tags, project, 1)
        return V, F, tags

    size = math.sqrt(area(V, F)/target)
    # Long strips first: a layout with few rings and many segments has the right flow at the wrong density.
    for _ in range(6):
        table = chords(F)
        width, faces, _ = figures(V, F, tags, table)
        wide = np.flatnonzero((width > 1.6*size) & (faces < 3*target))
        if not len(wide) or len(F)+faces[wide].sum() > 12*max(target, start["faces"]):
            break
        V, F, tags = split(V, F, tags, table, wide)
        added += len(wide)
        V = relax(V, F, tags, project, 2)
    V, F, tags = even(V, F, tags, size)
    while len(F) > target:
        over = len(F)-target
        new = drop(V, F, tags, lambda w, f, c: f < 2*over, lambda w, f, c: np.argsort(c))
        if new is None:
            break
        V, F, tags = new
        removed += 1
        if removed % 4 == 0:
            V = relax(V, F, tags, project, 1)
    stuck = len(F) > target*1.15
    while len(F) < target:
        table = chords(F)
        width, faces, _ = figures(V, F, tags, table)
        room = (target-len(F))*1.5
        ok = [k for k in np.argsort(-width) if faces[k] <= room]
        if not ok:
            break
        pick, total = [], 0
        for k in ok[:max(1, len(ok)//6)]:
            if width[k] < width[ok[0]]*.8 or total+faces[k] > max(room*.5, faces[ok[0]]):
                break
            pick.append(k)
            total += faces[k]
        V, F, tags = split(V, F, tags, table, pick or ok[:1])
        added += len(pick) or 1
        V = relax(V, F, tags, project, 1)
    V = relax(V, F, tags, project, 2)
    return V, F, tags, dict(before=start, faces=len(F), irregular=irregular(F), removed=removed, added=added, stuck=stuck)
