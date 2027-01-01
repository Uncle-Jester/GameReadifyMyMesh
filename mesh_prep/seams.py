# Cut regions into discs first. Merge only across a single arc to preserve disc topology.
import heapq
import math

import numpy as np


class Layout:
    def __init__(self, verts, faces, votes=None, limit=250., hard=(30., 60.)):
        self.v = np.asarray(verts, float)
        self.faces = [list(map(int, f)) for f in faces]
        self.limit = math.radians(limit)
        self.index, self.ends, self.ef, self.fe = {}, [], [], []
        for f, face in enumerate(self.faces):
            row = []
            for a, b in zip(face, face[1:]+face[:1]):
                k = (a, b) if a < b else (b, a)
                e = self.index.get(k)
                if e is None:
                    e = self.index[k] = len(self.ends)
                    self.ends.append(k)
                    self.ef.append([])
                self.ef[e].append(f)
                row.append(e)
            self.fe.append(row)
        self.ve = [[] for _ in self.v]
        for e, (a, b) in enumerate(self.ends):
            self.ve[a].append(e)
            self.ve[b].append(e)
        ends = np.array(self.ends)
        self.length = np.linalg.norm(self.v[ends[:, 0]]-self.v[ends[:, 1]], axis=1)
        self.normal, self.area = np.zeros((len(self.faces), 3)), np.zeros(len(self.faces))
        defect = np.full(len(self.v), 2*math.pi)
        for f, face in enumerate(self.faces):
            p = self.v[face]
            n = np.cross(p-p[0], np.roll(p, -1, 0)-p[0]).sum(0)
            size = np.linalg.norm(n)
            self.area[f], self.normal[f] = size/2, n/max(size, 1e-30)
            a, b = np.roll(p, 1, 0)-p, np.roll(p, -1, 0)-p
            c = (a*b).sum(1)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-30)
            for i, x in zip(face, np.arccos(np.clip(c, -1, 1))):
                defect[i] -= x
        self.fixed = {e for e, f in enumerate(self.ef) if len(f) != 2}
        self.curve = np.abs(defect)
        for e in self.fixed:
            self.curve[list(self.ends[e])] = 0
        self.want = np.zeros(len(self.ends))
        for e, f in enumerate(self.ef):
            if len(f) == 2:
                bend = math.degrees(math.acos(max(-1, min(1, float(self.normal[f[0]]@self.normal[f[1]])))))
                self.want[e] = min(1, max(0, (bend-hard[0])/(hard[1]-hard[0])))
        self.voted = np.zeros(len(self.ends))
        for pair, p in (votes or {}).items():
            e = self.index.get(tuple(sorted(pair)))
            if e is not None:
                self.voted[e] = p
        self.sharp = self.want
        self.quads = sum(len(f) == 4 for f in self.faces) > .9*len(self.faces)
        # Rounded bevels bend over several edges. They attract seams but do not force one.
        reach = .02*float(np.linalg.norm(np.ptp(self.v, axis=0)))
        self.want = np.maximum(self.sharp, [.75*self.bevel(e, reach, hard) for e in range(len(self.ends))])
        self.base = self.want.copy()
        # A vote also attracts the parallel edges next to it.
        near = .75*self.voted
        for _ in range(3 if self.quads else 0):
            grown = near.copy()
            for face in self.fe:
                if len(face) == 4:
                    for i in range(4):
                        grown[face[i]] = max(grown[face[i]], .8*near[face[i-2]])
            near = grown
        self.want = np.maximum(self.want, near)

    def bevel(self, e, reach, hard):
        if len(self.ef[e]) != 2:
            return 0.
        sides = []
        for f in self.ef[e]:
            x, walked = e, 0.
            while True:
                row = self.fe[f]
                if len(row) != 4:
                    break
                k = row.index(x)
                walked += (self.length[row[k-1]]+self.length[row[(k+1) % 4]])/2
                y = row[(k+2) % 4]
                if walked >= reach or len(self.ef[y]) != 2:
                    break
                f, x = self.ef[y][0] if self.ef[y][1] == f else self.ef[y][1], y
            sides.append(self.normal[f])
        turn = math.degrees(math.acos(max(-1, min(1, float(sides[0]@sides[1])))))
        return min(1, max(0, (turn-hard[0])/(hard[1]-hard[0])))

    def straight(self, e, v):
        if len(self.ve[v]) != 4 or any(len(self.ef[x]) != 2 for x in self.ve[v]):
            return None
        near = set(self.ef[e])
        out = [x for x in self.ve[v] if x != e and not near & set(self.ef[x])]
        return out[0] if len(out) == 1 else None

    def irregular(self, v):
        return len(self.ve[v]) != 4 and not any(e in self.fixed for e in self.ve[v])

    def runs(self, shortest=4):
        voted = {e for e in range(len(self.ends)) if self.voted[e] >= .5}
        if not self.quads:
            return voted, []
        keep, heads, seen = set(), [], set()
        for e in sorted(voted):
            if e in seen:
                continue
            chain, tips = [e], []
            for v in self.ends[e]:
                x = e
                while True:
                    y = self.straight(x, v)
                    if y not in voted or y in chain:
                        tips.append((x, v))
                        break
                    chain.append(y)
                    a, b = self.ends[y]
                    x, v = y, b if v == a else a
            seen.update(chain)
            if len(chain) >= shortest:
                keep.update(chain)
                heads += tips
        return keep, heads

    def flow_lines(self, cut, tips=()):
        seen = {v for e in cut for v in self.ends[e]}
        heads = []
        for e, v in tips:
            nxt = self.straight(e, v)
            if nxt is not None and nxt not in cut:
                heads.append((nxt, v))
        for v in range(len(self.v)):
            if self.ve[v] and self.irregular(v):
                seen.add(v)
                heads += [(e, v) for e in self.ve[v]]
        while heads:
            later = []
            for e, v in heads:
                if e in cut:
                    continue
                a, b = self.ends[e]
                far = b if v == a else a
                cut.add(e)
                if far in seen:
                    continue
                seen.add(far)
                nxt = self.straight(e, far)
                if nxt is not None:
                    later.append((nxt, far))
            heads = later

    def regions(self, cut, faces=None):
        todo = range(len(self.faces)) if faces is None else faces
        allowed = None if faces is None else set(faces)
        label, out = {}, []
        for f in todo:
            if f in label:
                continue
            label[f] = len(out)
            stack, group = [f], []
            while stack:
                g = stack.pop()
                group.append(g)
                for e in self.fe[g]:
                    if e in cut:
                        continue
                    for h in self.ef[e]:
                        if h not in label and (allowed is None or h in allowed):
                            label[h] = len(out)
                            stack.append(h)
            out.append(group)
        return label, out

    def shape(self, group, cut):
        # A disc has zero flaw. Holes, handles and closed shells increase it.
        parent = {}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        inside = set(group)
        for f in group:
            for v in self.faces[f]:
                parent[f, v] = (f, v)
        inner = outer = 0
        rim = set()
        for f in group:
            for e in self.fe[f]:
                if e in cut or len(self.ef[e]) != 2:
                    outer += 1
                    rim.update(self.ends[e])
                    continue
                a, b = self.ef[e]
                if f == a and b in inside:
                    inner += 1
                    for v in self.ends[e]:
                        x, y = find((a, v)), find((b, v))
                        if x != y:
                            parent[x] = y
        chi = sum(find(x) == x for x in parent)-inner-outer+len(group)
        curve = sum(self.curve[v] for v in {v for f in group for v in self.faces[f]}-rim)
        return (1-chi)+(0 if outer else 2), float(curve)

    def chains(self, group, cut):
        stop = {v for e in cut for v in self.ends[e]}
        seen, out = set(), []
        for f in group:
            for e in self.fe[f]:
                if e in cut or e in seen or len(self.ef[e]) != 2:
                    continue
                chain, ok = [e], True
                for v in self.ends[e]:
                    x = e
                    while v not in stop:
                        x = self.straight(x, v)
                        if x is None or x in cut:
                            ok = False
                            break
                        if x in chain:
                            break
                        chain.append(x)
                        a, b = self.ends[x]
                        v = b if v == a else a
                    if not ok:
                        break
                seen.update(chain)
                if ok:
                    out.append((sum(self.length[x]*(1.4-self.want[x]) for x in chain), chain))
        out.sort(key=lambda x: x[0])
        return [c for _, c in out]

    def tree_cut(self, group, cut):
        parent = {f: f for f in group}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        left = []
        inner = {e for f in group for e in self.fe[f] if e not in cut and len(self.ef[e]) == 2}
        for e in sorted(inner, key=lambda e: (self.want[e], -self.length[e])):
            a, b = map(find, self.ef[e])
            if a != b:
                parent[a] = b
            else:
                left.append(e)
        left, base = set(left), {v for e in cut for v in self.ends[e]}
        full = set(left)
        degree = {}
        for e in left:
            for v in self.ends[e]:
                degree[v] = degree.get(v, 0)+1
        queue = [v for v, d in degree.items() if d == 1 and v not in base]
        while queue:
            v = queue.pop()
            e = next((e for e in self.ve[v] if e in left), None)
            if e is None or degree[v] != 1:
                continue
            left.discard(e)
            for w in self.ends[e]:
                degree[w] -= 1
                if degree[w] == 1 and w not in base:
                    queue.append(w)
        return left or self.slit(full)

    def slit(self, allowed):
        start = self.ends[next(iter(allowed))][0]
        for _ in range(2):
            dist, prev, heap = {start: 0.}, {}, [(0., start)]
            while heap:
                d, v = heapq.heappop(heap)
                if d > dist[v]:
                    continue
                for e in self.ve[v]:
                    if e in allowed:
                        a, b = self.ends[e]
                        w = b if v == a else a
                        if d+self.length[e] < dist.get(w, 1e30):
                            dist[w], prev[w] = d+self.length[e], (v, e)
                            heapq.heappush(heap, (dist[w], w))
            start = max(dist, key=dist.get)
        path, v = set(), start
        while v in prev:
            v, e = prev[v]
            path.add(e)
        return path

    def halve(self, group, cut):
        inside = set(group)

        def grow(starts):
            owner, queue = {f: i for i, f in enumerate(starts)}, list(starts)
            for f in queue:
                for e in self.fe[f]:
                    if e not in cut:
                        for g in self.ef[e]:
                            if g in inside and g not in owner:
                                owner[g] = owner[f]
                                queue.append(g)
            return owner, queue[-1]
        a = grow([group[0]])[1]
        b = grow([a])[1]
        owner = grow([a, b])[0]
        return {e for f in group for e in self.fe[f] if e not in cut and len(self.ef[e]) == 2
                and len({owner.get(g) for g in self.ef[e]}) == 2}

    def make_discs(self, cut):
        queue = self.regions(cut)[1]
        for _ in range(4*len(self.faces)):
            if not queue:
                return
            group = queue.pop()
            flaw, curve = self.shape(group, cut)
            if flaw <= 0 and (curve <= self.limit or len(group) < 4):
                continue
            pool = self.chains(group, cut)
            best = None
            if flaw > 0:
                pick = pool[:16]
            else:
                pick = pool[::max(1, len(pool)//24)]
            for chain in pick:
                trial = cut | set(chain)
                parts = [self.shape(g, trial) for g in self.regions(trial, group)[1]]
                value = sum(max(0, p[0]) for p in parts)
                if flaw > 0:
                    rank = (value, sum(self.length[x]*(1.4-self.want[x]) for x in chain))
                    good = value < flaw
                else:
                    top = max(p[1] for p in parts)
                    rank, good = (value, top), top < curve*.9 and value == 0
                if good and (best is None or rank < best[0]):
                    best = rank, set(chain)
            extra = best[1] if best else (self.tree_cut(group, cut) if flaw > 0 else self.halve(group, cut))
            if not extra-cut:
                continue
            cut |= extra
            queue += self.regions(cut, group)[1]

    def arcs(self, cut):
        degree = {}
        for e in cut:
            for v in self.ends[e]:
                degree.setdefault(v, []).append(e)
        seen, out = set(), []

        def walk(e, v):
            arc, start = [e], v
            seen.add(e)
            while True:
                a, b = self.ends[arc[-1]]
                v = b if v == a else a
                nxt = [x for x in degree[v] if x not in seen]
                if len(degree[v]) != 2 or not nxt or (arc[-1] in self.fixed) != (nxt[0] in self.fixed):
                    return arc, start, v
                arc.append(nxt[0])
                seen.add(nxt[0])
        for v, es in degree.items():
            if len(es) != 2:
                out += [walk(e, v) for e in es if e not in seen]
        out += [walk(e, self.ends[e][0]) for e in cut if e not in seen]
        return out, degree

    def reach(self, v, steps, stop, avoid):
        paths, seen = [(v, [])], {v}
        for _ in range(steps):
            later = []
            for x, path in paths:
                for e in self.ve[x]:
                    y = self.ends[e][1] if self.ends[e][0] == x else self.ends[e][0]
                    if y in seen or y in avoid:
                        continue
                    if y in stop:
                        return path+[e]
                    seen.add(y)
                    later.append((y, path+[e]))
            paths = later
        return None

    def shadows(self, arc, cut):
        own = {v for e in arc for v in self.ends[e]}
        other = {v for e in cut-set(arc) for v in self.ends[e]}-own
        inner = sorted(own)
        return sum(self.reach(v, 2, other, own) is not None for v in inner) > .7*len(inner)

    def bridge(self, cut):
        arcs, degree = self.arcs(cut)
        total = self.area.sum()
        for arc, a, b in arcs:
            for tip in (a, b):
                if len(degree[tip]) != 1 or arc[0] in self.fixed:
                    continue
                own = {v for e in arc for v in self.ends[e]}
                path = self.reach(tip, 3, {v for e in cut for v in self.ends[e]}-own, own-{tip})
                if not path:
                    continue
                trial = cut | set(path)
                group = next(g for g in self.regions(cut)[1] if self.ef[arc[0]][0] in g)
                parts = self.regions(trial, group)[1]
                if len(parts) == 2 and min(self.area[x].sum() for x in parts) > .01*total \
                        and all(self.shape(x, trial)[0] == 0 for x in parts):
                    cut |= set(path)

    def simplify(self, cut):
        label, groups = self.regions(cut)
        curve = {i: self.shape(g, cut)[1] for i, g in enumerate(groups)}
        area = {i: float(self.area[g].sum()) for i, g in enumerate(groups)}
        total = sum(area.values())
        thin = 3*float(np.median(self.length))
        face = np.array([label[f] for f in range(len(self.faces))])
        while True:
            arcs, degree = self.arcs(cut)
            edge = {}
            for arc, _, _ in arcs:
                n = float(self.length[arc].sum())
                for r in {int(face[f]) for f in self.ef[arc[0]]}:
                    edge[r] = edge.get(r, 0)+n
            best = None
            for arc, a, b in arcs:
                if arc[0] in self.fixed:
                    continue
                r, s = (int(face[f]) for f in self.ef[arc[0]])
                loose = [v for v in (a, b) if len(degree[v]) == 1]
                if r == s and not loose:
                    continue
                inner = {v for e in arc for v in self.ends[e]}-{a, b} | set(loose)
                if a == b and len(degree[a]) == 2:
                    inner.add(a)
                k = curve[r]+(curve[s] if r != s else 0)+float(self.curve[list(inner)].sum())
                size = self.length[arc]
                n = float(size.sum())
                want = float((self.want[arc]*size).sum()/max(n, 1e-30))
                if loose:
                    # Short stubs are clutter. A long voted cut may end inside an island.
                    want *= min(1., 2*n/math.sqrt(area[r]))
                    if self.shadows(arc, cut):
                        want = 0.
                # Strips between two parallel seams on one ridge are clutter as well.
                bare = float((self.sharp[arc]*size).sum()/max(n, 1e-30))
                small = r != s and (min(area[r], area[s]) < total*.004
                                    or (bare < .5 and min(2*area[x]/edge[x] for x in (r, s)) < thin))
                if k > self.limit*(1.3 if small else 1) or (want > .55 and not small):
                    continue
                share = n/max(min(edge[r], edge[s]), 1e-30)
                rank = 2*want+.4*k/self.limit-1.2*share-(1 if small else 0)
                if best is None or rank < best[0]:
                    best = rank, arc, r, s, k
            if best is None:
                return face
            _, arc, r, s, k = best
            cut.difference_update(arc)
            curve[r] = k
            if r != s:
                area[r] += area.pop(s)
                curve.pop(s)
                face[face == s] = r

    def folded(self, cut, doubled, texels):
        label, groups = self.regions(cut)
        inside = {}
        for (f, g), n in doubled.items():
            if label[f] == label[g] and f != g:
                inside.setdefault(label[f], {})[f, g] = n
        return [pairs for i, pairs in inside.items()
                if len(pairs) >= 6 and sum(pairs.values()) > .004*sum(texels.get(f, 0) for f in groups[i])]

    def split(self, cut, collisions):
        for pairs in collisions:
            label, groups = self.regions(cut)
            group = groups[label[next(iter(pairs))[0]]]
            whole, hits, best = self.area[group].sum(), sum(pairs.values()), None
            pool = self.chains(group, cut) if len(group) > 3 else []
            for chain in pool[::max(1, len(pool)//60)]:
                trial = cut | set(chain)
                side, parts = self.regions(trial, group)
                if len(parts) != 2 or any(self.shape(x, trial)[0] > 0 for x in parts):
                    continue
                n = self.length[chain]
                apart = sum(k for (f, g), k in pairs.items() if side[f] != side[g])/hits
                rank = (.3*max(self.area[x].sum() for x in parts)/whole-1.5*apart
                        -.4*float((n*self.want[chain]).sum()/n.sum()))
                if best is None or rank < best[0]:
                    best = rank, set(chain)
            cut |= best[1] if best else self.halve(group, cut)
        self.make_discs(cut)
        return self.report(cut)

    def solve(self):
        cut = set(self.fixed) | {e for e in range(len(self.ends)) if self.sharp[e] > .5}
        keep, tips = self.runs()
        cut |= keep
        self.flow_lines(cut, tips)
        self.make_discs(cut)
        self.simplify(cut)
        self.bridge(cut)
        return self.report(cut)

    def report(self, cut):
        _, groups = self.regions(cut)
        shapes = [self.shape(g, cut) for g in groups]
        voted = {e for e in range(len(self.ends)) if self.voted[e] >= .5}
        return cut, dict(islands=len(groups), selected=len(cut), not_discs=sum(s[0] != 0 for s in shapes),
                         max_island_curvature_deg=math.degrees(max(s[1] for s in shapes)),
                         neural_edges=len(voted), neural_kept=self.followed(voted, cut))

    def followed(self, voted, cut):
        on = {v for e in cut for v in self.ends[e]}
        near = on | {w for v in on for e in self.ve[v] for w in self.ends[e]}
        return sum(all(v in near for v in self.ends[e]) for e in voted)

    def pairs(self, cut):
        return [self.ends[e] for e in sorted(cut)]


def central_draw(draws):
    # Averaging incompatible cuts can produce a disconnected layout.
    if len(draws) < 3:
        return max(draws, key=lambda d: d.sum())
    both = draws.astype(float)@draws.T
    size = draws.sum(1)
    overlap = both/np.maximum(size[:, None]+size[None]-both, 1)
    return draws[int((overlap.sum(1)-1).argmax())]


def chance_votes(pairs, chance, cutoff):
    if not (chance >= cutoff).any():
        return {}
    # Layout treats .5 and above as a seam, so everything below the cutoff must stay under it.
    vote = np.where(chance >= cutoff, 1., .499*chance/cutoff)
    return {tuple(sorted(map(int, e))): float(x) for e, x in zip(pairs, vote)}


def transfer(votes, verts, layout):
    v = layout.v
    picked = [e for e, p in votes.items() if p >= .25]
    if not picked:
        return {}
    near = {}
    for i in {i for e in picked for i in e}:
        near[i] = int(((v-verts[i])**2).sum(1).argmin())
    out = {}
    for a, b in picked:
        p, q = near[a], near[b]
        d = verts[b]-verts[a]
        n = max(float(np.linalg.norm(d)), 1e-30)
        dist, prev, heap = {p: 0.}, {}, [(0., p)]
        while heap:
            c, i = heapq.heappop(heap)
            if i == q:
                break
            if c > dist[i]:
                continue
            for e in layout.ve[i]:
                x, y = layout.ends[e]
                j = y if i == x else x
                w = v[j]-verts[a]
                off = float(np.linalg.norm(w-d*min(1, max(0, (w@d)/n**2))))
                if off > n:
                    continue
                nd = c+layout.length[e]*(1+4*off/n)
                if nd < dist.get(j, 1e30):
                    dist[j], prev[j] = nd, (i, e)
                    heapq.heappush(heap, (nd, j))
        while q in prev:
            q, e = prev[q]
            out[layout.ends[e]] = max(out.get(layout.ends[e], 0), votes[a, b])
    return out
