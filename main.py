#!/usr/bin/env python3
"""Exact 15-puzzle solver: A* over additive (disjoint) pattern databases.

Eight stored pattern tables (five tiles each, blank tracked) are read
through board symmetries to give twelve admissible bounds ("readings").
Each reading partitions the 15 tiles into three groups of five; its bound
is the Manhattan total plus twice the sum of the three group entries,
where a group entry is (pdb_value - manhattan_of_group) // 2 capped at 2.
Every slide moves exactly one tile, counted exactly once in a partition,
so a reading never overshoots the true optimum; the maximum of the twelve
readings is likewise admissible and consistent, so A* returns a proven
minimum.  A group whose tiles are the symmetry image of a stored group
reuses that stored table with positions mapped through the symmetry: the
abstract problem is isomorphic, so the entry is identical.

table.txt holds the eight group tables as ONE long line of text: entries
in lexicographic rank order of the six abstract positions (five group
tiles, then the blank), packed two bits per entry, the eight tables
concatenated, LZMA-compressed and base64-encoded.  Only the group
containing the moved tile can change entry when a tile slides (the other
groups see a zero-cost blank move, which cannot change their value), and
evaluation is lazy: a child is first scored by its parent's maximal
reading and fully evaluated only at the front of the queue, re-entering
the matching bucket if the full bound raises its f.  Entry values are
memoised per group across boards; the cache never affects results.

Input/output follow the bounty rules: read the single /input/<id>.in file
(1-14 boards back to back, 4 lines of 4 ints each) and write one answer
per line to /output/<id>.out.  With no /input file (local sample check)
it falls back to stdin/stdout.
"""
import os
import sys

# Neighbour cells of each cell, row-major 0..15.
NB = (
    (1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
    (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
    (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
    (8, 13), (9, 12, 14), (10, 13, 15), (11, 14),
)
# Board symmetries (dihedral group) as cell permutations:
# 0 identity, 1 flip columns, 2 flip rows, 3 rotate 180, 4 transpose,
# 5 rotate 90, 6 rotate 270, 7 anti-transpose.
SIG = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12),
    (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3),
    (15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
    (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15),
    (3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12),
    (12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3),
    (15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0),
)
# MD[tile * 16 + cell] = Manhattan distance of tile from its home cell.
MD = tuple(
    abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4) if t else 0
    for t in range(16) for c in range(16)
)
# MDDELTA[(tile << 8) | (blank << 4) | nb]: change in Manhattan total when
# tile slides from nb into blank.
MDDELTA = tuple(
    MD[t * 16 + blank] - MD[t * 16 + nb]
    for t in range(16) for blank in range(16) for nb in range(16)
)
LOW = tuple((1 << x) - 1 for x in range(16))
SH = (6, 4, 2, 0)  # 2-bit field shift by rank & 3

# The twelve readings.  Each group is (tiles in table order, stored table
# index, symmetry index): entry lookup maps each tile position and the
# blank through SIG[symmetry] before ranking into the stored table.
# Stored tables are the groups (1,2,3,4,8), (5,6,7,11,12),
# (9,10,13,14,15), (1,2,5,6,10), (3,4,7,8,12), (9,11,13,14,15),
# (11,12,13,14,15) and (10,11,13,14,15); see tools/make_table.py.
READINGS = (
    (((1, 2, 3, 4, 8), 0, 0), ((5, 6, 7, 11, 12), 1, 0),
     ((9, 10, 13, 14, 15), 2, 0)),
    (((4, 3, 2, 1, 5), 0, 1), ((8, 7, 6, 10, 9), 1, 1),
     ((11, 12, 13, 14, 15), 6, 0)),
    (((1, 5, 9, 13, 14), 0, 4), ((2, 6, 10, 11, 15), 1, 4),
     ((3, 7, 4, 8, 12), 2, 4)),
    (((13, 9, 5, 1, 2), 0, 5), ((14, 10, 6, 7, 3), 1, 5),
     ((11, 15, 4, 8, 12), 6, 4)),
    (((9, 10, 13, 14, 15), 2, 0), ((5, 6, 1, 2, 3), 2, 2),
     ((7, 11, 4, 8, 12), 7, 4)),
    (((9, 10, 13, 14, 15), 2, 0), ((1, 5, 2, 6, 7), 3, 4),
     ((3, 11, 4, 8, 12), 5, 4)),
    (((8, 7, 4, 3, 2), 2, 3), ((11, 12, 13, 14, 15), 6, 0),
     ((6, 10, 1, 5, 9), 7, 6)),
    (((3, 7, 4, 8, 12), 2, 4), ((2, 6, 1, 5, 9), 2, 6),
     ((10, 11, 13, 14, 15), 7, 0)),
    (((3, 7, 4, 8, 12), 2, 4), ((1, 2, 5, 6, 10), 3, 0),
     ((9, 11, 13, 14, 15), 5, 0)),
    (((14, 10, 13, 9, 5), 2, 7), ((11, 15, 4, 8, 12), 6, 4),
     ((6, 7, 1, 2, 3), 7, 2)),
    (((13, 14, 9, 10, 6), 3, 2), ((5, 7, 1, 2, 3), 5, 2),
     ((11, 15, 4, 8, 12), 6, 4)),
    (((4, 8, 3, 7, 6), 3, 6), ((2, 10, 1, 5, 9), 5, 6),
     ((11, 12, 13, 14, 15), 6, 0)),
)
R = len(READINGS)

# Flat per-group data, group id = reading * 3 + group index.  GTAB is
# filled by load_tables(); GCACHE memoises entry by (group tile positions
# packed in pospack, blank).
GTILES = []
GSIG = []
GMASK = []
GCACHE = []
TGID = []  # TGID[reading][tile] = group id containing tile
for _groups in READINGS:
    _tg = [0] * 16
    for _tiles, _label, _si in _groups:
        GTILES.append(_tiles)
        GSIG.append(SIG[_si])
        _mask = 0
        for _t in _tiles:
            _mask |= 15 << (4 * _t)
            _tg[_t] = len(GTILES) - 1
        GMASK.append(_mask)
        GCACHE.append({})
    TGID.append(tuple(_tg))
GTILES = tuple(GTILES)
GSIG = tuple(GSIG)
GMASK = tuple(GMASK)
TGID = tuple(TGID)
GTAB = [None] * (R * 3)

# Descriptors for the lazy update: UPD[moved][rdone] lists, for every
# reading except rdone, (group id, dpack shift, sums shift, dpack mask)
# of the group containing the moved tile.  CHILD[rdone][tile] is the same
# for the single reading a child is scored by.
UPD = []
for _moved in range(16):
    if _moved == 0:
        UPD.append(tuple(() for _ in range(R)))
        continue
    _per = []
    for _rdone in range(R):
        _lst = []
        for _ri in range(R):
            if _ri == _rdone:
                continue
            _gid = TGID[_ri][_moved]
            _dsh = 12 * _ri + 4 * (_gid - 3 * _ri)
            _lst.append((_gid, _dsh, 4 * _ri, ~(15 << _dsh)))
        _per.append(tuple(_lst))
    UPD.append(tuple(_per))
UPD = tuple(UPD)
CHILD = []
for _rdone in range(R):
    _per = [None] * 16
    for _t in range(1, 16):
        _gid = TGID[_rdone][_t]
        _dsh = 12 * _rdone + 4 * (_gid - 3 * _rdone)
        _per[_t] = (_gid, _dsh, 4 * _rdone, ~(15 << _dsh))
    CHILD.append(tuple(_per))
CHILD = tuple(CHILD)

# RANK3[(x0 << 8) | (x1 << 4) | x2] = (partial lexicographic rank of the
# first three abstract positions << 16) | bitmask of those positions.
RANK3 = [0] * 4096
for _x0 in range(16):
    for _x1 in range(16):
        if _x1 == _x0:
            continue
        _m01 = (1 << _x0) | (1 << _x1)
        _base = _x0 * 360360 + (_x1 - ((1 << _x0) & LOW[_x1]).bit_count()) * 24024
        for _x2 in range(16):
            if _x2 == _x0 or _x2 == _x1:
                continue
            _r = _base + (_x2 - (_m01 & LOW[_x2]).bit_count()) * 1716
            RANK3[(_x0 << 8) | (_x1 << 4) | _x2] = (_r << 16) | (_m01 | (1 << _x2))
RANK3 = tuple(RANK3)

TABLE_SIZE = 1441440  # packed bytes per group table: P(16,6) entries / 4
_tables = None


def load_tables():
    global _tables
    if _tables is None:
        import base64
        import lzma

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "table.txt")
        with open(path, "rb") as fh:
            # table.txt is a single base64 line; strip() only removes the
            # trailing newline.
            raw = lzma.decompress(base64.b64decode(fh.read().strip()))
        if len(raw) != 8 * TABLE_SIZE:
            raise ValueError("table.txt decoded to the wrong length")
        _tables = tuple(
            raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(8)
        )
        for ri, groups in enumerate(READINGS):
            for gi, (_tiles, label, _si) in enumerate(groups):
                GTAB[ri * 3 + gi] = _tables[label]
    return _tables


GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))


def solve(board):
    """Minimum number of single-tile slides to solve one board.

    Bucket A* (f is a small integer; LIFO within one f reaches the goal
    sooner) with lazy heuristic evaluation: a child is first scored by
    the single reading that was maximal at its parent -- itself an
    admissible bound -- and only when it reaches the front of the queue
    are the other readings updated.  If the full bound raises its f, it
    goes back into the matching bucket unexpanded, so every node is
    expanded in full-bound order and the first time the goal is popped
    its g is the proven optimum.

    Node fields: (state, pospack, blank, g, md, moved, rdone, dpack,
    sums).  state packs the tile at each cell in 4 bits; pospack packs
    the cell of each tile in 4 bits.  dpack holds the twelve readings'
    group entries, 4 bits each (reading r, group i at bits 12r+4i);
    sums holds each reading's entry sum in 4 bits.  In a lazy node only
    reading rdone has been updated for the move of tile `moved`; the
    other readings still hold the parent's entries, of which only the
    group containing `moved` can change.  A full node has moved == 0
    and rdone is its maximal reading.
    """
    pos = [0] * 16
    state = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        state |= t << (4 * cell)
    if state == GOAL:
        return 0
    load_tables()
    # Bound memoisation memory across a file of boards.
    if sum(len(c) for c in GCACHE) > 800000:
        for c in GCACHE:
            c.clear()
    gmask = GMASK
    gcache = GCACHE
    gtiles = GTILES
    gsig = GSIG
    gtab = GTAB
    rank3 = RANK3
    low = LOW
    sh_ = SH
    nb_ = NB
    mdd = MDDELTA
    blank = pos[0]
    md = 0
    for t in range(1, 16):
        md += MD[t * 16 + pos[t]]
    pospack = 0
    for t in range(16):
        pospack |= pos[t] << (4 * t)
    dpack = 0
    sums = 0
    bs = -1
    rmax = 0
    for ri in range(R):
        s = 0
        for gi in range(3):
            gid = ri * 3 + gi
            key = (pospack & gmask[gid]) | (blank << 64)
            cache = gcache[gid]
            e = cache.get(key)
            if e is None:
                tiles = gtiles[gid]
                sig = gsig[gid]
                tab = gtab[gid]
                x0 = sig[pos[tiles[0]]]
                x1 = sig[pos[tiles[1]]]
                x2 = sig[pos[tiles[2]]]
                x3 = sig[pos[tiles[3]]]
                x4 = sig[pos[tiles[4]]]
                x5 = sig[blank]
                v = rank3[(x0 << 8) | (x1 << 4) | x2]
                r = v >> 16
                m = v & 65535
                r += (x3 - (m & low[x3]).bit_count()) * 132
                m |= 1 << x3
                r += (x4 - (m & low[x4]).bit_count()) * 11
                m |= 1 << x4
                r += x5 - (m & low[x5]).bit_count()
                e = (tab[r >> 2] >> sh_[r & 3]) & 3
                cache[key] = e
            dpack |= e << (12 * ri + 4 * gi)
            s += e
        sums |= s << (4 * ri)
        if s > bs:
            bs = s
            rmax = ri
    buckets = [[] for _ in range(256)]
    h = md + 2 * bs
    buckets[h].append((state, pospack, blank, 0, md, 0, rmax, dpack, sums))
    best = {state: 0}
    best_get = best.get
    cur = h
    while cur < 256:
        bucket = buckets[cur]
        while bucket:
            state, pospack, blank, g, md, moved, rdone, dpack, sums = \
                bucket.pop()
            if g > best_get(state, 999):
                continue
            if state == GOAL:
                return g
            if moved:
                bs = (sums >> (4 * rdone)) & 15
                rmax = rdone
                for gid, dsh, ssh, dmask in UPD[moved][rdone]:
                    key = (pospack & gmask[gid]) | (blank << 64)
                    cache = gcache[gid]
                    e = cache.get(key)
                    if e is None:
                        tiles = gtiles[gid]
                        sig = gsig[gid]
                        tab = gtab[gid]
                        x0 = sig[(pospack >> (4 * tiles[0])) & 15]
                        x1 = sig[(pospack >> (4 * tiles[1])) & 15]
                        x2 = sig[(pospack >> (4 * tiles[2])) & 15]
                        x3 = sig[(pospack >> (4 * tiles[3])) & 15]
                        x4 = sig[(pospack >> (4 * tiles[4])) & 15]
                        x5 = sig[blank]
                        v = rank3[(x0 << 8) | (x1 << 4) | x2]
                        r = v >> 16
                        m = v & 65535
                        r += (x3 - (m & low[x3]).bit_count()) * 132
                        m |= 1 << x3
                        r += (x4 - (m & low[x4]).bit_count()) * 11
                        m |= 1 << x4
                        r += x5 - (m & low[x5]).bit_count()
                        e = (tab[r >> 2] >> sh_[r & 3]) & 3
                        cache[key] = e
                    old = (dpack >> dsh) & 15
                    if e != old:
                        dpack = (dpack & dmask) | (e << dsh)
                        sums += (e - old) << ssh
                    s = (sums >> ssh) & 15
                    if s > bs:
                        bs = s
                        rmax = ssh >> 2
                f = g + md + 2 * bs
                if f > cur:
                    buckets[f].append((state, pospack, blank, g, md, 0,
                                       rmax, dpack, sums))
                    continue
                rdone = rmax
            ng = g + 1
            child = CHILD[rdone]
            shblank = 4 * blank
            for nb in nb_[blank]:
                t = (state >> (4 * nb)) & 15
                ns = state ^ (t << (4 * nb)) ^ (t << shblank)
                if ng >= best_get(ns, 999):
                    continue
                npospack = pospack ^ ((blank ^ nb) << (4 * t)) ^ (nb ^ blank)
                gid, dsh, ssh, dmask = child[t]
                key = (npospack & gmask[gid]) | (nb << 64)
                cache = gcache[gid]
                e = cache.get(key)
                if e is None:
                    tiles = gtiles[gid]
                    sig = gsig[gid]
                    tab = gtab[gid]
                    x0 = sig[(npospack >> (4 * tiles[0])) & 15]
                    x1 = sig[(npospack >> (4 * tiles[1])) & 15]
                    x2 = sig[(npospack >> (4 * tiles[2])) & 15]
                    x3 = sig[(npospack >> (4 * tiles[3])) & 15]
                    x4 = sig[(npospack >> (4 * tiles[4])) & 15]
                    x5 = sig[nb]
                    v = rank3[(x0 << 8) | (x1 << 4) | x2]
                    r = v >> 16
                    m = v & 65535
                    r += (x3 - (m & low[x3]).bit_count()) * 132
                    m |= 1 << x3
                    r += (x4 - (m & low[x4]).bit_count()) * 11
                    m |= 1 << x4
                    r += x5 - (m & low[x5]).bit_count()
                    e = (tab[r >> 2] >> sh_[r & 3]) & 3
                    cache[key] = e
                old = (dpack >> dsh) & 15
                ndpack = (dpack & dmask) | (e << dsh)
                nsums = sums + ((e - old) << ssh)
                nmd = md + mdd[(t << 8) | (blank << 4) | nb]
                f = ng + nmd + 2 * ((nsums >> ssh) & 15)
                if f >= 256:
                    continue
                best[ns] = ng
                buckets[f].append((ns, npospack, nb, ng, nmd, t, rdone,
                                   ndpack, nsums))
        cur += 1
    raise RuntimeError("no solution found")  # boards are solvable


def main():
    in_dir = "/input"
    in_name = None
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                in_name = name
                break
    if in_name is not None:
        with open(os.path.join(in_dir, in_name), "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = [int(x) for x in data.split()]
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    out = ("\n".join(answers) + "\n") if answers else ""
    if in_name is not None:
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", in_name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
