#!/usr/bin/env python3
"""Exact 15-puzzle solver: A* over additive (disjoint) pattern databases.

Three stored pattern tables (five tiles each, blank tracked) are read
through board symmetries to give three admissible bounds ("readings").
Each reading partitions the 15 tiles into three groups of five; its bound
is the Manhattan total plus twice the sum of the three group entries,
where a group entry is (pdb_value - manhattan_of_group) // 2 capped at 2.
Every slide moves exactly one tile, counted exactly once in a partition,
so a reading never overshoots the true optimum; the maximum of the three
readings is likewise admissible and consistent, so A* returns a proven
minimum.  A group whose tiles are the symmetry image of a stored group
reuses that stored table with positions mapped through the symmetry: the
abstract problem is isomorphic, so the entry is identical.  Three
readings are a measured sweet spot: more readings raise the bound too
little to pay for their per-node evaluation and table decode time, and
fewer let hard boards expand far more nodes.

table.txt holds the three group tables as ONE long line of text: entries
in lexicographic rank order of the six abstract positions (five group
tiles, then the blank), packed two bits per entry, the three tables
concatenated, zlib-compressed and base64-encoded.  Only the group
containing the moved tile can change entry when a tile slides (the other
groups see a zero-cost blank move, which cannot change their value), and
evaluation is lazy: a child is first scored by its parent's maximal
reading and fully evaluated only at the front of the queue, re-entering
the matching bucket if the full bound raises its f.  Entry values are
memoised per group across boards; the cache never affects results.

Determinism: nothing here reads a clock, a random source, or hash order
(dicts are only looked up by integer key, never iterated; the input file
name is chosen from a sorted listing), and there is no time-based
cutoff.  All answers are computed before anything is written, then the
output file is replaced atomically, so a run killed by a timeout leaves
the same state (no output file) every time instead of a partial answer
whose length would depend on where the clock stopped it.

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

# The three readings.  Each group is (tiles in table order, stored table
# index, symmetry index): entry lookup maps each tile position and the
# blank through SIG[symmetry] before ranking into the stored table.
# Stored tables are the groups (9,10,13,14,15), (11,12,13,14,15) and
# (10,11,13,14,15); see tools/make_table.py.
READINGS = (
    (((14, 10, 13, 9, 5), 0, 7), ((11, 15, 4, 8, 12), 1, 4),
     ((6, 7, 1, 2, 3), 2, 2)),
    (((8, 7, 4, 3, 2), 0, 3), ((11, 12, 13, 14, 15), 1, 0),
     ((6, 10, 1, 5, 9), 2, 6)),
    (((3, 7, 4, 8, 12), 0, 4), ((2, 6, 1, 5, 9), 0, 6),
     ((10, 11, 13, 14, 15), 2, 0)),
)
R = len(READINGS)

# Unique groups across all readings (none repeats in these three, but
# the descriptor builder below stays correct if one ever does: a shared
# group is evaluated once and updates every reading containing it).
# GINFO[uid] = (tiles, table label, symmetry, mask
# selecting the group's tile positions in pospack); GCACHE[uid] memoises
# the group entry by (masked pospack, blank), shared by all readings
# using the group.  TGT[reading][tile] = (uid, group index) of the group
# containing the tile.
GINFO = []
GCACHE = []
TGT = []
_seen = {}
for _groups in READINGS:
    _tg = [None] * 16
    for _gi, (_tiles, _label, _si) in enumerate(_groups):
        _key = (_tiles, _label, _si)
        _uid = _seen.get(_key)
        if _uid is None:
            _mask = 0
            for _t in _tiles:
                _mask |= 15 << (4 * _t)
            _uid = len(GINFO)
            _seen[_key] = _uid
            GINFO.append((_tiles, _label, _si, _mask))
            GCACHE.append({})
        for _t in _tiles:
            _tg[_t] = (_uid, _gi)
    TGT.append(tuple(_tg))
GINFO = tuple(GINFO)
TGT = tuple(TGT)
del _seen

# Neighbour descriptors: NBDESC[blank] = ((neighbour cell, its state
# shift, Manhattan deltas by tile), ...), in fixed NB order.
NBDESC = tuple(
    tuple((nb, 4 * nb,
           tuple(MDDELTA[(t << 8) | (blank << 4) | nb] for t in range(16)))
          for nb in NB[blank])
    for blank in range(16)
)
SH4 = tuple(4 * t for t in range(16))

# Built by load_tables() once the tables exist: GFUNC[uid] evaluates a
# group entry; UPD[moved][rdone] lists one descriptor per unique group
# that must be refreshed when a lazy node is fully evaluated, as
# (entry function, dpack shift, sums shift, dpack mask, reading, extra
# targets for other readings sharing the group); CHILD[rdone][tile] is
# the single descriptor a child is scored by; ROOT[reading] lists
# (entry function, dpack shift) for its three groups.
GFUNC = None
UPD = None
CHILD = None
ROOT = None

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


def _entry_func(cache, mask, shifts, sig, tab):
    """Entry lookup for one unique group, memoised in its own cache.

    The cache is a pure memo: its contents and eviction can never change
    a returned entry, only how fast it is found.  Keys are integers, so
    hash randomisation cannot affect iteration or results (the cache is
    never iterated).
    """
    s0, s1, s2, s3, s4 = shifts
    rank3 = RANK3
    low = LOW
    sh_ = SH

    def entry(pospack, blank):
        key = (pospack & mask) | (blank << 64)
        e = cache.get(key)
        if e is None:
            x0 = sig[(pospack >> s0) & 15]
            x1 = sig[(pospack >> s1) & 15]
            x2 = sig[(pospack >> s2) & 15]
            x3 = sig[(pospack >> s3) & 15]
            x4 = sig[(pospack >> s4) & 15]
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
        return e

    return entry


def load_tables():
    global _tables, GFUNC, UPD, CHILD, ROOT
    if _tables is None:
        import base64
        import zlib

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "table.txt")
        with open(path, "rb") as fh:
            # table.txt is a single base64 line; strip() only removes the
            # trailing newline.  zlib decodes these three tables about
            # twice as fast as LZMA at a size the repo budget allows.
            raw = zlib.decompress(base64.b64decode(fh.read().strip()))
        if len(raw) != 3 * TABLE_SIZE:
            raise ValueError("table.txt decoded to the wrong length")
        _tables = tuple(
            raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(3)
        )
        GFUNC = tuple(
            _entry_func(GCACHE[uid], mask,
                        tuple(4 * t for t in tiles), SIG[si],
                        _tables[label])
            for uid, (tiles, label, si, mask) in enumerate(GINFO)
        )
        # Lazy-update descriptors, deduplicated by unique group: one
        # entry evaluation refreshes every reading sharing the group.
        upd = []
        for moved in range(16):
            if moved == 0:
                upd.append(tuple(() for _ in range(R)))
                continue
            per = []
            for rdone in range(R):
                targets = {}
                order = []
                for ri in range(R):
                    if ri == rdone:
                        continue
                    uid, gi = TGT[ri][moved]
                    dsh = 12 * ri + 4 * gi
                    target = (dsh, 4 * ri, ~(15 << dsh), ri)
                    if uid in targets:
                        targets[uid].append(target)
                    else:
                        targets[uid] = [target]
                        order.append(uid)
                per.append(tuple(
                    (GFUNC[uid],) + targets[uid][0]
                    + (tuple(targets[uid][1:]),)
                    for uid in order
                ))
            upd.append(tuple(per))
        UPD = tuple(upd)
        child = []
        for rdone in range(R):
            per = [None] * 16
            for t in range(1, 16):
                uid, gi = TGT[rdone][t]
                dsh = 12 * rdone + 4 * gi
                per[t] = (GFUNC[uid], dsh, 4 * rdone, ~(15 << dsh))
            child.append(tuple(per))
        CHILD = tuple(child)
        ROOT = tuple(
            tuple((GFUNC[TGT[ri][groups[gi][0][0]][0]], 12 * ri + 4 * gi)
                  for gi in range(3))
            for ri, groups in enumerate(READINGS)
        )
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
    the cell of each tile in 4 bits.  dpack holds the three readings'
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
    # Bound memoisation memory across a file of boards.  Clearing is a
    # pure performance choice at a fixed size threshold: it cannot
    # change any entry value or the search order.
    if sum(len(c) for c in GCACHE) > 800000:
        for c in GCACHE:
            c.clear()
    upd_all = UPD
    child_all = CHILD
    nbdesc = NBDESC
    sh4 = SH4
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
    for ri, groups in enumerate(ROOT):
        s = 0
        for func, dsh in groups:
            e = func(pospack, blank)
            dpack |= e << dsh
            s += e
        sums |= s << (4 * ri)
        if s > bs:
            bs = s
            rmax = ri
    buckets = [[] for _ in range(256)]
    bapp = [bucket.append for bucket in buckets]
    h = md + 2 * bs
    bapp[h]((state, pospack, blank, 0, md, 0, rmax, dpack, sums))
    best = {state: 0}
    best_get = best.get
    cur = h
    while cur < 256:
        bucket = buckets[cur]
        while bucket:
            state, pospack, blank, g, md, moved, rdone, dpack, sums = \
                bucket.pop()
            if g != best[state]:
                continue
            if state == GOAL:
                return g
            if moved:
                bs = (sums >> (4 * rdone)) & 15
                rmax = rdone
                for func, dsh, ssh, dmask, ri, extras in \
                        upd_all[moved][rdone]:
                    e = func(pospack, blank)
                    old = (dpack >> dsh) & 15
                    if e != old:
                        dpack = (dpack & dmask) | (e << dsh)
                        sums += (e - old) << ssh
                    s = (sums >> ssh) & 15
                    if s > bs:
                        bs = s
                        rmax = ri
                    for dsh, ssh, dmask, ri in extras:
                        old = (dpack >> dsh) & 15
                        if e != old:
                            dpack = (dpack & dmask) | (e << dsh)
                            sums += (e - old) << ssh
                        s = (sums >> ssh) & 15
                        if s > bs:
                            bs = s
                            rmax = ri
                f = g + md + 2 * bs
                if f > cur:
                    bapp[f]((state, pospack, blank, g, md, 0,
                             rmax, dpack, sums))
                    continue
                rdone = rmax
            ng = g + 1
            child = child_all[rdone]
            shblank = 4 * blank
            for nb, shnb, deltas in nbdesc[blank]:
                t = (state >> shnb) & 15
                ns = state ^ (t << shnb) ^ (t << shblank)
                if ng >= best_get(ns, 999):
                    continue
                npospack = pospack ^ ((blank ^ nb) << sh4[t]) ^ (nb ^ blank)
                func, dsh, ssh, dmask = child[t]
                e = func(npospack, nb)
                old = (dpack >> dsh) & 15
                ndpack = (dpack & dmask) | (e << dsh)
                nsums = sums + ((e - old) << ssh)
                nmd = md + deltas[t]
                f = ng + nmd + 2 * ((nsums >> ssh) & 15)
                if f >= 256:
                    continue
                best[ns] = ng
                bapp[f]((ns, npospack, nb, ng, nmd, t, rdone,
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
    out_path = None
    if in_name is not None:
        with open(os.path.join(in_dir, in_name), "rb") as fh:
            data = fh.read()
        # Remove any stale output from an earlier run in this directory
        # before computing, so a timeout leaves no output file at all,
        # identically on every run, rather than a previous answer.
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", in_name[:-3] + ".out")
        try:
            os.remove(out_path)
        except FileNotFoundError:
            pass
    else:
        data = sys.stdin.buffer.read()
    nums = [int(x) for x in data.split()]
    # Compute every answer before writing anything: a partial answer
    # written board by board would depend on where a timeout stopped
    # the run, which is exactly the nondeterminism to avoid.
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    out = ("\n".join(answers) + "\n") if answers else ""
    if out_path is not None:
        # Write beside the target and rename over it, so the output
        # file only ever appears complete.
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(out)
        os.replace(tmp_path, out_path)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
