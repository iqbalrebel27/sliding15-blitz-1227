#!/usr/bin/env python3
"""Exact 15-puzzle solver: A* over additive (disjoint) pattern databases.

Heuristic: two partitions of the 15 tiles into three groups of five, each
also read through the board transpose (four readings in all).  For one
partition the bound is the sum over its groups of a pattern-database value:
the fewest moves of that group's tiles that bring them home, with the blank
tracked and moves of other tiles costing 0.  Every slide moves exactly one
tile, so it is counted exactly once in a partition and the sum never
overshoots the true optimum; the maximum of the four readings is likewise
admissible (and consistent), so A* returns a proven minimum.

table.txt holds the six group tables (the transpose readings reuse them)
as ONE long line of text.  A table entry is
(pdb_value - manhattan_of_group) // 2, capped at 2, for
the abstract state (positions of the five group tiles, then the blank),
in lexicographic rank order, packed two bits per entry, the six tables
concatenated, LZMA-compressed and base64-encoded as text.  LZMA is kept
deliberately: measured on this data, zlib level 9 + base64 is ~1.31 MB
(over the 1 MiB repo limit) and base85 decoding is slower than the LZMA
decompression it would shorten, so LZMA + base64 is the fastest encoding
that fits.  Hence for a
reading: bound = manhattan_total + 2 * sum of its three table entries.
Only the group containing the moved tile changes entry when a tile slides
(the other groups see a zero-cost blank move, which cannot change their
value), so each child costs four table lookups.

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
# Transpose of a cell (mirror across the main diagonal; the blank's home
# corner is fixed, so a transposed board has the same optimum).
TP = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
# MD[tile * 16 + cell] = Manhattan distance of tile from its home cell.
MD = tuple(
    abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4) if t else 0
    for t in range(16) for c in range(16)
)
LOW = tuple((1 << x) - 1 for x in range(16))
SH = (6, 4, 2, 0)  # 2-bit field shift by rank & 3

# The two partitions.  Reading 0/1 use partition A (plain / transposed),
# reading 2/3 use partition C (plain / transposed).  A transposed reading
# lists, for each group of the base partition, the tiles whose homes are
# the transposes of that group's homes, in the same order.
PART_A = ((1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15))
PART_C = ((1, 2, 5, 6, 10), (3, 4, 7, 8, 12), (9, 11, 13, 14, 15))
READINGS = (
    (PART_A, False),
    (tuple(tuple(TP[t - 1] + 1 for t in g) for g in PART_A), True),
    (PART_C, False),
    (tuple(tuple(TP[t - 1] + 1 for t in g) for g in PART_C), True),
)
# TILE_GROUP[reading][tile] = group index of tile in that reading.
TILE_GROUP = []
for _groups, _trans in READINGS:
    _tg = [0] * 16
    for _gi, _g in enumerate(_groups):
        for _t in _g:
            _tg[_t] = _gi
    TILE_GROUP.append(tuple(_tg))
TILE_GROUP = tuple(TILE_GROUP)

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
            # trailing newline, the decoded bytes are unchanged.
            raw = lzma.decompress(base64.b64decode(fh.read().strip()))
        if len(raw) != 6 * TABLE_SIZE:
            raise ValueError("table.txt decoded to the wrong length")
        _tables = tuple(
            raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(6)
        )
    return _tables


def entry(tab, pos, tiles, blank, trans):
    """Table entry (half the delta over Manhattan) for one group."""
    if trans:
        x0 = TP[pos[tiles[0]]]
        x1 = TP[pos[tiles[1]]]
        x2 = TP[pos[tiles[2]]]
        x3 = TP[pos[tiles[3]]]
        x4 = TP[pos[tiles[4]]]
        x5 = TP[blank]
    else:
        x0 = pos[tiles[0]]
        x1 = pos[tiles[1]]
        x2 = pos[tiles[2]]
        x3 = pos[tiles[3]]
        x4 = pos[tiles[4]]
        x5 = blank
    # Lexicographic rank of the 6 distinct positions among P(16,6).
    r = x0 * 360360
    m = 1 << x0
    r += (x1 - (m & LOW[x1]).bit_count()) * 24024
    m |= 1 << x1
    r += (x2 - (m & LOW[x2]).bit_count()) * 1716
    m |= 1 << x2
    r += (x3 - (m & LOW[x3]).bit_count()) * 132
    m |= 1 << x3
    r += (x4 - (m & LOW[x4]).bit_count()) * 11
    m |= 1 << x4
    r += x5 - (m & LOW[x5]).bit_count()
    return (tab[r >> 2] >> SH[r & 3]) & 3


GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))


def solve(board):
    """Minimum number of single-tile slides to solve one board.

    Bucket A* (f is a small integer; LIFO within one f reaches the goal
    sooner) with lazy heuristic evaluation: a child is first scored by
    the single reading that was maximal at its parent -- itself an
    admissible bound -- and only when it reaches the front of the queue
    are the other three readings updated.  If the full bound raises its
    f, it goes back into the matching bucket unexpanded, so every node
    is expanded in full-bound order and the first time the goal is
    popped its g is the proven optimum.
    """
    pos = [0] * 16
    state = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        state |= t << (4 * cell)
    if state == GOAL:
        return 0
    blank = pos[0]
    md = 0
    for t in range(1, 16):
        md += MD[t * 16 + pos[t]]
    tabs = load_tables()
    # Per reading: three entries packed 4 bits each in dpack (reading r at
    # bits 12r..12r+11), and their sum in sums[r].  In a lazy node only
    # the reading `rdone` has been updated for the move of tile `moved`;
    # the other readings still hold the parent's entries, of which only
    # the group containing `moved` can change.
    dpack = 0
    sums = [0, 0, 0, 0]
    for ri in range(4):
        groups, trans = READINGS[ri]
        base = 0 if ri < 2 else 3
        s = 0
        for gi in range(3):
            e = entry(tabs[base + gi], pos, groups[gi], blank, trans)
            dpack |= e << (12 * ri + 4 * gi)
            s += e
        sums[ri] = s
    buckets = [[] for _ in range(512)]
    h = md + 2 * max(sums)
    # Node: (state, blank, g, md, dpack, sums, pos bytes, moved, rdone).
    buckets[h].append(
        (state, blank, 0, md, dpack, tuple(sums), bytes(pos), 0, 0))
    best = {state: 0}
    best_get = best.get
    cur = h
    while cur < 512:
        bucket = buckets[cur]
        while bucket:
            state, blank, g, md, dpack, sums, pos_b, moved, rdone = \
                bucket.pop()
            if g > best_get(state, 999):
                continue
            if state == GOAL:
                return g
            pos = list(pos_b)
            if moved:
                nsums = list(sums)
                for ri in range(4):
                    if ri == rdone:
                        continue
                    groups, trans = READINGS[ri]
                    base = 0 if ri < 2 else 3
                    gi = TILE_GROUP[ri][moved]
                    e = entry(tabs[base + gi], pos, groups[gi], blank,
                              trans)
                    sh = 12 * ri + 4 * gi
                    nsums[ri] = sums[ri] - ((dpack >> sh) & 15) + e
                    dpack = (dpack & ~(15 << sh)) | (e << sh)
                sums = tuple(nsums)
                f = g + md + 2 * max(sums)
                if f > cur:
                    buckets[f].append((state, blank, g, md, dpack, sums,
                                       pos_b, 0, 0))
                    continue
            ng = g + 1
            rmax = sums.index(max(sums))
            groups_r, trans_r = READINGS[rmax]
            base_r = 0 if rmax < 2 else 3
            tg_r = TILE_GROUP[rmax]
            for nb in NB[blank]:
                t = (state >> (4 * nb)) & 15
                ns = state ^ (t << (4 * nb)) ^ (t << (4 * blank))
                if ng >= best_get(ns, 999):
                    continue
                pos[t] = blank
                gi = tg_r[t]
                e = entry(tabs[base_r + gi], pos, groups_r[gi], nb,
                          trans_r)
                pos[t] = nb
                sh = 12 * rmax + 4 * gi
                ndpack = (dpack & ~(15 << sh)) | (e << sh)
                nsums = list(sums)
                nsums[rmax] = sums[rmax] - ((dpack >> sh) & 15) + e
                nmd = md + MD[t * 16 + blank] - MD[t * 16 + nb]
                f = ng + nmd + 2 * nsums[rmax]
                if f >= 512:
                    continue
                best[ns] = ng
                ba = bytearray(pos_b)
                ba[t] = blank
                ba[0] = nb
                buckets[f].append((ns, nb, ng, nmd, ndpack, tuple(nsums),
                                   bytes(ba), t, rmax))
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
