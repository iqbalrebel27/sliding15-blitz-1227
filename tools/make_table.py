#!/usr/bin/env python3
"""Regenerate ../table.txt from scratch (not used at run time).

For each group of five tiles, a 0-1 BFS over abstract states
(positions of the five group tiles, then the blank) computes the fewest
moves of group tiles that bring them home; sliding a non-group tile
moves only the blank and costs 0.  The stored entry is
(pdb_value - manhattan_of_group) // 2 capped at 2, in lexicographic
rank order of the six positions, packed two bits per entry.  The eight
group tables (as listed in GROUPS below; main.py reads them through
board symmetries to obtain twelve partition bounds) are concatenated,
LZMA-compressed (preset 9 extreme, for size; decode time is unchanged)
and base64-encoded as a single line of text.
"""
import base64
import itertools
import lzma
import os
from collections import deque

NB = []
for i in range(16):
    r, c = divmod(i, 4)
    NB.append(tuple(
        (r + dr) * 4 + (c + dc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= r + dr < 4 and 0 <= c + dc < 4
    ))
MD = [[abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
       for p in range(16)] for t in range(16)]
GROUPS = [(1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15),
          (1, 2, 5, 6, 10), (3, 4, 7, 8, 12), (9, 11, 13, 14, 15),
          (11, 12, 13, 14, 15), (10, 11, 13, 14, 15)]


def pdb(group):
    """Direct-indexed table: 4 bits per position, blank in the top bits."""
    tab = bytearray(b"\xff" * (1 << 24))
    start = sum((t - 1) << (4 * i) for i, t in enumerate(group)) + (15 << 20)
    tab[start] = 0
    queue = deque([start])
    while queue:
        s = queue.popleft()
        d = tab[s]
        blank = (s >> 20) & 15
        pos = [(s >> (4 * i)) & 15 for i in range(5)]
        for nb in NB[blank]:
            if nb in pos:
                i = pos.index(nb)
                ns = s + ((blank - nb) << (4 * i)) + ((nb - blank) << 20)
                nd = d + 1
            else:
                ns = s + ((nb - blank) << 20)
                nd = d
            if nd < tab[ns]:
                tab[ns] = nd
                if nd == d:
                    queue.appendleft(ns)
                else:
                    queue.append(ns)
    return tab


def main():
    packed = bytearray()
    for group in GROUPS:
        tab = pdb(group)
        entries = bytearray()
        for pos in itertools.permutations(range(16), 6):
            idx = sum(p << (4 * i) for i, p in enumerate(pos))
            md = sum(MD[t][p] for t, p in zip(group, pos))
            entries.append(min((tab[idx] - md) // 2, 2))
        for i in range(0, len(entries), 4):
            packed.append((entries[i] << 6) | (entries[i + 1] << 4)
                          | (entries[i + 2] << 2) | entries[i + 3])
        print(group, "done")
    encoded = base64.b64encode(
        lzma.compress(bytes(packed), preset=9 | lzma.PRESET_EXTREME))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "table.txt")
    with open(out, "wb") as fh:
        fh.write(encoded + b"\n")  # one long line, as shipped
    print("wrote", out, len(encoded), "base64 chars")


if __name__ == "__main__":
    main()
