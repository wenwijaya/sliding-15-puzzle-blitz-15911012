"""Optimal 15-puzzle solver.

Heuristic: max over five tile partitions of an additive pattern-database
bound.  Each partition splits the 15 tiles into three disjoint groups of
five; a group's table stores, for every placement of its five tiles,
k = (abstract distance - Manhattan sum) / 2 capped at 3, where the
abstract distance counts only moves of that group's tiles (the blank
moves freely through other tiles, minimised over blank positions).
So one partition bounds the answer by Manhattan + 2 * sum(k over its
groups), and the max over partitions is admissible.  Tables are packed
two bits per entry, lzma-compressed and base64-encoded in tables.txt;
they were built offline by 0-1 BFS over each group's abstract states.

Search: A* with buckets keyed by (f, -g), a best-g table for duplicate
detection (the bound can drop by two in one move, so states may be
reached again with a smaller g and are then re-expanded), and the goal
accepted when generated from a minimum-f node.  The five partition
updates per move are unrolled; per-tile move data is precomputed.
"""

import base64
import lzma
import os

PARTITIONS = (
    ((1, 2, 3, 4, 8), (7, 6, 5, 9, 10), (11, 12, 15, 14, 13)),
    ((1, 5, 9, 13, 14), (10, 6, 2, 3, 7), (11, 15, 12, 8, 4)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((4, 8, 12, 15, 14), (3, 7, 11, 10, 9), (1, 2, 5, 6, 13)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
)

# Neighbour cells of each cell, with their nibble shifts in a packed board.
NEIGHBOURS = tuple(
    tuple((cell, 4 * cell) for cell in cells)
    for cells in (
        (1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
        (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
        (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
        (8, 13), (9, 12, 14), (10, 13, 15), (11, 14),
    )
)

# Manhattan distance of each tile from each cell.
MDIST = tuple(
    tuple(abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
          for cell in range(16))
    for tile in range(16)
)


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as handle:
        packed = lzma.decompress(
            base64.b64decode(b"".join(handle.read().split())))
    tables = []
    shifts = [bytes((byte >> (2 * i)) & 3 for byte in range(256))
              for i in range(4)]
    for index in range(15):
        chunk = packed[index * 262144:(index + 1) * 262144]
        table = bytearray(1048576)
        table[0::4] = chunk.translate(shifts[0])
        table[1::4] = chunk.translate(shifts[1])
        table[2::4] = chunk.translate(shifts[2])
        table[3::4] = chunk.translate(shifts[3])
        tables.append(bytes(table))
    return tables


TABLES = load_tables()

# TILE_STEP[tile][step + 4], step in (-4, -1, 1, 4) being blank - cell:
# a flat tuple with, per partition, (packed-key delta, key extraction
# shift, packed-value shift, group table).
TILE_STEP = [None] * 16
for _tile in range(1, 16):
    _by_step = [None] * 9
    for _step in (-4, -1, 1, 4):
        _flat = []
        for _part in range(5):
            for _group in range(3):
                _tiles = PARTITIONS[_part][_group]
                if _tile in _tiles:
                    _slot = _tiles.index(_tile)
                    _flat.extend((_step << (4 * _slot + 20 * _group),
                                  20 * _group,
                                  2 * (3 * _part + _group),
                                  TABLES[3 * _part + _group]))
        _by_step[_step + 4] = tuple(_flat)
    TILE_STEP[_tile] = tuple(_by_step)


def solve(board):
    where = [0] * 16
    for cell, tile in enumerate(board):
        where[tile] = cell
    blank = where[0]
    manhattan = sum(MDIST[tile][where[tile]] for tile in range(1, 16))
    keys = []
    sums = []
    values = 0
    for part in range(5):
        packed = 0
        total = 0
        for group in range(3):
            key = 0
            for slot, tile in enumerate(PARTITIONS[part][group]):
                key |= where[tile] << (4 * slot)
            packed |= key << (20 * group)
            value = TABLES[3 * part + group][key]
            total += value
            values |= value << (2 * (3 * part + group))
        keys.append(packed)
        sums.append(total)
    bound = manhattan + 2 * max(sums)
    if bound == 0:
        return 0
    code = 0
    for cell, tile in enumerate(board):
        code |= tile << (4 * cell)
    base = bound - 2 if bound > 2 else 0
    buckets = [[] for _ in range(8192)]
    cursor = (bound - base) * 128 + 127
    # State: code, blank, previous blank, packed keys of the five
    # partitions, packed k values, k sums of the five partitions,
    # Manhattan sum, g.
    buckets[cursor].append((code, blank, -1, keys[0], keys[1], keys[2],
                            keys[3], keys[4], values, sums[0], sums[1],
                            sums[2], sums[3], sums[4], manhattan, 0))
    best_g = {code: 0}
    pending = 1
    while pending:
        while not buckets[cursor]:
            cursor += 1
        (code, blank, previous, k0, k1, k2, k3, k4, values,
         s0, s1, s2, s3, s4, manh, g) = buckets[cursor].pop()
        pending -= 1
        if best_g.get(code, -1) != g:
            continue
        next_g = g + 1
        blank_shift = 4 * blank
        for cell, cell_shift in NEIGHBOURS[blank]:
            if cell == previous:
                continue
            tile = (code >> cell_shift) & 15
            child_code = code ^ (tile << cell_shift) ^ (tile << blank_shift)
            if best_g.get(child_code, 999) <= next_g:
                continue
            (d0, x0, v0, t0, d1, x1, v1, t1, d2, x2, v2, t2,
             d3, x3, v3, t3, d4, x4, v4, t4) = TILE_STEP[tile][blank - cell + 4]
            nk0 = k0 + d0
            dv0 = t0[(nk0 >> x0) & 1048575] - ((values >> v0) & 3)
            nk1 = k1 + d1
            dv1 = t1[(nk1 >> x1) & 1048575] - ((values >> v1) & 3)
            nk2 = k2 + d2
            dv2 = t2[(nk2 >> x2) & 1048575] - ((values >> v2) & 3)
            nk3 = k3 + d3
            dv3 = t3[(nk3 >> x3) & 1048575] - ((values >> v3) & 3)
            nk4 = k4 + d4
            dv4 = t4[(nk4 >> x4) & 1048575] - ((values >> v4) & 3)
            ns0 = s0 + dv0
            ns1 = s1 + dv1
            ns2 = s2 + dv2
            ns3 = s3 + dv3
            ns4 = s4 + dv4
            top = ns0
            if ns1 > top:
                top = ns1
            if ns2 > top:
                top = ns2
            if ns3 > top:
                top = ns3
            if ns4 > top:
                top = ns4
            dist = MDIST[tile]
            child_manh = manh + dist[blank] - dist[cell]
            estimate = child_manh + 2 * top
            if estimate == 0:
                return next_g
            best_g[child_code] = next_g
            index = (next_g + estimate - base) * 128 + (127 - next_g)
            buckets[index].append(
                (child_code, cell, blank, nk0, nk1, nk2, nk3, nk4,
                 values + (dv0 << v0) + (dv1 << v1) + (dv2 << v2)
                 + (dv3 << v3) + (dv4 << v4),
                 ns0, ns1, ns2, ns3, ns4, child_manh, next_g))
            pending += 1
            if index < cursor:
                cursor = index
    return -1


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    for start in range(0, len(numbers), 16):
        answers.append(str(solve(numbers[start:start + 16])))
    os.makedirs("/output", exist_ok=True)
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", output_name), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
