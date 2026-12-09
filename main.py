"""Shortest Path Blitz: fastest exact solver.

Reads one case (N M Q, M directed edges "u v w", Q queries "s t") from
/input/<id>.in and writes one exact shortest-path distance per query to
/output/<id>.out (-1 when unreachable). The input/output directories come
from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set (the process driver's
stand-ins for the /input and /output mounts), else /input and /output.
Falls back to stdin/stdout when no input directory exists
(local runs: python3 main.py < case.in).

Speed plan (the board is decided by CPU time among exact entries):
  * whole-file read + one C-level int parse of every token;
  * queries deduplicated by (source, target) pair, then grouped by source,
    so each distinct source runs Dijkstra once and repeated pairs cost
    nothing (one hidden test asks 50,000 queries over 25 pairs);
  * per-source Dijkstra with a binary heap that stops the moment every
    target of that source is settled;
  * adjacency in CSR form (flat neighbour/weight arrays + offsets):
    the flat layout beats lists of tuples on the large sparse graphs,
    where the heap loop dominates;
  * a fresh distance list per source (a C-level alloc, cheaper than
    resetting a shared one node by node);
  * M == 0 answered without any search; s == t answered 0 directly;
  * zero-weight edges, parallel edges and self-loops handled by plain
    Dijkstra (all weights are >= 0); exact Python ints throughout, so
    answers past 2**53 stay exact.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    n = nums[0]
    m = nums[1]
    q = nums[2]

    ans = [-1] * q
    idx = 3 + 3 * m
    if m == 0:
        # No edges: only s == t is reachable, at distance 0.
        for i in range(q):
            if nums[idx] == nums[idx + 1]:
                ans[i] = 0
            idx += 2
        return ans

    # CSR adjacency: start[u]..start[u+1] index to[u] / wt[u].
    deg = [0] * n
    j = 3
    for _ in range(m):
        deg[nums[j]] += 1
        j += 3
    start = [0] * (n + 1)
    for i in range(n):
        start[i + 1] = start[i] + deg[i]
    to = [0] * m
    wt = [0] * m
    cur = start[:-1][:]
    j = 3
    for _ in range(m):
        u = nums[j]
        v = nums[j + 1]
        w = nums[j + 2]
        j += 3
        p = cur[u]
        to[p] = v
        wt[p] = w
        cur[u] = p + 1

    # Deduplicate queries by (source, target), grouped by source.
    # by_src[s] is {target: [query indices]}.
    by_src = {}
    idx = 3 + 3 * m
    for i in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        if s == t:
            ans[i] = 0
            continue
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [i]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [i]
            else:
                lst.append(i)

    push = heappush
    pop = heappop
    for src, need in by_src.items():
        pending = len(need)
        dist = [INF] * n
        dist[src] = 0
        heap = [(0, src)]
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if u in need:
                for i in need.pop(u):
                    ans[i] = d
                pending -= 1
                if pending == 0:
                    break
            for ei in range(start[u], start[u + 1]):
                v = to[ei]
                nd = d + wt[ei]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))

    return ans


def main():
    import sys

    argv = sys.argv
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
        with open(in_path, "rb") as f:
            data = f.read()
        out = "\n".join(map(str, solve(data)))
        if out_path:
            with open(out_path, "w") as f:
                f.write(out)
                f.write("\n")
        else:
            sys.stdout.write(out)
            sys.stdout.write("\n")
        return

    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = None
    if names:
        in_name = sorted(fn for fn in names if fn.endswith(".in"))[0]
        with open(os.path.join(in_dir, in_name), "rb") as f:
            data = f.read()
        out = "\n".join(map(str, solve(data)))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, in_name[:-3] + ".out"), "w") as f:
            f.write(out)
            f.write("\n")
    else:
        # Local fallback: stdin -> stdout.
        data = sys.stdin.buffer.read()
        sys.stdout.write("\n".join(map(str, solve(data))))
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
