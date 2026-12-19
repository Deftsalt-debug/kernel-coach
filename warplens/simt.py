"""Rebuild warp-level execution from 32 independent lane histories.

Each lane reports the source lines it executed. A real SIMT core runs the lanes in lockstep: at a
divergent branch it runs one side, then the other, and rejoins them at the branch's immediate
post-dominator. This module recovers the control-flow graph from the lines themselves, finds those
join points, and replays the histories through a SIMT stack.
"""

from collections.abc import Iterator

EXIT = -1


class FlowGraph:
    """Control flow seen so far, with immediate post-dominators computed on demand."""

    def __init__(self) -> None:
        self.succ: dict[int, set[int]] = {}
        self._ipdom: dict[int, int] | None = None

    def add(self, history: list[int]) -> None:
        for a, b in zip(history, [*history[1:], EXIT], strict=True):
            out = self.succ.setdefault(a, set())
            if b not in out:
                out.add(b)
                self._ipdom = None

    def ipdom(self, node: int) -> int:
        if self._ipdom is None:
            self._ipdom = self._solve()
        return self._ipdom[node]

    def _solve(self) -> dict[int, int]:
        nodes = set(self.succ) | {EXIT}
        post = {n: set(nodes) for n in nodes}
        post[EXIT] = {EXIT}
        changed = True
        while changed:
            changed = False
            for n, out in self.succ.items():
                new = set.intersection(*(post[s] for s in out)) | {n}
                if new != post[n]:
                    post[n] = new
                    changed = True
        # Post-dominators of n form a chain; the immediate one has the most post-dominators itself.
        return {n: max(post[n] - {n}, key=lambda p: len(post[p])) for n in self.succ}


def replay(histories: list[list[int]], graph: FlowGraph) -> Iterator[tuple[list[int], list[int]]]:
    """Yield (lanes, positions) for every line a warp issues; positions index each lane's history."""
    pos = [0] * len(histories)

    def at(lane: int) -> int:
        h = histories[lane]
        return h[pos[lane]] if pos[lane] < len(h) else EXIT

    stack: list[tuple[int, list[int]]] = [(EXIT, [i for i, h in enumerate(histories) if h])]
    while stack:
        join, lanes = stack[-1]
        here = at(lanes[0]) if lanes else join
        if here in (join, EXIT):
            stack.pop()
            continue
        yield lanes, [pos[i] for i in lanes]
        for i in lanes:
            pos[i] += 1
        targets: dict[int, list[int]] = {}
        for i in lanes:
            targets.setdefault(at(i), []).append(i)
        if len(targets) > 1:
            meet = graph.ipdom(here)
            # The current entry sleeps until every side has reached the join point.
            for target, side in targets.items():
                if target != meet:
                    stack.append((meet, side))
