"""Rewrite `kernel<<<grid, block>>>(args);` into a shim call. Everything else in a .cu is valid C++."""

import re
import sys
from pathlib import Path


def split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    return [*parts, text[start:].strip()]


def translate(source: str) -> str:
    # Launch arguments can contain calls, so find the closing parenthesis by counting.
    out, pos = [], 0
    for m in re.finditer(r"(\w+)<<<(.*?)>>>\(", source, re.S):
        depth, i = 1, m.end()
        while depth:
            depth += (source[i] == "(") - (source[i] == ")")
            i += 1
        grid, block = split_top_level(m[2])
        args = source[m.end() : i - 1]
        out.append(source[pos : m.start()])
        out.append(f"shim::launch({grid}, {block}, [&] {{ {m[1]}({args}); }})")
        pos = i
    if not out:
        raise SystemExit("no kernel launch found")
    return "".join([*out, source[pos:]])


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(f'#line 1 "{src}"\n' + translate(src.read_text()))
