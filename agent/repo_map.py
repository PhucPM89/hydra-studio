from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import List


def map_python_file(path: Path) -> List[str]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception:
        return [f"{path.name}: (parse error)"]

    entries: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in item.args.args]
                    methods.append(f"{item.name}({','.join(args)})[L{item.lineno}-L{item.end_lineno}]")
            entries.append(f"{path.name} class {node.name}[L{node.lineno}-L{node.end_lineno}]: " + ", ".join(methods[:8]))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            entries.append(f"{path.name} def {node.name}({','.join(args)})[L{node.lineno}-L{node.end_lineno}]")
    return entries


def build_repo_map(root: Path, max_lines: int = 30) -> str:
    out: List[str] = []
    if root.is_file():
        return "\n".join(map_python_file(root))

    for p in sorted(root.rglob("*.py")):
        if any(skip in p.parts for skip in ("__pycache__", "models", ".git", "venv")):
            continue
        out.extend(map_python_file(p))
        if len(out) >= max_lines:
            break

    for p in sorted(root.rglob("*.cpp")):
        if len(out) >= max_lines:
            break
        src = p.read_text(encoding="utf-8", errors="replace")
        sigs = re.findall(r"EXPORT\s+\w+\*?\s+(\w+)\s*\(", src)
        if sigs:
            out.append(f"{p.name}: EXPORT " + ", ".join(sigs[:8]))

    return "\n".join(out[:max_lines])
