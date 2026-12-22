from __future__ import annotations

import ast
import re
from typing import Optional, Tuple


def extract_patch_code(raw_output: str, orig_source: str) -> Tuple[Optional[str], str]:
    search_match = re.search(
        r"<<<SEARCH\s*\n(.*?)\n===\s*\n(.*?)\n>>>REPLACE",
        raw_output,
        flags=re.DOTALL,
    )
    if search_match:
        old_block = search_match.group(1)
        new_block = search_match.group(2)
        if old_block in orig_source:
            patched = orig_source.replace(old_block, new_block, 1)
            return _validate_python(patched)
        old_strip = old_block.strip()
        if old_strip and old_strip in orig_source:
            patched = orig_source.replace(old_strip, new_block.strip(), 1)
            return _validate_python(patched)
        return None, "SEARCH block not found in source"

    fence_matches = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_output, flags=re.DOTALL)
    for blk in fence_matches:
        candidate = blk.strip() + "\n"
        ok_src, err = _validate_python(candidate)
        if ok_src is not None:
            return ok_src, ""

    lines = raw_output.splitlines()
    def_idx = next((i for i, ln in enumerate(lines) if ln.startswith(("def ", "class ", "from ", "import "))), -1)
    if def_idx != -1:
        end_idx = len(lines)
        for i in range(def_idx + 1, len(lines)):
            if lines[i].startswith(("```", "Người dùng:", "Trợ lý:", "# Test", "assert ")):
                end_idx = i
                break
        candidate = "\n".join(lines[def_idx:end_idx]).strip() + "\n"
        ok_src, err = _validate_python(candidate)
        if ok_src is not None:
            return ok_src, ""

    return None, "No valid Python patch extracted"


def _validate_python(src: str) -> Tuple[Optional[str], str]:
    try:
        ast.parse(src)
        return src, ""
    except SyntaxError as e:
        return None, f"SyntaxError line {e.lineno}: {e.msg}"
