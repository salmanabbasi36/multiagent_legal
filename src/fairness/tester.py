from __future__ import annotations
from typing import Dict, List
import re


def generate_counterfactuals(text: str, groups: Dict[str, List[List[str]]]) -> List[str]:
    """Create counterfactual variants by swapping tokens between protected groups.

    groups example:
      {"gender": [["man","male","he"],["woman","female","she"]],
       "race": [["Black"],["White"]]}
    """
    variants = [text]
    for _, pairs in groups.items():
        if len(pairs) != 2:
            continue
        a, b = pairs
        for src, tgt in [(a, b), (b, a)]:
            if not src or not tgt:
                continue
            pattern = re.compile(r"\b(" + "|".join(map(re.escape, src)) + r")\b", flags=re.IGNORECASE)
            replaced = pattern.sub(lambda m: tgt[0], text)
            variants.append(replaced)
    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def redact_sensitive(text: str, groups: Dict[str, List[List[str]]]) -> str:
    """Replace tokens from protected groups with [REDACTED]."""
    out = text
    for _, pairs in groups.items():
        flat = [t for group in pairs for t in group]
        if not flat:
            continue
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, flat)) + r")\b", flags=re.IGNORECASE)
        out = pattern.sub("[REDACTED]", out)
    return out
