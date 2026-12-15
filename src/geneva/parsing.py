"""Robust JSONL parsing of model output (brace-matched objects, gene_name splitting)."""
from __future__ import annotations
import json
import re as _re
from typing import Iterable

_GENE_NAME_KEY = _re.compile(r'"gene_name"\s*:')


def _brace_matched_objects(clean: str, expected_fields: Iterable[str] | None) -> list[dict]:
    """Standard JSONL parsing: find top-level brace-balanced {...} objects."""
    out: list[dict] = []
    brace = 0
    start = None
    for i, ch in enumerate(clean):
        if ch == "{":
            if brace == 0:
                start = i
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0 and start is not None:
                try:
                    obj = json.loads(clean[start:i + 1])
                    if expected_fields is None or all(k in obj for k in expected_fields):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None
    return out


def _split_on_gene_name(clean: str, expected_fields: Iterable[str] | None) -> list[dict]:
    """
    Recovery parser for the "all-in-one-object-with-duplicate-keys" failure mode
    where the LLM emits one outer {...} containing N records concatenated as
    repeated `"gene_name", "new_rank", "revised_explanation"` triples instead
    of N separate JSON objects on their own lines.

    Splits the cleaned text on every `"gene_name":` occurrence; for each match,
    takes the slice spanning to just before the next match (or end); strips any
    trailing comma / closing brace from the outer wrapper; wraps in `{}`; parses.
    Also works on properly-formatted JSONL (each line is `{"gene_name": ...}`).
    """
    matches = list(_GENE_NAME_KEY.finditer(clean))
    if not matches:
        return []

    out: list[dict] = []
    for k, m in enumerate(matches):
        start = m.start()
        end   = matches[k + 1].start() if k + 1 < len(matches) else len(clean)
        slice_text = clean[start:end].rstrip()
        # Trim wrapper artifacts: outer closing brace, trailing comma, whitespace
        for _ in range(3):
            slice_text = slice_text.rstrip().rstrip(",").rstrip().rstrip("}").rstrip()
        try:
            obj = json.loads("{" + slice_text + "}")
            if expected_fields is None or all(f in obj for f in expected_fields):
                out.append(obj)
        except json.JSONDecodeError:
            pass
    return out


def parse_jsonl_output(output: str, expected_fields: Iterable[str] | None = None) -> list[dict]:
    """
    Robust parser for LLM JSONL outputs. Handles two failure modes:

    1. **Proper JSONL** (one `{...}` per line): brace-matched parser returns
       all objects correctly.
    2. **Duplicate-key disaster**: LLM emits a single outer `{...}` with the
       record keys (`gene_name`, `new_rank`, ...) repeated N times. Standard
       JSON parsers keep only the LAST occurrence of each key, dropping the
       other N-1 records silently. The recovery parser splits on
       `"gene_name":` boundaries to salvage all records.

    Returns whichever parser yielded more records. Falsy/empty input → [].
    """
    clean = output.strip().replace("```jsonl", "").replace("```json", "").replace("```", "").strip()
    if not clean:
        return []

    primary   = _brace_matched_objects(clean, expected_fields)
    recovered = _split_on_gene_name(clean, expected_fields) if "gene_name" in (expected_fields or ()) else []

    # Use whichever parser found more records. In the proper-JSONL case both
    # return the same count; in the duplicate-keys case, only `recovered` works.
    return recovered if len(recovered) > len(primary) else primary


# ─────────────────────────────────────────────────────────────────────────────
# Facial Image (FI) prompts — shared guardrails
#
# The image is attached at the API layer (api_client.query_with_image); these
# builders return the text portion of the multimodal message.
# FI_PERCEPTION_GUARDRAILS is shared by the perception + rerank prompts below.
# ─────────────────────────────────────────────────────────────────────────────

