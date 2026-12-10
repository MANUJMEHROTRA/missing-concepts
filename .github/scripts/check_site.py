#!/usr/bin/env python3
"""Pre-deploy sanity check for the revision site.

The left nav and the landing-page card grid are both built from concepts.json
at runtime, so a typo there breaks every page silently. This fails the deploy
instead. Stdlib only, no install step.

Run locally with:  python3 .github/scripts/check_site.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
problems: list[str] = []


def fail(msg: str) -> None:
    problems.append(msg)


# ---------------------------------------------------------------- shared files
for rel in ("index.html", "README.md", "concepts.json", "assets/docs.css", "assets/docs.js"):
    if not (ROOT / rel).is_file():
        fail(f"missing {rel}")

manifest_path = ROOT / "concepts.json"
if not manifest_path.is_file():
    print("concepts.json is missing; cannot check the concepts.", file=sys.stderr)
    sys.exit(1)

try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except json.JSONDecodeError as exc:
    print(f"concepts.json is not valid JSON: {exc}", file=sys.stderr)
    sys.exit(1)

concepts = manifest.get("concepts")
if not isinstance(concepts, list) or not concepts:
    fail("concepts.json has no non-empty 'concepts' list")
    concepts = []

# ------------------------------------------------------------- every concept
seen_ids: set[str] = set()
for i, c in enumerate(concepts):
    where = f"concepts[{i}]"
    if not isinstance(c, dict):
        fail(f"{where} is not an object")
        continue

    cid = c.get("id")
    title = c.get("title")
    folder = c.get("folder")
    for key, val in (("id", cid), ("title", title), ("folder", folder)):
        if not isinstance(val, str) or not val.strip():
            fail(f"{where} has no usable '{key}'")
    if isinstance(cid, str):
        if cid in seen_ids:
            fail(f"duplicate concept id {cid!r}")
        seen_ids.add(cid)

    bullets = c.get("bullets")
    if not isinstance(bullets, list) or not bullets:
        fail(f"{where} ({title}) has no bullets; its nav entry and card would be blank")

    if not isinstance(folder, str) or not folder:
        continue
    folder_path = ROOT / folder
    if not folder_path.is_dir():
        fail(f"{where} points at folder {folder!r}, which does not exist")
        continue

    outputs = c.get("outputs") or {}
    if not isinstance(outputs, dict):
        fail(f"{where} ({title}) has a non-object 'outputs'")
        outputs = {}

    # outputs.page/md/nb are booleans saying which of the three were built;
    # each true one must have its file on disk or the links 404.
    if outputs.get("page") and not (folder_path / "index.html").is_file():
        fail(f"{folder}: outputs.page is true but index.html is missing")
    if outputs.get("md") and not (folder_path / "README.md").is_file():
        fail(f"{folder}: outputs.md is true but README.md is missing")

    nb_name = c.get("notebook")
    if outputs.get("nb"):
        if not isinstance(nb_name, str) or not nb_name:
            fail(f"{folder}: outputs.nb is true but no 'notebook' filename is given")
        elif not (folder_path / nb_name).is_file():
            fail(f"{folder}: notebook {nb_name!r} is missing")
        else:
            # Colab fetches the raw file, so a half-written notebook only shows
            # up there. Check the structure here instead.
            nb_path = folder_path / nb_name
            try:
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                fail(f"{folder}/{nb_name} is not valid JSON: {exc}")
            else:
                if nb.get("nbformat") != 4:
                    fail(f"{folder}/{nb_name} is not nbformat 4")
                cells = nb.get("cells")
                if not isinstance(cells, list) or not cells:
                    fail(f"{folder}/{nb_name} has no cells")

# ----------------------------------------------------------------- the report
if problems:
    print(f"Site check failed ({len(problems)} problem(s)):", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    sys.exit(1)

n = len(concepts)
print(f"Site check passed: {n} concept{'s' if n != 1 else ''}, all declared outputs present.")
