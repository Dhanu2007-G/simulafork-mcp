"""Verify LaTeX manuscript integrity: all \\sfk macros defined & all \\cite keys exist."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    gen_path = REPO_ROOT / "paper" / "generated_metrics.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"

    gen = gen_path.read_text(encoding="utf-8") if gen_path.is_file() else ""
    bib = bib_path.read_text(encoding="utf-8") if bib_path.is_file() else ""

    defined_macros = set(re.findall(r"\\newcommand\{\\(sfk[A-Za-z]+)\}", gen))
    used_macros = set(re.findall(r"\\(sfk[A-Za-z]+)\b", tex))
    missing_macros = sorted(used_macros - defined_macros)

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",") if k.strip()}
    missing_cites = sorted(cited_keys - bib_keys)

    fig_refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing_figs = sorted(f for f in fig_refs if not (REPO_ROOT / "paper" / f).is_file())

    heading_titles = re.findall(r"\\(?:section|subsection|subsubsection|paragraph)\{([^}]*)\}", tex)
    unescaped_amps = sorted(h for h in heading_titles if re.search(r"(?<!\\)&", h))

    print(
        f"LaTeX check: {len(used_macros)} macros used ({len(defined_macros)} defined), "
        f"{len(cited_keys)} citations used ({len(bib_keys)} in bib), "
        f"{len(fig_refs)} figures referenced, "
        f"{len(unescaped_amps)} unescaped heading ampersands."
    )
    ok = True
    if missing_macros:
        print(f"ERROR: Undefined \\sfk macros: {missing_macros}", file=sys.stderr)
        ok = False
    if missing_cites:
        print(f"ERROR: Undefined \\cite keys: {missing_cites}", file=sys.stderr)
        ok = False
    if missing_figs:
        print(f"ERROR: Missing figure files: {missing_figs}", file=sys.stderr)
        ok = False
    if unescaped_amps:
        print(f"ERROR: Unescaped & in headings: {unescaped_amps}", file=sys.stderr)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
