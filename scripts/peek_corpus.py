"""Look inside every PDF under data/corpus: real title, page count, DRAFT warnings, exact duplicates.

    python scripts/peek_corpus.py --dir data/corpus

Use it BEFORE ingesting: opaque filenames (e.g. 102MDITSERVICES56B3...pdf) become unreadable doc_ids, drafts get
cited as if they were final, and duplicate files make retrieval return the same passage twice.
"""

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

from pypdf import PdfReader

DRAFT = re.compile(r"initial public draft|public draft|\bdraft\b|\bipd\b|\b2pd\b", re.IGNORECASE)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def first_text(path: Path, pages: int = 2, limit: int = 4000) -> tuple[int, str]:
    reader = PdfReader(str(path))
    text = " ".join((reader.pages[i].extract_text() or "") for i in range(min(pages, len(reader.pages))))
    return len(reader.pages), re.sub(r"\s+", " ", text).strip()[:limit]


def inspect(path: Path) -> dict:
    n_pages, text = first_text(path)
    return {
        "file": path.name,
        "pages": n_pages,
        "draft": bool(DRAFT.search(path.name) or DRAFT.search(text)),
        "preview": text[:160],
        "sha256": sha256_of(path),
        "empty": len(text) < 50,  # likely a scanned PDF
    }


def find_duplicates(rows: list[dict]) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        groups[r["sha256"]].append(r["file"])
    return [files for files in groups.values() if len(files) > 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("data/corpus"))
    args = ap.parse_args()
    pdfs = sorted(args.dir.rglob("*.pdf"))
    if not pdfs:
        print(f"No PDFs under {args.dir}", file=sys.stderr)
        return 2
    rows = []
    for p in pdfs:
        try:
            r = inspect(p)
        except Exception as e:  # noqa: BLE001 - report unreadable files, keep going
            print(f"UNREADABLE {p}: {e}")
            continue
        r["file"] = p.relative_to(args.dir).as_posix()
        rows.append(r)
        flags = ("DRAFT " if r["draft"] else "") + ("SCANNED? " if r["empty"] else "")
        print(f"{r['file']}  [{r['pages']} pages] {flags}\n    {r['preview']}\n")
    dups = find_duplicates(rows)
    for group in dups:
        print("EXACT DUPLICATES (keep one): " + " | ".join(group))
    drafts = [r["file"] for r in rows if r["draft"]]
    print(f"\n{len(rows)} PDFs, {len(drafts)} look like drafts, {len(dups)} duplicate group(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
