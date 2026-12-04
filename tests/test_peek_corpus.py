import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import peek_corpus as pc  # noqa: E402


def make_pdf(path: Path, text: str) -> None:
    """Smallest valid one-page PDF containing `text` (no PDF library needed in CI)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(out)


LONG = " ".join(["Incident response recommendations for cybersecurity risk management"] * 3)


def test_flags_drafts_from_text_and_from_filename(tmp_path):
    make_pdf(tmp_path / "a.pdf", "Initial Public Draft " + LONG)
    make_pdf(tmp_path / "b.ipd.pdf", LONG)
    make_pdf(tmp_path / "c.pdf", LONG)
    r = {x["file"]: x for x in (pc.inspect(p) for p in sorted(tmp_path.glob("*.pdf")))}
    assert r["a.pdf"]["draft"] and r["b.ipd.pdf"]["draft"] and not r["c.pdf"]["draft"]
    assert r["c.pdf"]["pages"] == 1 and "Incident response" in r["c.pdf"]["preview"]


def test_finds_exact_duplicates_even_with_different_names(tmp_path):
    make_pdf(tmp_path / "NIST.CSWP.29.pdf", LONG)
    (tmp_path / "NIST.CSWP.29.pdf.pdf").write_bytes((tmp_path / "NIST.CSWP.29.pdf").read_bytes())
    make_pdf(tmp_path / "other.pdf", LONG + " different")
    rows = [pc.inspect(p) for p in sorted(tmp_path.glob("*.pdf"))]
    dups = pc.find_duplicates(rows)
    assert len(dups) == 1 and set(dups[0]) == {"NIST.CSWP.29.pdf", "NIST.CSWP.29.pdf.pdf"}


def test_flags_scanned_pdfs_with_no_text(tmp_path):
    make_pdf(tmp_path / "scan.pdf", "")
    assert pc.inspect(tmp_path / "scan.pdf")["empty"] is True
