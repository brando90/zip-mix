"""Regression checks for the anonymous package, including the former verifier exemption."""
from pathlib import Path

import fitz
import pytest

import build_anonymous_supplement as builder


def test_selection_excludes_operational_files():
    exp = Path("experiments", builder.INCLUDE_EXPS[0])
    for rel in ("expt_v1/cc.md", "preflight.md", "plan/qa_report.md", "qa/report.json",
                "data/raw.json", ".private.py", "tmp/script.py", "results/reference_blocks.json"):
        assert not builder.allowed(exp / rel)
    for rel in ("main.tex", "main.pdf", "refs.bib", "build_anonymous_supplement.py",
                "test_anonymous_supplement.py"):
        assert not builder.allowed(builder.PAPER / rel)
    assert builder.allowed(exp / "expt_v1" / "train.py")
    assert builder.allowed(exp / "expt_v1" / "PROTOCOL.md")
    assert builder.allowed(builder.PAPER / "verify_numbers.py")


@pytest.mark.parametrize("name,content", [
    ("verify_numbers.py", 'PATTERN = r"Sanmi\\s+Koyejo"'),
    ("notes.md", "Stanford Network Analysis Project"),
    ("metrics.csv", "node,mercury*"),
    ("manifest.json", r'{"author":"Bran\u0064o"}'),
    ("results.json", '{"link":"https://example.org/%4Diranda"}'),
    ("nested/skampere1/report.py", "# public"),
    ("results.json", '{"data":"/Users/local/home"}'),
])
def test_no_filename_or_content_exemptions(tmp_path, name, content):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    with pytest.raises(ValueError, match="private identifier"):
        builder.audit(tmp_path)


@pytest.mark.parametrize("leak", ["title", "link", "text", "custom"])
def test_pdf_metadata_links_and_text(tmp_path, leak):
    path = tmp_path / "anonymous.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        pdf.set_metadata({"author": "Anonymous Authors", "title": "Sherlock" if leak == "title" else ""})
        page.insert_text((40, 60), "Stanford" if leak == "text" else "Anonymous")
        if leak == "custom":
            info_ref = int(pdf.xref_get_key(-1, "Info")[1].split()[0])
            pdf.xref_set_key(info_ref, "CustomSite", "(mercury1)")
        if leak == "link":
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(40, 40, 90, 64),
                              "uri": "https://example.org/%4Fbbad"})
        pdf.save(path)
    with pytest.raises(ValueError, match="private identifier"):
        builder.audit(tmp_path)


def test_real_verifier_is_scrubbed_and_aliases_are_consistent():
    rel = builder.PAPER / "verify_numbers.py"
    public = builder.public_text(rel, (builder.REPO / rel).read_text())
    builder.check_public(public, "verifier")
    compile(public, str(rel), "exec")
    assert builder.scrub("legal_patent_analysis_sherlock.json") in public


def test_failed_audit_never_publishes(tmp_path, monkeypatch):
    out = tmp_path / "pending.zip"
    monkeypatch.setattr(builder, "committed_files", lambda: [(Path("test.csv"), b"person@example.net")])
    with pytest.raises(ValueError, match="private identifier"):
        builder.build(out)
    assert not list(tmp_path.iterdir())
