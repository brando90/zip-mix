#!/usr/bin/env python3
"""Build a deterministic anonymous supplement from a single committed Git tree.

Run after committing the current paper, PDF and receipts. Requires PyMuPDF,
Poppler and the study test dependencies. Publish only after a cold extraction,
identity scan, number checks and offline unit tests have all succeeded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote
import zipfile

import fitz

REPO = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent.relative_to(REPO)
PAPER_FILES = {
    PAPER / name for name in (
        "body.tex", "icml2027_anon.pdf", "verify_numbers.py", "scripts/make_figures.py"
    )
}
INCLUDE_EXPS = [
    "04_validation_guided_zipmix",
    "08_tilt_dose_and_frontier_zipmix_start_01Dec2026",
    "09_doge_stacked_alignment_controls_start_13Dec2026",
    "10_nontopical_reference_control_start_13Dec2026",
    "11_second_targets_replication_start_13Dec2026",
    "13_pubmed_doge_tfidf_fill_in_start_14Dec2026",
    "14_seed_block_clustered_cis_start_14Dec2026",
    "15_capacity_check_30m_pubmed_start_14Dec2026",
    "16_capacity_check_30m_legal_code_start_14Dec2026",
    "17_matched_granularity_and_baselines_start_25Dec2026",
    "18_ncd_mechanistic_theory_start_25Dec2026",
    "19_nonrepeating_scaleup_125m_start_25Dec2026",
    "20_continual_pretraining_downstream_start_25Dec2026",
    "21_stratified_collisionfree_125m_start_26Dec2026",
    "22_powered_cpt_positive_control_start_26Dec2026",
    "23_powered_qa_cpt_positive_control_start_28Dec2026",
    "24_fullpool_decontam_and_causal_attribution_audit_start_29Dec2026",
    "25_clean_margin_and_bioqa_transfer_start_30Dec2026",
]
STUDY_SCRIPTS = set("""
    analyze analyze_mechanistic clustered_ci eval_downstream exp24_core
    next_stage_diagnostics plot_mixtures prepare prepare_code_qa_split
    prepare_nonrepeating prepare_pool prepare_qa_pool prepare_qwen_pool
    prepare_retarget prepare_scores prepare_v2 report_results run_framing_control
    run_nontopical run_part_a_c2_scaleup run_part_b_c1_compact run_timing_microbench
    score_target train train_125m train_cpt train_exp21 train_exp22 train_exp23
""".split())
RECEIPTS = set("""
    analysis analysis_clean_seed311 bin_capacity clustered_ci code_qa_analysis
    code_qa_score_manifest code_qa_scores.meta code_qa_split_manifest
    cpu_timing_microbench_128tok cpu_timing_microbench_512tok curves decision
    framing_null_control legal_patent_analysis legal_patent_analysis_sherlock
    legal_patent_score_manifest legal_patent_scores.meta manifest mechanistic_analysis
    mixture_diagnostics next_stage_diagnostics part_a_c2_scaleup part_b_c1_compact
    pool_manifest pubmed_analysis pubmed_score_manifest pubmed_scores.meta
    qa_pool_manifest qwen_pool_manifest timing_metrics
""".split())


# Restrict membership by both location and role. Exclude operational notes,
# correspondence, review drafts, run logs, corpus samples, caches and launchers.
def allowed(path: Path) -> bool:
    if path in PAPER_FILES:
        return True
    if any(part.startswith(".") for part in path.parts):
        return False
    if len(path.parts) < 3 or path.parts[0] != "experiments":
        return False
    exp, *dirs, name = path.parts[1:]
    if exp not in INCLUDE_EXPS:
        return False
    # The new study keeps its scripts and summary JSON in its root or results/.
    if exp.startswith("25_") and (not dirs or dirs == ["results"]):
        return name in {"PROTOCOL.md", "PREREG.md"} or path.suffix in {".py", ".json"}
    if dirs and exp.startswith("04_") and dirs[0] in {"expt_v1", "expt_v2", "expt_v3"}:
        dirs.pop(0)
    if not dirs:
        return (
            name in {"PROTOCOL.md", "PREREG.md", "data_manifest.json"}
            or re.fullmatch(r"config(?:_shard\d|_mps_fp32)?\.json", name) is not None
            or (path.suffix == ".py" and path.stem in STUDY_SCRIPTS)
            or name in {"test_train.py", f"test_exp{exp[:2]}.py"}
        )
    if dirs == ["results"] and name == "tests.csv":
        return exp.startswith("10_")
    if not name.endswith(".json"):
        return False
    if dirs == ["results"]:
        return path.stem in RECEIPTS or re.fullmatch(
            r"(?:manifest|frozen_config)_(?:shard\d|code_qa|legal_patent)\.json", name
        ) is not None
    if exp.startswith("14_"):
        return dirs in [["results_exp13"], ["results_exp15"], ["results_exp16"]] and name == "clustered_ci.json"
    return dirs[:2] == ["results", "measured"] and name in {
        "metrics.json", "mixture.json", "frozen_config.json", "manifest.json", "analysis.json"
    }


def committed_files():
    """Read regular blobs by object ID so even tracked working edits cannot leak."""
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", "HEAD", "--", "experiments", str(PAPER)], cwd=REPO,
    )
    selected = {}
    for entry in listing.split(b"\0")[:-1]:
        meta, raw_path = entry.split(b"\t", 1)
        mode, _, oid = meta.split()
        path = Path(raw_path.decode("utf-8"))
        if allowed(path):
            if mode not in {b"100644", b"100755"}:
                raise ValueError(f"Not a regular file: {path}")
            selected[path] = oid
    if missing := PAPER_FILES - selected.keys():
        raise ValueError(f"Uncommitted or missing paper files: {missing}")
    blobs = io.BytesIO(subprocess.check_output(
        ["git", "cat-file", "--batch"], cwd=REPO,
        input=b"".join(oid + b"\n" for oid in selected.values()),
    ))
    for path, oid in selected.items():
        actual, kind, size = blobs.readline().split()
        data = blobs.read(int(size))
        if (actual, kind, len(data), blobs.read(1)) != (oid, b"blob", int(size), b"\n"):
            raise ValueError(f"Invalid Git blob: {path}")
        yield path, data


# Public aliases must agree in filenames, CLI options, receipt keys and code.
REPLACEMENTS = [
    (r"https?://github\.com/brando90/zip-mix[^\s)\]>\"']*", "repository-link-withheld"),
    (r"(?:/Users/brandomiranda|/scratch/users/brando9|/dfs/scratch[01]/brando9|/lfs/\w+/0/brando9|/home/users/brando9)", "/workspace"),
    (r"brando(?:miranda|90|9)?|miranda|sanmi|koyejo|elyas|obbad", "anonymous"),
    (r"stanford(?: network analysis project| university)?", "institution"),
    (r"\bSNAP\b", "compute cluster"),
    (r"sherlock", "clusterA"),
    (r"mercury1", "clusterB1"),
    (r"mercury2", "clusterB2"),
    (r"mercury", "clusterB"),
    (r"skampere", "clusterC"),
    (r"\bsh0[0-9]-[0-9a-z]+\b", "gpu-node"),
    (r'("(?:prereg_commit|registration)"\s*:\s*)"[0-9a-f]{7,40}"', r'\1"withheld"'),
]
REDACTIONS = [(re.compile(p, re.I), repl) for p, repl in REPLACEMENTS]


def scrub(text: str) -> str:
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def public_text(path: Path, text: str) -> str:
    if path.suffix == ".md":
        text = text.replace("at 0cc9b60", "at the earlier source snapshot")
    if path == PAPER / "body.tex":
        # The inactive preprint branch contains a repository link.
        text = re.sub(r"(?ms)^\\ifanon\s*$(.*?)^\\else\s*$.*?^\\fi\s*$", r"\1", text)
    if path == PAPER / "verify_numbers.py":
        # Keep a generic regression check in the distributed verifier. The
        # private pattern is applied externally to every member after extraction.
        text = re.sub(
            r'(?m)^(\s*)r"\(Brando[^"\n]+\)",$',
            r'\1r"(repository-link-withheld|private-author|private-host)",', text,
        )
    return scrub(text)


# Independent from replacements: no member (including the verifier) is exempt.
PRIVATE = re.compile(
    r"brando|miranda|sanmi|koyejo|elyas|obbad|stanford|\bSNAP\b|sherlock|mercury|skampere"
    r"|\bsh0[0-9]-[0-9a-z]+\b|file://|mailto:|/(?:Users|home|dfs|lfs|scratch/users)/"
    r"|[\w.+-]+@[\w.-]+\.[a-z]+|(?:drive|docs)\.google\.com|github\.com/[^/]+/zip-mix",
    re.I,
)


def check_public(text: str, label: str) -> None:
    if PRIVATE.search(unquote(text)):
        raise ValueError(f"Possible private identifier in {label}")


def check_pdf(path: Path) -> None:
    """Check metadata and link destinations separately from public citations."""
    with fitz.open(path) as doc:
        if doc.metadata.get("author") != "Anonymous Authors" or doc.embfile_count():
            raise ValueError("Unexpected PDF author or attachment")
        check_public(str(doc.metadata) + doc.get_xml_metadata() + str(doc.get_toc()), "PDF metadata")
        # Also cover custom Info keys and action dictionaries omitted from
        # the standard metadata fields and visible page text.
        for xref in range(1, doc.xref_length()):
            check_public(doc.xref_object(xref), f"PDF object {xref}")
        for page in doc:
            check_public(str(page.get_links()), "PDF link")
            for annot in page.annots():
                check_public(str(annot.info), "PDF annotation")
            text = " ".join(page.get_text().split())
            # ZIP-FIT is cited as third-party prior work. Only its exact
            # bibliography author string and parenthetical citation are allowed.
            text = text.replace(
                "Obbad, E., Mlauzi, I., Miranda, B., Schaeffer, R., Obbad, K., Bedi, S., and Koyejo, S. ZIP-FIT",
                "ZIP-FIT",
            ).replace("Obbad et al., 2024", "prior work")
            text = text.replace("Anonymous Author <anon.email@domain.com>", "Anonymous Author")
            check_public(text, f"PDF page {page.number + 1}")


def audit(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        check_public(rel, "archive path")
        if path.is_dir():
            continue
        if path.suffix == ".pdf":
            check_pdf(path)
            continue
        text = path.read_text(encoding="utf-8")
        check_public(text, rel)
        if path.suffix == ".json":
            check_public(str(json.loads(text)), rel)
        elif path.suffix == ".py":
            compile(text, rel, "exec")


def cold_test(root: Path) -> None:
    for tool in ("pdftotext", "pdffonts"):
        if shutil.which(tool) is None:
            raise FileNotFoundError(f"Install Poppler for the required {tool} check")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, str(PAPER / "verify_numbers.py"), "--self-test"],
                   cwd=root, env=env, check=True)
    for number in (18, 21, 22, 23, 24, 25):
        tests = sorted(root.glob(f"experiments/{number}_*/test_*.py"))
        if not tests and number != 25:
            raise FileNotFoundError(f"Missing Experiment {number} tests")
        if tests:
            subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
                           cwd=root, env=env, check=True)


INSTRUCTIONS = f"""# Anonymous reproduction materials

From this directory, run `python {PAPER}/verify_numbers.py --self-test`
to check selected paper values and run the negative tests. Install Poppler
(pdftotext and pdffonts) for page and font checks. The anonymous PDF is included.
Use `python {PAPER}/scripts/make_figures.py` to regenerate the figures.

Run each study separately with `python -m pytest -q experiments/21_*/test_*.py`,
substituting 18, 22, 23, 24 or 25 for 21 as applicable. The scripts use NumPy,
SciPy, Matplotlib, PyTorch, Transformers and pytest. Some tests need a cached
tokenizer. The anonymized verifier uses placeholders for private identifiers.

This package includes selected results and source files. It excludes raw data,
model checkpoints and cluster infrastructure. Cluster names are aliases in both
code and receipts. Dates in protocols are historical. Repository links and
identifying references are withheld for review. Original file hashes in historical
records may differ from the corresponding anonymized copies.
"""


def build(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip output path")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp) / "supplement.zip"
        root = Path(tmp) / "extracted"
        with zipfile.ZipFile(archive, "w") as zf:
            def add(name: str, data: bytes) -> None:
                if name in zf.NameToInfo:
                    raise ValueError("Duplicate anonymized member")
                info = zipfile.ZipInfo(name, date_time=(2026, 12, 30, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, data)

            add("README.md", INSTRUCTIONS.encode())
            for path, data in committed_files():
                if path.suffix != ".pdf":
                    data = public_text(path, data.decode("utf-8")).encode("utf-8")
                add(scrub(path.as_posix()), data)
            count = len(zf.infolist())
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
        audit(root)
        cold_test(root)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.replace(out)
    print(f"PASS: {count} members scanned and cold-tested. {out} sha256={digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/icml2027_zipmix_anonymous_supplement.zip"))
    build(parser.parse_args().out.resolve())
