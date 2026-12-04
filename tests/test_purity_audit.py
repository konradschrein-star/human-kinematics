"""Automated AST and salted SHA-256 purity gate verifying zero-leak & zero-OS-actuation boundaries."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "human_kinematics"
TESTS_DIR = REPO_ROOT / "tests"

_AUDIT_SALT = b"human-kinematics:purity-gate:v2:"
_SPAN_RE = re.compile(r"[a-z0-9_.-]+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_SUBSTRING_LENGTHS: tuple[int, ...] = tuple(range(4, 17))


def _digest(token: str, salt: bytes = _AUDIT_SALT) -> str:
    return hashlib.sha256(salt + token.lower().encode("utf-8")).hexdigest()


# Salted SHA-256 digests of forbidden OS-input/automation top-level module names.
_FORBIDDEN_IMPORT_HASHES: frozenset[str] = frozenset(
    {
        "221a02ba96fcba3b68e9e06bd4c42eb1ae4b9906fa2b152c892718f0e4827c4c",
        "348b3a32217ee5328685e2363b017c6bacb4253c9fa824be47058d06901df310",
        "4fe11c76ac2383e885baf1e60c6a30856cc4af8e13e5921b3a24c1ff10b74c87",
        "51dbaa1387f465510a6ae6a8a11733d1540c397dcd993e0c3ad9e0bcecfd3d09",
        "52ef1e99ff212e5663213f12f3be3bd626f5fafefd35988123342dbe03fc1cc9",
        "58e2f3343906a5a122c0982011af945de43bd2c2238bbd2baab830b1c7cb18c5",
        "79fa9623f96a44e8198178c6b8f36152bdfe09e380687c8c369bb138f8b2bb27",
        "b9dd413f9092627c1f27b20d0bb1a16da163d5a5ed607f26319dbc899e5cb313",
        "c276384f8d7c8e98200fe0d5a9122b0234db214b93452a506956519ebe48375c",
        "c69b77485b4298d12d6c4a62a3c9ef66b3a7804c13cdd53b9f11417427b94d57",
        "d6c7429e3b3182274ba8a8c7cc9ccdd2c9400dcb9e940d204fd7b9d958ae2208",
        "e3d3d6a478efbeba004027e89324555dfa57f8695e1d2c9a8fcdce03740bdf43",
    }
)

# Salted SHA-256 digests of excluded non-public module filenames under src/.
_FORBIDDEN_MOAT_FILE_HASHES: frozenset[str] = frozenset(
    {
        "396174f20ab60503b193c28d4911ea2873b5fac017e03ed0129aaa9628a994bb",
        "3a973932319deba72aee9499aeea27c761e91aaba46ced05d519cb377673382c",
        "5482a6a5c69565a21bbeaf4a1b2ae9c76f5b3bc014b9136c9c54f1b8d7fe78ac",
        "5b4177c79ea815bb14d0138d853734442c67443b10b0478d1cfa0518cd631ba4",
        "6cbeb8791ecdbaa670dd8240a0ddbc06ac19112891013158c9f7bac98237311e",
        "7710c4d82c471c09f29552b6a398c92cab6f727e73c7ed5835507b5c72959657",
        "7dd177cc42dc6658f816d11bcade213d56e0d4c1cb44752dcf920a94c07c1120",
        "d403b7580149521f14d74315eccbba50ad65aff5e53d0709fb5e13433d8926ae",
        "dcfc2b5c2a9a63e95cfc2e16f14ba4c45631047c784cc7ddc3f1e277e827806a",
    }
)

# Salted SHA-256 digests of forbidden lowercased substrings / stems across all audited files.
_FORBIDDEN_SUBSTRING_HASHES: frozenset[str] = frozenset(
    {
        "068b6f51d37df0b847d0107046ce1c5b6477d29c5a56b1b1e62e0309ee4a1d06",
        "0b77f89d312fc0f5824eceeb6f63776e53a37ecd03f786a7417c39df517d8cd6",
        "0b981b9452469bf1c5323759cb147b9533f74797d8534fa78048d3a0d99c26da",
        "1f23f79caebd1f570ceb970d7af4b9b614bf86254528b5a93ef0f043fca19cd5",
        "23c6c42aa1cdbe462b6aa02ec02039fe68f5ace65e89facb04f7eea8ff0eb982",
        "31aac42e7070228b303c415bb6ef7ec5a4839d9f9128bbb8babbb8aa391da197",
        "33f9e1330e641a80e80d772643bf609aaae43aff2a441af9119174312070e56b",
        "4906fdb2f48a7b97a16a642f537c4a46ea3a3cdfaf5ae0294413899f88328b74",
        "4e4b8e56b3dbffa64ec5293e4df7d2e4554accfc774d388fac9dbc8cc43d8e3d",
        "51dbaa1387f465510a6ae6a8a11733d1540c397dcd993e0c3ad9e0bcecfd3d09",
        "58c9dc0e41a1644c44750f7d4d9b2bd30f8e44492b4232ceeb6ade8a0a43a5b3",
        "58e2f3343906a5a122c0982011af945de43bd2c2238bbd2baab830b1c7cb18c5",
        "5be625cf998affa798badb95d7d1be9527ff9b1e9d78f4dd21fbc0cec0fd69b3",
        "5d6799a572bb5fc299d28681e5f02a389493e3bf333bcdfca443fbd1da9a9ae0",
        "608680307cc794df1e8fcd9ae674b46efa1b6856777b2d2b047b59254f159d8e",
        "68a118ba780d8a35331655459b92592fd208115d27c460044764f6ad2bff9ced",
        "6f945f260d7a60d1906aeb8d17748f22af90ab18e85d6dfa4de7545c854781bb",
        "8999f9313ad3ee28671bad2f26f442b4b17cdbb44d52526317cbede008b37f76",
        "8ecabba14256bb7b5fd31246cac276058d905ec4b6d19761078e1840db591f26",
        "941b31c610c9069229338053fddeb1c58c867341b6b639bc95a736539732245f",
        "98f7cc1614bae1f44ebe14c2be3e770e328c6919b18569a21b3a460b3f4a2ca2",
        "9dd1ac81d4f090164819daa1138c6a56903a709abb69f730e33531e922193a77",
        "a41ef918ec97cdc57fd85de4e3d8198a633d38a0bc9f1538f8f860fdd78e086b",
        "a83ce83f85ef924a8786c8ccc77b2c507f8439e1fc75014bb97610fbbe714c4b",
        "ab0c06ef54c2ad261587a0cf2e4e5af9708630b595d34f8037e88c92594872be",
        "aea9dfb8c18f1819ddab5f1de99161c00ed3710802e8b67964d50d8c1897dd23",
        "bfc586c88b39cc52d39e12747a470eb63c06dcff2d689a86f0c8ffeef0c2285f",
        "c700e9fd9e6a89983a48e29fed01d818417e72cda711faea2f895b9d5bad38f1",
        "cfff72c6d29a637da13b3c80eb4533cc1fcbbd22b97a527932a4a57c10c58b6d",
        "d47e1a0d439a68371d2202dcd5a2402e56f37117d0890e24185b9b8b2a552534",
        "d6c7429e3b3182274ba8a8c7cc9ccdd2c9400dcb9e940d204fd7b9d958ae2208",
        "deefbe560bfa7a6f0eea6ca6735b70301927d236380e86307174ace10acc1bc5",
        "e04ad4392bb01255a742cc59176745599e407bb0edeb47b53ce3b1152de0c34c",
        "e5e5c23ec41a83d25b52e10f1dd8579cd3483a9e04c8d91f70f8d93681f43588",
        "ea9f91ad00f83b0865160614341a82488ae3fe802a70a3422bd63a023aa8cbe1",
        "f7e78802ff81d2330d31fa6f21a18ca095ec215e0881491ce54a72e9dd61270b",
        "f7f9567e55d042f5bbcfafe1933abbd68ac296291ef875c74fe82185dda05d3d",
        "f82a4e2d3e1fedb021f05ffca9eafd7e2764ed93188621732ba6796c9d6d97ff",
    }
)

# Salted SHA-256 digests of forbidden standalone word-boundary tokens.
_FORBIDDEN_BOUNDARY_HASHES: frozenset[str] = frozenset(
    {
        "18f4e7e4ec3324231bdad5fee115f1c540670fe486982143aa27f1c5560a0b66",
        "39edba21071fb4d60fdf6c64d75ee3b2ca4036228f27506c5d1999586ea062b3",
        "584658ae801b5d73b5d4924b7134289768b1d3464f143954dd00d197caddf978",
        "ae41935f1959d7620d55fa42a3621d5a1742a45ef743d8e7589d06168dbecb96",
        "e38b00d0fbeb1a950f30d666cf251d60393d514e386fe0d9fd725e7be469b07d",
    }
)


def _iter_audited_files() -> list[Path]:
    files: set[Path] = set()
    for folder in (SRC_DIR, TESTS_DIR):
        files.update(folder.rglob("*.py"))
    for doc_name in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "SECURITY.md",
        "METHODOLOGY.md",
        "CITATION.bib",
    ):
        doc = REPO_ROOT / doc_name
        if doc.is_file():
            files.add(doc)
    notebooks_dir = REPO_ROOT / "notebooks"
    if notebooks_dir.is_dir():
        for ext in ("*.ipynb", "*.py", "*.md"):
            for path in notebooks_dir.rglob(ext):
                if ".ipynb_checkpoints" not in path.parts:
                    files.add(path)
    github_dir = REPO_ROOT / ".github"
    if github_dir.is_dir():
        for ext in ("*.yml", "*.yaml", "*.md", "*.json"):
            files.update(github_dir.rglob(ext))
    web_src = REPO_ROOT / "web" / "src"
    if web_src.is_dir():
        for ext in ("*.ts", "*.tsx", "*.css", "*.json"):
            files.update(web_src.rglob(ext))
    for web_root_file in ("index.html", "package.json"):
        candidate = REPO_ROOT / "web" / web_root_file
        if candidate.is_file():
            files.add(candidate)
    return sorted(files)


def _scan_lines_for_forbidden_hashes(
    lines: list[str],
    *,
    substring_hashes: frozenset[str],
    boundary_hashes: frozenset[str],
    substring_lengths: tuple[int, ...] = _SUBSTRING_LENGTHS,
    salt: bytes = _AUDIT_SALT,
    safe_spans: set[str] | None = None,
    safe_subs: set[str] | None = None,
    safe_words: set[str] | None = None,
) -> list[tuple[int, list[str]]]:
    spans_cache = safe_spans if safe_spans is not None else set()
    subs_cache = safe_subs if safe_subs is not None else set()
    words_cache = safe_words if safe_words is not None else set()
    sha256 = hashlib.sha256

    matches: list[tuple[int, list[str]]] = []
    for lineno, line in enumerate(lines, 1):
        low = line.lower()
        found: list[str] = []

        for tok in _WORD_RE.findall(low):
            if tok in words_cache or not tok.islower():
                continue
            if sha256(salt + tok.encode("utf-8")).hexdigest() in boundary_hashes:
                found.append(tok)
            else:
                words_cache.add(tok)

        for span in _SPAN_RE.findall(low):
            if span in spans_cache or not span.islower():
                continue
            span_hit = False
            span_len = len(span)
            for n in substring_lengths:
                if n > span_len:
                    break
                for idx in range(span_len - n + 1):
                    sub = span[idx : idx + n]
                    if sub in subs_cache:
                        continue
                    if sha256(salt + sub.encode("utf-8")).hexdigest() in substring_hashes:
                        found.append(sub)
                        span_hit = True
                    else:
                        subs_cache.add(sub)
            if not span_hit:
                spans_cache.add(span)

        if found:
            matches.append((lineno, sorted(set(found))))
    return matches


def test_no_private_moat_modules_exist() -> None:
    leaked = sorted(
        p.name for p in SRC_DIR.rglob("*.py") if _digest(p.name) in _FORBIDDEN_MOAT_FILE_HASHES
    )
    assert not leaked, f"excluded private modules found in src/: {leaked}"


def test_zero_os_input_or_automation_imports_ast() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if _digest(top) in _FORBIDDEN_IMPORT_HASHES:
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod and _digest(mod) in _FORBIDDEN_IMPORT_HASHES:
                    violations.append(f"{py_file.name}:{node.lineno}: from {node.module} import ...")
    assert not violations, "forbidden OS/automation imports detected:\n" + "\n".join(violations)


def test_zero_forbidden_words_across_repository() -> None:
    safe_spans: set[str] = set()
    safe_subs: set[str] = set()
    safe_words: set[str] = set()
    hits: list[str] = []

    for path in _iter_audited_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        line_hits = _scan_lines_for_forbidden_hashes(
            lines,
            substring_hashes=_FORBIDDEN_SUBSTRING_HASHES,
            boundary_hashes=_FORBIDDEN_BOUNDARY_HASHES,
            safe_spans=safe_spans,
            safe_subs=safe_subs,
            safe_words=safe_words,
        )
        for lineno, found in line_hits:
            hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {found}")

    assert not hits, "forbidden terms found:\n" + "\n".join(hits[:25])


def test_audited_file_coverage_includes_docs_notebooks_workflows_and_web() -> None:
    audited_rel = {p.relative_to(REPO_ROOT).as_posix() for p in _iter_audited_files()}
    for required in (
        "METHODOLOGY.md",
        "CITATION.bib",
        "SECURITY.md",
        "README.md",
        "pyproject.toml",
        "notebooks/sigma_lognormal_walkthrough.ipynb",
        ".github/workflows/pages.yml",
        "web/index.html",
        "web/package.json",
    ):
        assert required in audited_rel, f"purity audit missed required path: {required}"


def test_purity_hash_scanner_catches_synthetic_tokens_and_boundaries() -> None:
    test_salt = b"synthetic-unit-test-salt:"
    sub_hashes = frozenset(
        {
            _digest("probealpha", test_salt),
            _digest("beta-gamma", test_salt),
            _digest("mod.subapi", test_salt),
        }
    )
    wb_hashes = frozenset({_digest("qx", test_salt), _digest("z9k", test_salt)})
    sample_lines = [
        "clean scientific kinematics line with qx_extended identifier",
        "embedded MyProbeAlphaRunner token in camelCase",
        "hyphenated host beta-gamma-02.local reference",
        "dotted call mod.subapi.invoke()",
        "standalone boundary token Z9K in uppercase",
    ]
    found = _scan_lines_for_forbidden_hashes(
        sample_lines,
        substring_hashes=sub_hashes,
        boundary_hashes=wb_hashes,
        salt=test_salt,
    )
    assert found == [
        (2, ["probealpha"]),
        (3, ["beta-gamma"]),
        (4, ["mod.subapi"]),
        (5, ["z9k"]),
    ]


def test_web_index_has_no_external_cdn_requests() -> None:
    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8").lower()
    assert "fonts.googleapis.com" not in html
    assert "fonts.gstatic.com" not in html
    assert "https://" not in html
    assert "http://" not in html
