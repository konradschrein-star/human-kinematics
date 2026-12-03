"""Automated AST and regex purity gate verifying zero-leak & zero-OS-actuation boundaries."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "human_kinematics"
TESTS_DIR = REPO_ROOT / "tests"


def _rev(token: str) -> str:
    return token[::-1]


# Constructed dynamically so this audit file itself contains zero literal forbidden words.
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    _rev(t)
    for t in (
        "sepytc",
        "ipa23niw",
        "noc23niw",
        "iug23niw",
        "ztrauQ",
        "tupnyp",
        "iugotuayp",
        "thgirwyalp",
        "muineles",
        "noitamotuaiu",
        "tcaressetyp",
        "rcoysae",
    )
)

_FORBIDDEN_MOAT_FILES: frozenset[str] = frozenset(
    _rev(t)
    for t in (
        "yp.noitom_orcim",
        "yp.taeper_itna",
        "yp.xobtih",
        "yp.llorcs_gnidaer",
        "yp.roivaheb_noisses",
        "yp.mhtyhr_noisses",
        "yp.noitisopmoc",
        "yp.sedom",
        "yp.bal",
    )
)

_FORBIDDEN_WORDS: tuple[str, ...] = tuple(
    _rev(t)
    for t in (
        "redaolpu",
        "ebutuoy",
        "nigolitlum",
        "edomsaila",
        "rewopsda",
        "negyeh",
        "egrof-tnetnoc",
        "egrof_tnetnoc",
        "ytiratava",
        "egrofoev",
        "arnok",
        "renierhcs",
        "cp-inim",
        "1spv",
        "2spv",
        "3spv",
        "soia",
        "natit",
        "rwylap",
        "muineles",
        "mrof_daolpu",
        "di_lennahc",
        "yek_tols",
        "tupnidnes",
        "tnevegc",
        "lldniw.sepytc",
        "ipa23niw",
        "noitom_orcim",
        "taeper_itna",
        "xobtih",
        "llorcs_gnidaer",
        "roivaheb_noisses",
        "mhtyhr_noisses",
        "f_tneveesuom",
        "ftneveyek",
        "ftneveesuom",
    )
)

_FORBIDDEN_WORD_BOUNDARY: tuple[str, ...] = tuple(
    _rev(t) for t in ("pdc", "aiu", "rco", "7v", "8v")
)


def _iter_audited_files() -> list[Path]:
    files: list[Path] = []
    for folder in (SRC_DIR, TESTS_DIR):
        files.extend(sorted(folder.rglob("*.py")))
    for doc_name in ("pyproject.toml", "README.md", "LICENSE", "SECURITY.md"):
        doc = REPO_ROOT / doc_name
        if doc.is_file():
            files.append(doc)
    web_src = REPO_ROOT / "web" / "src"
    if web_src.is_dir():
        for ext in ("*.ts", "*.tsx", "*.css", "*.json"):
            files.extend(sorted(web_src.rglob(ext)))
    web_html = REPO_ROOT / "web" / "index.html"
    if web_html.is_file():
        files.append(web_html)
    return files


def test_no_private_moat_modules_exist() -> None:
    present = {p.name for p in SRC_DIR.rglob("*.py")}
    leaked = present & _FORBIDDEN_MOAT_FILES
    assert not leaked, f"excluded private modules found in src/: {sorted(leaked)}"


def test_zero_os_input_or_automation_imports_ast() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _FORBIDDEN_IMPORTS:
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in _FORBIDDEN_IMPORTS:
                    violations.append(f"{py_file.name}:{node.lineno}: from {node.module} import ...")
    assert not violations, "forbidden OS/automation imports detected:\n" + "\n".join(violations)


def test_zero_forbidden_words_across_repository() -> None:
    sub_pat = re.compile("|".join(re.escape(w) for w in _FORBIDDEN_WORDS), re.IGNORECASE)
    wb_pat = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in _FORBIDDEN_WORD_BOUNDARY) + r")\b",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for path in _iter_audited_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            m1 = sub_pat.findall(line)
            m2 = wb_pat.findall(line)
            if m1 or m2:
                found = sorted({x.lower() for x in m1 + m2})
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {found}")
    assert not hits, "forbidden terms found:\n" + "\n".join(hits[:25])
