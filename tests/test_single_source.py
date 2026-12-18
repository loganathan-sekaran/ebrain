"""PLAN.md is the only place that holds gate thresholds and horizon month ranges.

A maintained doc that restates one fails this test. Legacy docs are exempt until they are
rewritten (TRK-17 to TRK-23) or archived; remove a doc from EXEMPT once it is rewritten.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

EXEMPT = {
    "docs/PLAN.md",  # the source of truth itself
    "docs/12-project-plan-review-and-recommendations.md",  # historical tracker
    "docs/13-design-review-2026-11.md",  # review record; quotes old thresholds
    "docs/01-feasibility-analysis.md",
    "docs/03-developmental-phases.md",
    "docs/04-implementation-roadmap.md",
    "docs/05-technical-stack.md",
    "docs/06-challenges-and-solutions.md",
    "docs/07-model-cloning-and-knowledge-transfer.md",
    "docs/08-tech-stack-decision-framework.md",
    "docs/10-computational-advantages-and-tool-use.md",
    "docs/11-philosophy-best-of-both-worlds.md",
    "docs/appendix-a-bio-inspired-neuron-research-branch.md",
    "docs/appendix-b-architecture-v1-unscheduled.md",
}

FENCE = re.compile(r"^```.*?^```", re.S | re.M)
NUMBER = r"\d[\d,]*(?:\.\d+)?"
DASH = r"(?:[\u2013-]|to)"
RULES = {
    "horizon month range": re.compile(rf"\bmonths?\s+\d+\s*{DASH}\s*\d+", re.I),
    "margin restated": re.compile(
        rf"\b(?:beats?|beating)\b.*\bby\s*\**\s*(?:≥|>=|>)?\s*{NUMBER}\s*points?", re.I
    ),
    "non-inferiority margin restated": re.compile(
        rf"non-inferior.*\bwithin\s*\**\s*{NUMBER}\s*points?", re.I
    ),
    "AUROC threshold restated": re.compile(r"AUROC\**\s*\**(?:≥|>=|>|of)\s*0?\.\d", re.I),
    "percentage range restated": re.compile(rf"\b\d+\s*{DASH}\s*\d+\s*%"),
    "horizon total restated": re.compile(rf"(?:≤|<=|cap of|capped at)\s*{NUMBER}\s*GPU-h", re.I),
}
GATE = re.compile(r"\bGate\s*[123]\b")
# On a line about a gate, any threshold-like number counts. "p < 0.05" is a statistic, not a gate.
GATE_NUMBER = re.compile(
    rf"(?<!\bp )(?<!\bp)(?:≥|≤|>=|<=|(?<![-=])>|<)\s*{NUMBER}"
    rf"|\b(?:needs?|requires?|reach(?:es)?|at least)\s+{NUMBER}\s*%|\b\d+\s+escapes",
    re.I,
)


def _maintained() -> list[Path]:
    files = [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]
    return sorted(
        f
        for f in files
        if str(f.relative_to(ROOT)) not in EXEMPT and "archive" not in f.relative_to(ROOT).parts
    )


def _violations(text: str) -> list[str]:
    found = []
    for raw in FENCE.sub("", text).splitlines():
        line = raw.lstrip("> ")
        for name, rule in RULES.items():
            if rule.search(line):
                found.append(f"{name}: {raw.strip()[:100]}")
        if GATE.search(line) and GATE_NUMBER.search(line):
            found.append(f"gate threshold restated: {raw.strip()[:100]}")
    return found


@pytest.mark.parametrize("md", _maintained(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_restated_plan_numbers(md: Path) -> None:
    found = _violations(md.read_text())
    assert not found, f"{md.name} restates PLAN.md numbers; link to PLAN.md instead: {found}"


def test_exempt_files_exist() -> None:
    missing = [f for f in EXEMPT if not (ROOT / f).exists()]
    assert not missing, f"stale EXEMPT entries: {missing}"


@pytest.mark.parametrize(
    "line",
    [
        "Gate 1 needs ACC ≥ 2 points",
        "Gate 1: ACC≥2",
        "Gate 2 needs 80% success",
        "Gate 3 requires 0 escapes",
        "H1 runs in Months 1\u20133",
        "H1 covers months 1 to 3",
        "beats the control by ≥ 2 points",
        "must beat the control by 2 points",
        "BWT is non-inferior to the control within 1 point",
        "AUROC ≥ 0.90",
        "single-pass accuracy of 20\u201360%",
        "H1 has a cap of 400 GPU-hours",
    ],
)
def test_rules_catch_restatements(line: str) -> None:
    assert _violations(line)


@pytest.mark.parametrize(
    "line",
    [
        "Gate 1 fails (p < 0.05)",
        "each Gate 1 condition is reported with its 95% CI",
        "Gate 1 conditions are in PLAN.md -> see section 3.1",
        "reproduce the reference number to within 3 points",
        "the last 10% of each task is its validation slice",
        "Month 2 of Horizon 1: growth",
    ],
)
def test_rules_allow_ordinary_text(line: str) -> None:
    assert not _violations(line)
