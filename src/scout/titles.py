"""Job title helpers: matching, shortening and merging."""

from __future__ import annotations

import re

_VAGUE_ANSWERS = {"any", "not sure", "unsure", "idk", "whatever", "anything", "none", "-", ""}

# Seniority tokens dropped when broadening a job title.
_SENIORITY_WORDS = {"senior", "lead", "junior", "jr", "jr.", "staff", "principal"}

# Related/generalized titles used on the first broaden retry (drop seniority,
# then related titles). Kept small and deterministic.
_RELATED_TITLES: dict[str, list[str]] = {
    "data analyst": ["business analyst", "analytics", "data scientist"],
    "business analyst": ["data analyst", "analytics reporting"],
    "software engineer": ["developer", "software developer", "programmer"],
    "senior software engineer": ["software engineer", "developer", "programmer"],
    "data scientist": ["data analyst", "machine learning engineer"],
    "machine learning engineer": ["data scientist", "data analyst"],
    "product manager": ["program manager", "product owner"],
    "devops engineer": ["site reliability engineer", "platform engineer"],
    "frontend engineer": ["ui developer", "web developer"],
    "backend engineer": ["api developer", "software developer"],
}


def _is_vague(answer: str | None) -> bool:
    if not answer:
        return True
    return answer.strip().lower() in _VAGUE_ANSWERS


def _strips_seniority(role: str) -> str:
    """Return the role with seniority tokens removed ('Senior Data Analyst' -> 'Data Analyst')."""
    words = [w for w in role.split() if w.strip(".,").lower() not in _SENIORITY_WORDS]
    return " ".join(words).strip() or role


# Job nouns: an answer that already contains one is used as a full title.
# Seniority tokens (senior/lead/staff/principal/junior) are NOT job nouns.
_JOB_NOUNS: set[str] = {
    "engineer", "analyst", "developer", "scientist", "manager", "designer",
    "architect", "consultant", "specialist", "administrator", "assistant",
    "director", "officer", "representative", "coordinator",
    "technician", "advisor",
}

# Senior-level tokens: only these count as senior-level for the outlook.
SENIOR_LEVEL: set[str] = {"senior", "lead", "staff", "principal"}


def _has_job_noun(text: str) -> bool:
    return any(
        word.strip(".,").lower() in _JOB_NOUNS
        for word in (text or "").split()
    )


def _extract_noun(text: str) -> str | None:
    for word in (text or "").split():
        w = word.strip(".,")
        if w.lower() in _JOB_NOUNS:
            return w
    return None


def _merge_role(answer: str, original_role: str) -> str:
    """Merge a role answer into the original request role.

    A full title (contains a job noun) is used as-is. If the answer has no job
    noun, keep the noun from the original request so "Engineer" + "Software"
    becomes "Software Engineer".
    """
    answer = (answer or "").strip()
    original_role = (original_role or "").strip()
    if not answer:
        return original_role
    if _has_job_noun(answer):
        return answer
    noun = _extract_noun(original_role)
    if noun:
        return f"{answer} {noun}".strip()
    return answer


# ---------------------------------------------------------------------------
# filter_relevant
# ---------------------------------------------------------------------------

def _title_words(title: str) -> set[str]:
    """Lowercase words of a title with common spellings unified."""
    text = title.lower()
    text = re.sub(r"\bsr\b\.?", "senior", text)
    text = re.sub(r"\bjr\b\.?", "junior", text)
    text = re.sub(r"\b(front|back)[ -]end\b", r"\1end", text)
    return {w.rstrip("s") if len(w) > 3 else w
            for w in re.findall(r"[a-z0-9+#.]*[a-z0-9+#]", text)}


def _title_matches(variant: str, title: str) -> bool:
    """True when the posting title is the searched role (or a close form).

    All role words of the variant must be in the title, or the title must be a
    shorter form of the variant ("Analyst"). A senior-level search only keeps
    senior-level titles; a junior search drops senior ones.
    """
    def same(text: str) -> str:
        # Common ways of writing the same job.
        text = re.sub(r"\bml\b", "machine learning", text.lower())
        return re.sub(r"\bsoftware (developer|development engineer)\b",
                      "software engineer", text)

    variant, title = same(variant), same(title)
    senior = _title_words(" ".join(SENIOR_LEVEL))
    levels = senior | {"junior"}
    wanted, got = _title_words(variant), _title_words(title)
    core = wanted - levels
    level = wanted & levels
    if not core or not got:
        return False
    if level & senior and not got & senior:
        return False
    if "junior" in level and got & senior:
        return False
    if core <= got:
        return True
    return got <= core and bool(got & _title_words(" ".join(_JOB_NOUNS)))


# ---------------------------------------------------------------------------
# broaden_query  (broadens the search plan, never the original request)
# ---------------------------------------------------------------------------

def base_role(role: str) -> str:
    """The role with seniority tokens removed."""
    return _strips_seniority(role)


def _shorten_title(title: str) -> str | None:
    """Return a shorter form of a multi-word title by dropping the leading word.

    'quantum computing engineer' -> 'computing engineer'. Returns None for
    single-word titles that cannot be shortened.
    """
    words = [w for w in (title or "").split() if w.strip()]
    if len(words) <= 1:
        return None
    return " ".join(words[1:])


def _merge_variants(existing: list[str], *additions: str) -> list[str]:
    """Merge new title variants into the ones searched so far, deduped.

    The original title is never dropped: every variant searched at any stage
    stays in the list so filter_relevant can match postings from every title
    searched so far.
    """
    merged: list[str] = []
    seen: set[str] = set()
    for v in [*existing, *additions]:
        v = str(v).strip().lower()
        if v and v not in seen:
            seen.add(v)
            merged.append(v)
    return merged

