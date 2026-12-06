"""Find which of the engineer's skills and categories a text refers to.

Used by search (an extra ranked list of chunks tagged with those skills/categories).
Combines:
- common interview/JD vocabulary ("infrastructure as code" -> Terraform), see `vocabulary.py`;
- direct skill names and aliases (short names like "Go" or "AI" must match case-exactly,
  so the verb "go" does not count);
- category names ("AI & GenAI" via "AI", "Database Design & Migration" via "database").
"""

import re
from dataclasses import dataclass, field

from resumefit.experience.lookup import NOT_USED
from resumefit.experience.models import ExperienceFile
from resumefit.vocabulary import normalise, targets_for

SHORT_NAME = 3  # names this short must match with exact capitalisation
_GENERIC_CATEGORY_WORDS = {
    "engineering",
    "development",
    "design",
    "and",
    "&",
    "quality",
    "productivity",
}


@dataclass
class Tags:
    skills: set[str] = field(default_factory=set)
    categories: set[str] = field(default_factory=set)
    # Categories matched only by a generic word ("API", "backend"), not by a named skill or
    # vocabulary term. Too weak to imply experience on their own.
    generic_categories: set[str] = field(default_factory=set)

    def specific(self) -> "Tags":
        """Only named skills and vocabulary matches."""
        return Tags(set(self.skills), self.categories - self.generic_categories)

    def __bool__(self) -> bool:
        return bool(self.skills or self.categories)

    def labels(self) -> list[str]:
        return sorted(self.categories) + sorted(self.skills)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9.+#/-]+", text.lower()))


def _mentions(text: str, name: str) -> bool:
    if len(name) <= SHORT_NAME:
        return re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", text) is not None
    return re.search(rf"(?<![\w.]){re.escape(name.lower())}(?![\w])", text.lower()) is not None


def resolve_tags(data: ExperienceFile, text: str) -> Tags:
    tags = Tags()
    skill_names = [s.name for s in data.skills]

    for target in targets_for(text):
        kind, _, value = target.partition(":")
        if kind == "skill":
            tags.skills.add(value)
        elif kind == "skill-prefix":
            tags.skills.update(name for name in skill_names if name.startswith(value))
        elif kind == "category":
            tags.categories.add(value)

    for skill in data.skills:
        if any(_mentions(text, n) for n in [skill.name, *skill.aliases]):
            tags.skills.add(skill.name)

    asked = _words(normalise(text))
    for category in data.categories:
        words = _words(category.name) - _GENERIC_CATEGORY_WORDS
        if words and words <= asked and category.name not in tags.categories:
            tags.categories.add(category.name)
            tags.generic_categories.add(category.name)

    # Vocabulary targets only count when they exist in this person's data.
    tags.skills &= set(skill_names)
    tags.categories &= {c.name for c in data.categories}
    tags.generic_categories &= tags.categories
    return tags


def tagged_project_ids(data: ExperienceFile, tags: Tags) -> dict[str, list[str]]:
    """Project id -> matching tag labels. Skills only count when used, not just discussed."""
    matches: dict[str, list[str]] = {}
    for project in data.projects:
        for link in project.skills:
            if link.name in tags.skills and link.involvement.value not in NOT_USED:
                matches.setdefault(project.id, []).append(link.name)
        for name in project.categories:
            if name in tags.categories:
                matches.setdefault(project.id, []).append(name)
    return matches
