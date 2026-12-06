"""Small lookups over an experience file."""

from resumefit.experience.models import ExperienceFile, Involvement

INVOLVEMENT_RANK = {member.value: rank for rank, member in enumerate(Involvement)}
"""Involvement -> rank, strongest (implemented) first."""

NOT_USED = {"discussed", "mentioned"}
"""Involvement levels that are not practical experience."""


def skill_lookup(data: ExperienceFile) -> dict[str, str]:
    """Lower-cased skill name or alias -> canonical skill name."""
    lookup: dict[str, str] = {}
    for skill in data.skills:
        lookup[skill.name.casefold()] = skill.name
    for skill in data.skills:
        for alias in skill.aliases:
            lookup.setdefault(alias.casefold(), skill.name)
    return lookup


def project_names(data: ExperienceFile) -> dict[str, str]:
    return {p.id: p.name for p in data.projects}
