"""Small lookups over an experience file."""

import re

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


VENDOR_PREFIXES = ("Google Cloud ", "Google ", "Amazon ", "AWS ", "Azure ", "Microsoft ", "Apache ")


def short_forms(skill_name: str) -> set[str]:
    """How a resume may shorten a vendor-prefixed skill: "Google Cloud Pub/Sub" -> "Cloud Pub/Sub",
    "Pub/Sub". A single generic word ("Google Cloud Storage" -> "Storage") is not a short form."""
    forms = set()
    for prefix in VENDOR_PREFIXES:
        if skill_name.startswith(prefix):
            rest = skill_name[len(prefix) :].strip()
            if len(rest.split()) >= 2 or re.search(r"[^A-Za-z ]", rest):
                forms.add(rest)
    return forms
