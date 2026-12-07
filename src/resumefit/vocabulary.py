"""Common interview vocabulary mapped to the words used in experience data.

Interviewers and job descriptions say "distributed systems" or "message queues";
PR-derived data says "Pub/Sub", "Cloud Tasks" or "dead-letter queue". Embeddings
don't always bridge that gap, so the most common terms are mapped explicitly.

Targets are "skill:<name>", "skill-prefix:<prefix>" or "category:<name>".
"""

import re

# Words that carry no meaning for matching ("Python fundamentals" -> "python").
FILLER = {
    "fundamentals",
    "basics",
    "best",
    "practices",
    "practice",
    "experience",
    "development",
    "programming",
    "platform",
    "platforms",
    "tooling",
    "tools",
    "concepts",
    "principles",
    "knowledge",
    "skills",
    "core",
    "advanced",
    "strong",
    "solid",
    "hands-on",
    "working",
}

_QUEUES = ["skill:Google Cloud Pub/Sub", "skill:Google Cloud Tasks", "skill:Dead Letter Queues"]
_AI = ["category:AI & GenAI"]

TERMS: dict[str, list[str]] = {
    "distributed systems": ["category:System Design", "category:Reliability & Observability"],
    "distributed system": ["category:System Design", "category:Reliability & Observability"],
    "microservices": ["category:System Design", "category:Reliability & Observability"],
    "message queues": _QUEUES,
    "message queue": _QUEUES,
    "messaging": _QUEUES,
    "queues": _QUEUES,
    "event-driven": _QUEUES,
    "pub/sub": _QUEUES,
    "containerization": ["skill:Docker"],
    "containerisation": ["skill:Docker"],
    "containers": ["skill:Docker"],
    "caching": ["skill:Redis"],
    "testing": ["category:Testing & Quality Engineering"],
    "unit testing": ["category:Testing & Quality Engineering"],
    "error handling": ["category:Reliability & Observability"],
    "fault tolerance": ["category:Reliability & Observability"],
    "resilience": ["category:Reliability & Observability"],
    "monitoring": ["category:Reliability & Observability"],
    "infrastructure as code": ["skill:Terraform"],
    "iac": ["skill:Terraform"],
    "golang": ["skill:Go"],
    "ci/cd": ["skill:GitHub Actions", "skill:CI/CD"],
    "aws": ["skill-prefix:AWS", "skill-prefix:Amazon"],
    "gcp": ["skill-prefix:Google Cloud"],
    "google cloud": ["skill-prefix:Google Cloud"],
    "serverless": [
        "skill:AWS Lambda",
        "skill:Google Cloud Functions",
        "skill:Firebase Cloud Functions",
    ],
    "llm": _AI,
    "llms": _AI,
    "genai": _AI,
    "generative ai": _AI,
    "ai": _AI,
    "machine learning": [],  # explicitly no mapping: ML work is not the same as using LLM APIs
}


def normalise(phrase: str) -> str:
    """Lower-case, drop filler words: "Python fundamentals" -> "python"."""
    words = [w for w in re.findall(r"[a-z0-9.+#/-]+", phrase.lower()) if w not in FILLER]
    return " ".join(words) or phrase.lower().strip()


def targets_for(phrase: str) -> list[str]:
    """Mapped targets for every vocabulary term found in the phrase (whole words)."""
    text = f" {normalise(phrase)} "
    found: list[str] = []
    for term, targets in TERMS.items():
        if re.search(rf"(?<![\w/]){re.escape(term)}(?![\w/])", text):
            found += [t for t in targets if t not in found]
    return found


def terms_in(phrase: str) -> list[str]:
    """The vocabulary terms found in a phrase ("LLM features" -> ["llm"])."""
    text = f" {normalise(phrase)} "
    return [term for term in TERMS if re.search(rf"(?<![\w/]){re.escape(term)}(?![\w/])", text)]
