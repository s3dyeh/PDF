"""Documentation shipped with the installed distribution."""

from importlib.resources import files

from .resources import message

DOCUMENTATION_TOPICS = ("index", "flow", "flow-ar", "customization", "vllm", "api", "benchmarks")


def documentation(topic: str = "index") -> str:
    """Return an installed Markdown guide by its documented topic name."""
    if topic not in DOCUMENTATION_TOPICS:
        raise ValueError(message("error.unknown_documentation_topic", topic=topic))
    return files("s3dyeh").joinpath("docs", f"{topic}.md").read_text(encoding="utf-8")
