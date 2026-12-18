"""Identify evaluated source and dependencies, including an uncommitted working tree."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def provenance(manifest: Path) -> dict:
    """Hash source bytes instead of treating a parent git commit as the tested code."""
    package = Path(__file__).resolve().parents[1]
    source_hash = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".md"):
            source_hash.update(path.relative_to(package).as_posix().encode() + b"\0")
            source_hash.update(path.read_bytes() + b"\0")
    dependencies = {}
    for name in ("quakecoord", "pydantic", "networkx", "httpx"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    lock = manifest.resolve().parent.parent / "uv.lock"
    return {
        "source_sha256": source_hash.hexdigest(),
        "source_hash_method": "sorted package .py/.md: relative path + NUL + bytes + NUL",
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
        "dependencies": dependencies,
    }
