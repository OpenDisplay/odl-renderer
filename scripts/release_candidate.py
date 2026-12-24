"""Record what a release candidate contains, and refuse to publish anything else.

A candidate is a directory with the built files in dist/ and a record.json that describes them.
Run from the root of a checkout: the project's name comes from its pyproject.toml.

python3 scripts/release_candidate.py record DIR --revision SHA --run-id ID
python3 scripts/release_candidate.py verify DIR --revision SHA --run-id ID --version V --hashes "$(sha256sum *)"
python3 scripts/release_candidate.py check-run --revision SHA < run.json
python3 scripts/release_candidate.py check-tag --revision SHA --version V
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

RECORD_FILE = "record.json"


def _project() -> dict:
    return tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]


def _hash_files(dist: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(dist.iterdir()):
        if not path.is_file():
            sys.exit(f"{path.name} is not a file")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _check_names(names: set[str], project: str, version: str) -> None:
    prefix = f"{re.sub(r'[-_.]+', '_', project).lower()}-{version}"
    sdist = f"{prefix}.tar.gz"
    if sdist not in names:
        sys.exit(f"The source distribution {sdist} is missing")
    wheels = names - {sdist}
    if not wheels:
        sys.exit("There is no wheel")
    for name in sorted(wheels):
        if not (name.startswith(f"{prefix}-") and name.endswith(".whl")):
            sys.exit(f"{name} is not a wheel of {project} {version}")


def _compare_files(files: dict[str, str], expected: dict[str, str], source: str) -> None:
    for name in sorted(files.keys() | expected.keys()):
        if name not in files:
            sys.exit(f"{name} is in the {source} but not in the candidate")
        if name not in expected:
            sys.exit(f"{name} is in the candidate but not in the {source}")
        if files[name] != expected[name]:
            sys.exit(f"{name} has another SHA-256 hash than in the {source}")


def _parse_hashes(text: str) -> dict[str, str]:
    """Read the output of sha256sum. Lines may be joined by spaces, as a web form does."""
    words = text.split()
    hashes = dict(zip(words[1::2], words[::2], strict=False))
    if not words or len(words) % 2 or not all(re.fullmatch("[0-9a-f]{64}", word) for word in words[::2]):
        sys.exit("The approved hashes must be pairs of a SHA-256 hash and a filename")
    if len(hashes) != len(words) // 2:
        sys.exit("The approved hashes name a file twice")
    return hashes


def record(options: argparse.Namespace) -> None:
    project = _project()
    files = _hash_files(options.candidate / "dist")
    _check_names(set(files), project["name"], project["version"])
    content = {
        "project": project["name"],
        "version": project["version"],
        "revision": options.revision,
        "run_id": options.run_id,
        "files": files,
    }
    (options.candidate / RECORD_FILE).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    for name, sha256 in files.items():
        print(f"{sha256}  {name}")


def verify(options: argparse.Namespace) -> None:
    approved = _parse_hashes(options.hashes)
    try:
        content = json.loads((options.candidate / RECORD_FILE).read_text(encoding="utf-8"))
        recorded_files = dict(content["files"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Cannot read {RECORD_FILE}: {error!r}")
    expected = {
        "project": _project()["name"],
        "version": options.version,
        "revision": options.revision,
        "run_id": options.run_id,
    }
    for field, value in expected.items():
        if content.get(field) != value:
            sys.exit(f"The candidate has {field} {content.get(field)!r}, expected {value!r}")
    files = _hash_files(options.candidate / "dist")
    _compare_files(files, recorded_files, "record")
    _compare_files(files, approved, "approved hashes")
    _check_names(set(files), expected["project"], options.version)
    print(f"Verified {len(files)} files of {expected['project']} {options.version}")


def check_run(options: argparse.Namespace) -> None:
    """Check GitHub's own description of the run, which the candidate cannot influence."""
    try:
        run = json.load(sys.stdin)
    except ValueError:
        sys.exit("Cannot read the description of the workflow run")
    expected = {
        "path": ".github/workflows/candidate.yml",
        "event": "workflow_dispatch",
        "conclusion": "success",
        "head_sha": options.revision,
    }
    for field, value in expected.items():
        if run.get(field) != value:
            sys.exit(f"The workflow run has {field} {run.get(field)!r}, expected {value!r}")


def _fetch_tree(ref: str) -> str:
    fetch = subprocess.run(["git", "fetch", "--quiet", "--no-tags", "origin", ref])
    if fetch.returncode:
        sys.exit(f"Cannot fetch {ref}")
    command = ["git", "rev-parse", "--verify", "FETCH_HEAD^{tree}"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def check_tag(options: argparse.Namespace) -> None:
    """Compare trees, not commits: merging the release pull request makes a new commit."""
    tag = f"{_project()['name']}-v{options.version}"
    if _fetch_tree(f"refs/tags/{tag}") != _fetch_tree(options.revision):
        sys.exit(f"The source of {tag} differs from the candidate's revision {options.revision}")
    print(f"{tag} has the same source as {options.revision}")


def _matching(pattern: str, description: str):
    def parse(value: str) -> str:
        if not re.fullmatch(pattern, value):
            raise argparse.ArgumentTypeError(f"{value!r} is not {description}")
        return value

    return parse


def main(arguments: list[str] | None = None) -> None:
    candidate = argparse.ArgumentParser(add_help=False)
    candidate.add_argument("candidate", type=Path)
    candidate.add_argument("--run-id", type=int, required=True)
    revision = argparse.ArgumentParser(add_help=False)
    revision.add_argument("--revision", type=_matching("[0-9a-f]{40}", "a full commit id"), required=True)
    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--version", type=_matching("[0-9][0-9a-z.]*", "a version"), required=True)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("record", parents=[candidate, revision]).set_defaults(run=record)
    verify_parser = commands.add_parser("verify", parents=[candidate, revision, version])
    verify_parser.add_argument("--hashes", required=True)
    verify_parser.set_defaults(run=verify)
    commands.add_parser("check-run", parents=[revision]).set_defaults(run=check_run)
    commands.add_parser("check-tag", parents=[revision, version]).set_defaults(run=check_tag)
    options = parser.parse_args(arguments)
    options.run(options)


if __name__ == "__main__":
    main()
