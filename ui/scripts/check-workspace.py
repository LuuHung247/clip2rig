#!/usr/bin/env python3
"""Check portable code/QA policy, optionally including the private agent setup."""

from __future__ import annotations

import ast
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents" / "skills"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_bundle() -> tuple[int, int]:
    lock = json.loads((ROOT / "skills.lock.json").read_text(encoding="utf-8"))
    require(lock["schema_version"] == 1, "Unsupported lock schema")
    entries = lock["skills"]
    names = [entry["name"] for entry in entries]
    require(len(names) == len(set(names)), "Duplicate skill names in lock")
    expected = {entry["directory"] for entry in entries}
    actual = {p.relative_to(ROOT).as_posix() for p in SKILLS.iterdir() if p.is_dir()}
    require(actual == expected, f"Skill directory mismatch: {actual ^ expected}")
    count = 0

    for entry in entries:
        name = entry["name"]
        require(re.fullmatch(r"[a-z0-9-]+", name) is not None, f"Invalid skill name: {name}")
        require(entry["directory"] == f".agents/skills/{name}", f"Invalid skill path: {name}")
        require(re.fullmatch(r"[a-f0-9]{40}", entry["commit"]) is not None, f"Unpinned source: {name}")
        directory = ROOT / entry["directory"]
        require(not directory.is_symlink(), f"Unexpected skill symlink: {name}")
        files = {}
        for path in directory.rglob("*"):
            require(not path.is_symlink(), f"Unexpected symlink: {path}")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                if path.suffix == ".py":
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        require(files == entry["files"], f"Files or hashes changed in {name}; review against skills.lock.json")

        text = (directory / "SKILL.md").read_text(encoding="utf-8")
        require(text.startswith("---\n"), f"Missing skill frontmatter: {name}")
        header = text.split("\n---\n", 1)[0]
        declared = re.search(r"^name:\s*(.+)$", header, re.MULTILINE)
        require(declared is not None and declared.group(1).strip("\"'") == name, f"Skill name mismatch: {name}")
        require(re.search(r"^description:\s*\S", header, re.MULTILINE) is not None, f"Missing description: {name}")
        require("${CLAUDE_PLUGIN_ROOT}" not in text and "{{model}}" not in text, f"Unresolved template: {name}")

        # Check actual Markdown reference links in each entrypoint.
        for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text):
            if "://" in target or target.startswith("#"):
                continue
            relative = unquote(target.split("#", 1)[0])
            require((directory / relative).exists(), f"Broken skill reference: {name}: {target}")
        count += len(files)

    return len(entries), count


def search(*args: str) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", str(SKILLS / "ui-ux-pro-max/scripts/search.py"), *args, "--json"],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
    )
    return json.loads(result.stdout)


def check_search() -> None:
    ux = search("keyboard focus modal", "--domain", "ux")
    require(ux.get("domain") == "ux" and ux.get("count", 0) > 0, "UX search returned no usable matches")
    require(any("focus" in str(row).lower() for row in ux["results"]), "UX results did not address focus")
    react = search("state component", "--stack", "react")
    require(react.get("stack") == "react" and react.get("count", 0) > 0, "React stack search failed")
    system = search("analytics operations dashboard", "--design-system", "-p", "Template verification")
    require(bool(system.get("design_system")), "Design-system generator returned no design system")
    require(not system.get("persistence"), "Smoke check unexpectedly requested persistence")


STARTER_HANDOFF = """# Handoff

- Goal: this workspace is a fresh copy of UI-Template; the next user brief defines the product.
- Constraints: read AGENTS.md; keep agent context and QA artifacts local; build the product here.
- State: code foundation, pinned skills and docs present; no product identity yet.
- Decisions: follow AGENTS.md and docs/workflow.md; concept mode open unless the user asks for guided.
- Checks: run npm ci and npm --prefix qa ci before the first browser or design check.
- Blockers: none.
- Next: npm run concept:start -- "<verbatim brief>" and follow it before any UI code.
"""


def ensure_handoff() -> None:
    # HANDOFF.md is local session state and never committed, so a git clone of the template
    # starts without one. Create a starter checkpoint instead of failing the clone.
    handoff = ROOT / "HANDOFF.md"
    if not handoff.exists() and (ROOT / "AGENTS.md").is_file():
        handoff.write_text(STARTER_HANDOFF)
        print("Created HANDOFF.md (starter checkpoint for a fresh clone; update it as work progresses)")


def codex_agent_problems(root: Path) -> list[str]:
    """Each Codex role in .codex/config.toml must load a top-level developer_instructions.
    Keys written after a TOML table header belong to that table, which silently drops them."""
    config_path = root / ".codex/config.toml"
    if not config_path.is_file():
        return []
    problems = []
    for name, role in tomllib.loads(config_path.read_text(encoding="utf-8")).get("agents", {}).items():
        role_path = config_path.parent / str(role.get("config_file", ""))
        if not role_path.is_file():
            problems.append(f"Codex agent {name}: missing {role_path.relative_to(root)}")
            continue
        data = tomllib.loads(role_path.read_text(encoding="utf-8"))
        if not str(data.get("developer_instructions", "")).strip():
            problems.append(f"Codex agent {name}: {role_path.relative_to(root)} has no top-level developer_instructions (put it before any [table] header)")
    return problems


def check_local_workflow() -> None:
    ensure_handoff()
    for problem in codex_agent_problems(ROOT):
        require(False, problem)
    required = [
        "AGENTS.md", "HANDOFF.md", "docs/project-profiles.md", "docs/testing.md",
        "docs/design/motion.md", "docs/design/concept-studio.md", "docs/workflow.md",
        "docs/templates/GOAL.template.json", ".codex/config.toml", ".codex/agents/design-critic.toml", ".codex/agents/type-director.toml", ".codex/agents/ref-scout.toml",
        "docs/templates/REVIEW.template.json",
        "docs/decisions/README.md", "docs/templates/HANDOFF.template.md",
        "qa/package.json", "qa/package-lock.json", "qa/routes.json",
        "qa/playwright.config.mjs", "qa/run.mjs",
        ".github/workflows/template-check.yml",
    ]
    for relative in required:
        require((ROOT / relative).is_file(), f"Missing workflow file: {relative}")
    owned_docs = [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "HANDOFF.md", *sorted((ROOT / "docs").rglob("*.md"))]
    for path in owned_docs:
        text = path.read_text(encoding="utf-8")
        require(not re.search(r"[\u2013\u2014]", text), f"Forbidden long dash in {path.relative_to(ROOT)}")
        for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text):
            if "://" not in target and not target.startswith("#"):
                require((path.parent / unquote(target.split("#", 1)[0])).exists(), f"Broken document reference: {path.relative_to(ROOT)}: {target}")
    print("PASS: local session/design workflow, document policy and links")


IGNORED_PATHS = [
    "AGENTS.md", "README.md", "HANDOFF.md", "PRODUCT.md", "DESIGN.md",
    "skills.lock.json", ".agents/skills/example/SKILL.md", ".agent-local/notes.json",
    "docs/project-profiles.md", "references/bulletproof-react/README.md", "qa/evidence/selftest.json",
    "qa/__screenshots__/chromium-390/example.png", "qa/test-results/trace.zip",
    "qa/playwright-report/index.html", "screenshots/debug.png", "recordings/demo.webm",
    "artifacts/session.json", "dist/app.js", "node_modules/example/index.js", ".env",
]
SOURCE_PATHS = [
    "src/app.tsx", "src/evidence/model.json", "public/logo.svg",
    "public/screenshots/product.png", "content/guide.md", "content/story.mdx",
    "qa/tests/app.spec.mjs", "qa/fixtures/data.json", "qa/routes.json",
    "qa/package-lock.json", "package.json", "package-lock.json", ".env.example",
    "vite.config.ts", ".github/workflows/template-check.yml", "LICENSE",
]


def ignored_paths(paths: list[str]) -> set[str]:
    if not paths:
        return set()
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "--no-index", "--stdin", "-z"],
        input="\0".join(paths) + "\0", capture_output=True, text=True, check=False,
    )
    require(result.returncode in (0, 1), result.stderr or "git check-ignore failed")
    return set(filter(None, result.stdout.split("\0")))


def check_code() -> None:
    top = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], text=True).strip()
    require(Path(top).resolve() == ROOT, "Initialize Git at the project root before running checks")
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"], text=True).split("\0")
    leaked = ignored_paths(list(filter(None, tracked)))
    require(not leaked, f"Ignored local/generated files are already tracked; remove only their index entries after review: {sorted(leaked)}")
    # The template repository re-includes its agent bundle in a marked block that the project
    # creator strips; derived projects must ignore every path in IGNORED_PATHS.
    template_repo = '>>> template repository only' in (ROOT / '.gitignore').read_text()
    bundle = ('AGENTS.md', 'README.md', 'skills.lock.json', 'docs/', '.agents/')
    expected = [p for p in IGNORED_PATHS if not (template_repo and (p in bundle or p.startswith(bundle)))]
    require(ignored_paths(expected) == set(expected), "Ignore policy does not exclude all local agent/artifact paths")
    require(not ignored_paths(SOURCE_PATHS), "Ignore policy excludes product source, content or assets")
    for relative in [".npmrc", "qa/.npmrc", ".github/dependabot.yml",
                     ".github/workflows/dependency-audit.yml", "tooling/check-bundle.mjs",
                     "tooling/bundle-budget.json",
                     "package.json", "package-lock.json", "index.html", "vite.config.ts",
                     "eslint.config.mjs", "tsconfig.app.json", "src/main.tsx", "src/app/app.tsx",
                     "qa/package.json", "qa/package-lock.json", "qa/routes.json", "qa/run.mjs",
                     "qa/playwright.config.mjs", "qa/support/git-inputs.mjs",
                     "qa/support/evidence.mjs", "qa/support/concept.mjs", "qa/support/scene-rules.mjs",
                     "qa/concept.mjs", "qa/scan.mjs", "qa/read.mjs", "qa/support/reading.mjs", "qa/ref.mjs", "qa/support/ref-summary.mjs", "qa/support/browser-probe.mjs", "qa/type.mjs", "qa/type-catalog.mjs", "qa/support/type.mjs", "qa/support/ref-funnel.mjs", "qa/support/finish-rules.mjs", "qa/support/media.mjs", "qa/media.mjs", "qa/data/type-catalog.json", ".github/workflows/template-check.yml"]:
        require((ROOT / relative).is_file(), f"Missing code/QA file: {relative}")
    manifest = json.loads((ROOT / "qa/routes.json").read_text(encoding="utf-8"))
    require(isinstance(manifest.get("routes"), list), "QA route manifest must contain a routes array")
    candidates = subprocess.check_output([
        "git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"
    ], text=True).split("\0")
    for relative in sorted(set(filter(None, candidates))):
        path = ROOT / relative
        if not path.is_file():
            continue
        if relative.startswith("scripts/") and path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        elif relative.startswith(("qa/", "tooling/")) and path.suffix == ".mjs":
            subprocess.run(["node", "--check", str(path)], check=True, capture_output=True, text=True)
    print(f"PASS: code/QA syntax and Git inclusion policy; {len(manifest['routes'])} product routes configured")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["local", "code"], default="local",
                        help="local: code plus private agent setup; code: portable code/QA checks only")
    args = parser.parse_args()
    try:
        check_code()
        if args.mode == "local":
            skills, files = check_bundle()
            print(f"PASS: {skills} skill manifests, {files} pinned files, Python syntax and reference links")
            check_search()
            print("PASS: offline UX search, React stack search, design-system generation")
            check_local_workflow()
        print(f"Mode: {args.mode}. These checks do not certify a product build or browser behavior.")
        return 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
