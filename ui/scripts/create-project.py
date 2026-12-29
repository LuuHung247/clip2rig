#!/usr/bin/env python3
"""Create a separate runnable workspace with the complete local agent bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


CODEX_CONFIG = ['.codex/config.toml', '.codex/agents/design-critic.toml', '.codex/agents/type-director.toml', '.codex/agents/ref-scout.toml']
# The template repository tracks its agent bundle through a marked .gitignore block; derived
# projects get the policy without it, so their bundle stays local and out of product Git.
TEMPLATE_BLOCK = re.compile(r'\n?# >>> template repository only.*?# <<< template repository only\n?', re.S)
BUNDLE_PATHS = ('AGENTS.md', 'README.md', 'skills.lock.json')
BUNDLE_DIRS = ('docs/', '.agents/', '.codex/')


def is_bundle(name: str) -> bool:
    return name in BUNDLE_PATHS or name.startswith(BUNDLE_DIRS)


def project_gitignore(text: str) -> str:
    return TEMPLATE_BLOCK.sub('\n', text).rstrip('\n') + '\n'


def check_setup(root: Path) -> None:
    subprocess.run([sys.executable, 'scripts/check-workspace.py'], cwd=root, check=True)


def create_project(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve()
    destination = destination.expanduser()
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'Destination already exists: {destination}')
    destination = destination.resolve()
    if destination == source or source in destination.parents:
        raise ValueError('Destination must be outside the template')
    for name in ['AGENTS.md', 'skills.lock.json', '.agents/skills', 'docs/workflow.md']:
        if not (source / name).exists():
            raise ValueError(f'Missing agent bundle input: {name}')
    check_setup(source)

    candidates = subprocess.check_output([
        'git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'
    ], cwd=source).decode().split('\0')
    names = sorted(set(filter(None, candidates)))
    ignored = subprocess.run([
        'git', 'check-ignore', '--no-index', '--stdin', '-z'
    ], cwd=source, input='\0'.join(names) + '\0', text=True, capture_output=True, check=False)
    if ignored.returncode not in (0, 1):
        raise ValueError(ignored.stderr)
    excluded = set(ignored.stdout.split('\0'))
    files = [name for name in names if name not in excluded and not is_bundle(name) and (source / name).exists()]
    if any((source / name).is_symlink() or not (source / name).is_file() for name in files):
        raise ValueError('Source code entries must be ordinary files')
    for folder in [source / 'docs', source / '.agents/skills']:
        if any(path.is_symlink() for path in folder.rglob('*')):
            raise ValueError(f'Local agent bundle cannot contain symlinks: {folder}')

    # Reserve a new destination exclusively. On failure retain it for inspection.
    destination.mkdir(parents=True, exist_ok=False)
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    if (source / '.gitignore').is_file():
        (destination / '.gitignore').write_text(project_gitignore((source / '.gitignore').read_text()))
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(source / '.agents/skills', destination / '.agents/skills', ignore=ignore)
    shutil.copytree(source / 'docs', destination / 'docs', ignore=ignore)
    for name in ['AGENTS.md', 'skills.lock.json']:
        shutil.copy2(source / name, destination / name)
    # Project-local Codex settings (reasoning effort, design_critic role). Allowlist
    # only: history, auth or other private runtime state must never be inherited.
    for name in CODEX_CONFIG:
        if (source / name).is_file() and not (source / name).is_symlink():
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, destination / name)

    # Do not inherit a completed task, product identity, reports or private settings.
    (destination / 'HANDOFF.md').write_text('''# Handoff

- Goal: new project created from UI-Template; the next user brief defines the product.
- Constraints: read AGENTS.md; keep agent context and QA artifacts local.
- State: code foundation and pinned skills/docs copied; no product identity selected.
- Decisions: use docs/workflow.md; read relevant skills before design/code.
- Checks: bootstrap runs the full local checker in source and destination.
- Blockers: no product brief has been compiled here yet.
- Next: run npm ci, then npm run concept:start -- "<verbatim brief>" and follow it
  before any UI code; create PRODUCT.md/DESIGN.md and a fresh local goal.
''')
    (destination / 'README.md').write_text('''# New React workspace

Read AGENTS.md and HANDOFF.md, then run npm run concept:start for any new UI.
Install with npm ci; start with npm run dev; validate code with npm run check.
The product brief, design identity and local goal must be created for this project.
''')
    package_name = re.sub(r'[^a-z0-9._-]+', '-', destination.name.lower()).strip('._-') or 'react-project'
    for name in ['package.json', 'package-lock.json']:
        path = destination / name
        data = json.loads(path.read_text())
        data['name'] = package_name
        if name == 'package-lock.json':
            data['packages']['']['name'] = package_name
        path.write_text(json.dumps(data, indent=2) + '\n')
    subprocess.run(['git', 'init', '-q', '-b', 'main', str(destination)], check=True)
    check_setup(destination)
    print(f'Ready: {destination}')
    print('Next, inside the destination:')
    print('  1. npm ci && npm --prefix qa ci')
    print('  2. npm run concept:start -- "<user brief, verbatim>"  (read the whole printed guide)')
    print('     then npm run design:read -- concept, and -- build once the register is chosen')
    print('  3. fill .agent-local/concept.json until npm run concept:check passes, then build a slice first')
    print('Read destination AGENTS.md and HANDOFF.md one file per command.')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        create_project(args.source, args.destination)
        return 0
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        print(f'Creation failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
