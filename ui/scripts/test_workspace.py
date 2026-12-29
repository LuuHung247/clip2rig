"""Regression checks for a code-only checkout, without private agent files."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_BLOCK = re.compile(r'\n?# >>> template repository only.*?# <<< template repository only\n?', re.S)
BUNDLE_PATHS = ('AGENTS.md', 'README.md', 'skills.lock.json')
BUNDLE_DIRS = ('docs/', '.agents/', '.codex/')


def copy_code_only(source: Path, destination: Path) -> None:
    """A derived project's code-only checkout: the template-only block is gone, so no bundle."""
    destination.mkdir(parents=True, exist_ok=False)
    names = subprocess.check_output([
        'git', '-C', str(source), 'ls-files', '--cached', '--others', '--exclude-standard', '-z'
    ]).decode().split('\0')
    names = sorted(set(filter(None, names)))
    result = subprocess.run([
        'git', '-C', str(source), 'check-ignore', '--no-index', '--stdin', '-z'
    ], input='\0'.join(names) + '\0', capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    ignored = set(result.stdout.split('\0'))
    for name in names:
        if name in ignored or name in BUNDLE_PATHS or name.startswith(BUNDLE_DIRS):
            continue
        original = source / name
        if not original.exists():
            continue
        if original.is_symlink() or not original.is_file():
            raise ValueError(f'Unexpected source entry: {name}')
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    policy = destination / '.gitignore'
    if policy.is_file():
        policy.write_text(TEMPLATE_BLOCK.sub('\n', policy.read_text()).rstrip('\n') + '\n')
    subprocess.run(['git', 'init', '-q', str(destination)], check=True)


class CodeOnlyCheckoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ui-template-checkout-')
        self.root = Path(self.temporary.name) / 'project'
        copy_code_only(ROOT, self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def checker(self, mode):
        return subprocess.run([
            sys.executable, 'scripts/check-workspace.py', '--mode', mode
        ], cwd=self.root, capture_output=True, text=True, timeout=30)

    def test_code_checks_work_without_agent_installation(self):
        for name in ['.agents', 'docs', 'AGENTS.md', 'HANDOFF.md', 'README.md',
                     'skills.lock.json', 'qa/evidence', 'qa/__screenshots__']:
            self.assertFalse((self.root / name).exists(), name)
        result = self.checker('code')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Git inclusion policy', result.stdout)

    def test_local_mode_reports_missing_private_setup(self):
        result = self.checker('local')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('skills.lock.json', result.stderr)

    def test_force_tracked_notes_fail_without_deleting_local_files(self):
        note = self.root / 'HANDOFF.md'
        note.write_text('Local-only context\n')
        subprocess.run(['git', '-C', str(self.root), 'add', '-f', 'HANDOFF.md'], check=True)
        result = self.checker('code')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already tracked', result.stderr)
        self.assertTrue(note.exists())

    def test_goal_gate_tests_work_without_private_goal_or_guides(self):
        result = subprocess.run([
            'node', '--test', 'qa/selftest/goal.test.mjs'
        ], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r'# pass [1-9][0-9]*')
        self.assertIn('# fail 0', result.stdout)

    def test_fingerprint_tests_work_in_code_only_checkout(self):
        result = subprocess.run([
            'node', '--test', 'qa/selftest/evidence.test.mjs'
        ], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('# pass 5', result.stdout)


class FreshCloneTests(unittest.TestCase):
    """A git clone of the template repository has the bundle but no local HANDOFF.md."""

    def test_fresh_clone_gets_a_starter_handoff(self):
        with tempfile.TemporaryDirectory(prefix='ui-template-clone-') as parent:
            clone = Path(parent) / 'clone'
            subprocess.run(['git', 'clone', '-q', str(ROOT), str(clone)], check=True)
            shutil.copy2(ROOT / 'scripts/check-workspace.py', clone / 'scripts/check-workspace.py')
            self.assertFalse((clone / 'HANDOFF.md').exists())
            result = subprocess.run([sys.executable, 'scripts/check-workspace.py', '--mode', 'local'],
                                    cwd=clone, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('Created HANDOFF.md', result.stdout)
            self.assertIn('concept:start', (clone / 'HANDOFF.md').read_text())


class CodexAgentConfigTests(unittest.TestCase):
    """Role instructions placed after a TOML table header silently become part of that table."""

    def load_checker(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('check_workspace', ROOT / 'scripts/check-workspace.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_detects_instructions_swallowed_by_a_table(self):
        checker = self.load_checker()
        with tempfile.TemporaryDirectory(prefix='codex-agents-') as temporary:
            root = Path(temporary)
            (root / '.codex/agents').mkdir(parents=True)
            (root / '.codex/config.toml').write_text('[agents.scout]\ndescription = "x"\nconfig_file = "agents/scout.toml"\n')
            (root / '.codex/agents/scout.toml').write_text('sandbox_mode = "workspace-write"\n[sandbox_workspace_write]\nnetwork_access = true\ndeveloper_instructions = "lost"\n')
            self.assertTrue(any('developer_instructions' in problem for problem in checker.codex_agent_problems(root)))
            (root / '.codex/agents/scout.toml').write_text('developer_instructions = "kept"\n[sandbox_workspace_write]\nnetwork_access = true\n')
            self.assertEqual(checker.codex_agent_problems(root), [])

    def test_template_agents_load_their_instructions(self):
        self.assertEqual(self.load_checker().codex_agent_problems(ROOT), [])


if __name__ == '__main__':
    unittest.main()
