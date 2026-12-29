"""Integration checks for deriving a new code and agent workspace."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CreateProjectTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ui-bootstrap-')
        self.parent = Path(self.temporary.name)
        self.target = self.parent / 'new-project'
        self.source = self.parent / 'fixture-source'
        self.source.mkdir()
        def put(name, value):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        put('.gitignore', '.agents/\n.agent-local/\ndocs/\nAGENTS.md\nHANDOFF.md\nREADME.md\nPRODUCT.md\nDESIGN.md\nskills.lock.json\nqa/evidence/\nqa/__screenshots__/\nnode_modules/\ndist/\n.codex/\n')
        put('AGENTS.md', 'Read local skills and workflow.')
        put('docs/workflow.md', 'A synthetic workflow for bootstrap tests.')
        put('.agents/skills/frontend-design/SKILL.md', 'Synthetic pinned skill fixture.')
        put('skills.lock.json', '{"fixture": true}')
        put('src/app/app.tsx', 'export function App() { return null; }')
        put('package.json', '{"name":"old-name","private":true}')
        put('package-lock.json', '{"name":"old-name","packages":{"":{"name":"old-name"}}}')
        put('scripts/check-workspace.py', "from pathlib import Path\nfor name in ['AGENTS.md', '.agents/skills/frontend-design/SKILL.md', 'docs/workflow.md', 'src/app/app.tsx']:\n assert Path(name).is_file(), name\nprint('Fixture setup valid')\n")
        for name in ['.agent-local/goal.json', 'PRODUCT.md', 'DESIGN.md', 'HANDOFF.md', 'qa/evidence/old.json', 'qa/__screenshots__/old.png', 'dist/old.js', 'node_modules/old.js', '.codex/history.jsonl']:
            put(name, 'Old task state, must not be inherited')
        put('.codex/config.toml', 'model_reasoning_effort = "high"\n')
        put('.codex/agents/design-critic.toml', 'sandbox_mode = "read-only"\n')
        put('.codex/agents/type-director.toml', 'sandbox_mode = "workspace-write"\n')
        put('.codex/agents/ref-scout.toml', 'sandbox_mode = "workspace-write"\n')
        put('docs/design/concept-studio.md', 'Synthetic concept guide.')
        subprocess.run(['git', 'init', '-q', str(self.source)], check=True)

    def tearDown(self):
        self.temporary.cleanup()

    def run_creator(self, *args):
        return subprocess.run([
            sys.executable, str(ROOT / 'scripts/create-project.py'), str(self.target), *(args or ('--source', str(self.source)))
        ], cwd=ROOT, capture_output=True, text=True, timeout=45)

    def test_copies_code_and_agent_bundle_without_previous_task_or_artifacts(self):
        result = self.run_creator()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.target / 'src/app/app.tsx').is_file())
        self.assertTrue((self.target / '.agents/skills/frontend-design/SKILL.md').is_file())
        self.assertTrue((self.target / 'docs/workflow.md').is_file())
        self.assertEqual((self.target / 'skills.lock.json').read_bytes(), (self.source / 'skills.lock.json').read_bytes())
        for name in ['.agent-local', 'PRODUCT.md', 'DESIGN.md', 'qa/evidence', 'qa/__screenshots__', 'node_modules', 'dist', '.codex/history.jsonl']:
            self.assertFalse((self.target / name).exists(), name)
        for name in ['.codex/config.toml', '.codex/agents/design-critic.toml', '.codex/agents/type-director.toml', '.codex/agents/ref-scout.toml']:
            self.assertEqual((self.target / name).read_bytes(), (self.source / name).read_bytes(), name)
        self.assertIn('concept:start', result.stdout)
        self.assertIn('new project created', (self.target / 'HANDOFF.md').read_text())
        self.assertEqual(json.loads((self.target / 'package.json').read_text())['name'], 'new-project')
        self.assertEqual(json.loads((self.target / 'package-lock.json').read_text())['packages']['']['name'], 'new-project')
        self.assertNotIn('template repository only', (self.target / '.gitignore').read_text())
        ignored = subprocess.run(['git', 'check-ignore', '.agents/skills/frontend-design/SKILL.md', 'docs/workflow.md', 'HANDOFF.md'], cwd=self.target, capture_output=True, text=True)
        self.assertEqual(ignored.returncode, 0)
        self.assertEqual(len(ignored.stdout.splitlines()), 3)

    def test_existing_destination_is_preserved(self):
        self.target.mkdir()
        marker = self.target / 'user-file.txt'
        marker.write_text('preserve this')
        result = self.run_creator()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(marker.read_text(), 'preserve this')
        self.assertEqual(list(self.target.iterdir()), [marker])

    def test_missing_local_bundle_fails_before_creating_a_destination(self):
        source = self.parent / 'code-only'
        source.mkdir()
        result = self.run_creator('--source', str(source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing agent bundle', result.stderr)
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
