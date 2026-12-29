# Contributing

**Bug reports**: the command, its last lines, `docker logs clip2rig-api-1` around that time, your card, and the frame
numbers where the rig is wrong. Send a clip only if you may share it. Security problems: [SECURITY.md](SECURITY.md).

**Language**: English everywhere, in code, comments, messages, docs and commits. `README.vi.md` is the one translation.

## Results

- Fix the step that causes the fault, not its output. Never edit a rig, an export or a cache to make a test pass.
- No rule for one clip's name or one time in it. Keep measured, inferred and missing joints apart.
- After a change to tracking, clean-up or export, upload the video again as a new job. Compare with the version before and
  look at the pictures: wrong person, wrong joint, missing joint, jitter. Also run clips nobody used for tuning.
- Write down what counts as better before you see the result. [WHAT-FAILED.md](docs/WHAT-FAILED.md) lists what was tried already.

## Structure

- Split by subject: what changes together stays together. Aim for under 600 lines a file; over 800 needs a reason. One published
  test shows why it matters to agents: after duplication was pulled out of a 17,155-line file and it was split by subject, an agent read 27,360 tokens
  instead of 159,564 for the same change ([Edwards-Alexander, 2026](https://martinfowler.com/articles/exploring-gen-ai/refactoring-economic-benefit.html)).
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) says what is where, who writes which file, and where to add a format, a check or a reader.
- `server.py` only starts the modules of `clip2rig/web`. New logic goes to `clip2rig/`, not to `tools/`. Nothing outside `web` imports `web`.
  Every lock, queue and folder has one owner.
- Pull a helper out when it has a name of its own and a second caller. Things that only look alike stay apart.

## Code

- The smallest change that fully works: an existing helper, then the standard library, then an installed package, then new code.
- A comment is one line and says why. No history, dates or clip names. Longer reasons and measurements go to `docs/`.
- Remove dead code and unused options. Keep checks of outside input, error handling that saves data, and security.
- Refactoring: first tests that pin today's behaviour, then move, then clean. Never move and change in one commit.
- New outside code or a new model: source, revision and licence in `THIRD_PARTY.md`. No weights, no other people's clips.

## Before a pull request

```bash
ruff check .                       # ruff 0.17.8
docker exec -w /workspace/clip2rig clip2rig-api-1 sh -c '
  failed=0
  for file in tests/test_*.py; do
    python -W ignore -m unittest "tests.$(basename "$file" .py)" >/tmp/test.log 2>&1 || { echo "FAILED $file"; tail -n 20 /tmp/test.log; failed=1; }
  done; exit $failed'
cd ui && npm ci && npm run check
```

One process for each file: some tests patch the server module and would disturb the next.

CI does the same on a machine **without model weights and without a card**. Tests that need weights are skipped there and listed at the end of
the log. So CI never tracks a person or reads a joint: a green run does not say that rigs are still good. That is what "Results" above is for.
CI also runs CodeQL, zizmor (the workflows), gitleaks (secrets, whole history), pip-audit and npm audit, on each pull request and once a week.

Commits: `feat: …`, `fix: …`, `docs: …`, one working step each. By sending a change you license it under [Apache-2.0](LICENSE).
