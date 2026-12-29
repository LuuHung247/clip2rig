**Making a rig or a camera from a video? Read [skills/clip2rig/SKILL.md](skills/clip2rig/SKILL.md) and nothing else first**: not the README, not the rest of
this page. Every command prints the next one.

# clip2rig, for agents that change its code

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (what is where) and [CONTRIBUTING.md](CONTRIBUTING.md) (rules, tests).

- Never edit files in `.runtime` or exports by hand, and do not open them: `motion.json`, scripts and BVH are 80 KB to 1 MB for a few seconds.
- Do not open the server to a network: it has no login.
- The 24 MCP tool definitions take 16 KB of context; the command line takes none.
