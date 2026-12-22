---
name: version-bump
description: Bump pegaflow-llm package version. Use when the user asks to bump version, release a new version, increment version, or update package version.
---

# Version Bump

Bump the `pegaflow-llm` release version across the Rust workspace and the
Python package. The release version is the workspace version: bumping it
changes the server/client version handshake, so every surface must match.

## Files to update

| File | What changes |
|------|--------------|
| `Cargo.toml` | `[workspace.package] version` |
| `Cargo.lock` | `version` of each of the eight workspace packages (see below) |
| `python/pyproject.toml` | `version` under `[project]` and under `[tool.commitizen]` |

`Cargo.lock` has eight workspace entries: `pegaflow-common`,
`pegaflow-core`, `pegaflow-metaserver`, `pegaflow-pd-wire`,
`pegaflow-proto`, `pegaflow-py`, `pegaflow-server`, `pegaflow-transfer`.
Only replace their versions; leave every dependency entry alone.

## Steps

**Important:** Create a branch first since pre-commit hooks forbid commits to master.

1. **Check current version:**

```bash
grep -nE '^version' Cargo.toml python/pyproject.toml
```

2. **Create release branch** (name uses the new version):

```bash
git checkout -b release/v<new_version>
```

3. **Edit the three files:**

- `Cargo.toml`: `[workspace.package] version = "<new_version>"`
- `Cargo.lock`: the `version` of each of the eight workspace package entries
- `python/pyproject.toml`: both version fields, under `[project]` and
  `[tool.commitizen]`

Default version rule: if the user does not name a version, bump the
PATCH component (`0.25.1` → `0.25.2`). If the user names a version (e.g.
`0.26.1`), use it as given even when it changes MINOR/MAJOR.

4. **Verify before committing:**

```bash
cargo metadata --no-deps --format-version 1 --offline \
  | python3 -c "import sys,json; print(sorted({p['version'] for p in json.load(sys.stdin)['packages']}))"
git diff --check
```

The metadata command must report only `<new_version>`; this also proves
`Cargo.lock` matches `Cargo.toml`.

5. **Commit the change:**

```bash
git add Cargo.toml Cargo.lock python/pyproject.toml
git commit -m "chore: bump version to <new_version>"
```

The commit message body should carry `## Summary` and `## Test Plan`
sections (see recent `chore: bump version to ...` commits). If the
pre-commit hook cannot run (`prek: not found`), run the manual checks from
step 4 and commit with `--no-verify`, noting that in the commit body.

## Workflow

1. **Push the release branch:**

```bash
git push -u origin release/v<new_version>
```

2. **Create a pull request** to the default branch:

```bash
gh pr create --base master --title "chore: bump version to <new_version>" --body "..."
```

The PR body should list the Summary, the files bumped, and the Test Plan
(include the step 4 verification output/commands).

3. **After PR review and merge to master:**

User will manually create the GitHub release via the web UI or CLI.
