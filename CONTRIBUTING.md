# Contributing

## Build and check

Each crate is its own Cargo project: `language`, `api`, `cli`, `lsp` and `engine`. In the folder of each crate you change, run:

```sh
cargo fmt
cargo clippy --all-targets
cargo test
```

CI runs the same checks on every pull request, and fails on any clippy warning. The engine also needs LLVM 19: on Debian or Ubuntu, install `llvm-19-dev` and `libpolly-19-dev`.

## Commits

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org):

```
<type>(<scope>): <description>
```

The scope is optional.

| Type | For | Version |
|---|---|---|
| `feat` | A new feature | Minor |
| `fix` | A bug fix | Patch |
| `perf` | A speedup | Patch |
| `refactor` | A change that neither adds a feature nor fixes a bug | None |
| `docs` | Documentation only | None |
| `test` | Tests only | None |
| `build` | The build or dependencies | None |
| `ci` | The CI workflows | None |
| `chore` | Anything else | None |
| `revert` | Undoing an earlier commit | As the commit it undoes |

The major version only changes by hand, when a release is given its version.

Keep each commit message to its subject line, with no body: explanations belong in the pull request's description. Don't add `Co-Authored-By` trailers for AI tools.

## Pull requests

Open pull requests against `master`. Keep each one to a single change, and make sure CI passes.

## Releases

The Release workflow runs by hand. It picks the next version from the commits since the last release, then tags it and publishes a GitHub release with notes on the features, fixes and speedups.
