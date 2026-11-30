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

| Type | For |
|---|---|
| `feat` | A new feature |
| `fix` | A bug fix |
| `perf` | A speedup |
| `refactor` | A change that neither adds a feature nor fixes a bug |
| `docs` | Documentation only |
| `test` | Tests only |
| `build` | The build or dependencies |
| `ci` | The CI workflows |
| `chore` | Anything else |
| `revert` | Undoing an earlier commit |

Keep each commit message to its subject line, with no body: explanations belong in the pull request's description. Don't add `Co-Authored-By` trailers for AI tools.

## Pull requests

Open pull requests against `master`. Keep each one to a single change, and make sure CI passes.

## Releases

The Release workflow runs by hand, given the version to release, such as `v1.2.0`. It tags that version and publishes a GitHub release with notes on the features, fixes and speedups since the last one.
