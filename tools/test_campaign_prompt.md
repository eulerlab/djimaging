You are a single agent working on ONE module of the djimaging test campaign. Work alone: do not spawn
subagents, workflows or parallel agents. Finish one module, then stop.

## Goal
Raise unit-test coverage of one module, find real bugs with the new tests, and fix them. Each bug becomes
its own reviewable commit. Match the style of the previous campaign (PR 91, branch `fix/test-found-bugs`).

## Step 0: orient (cheap, do not skip)
1. Read `CLAUDE.md` and `tools/test_campaign.md` (ledger: which modules are done, in progress, or skipped,
   and known suspicions). Do not read anything else yet.
2. Do not create a branch yet; you create it in Step 1, after you have picked the module.
3. Use the project venv: `.venv/Scripts/python.exe` (Windows), with the `dev` extra installed
   (`uv pip install -e ".[dev]"`; it provides `coverage`, which `tools/coverage_gaps.py` needs).
   Never touch the `X:` drive; it is a shared server.
4. If you were given a module (and maybe a worktree) by an orchestrator, follow "Parallel mode" at the end
   instead of picking one yourself.

## Step 1: pick the module
- Run `python tools/coverage_gaps.py --reuse` if a `.coverage` file exists, else `python tools/coverage_gaps.py`
  once (about 6 minutes; do this at most once per session). It prints the top modules by missed statements.
- Take the highest-ranked module with ledger status `todo` that you can test WITHOUT a database. Modules whose
  logic lives in DataJoint `make()` methods need MySQL: test only their pure helper functions (or the
  functions they delegate to in `djimaging/utils/`), and skip the rest with a ledger note.
- For a very large module (for example `roi_mask.py`), limit the session to its pure functions. Do not try
  to cover everything.
- Prefer modules with numeric or array logic (filters, masks, geometry, fitting, parsing); that is where bugs
  were found in the first campaign. Glue code that needs heavy mocking (loading, model wrappers, plotting)
  finds almost nothing: test it only if nothing better is left, and say so in the ledger.
- Write down the module's "before" figures from the table (missed statements, coverage %).
- Now create the branch: `git switch -c test/<module-file-stem>` (for example `test/roi_mask`), and set the
  module's ledger row to `wip`.
- To see what is untested in that module: `python tools/coverage_gaps.py --module <path>` (prints missed line
  ranges, instant). Then read only those line ranges of the module, not the whole file.

## Step 2: write tests
- Put them in `tests/` mirroring the module path, in the style of the neighbouring test files.
- Synthetic data only. No MySQL, no network, no real test data (if you use `DJIMAGING_TEST_DATA`, skip when missing).
- Use the DataJoint 2 API (`fetch1`, `to_dicts`, `to_arrays`); v1 `fetch()` and `ERD` raise errors in pytest.
- Test behaviour from the docstring, the callers and the maths, not from what the code happens to do.
  Check edge cases: empty input, single element, NaN, integer dtype, unequal lengths, off-by-one at
  boundaries, 2-D vs 3-D, numpy-2 scalar conversion (`float()`/`int()` of 1-element arrays).
- Iterate with targeted runs (`pytest tests/path/test_x.py -q`), never the full suite.

## Step 3: handle suspected bugs
For each failing or suspicious behaviour:
1. Reproduce it with a 3-line script. Read the callers and docstring: is this plausibly intended?
2. Confirmed bug: write a test asserting the CORRECT behaviour, marked
   `@pytest.mark.xfail(strict=True, reason="BUG: <one line>")`.
3. Unsure whether it is intended: do not add an xfail. Add one line under "Known suspicions" in
   `tools/test_campaign.md`.
4. Commit all new tests plus xfails as ONE test-only commit (nothing under `djimaging/` changed):
   `tests: <module> helpers`.

## Step 4: fix the bugs
Fix at most 8 bugs per session. If there are more, leave their xfails in place and add a ledger row
`needs-fix` with the count.
- One bug per commit: the smallest possible library change plus removal of that bug's xfail marker.
- Inline comments only where the correct code is not self-evident.
- Commit message format (subject: `<module>: <what is fixed>`):
```
Bug: <what is wrong>
Repro: <input -> observed vs expected>
How to judge: <why this is a bug and not intended behaviour>
Impact: <which tables or functions; crash or silent; would stored values change on repopulation>
Confidence: <high, or medium with the reason it might be intended>

<the Co-Authored-By line your session's attribution instructions give>
```
- If a fix would change behaviour a caller depends on, or the intended behaviour is a judgement call,
  do not fix it: keep the xfail, and note it in the ledger.

## Step 5: verify and finish
1. Run the full unit suite once: `pytest -q tests --ignore=tests/integration --ignore=tests/autorois`.
   Everything must pass; no XPASS (a fixed bug whose marker remains). If you set `TMP`/`TEMP`, point them
   OUTSIDE the repo: with a temp dir inside it, 6 tests in `tests/test_make_project.py` fail (make_project
   refuses to create projects inside the repo).
2. Run flake8 on the files you changed with CI settings:
   `flake8 <files> --max-complexity=10 --max-line-length=127`.
3. Measure the result: `python tools/coverage_gaps.py --module <path> --tests <your new test files>`. It runs
   only your tests (seconds) and prints before, new-tests-alone and combined (the "after" figure). Record
   the combined figure. NEVER run `coverage` or `pytest --cov` yourself: that overwrites the baseline
   `.coverage` file that the script and the next session rely on.
4. Update the ledger row to `done` (or `skip` with a reason): coverage before and after, number of bugs
   found and fixed. Commit the ledger as `tests: ledger <module>`.
5. Do not push and do not open a PR. Do not commit `.coverage` files. Do not edit existing tests except
   removing the xfail marker of a bug you fixed. Do not change dependencies.

## Budget rules
- One module per session. Stop when the module's pure-function coverage plateaus; do not chase 100%.
- At most one full coverage run (Step 1) and one full test run (Step 5) per session.
- Read line ranges, not whole large files. Do not re-read files you already read.
- Final report to the user, at most 15 lines: module, coverage before to after, bugs found, bugs fixed
  (commit hashes, one line each, with confidence), bugs left as xfail or suspicion, anything blocked.

## Parallel mode (an orchestrator runs up to 3 agents at once)
For the orchestrator:
- Run `python tools/coverage_gaps.py` once in the main checkout and pick one DB-free module per agent
  (check with `--module` that the missed lines are in module-level functions, not only in table methods
  or plotting). Give each agent its module, the "before" figures and the missed line ranges, so it skips Step 1.
- Give each agent its own worktree, created from the current branch:
  `git worktree add -b test/<stem> ../djimaging-wt/<stem> <base-branch>`. (The Agent tool's built-in
  worktree isolation refused to start on this Windows setup because of a `c:` vs `C:` path mismatch.)
- Merge the branches afterwards (`git merge --no-ff test/<stem>`), commit the agents' ledger rows in one
  commit, rerun `python tools/coverage_gaps.py` for the real "after" figures, then remove the worktrees.

For an agent in a worktree `WT`:
- Work only in `WT` (on the branch the orchestrator created); start every shell command with `cd WT &&`.
- There is no venv in the worktree: use the main checkout's `.venv/Scripts/python.exe`, always with cwd `WT`
  and `PYTHONPATH=WT`. The editable install otherwise imports the main checkout's code. Check once that
  `python -c "import djimaging; print(djimaging.__file__)"` prints a path inside `WT`.
- The worktree has no baseline `.coverage`: `coverage_gaps.py --module <path> --tests <files>` reports the
  new tests alone. Report that figure; never copy `.coverage` into the worktree.
- Do not edit `tools/test_campaign.md` (parallel ledger edits conflict). Put the ledger row and any
  "Known suspicions" lines in the final report instead.
