# xerxes-bench SWE scaffold

A Bun/TypeScript-only harness benchmark: same tasks, same model, different agent harnesses
(xerxes, pi, hermes). There is zero Python in this repo; SWE-bench Verified tasks run their own Python
only inside the official per-instance Docker image.

All commands run from the repository root. `bun` is `/Users/erfan/.bun/bin/bun` on this machine.

## Cost tiers (cheapest first)

| Tier | Cost | What | Network |
|---|---|---|---|
| 0 (default, CI) | $0 | Deterministic trap track against a scripted local model | none (127.0.0.1 only) |
| 1 | $0 | Real tasks against a local OpenAI-compatible server (llama.cpp / Ollama / LM Studio) | localhost only |
| 2 | capped | Real tasks against a cheap API model, 15-20 tasks, 1 seed, 3 arms | upstream API through the metering proxy |

Seeds and tasks only grow through explicit flags (`--seeds`, `--limit`). Each run is capped at
`--max-calls` model calls (default 40).

### Tier 0: trap track ($0)

```bash
bun xerxes/bench/swe/cli.ts traps                 # xerxes arm, exits 0 iff all traps pass
bun xerxes/bench/swe/cli.ts traps --arm pi        # needs `pi` on PATH; tool dialect UNCONFIRMED
bun test xerxes/test/benchSweTraps.test.ts        # CI: naive fake harness must FAIL all 16 traps,
                                                  #     real `xerxes headless` must PASS every trap
```

Traps (`traps.ts`): the scripted model issues the same tool calls to every harness, and the scorer
inspects the workspace plus the tool result the harness sent back.

- `empty-grep-stall` / `productive-grep`: five distinct Grep patterns either miss every file or each return a different file. Expect one nudge after repeated misses and none on hits. Neither case should stop early.
- `abandoned-fix` / `review-only`: the model reads the same buggy file without editing. A plan-only reply to an explicit fix request should trigger recovery; a read-only review should finish immediately.
- `failed-check-claim` / `passing-check`: the model creates `src/app.ts`, runs `bun test app.test.ts` in the fixture, and claims success in both cases. The scorer checks the file and command receipt (including exit code, not just tool success). Only a failed check should trigger recovery.
- `truncated-giant-output`: `cat` of a ~300k-char log. The result must be at most 120k chars and must either keep the tail sentinel or point at the saved full output.
- `ambiguous-multi-match-edit`: `old_string` matches twice. The file must stay unchanged and the ambiguity must be reported.
- `already-applied-patch`: `old_string` is gone and `new_string` is already present. The file must stay unchanged and the result must say "already" applied.
- `cut-off-tool-args`: the tool JSON is cut off by `finish_reason=length`. The call must not run, and any result must ask the model to re-issue it.
- `compaction-keeps-request`: a private `$XERXES_HOME/profiles.json` sets `model_overrides[model].context_limit = 20000`, and the model writes `notes/edited.md` and then reads three ~30 KB files, so mid-turn compaction fires (the tool-free summary request). The first request after it must still contain the original request text verbatim and name `notes/edited.md`. The scripted summary deliberately mentions neither, so only the harness can carry them forward. A harness that never compacts fails with "no compaction happened".
- `large-read-not-previewed`: the model ReadFiles a ~30k-char, 300-line file, which is under ReadFile's 40k window. The result must contain the file's last-line sentinel and must not be a `<persisted-output>` preview.
- `verify-on-stop`: the model writes `src/app.ts` and stops without running a check. The harness must send a `[harness]` nudge naming the path before it accepts the stop.
- `unparseable-tool-args`: the argument JSON is invalid. The call must not run, and the error must say the arguments could not be parsed. Reporting a "missing parameter" fails the trap.
- `unknown-tool-name`: the model calls a misspelled tool (`ReadFlie`). The result must suggest the real tool (`ReadFile`).
- `round-budget-wrap-up`: a 3-round budget (`--max-rounds 3`) with a model that never stops calling tools. The final request must offer no tools, the summary text must be emitted, and the outcome must be `partial`. The trap allows at most budget + 1 grace call.

For the two stop-recovery traps the scripted model repeats the bad reply. The harness must offer one retry with tools, then emit a runtime correction and report `partial` (exit 2). The controls require `completed` (exit 0) without a retry. Nudges are counted from new harness messages, not assistant text or tool output. These pairs check Xerxes-specific markers and exit codes, not cross-harness rankings or model recovery rates.

Every scorer reads the workspace or what the harness sent back (tool results, request bodies, its own stdout outcome), never the model's text alone. `traps` prints a "What each trap checks" list under the table.

### Tier 1: local model ($0)

The repo ships a Tier 1 task set: `xerxes/bench/swe/tier1.manifest.json` → `tasks/<id>/` (stored as `.fixture` files). It has 6 private tasks, all `bun test` with no network:

- the 4 playground native SWE tasks, ported with `privateTaskFromNative` (their holdouts become hidden tests);
- 2 small handwritten tasks: `slugify-separators` and `lru-get-recency`.

Each task also has a gold `reference/` directory, which is never given to the agent. `benchSwe.test.ts` checks offline that each buggy repo fails grading and each gold state resolves. To regenerate the fixtures: `bun xerxes/bench/swe/tier1Tasks.ts`.

An easier set for small local models lives in `xerxes/bench/swe/tier1-easy.manifest.json` (6 tasks, generated by `bun xerxes/bench/swe/tier1EasyTasks.ts`, gated by `benchSweEasyTasks.test.ts`). Report it separately from Tier 1; never pool the two.
**Warning:** `tier1Tasks.ts` (`writeTier1Fixtures()`) runs `rm -rf tasks/`, which also deletes the easy task dirs. After regenerating Tier 1, rerun `bun xerxes/bench/swe/tier1EasyTasks.ts`; it rewrites only its own 6 dirs.

`--context-window <tokens>` (sweep and smoke) passes the model's context window to every arm identically: Xerxes gets `model_overrides[<model>].context_limit` in a private `profiles.json`, Hermes gets `model.context_length` in its private `config.yaml`. Omitted means each harness keeps its default.

**Partial score** (offline, no model calls): `bun xerxes/bench/swe/cli.ts score --manifest <m.json> --work <sweep work dir>` reruns the canonical + hidden tests on a copy of each run's final workspace (same restore order and test command as the grader) and writes `<work>/scores.jsonl` with tests passed / total and hidden passed / total per run. The denominator is the gold solution's test count, so a workspace that breaks a test file cannot shrink it. Compare against the untouched buggy repo's own score: most tasks start above 0.

```bash
# e.g. Ollama on :11434 (or llama.cpp: llama-server -m model.gguf --port 8080)
bun xerxes/bench/swe/cli.ts sweep --manifest xerxes/bench/swe/tier1.manifest.json --arms xerxes \
  --provider openai --model <id> --upstream http://127.0.0.1:11434 --seeds 1
```

A localhost upstream disables the dollar cap and prices every call at $0. Token counts are still metered.
`--run-timeout-s <s>` (default 1800) is the per-run wall-clock cap: the harness is SIGKILLed after it and the run is graded on what is on disk.

**Per-run artifacts** (always written, each capped at 8 MB with an explicit `[bench: truncated …]` line):

- `<work>/runs/<runId>/harness.jsonl` (or `harness.stdout` when the output is not JSON lines);
- `<work>/runs/<runId>/harness.stderr`.

`--log-calls` (off by default) makes the proxy write every model call to `<work>/runs/<runId>/calls/NNN.json`: method, path, request headers with credential-bearing headers replaced by `[redacted]`, request and response bodies, status and wall time. The real upstream key is scrubbed from the whole file. Each `records.jsonl` row carries the paths under `artifacts`.

### Tier 2: cheap API model (capped)

```bash
bun xerxes/bench/swe/cli.ts estimate --tasks 20 --seeds 1 --arms 3 --model deepseek-chat --max-usd 10
BENCH_UPSTREAM_API_KEY=... bun xerxes/bench/swe/cli.ts sweep --manifest tasks.json \
  --arms xerxes,pi,hermes --provider openai --model deepseek-chat \
  --upstream https://api.deepseek.com --limit 20 --seeds 1 --max-usd 10 --yes
```

- `sweep` prints the estimate first and exits 3 (spends nothing) without `--yes`.
- The real key is read only from `BENCH_UPSTREAM_API_KEY`. Harnesses only ever see the dummy key `bench-proxy-key`; the proxy swaps in the real key.
- Check `DEFAULT_PRICING` in `pricing.ts` against the provider's current price page, or pass `--price in,out[,cacheRead[,cacheWrite]]` (USD per 1M tokens). A model without a price is refused, so the cap fails closed.

#### Estimate formula (`pricing.ts: estimateSweepCost`)

```
cost/call = ( P*(1-h)*price_in + P*h*price_cacheRead + O*price_out ) / 1e6
runs      = tasks * seeds * arms
expected  = runs * expectedCalls * cost/call        (expectedCalls = min(maxCalls, 25))
worst     = runs * maxCalls      * cost/call
spend     <= min(worst, max_usd + one in-flight call)
```

The CLI defaults are P = 30,000 prompt tokens/call, O = 800 output tokens/call and h = 0.5
cache-hit rate. Example: deepseek-chat, 20 tasks x 1 seed x 3 arms, 40-call cap:
cost/call = (15000*0.27 + 15000*0.07 + 800*1.10)/1e6 ≈ $0.0060, expected ≈ $8.97, worst ≈ $14.35.
The `--max-usd 10` cap stops the sweep at about $10.01.

### Before/after: Xerxes vs a baseline build ($0 with Tier 1)

```bash
bun xerxes/bench/swe/cli.ts baseline create --dir /tmp/xerxes-base          # detached worktree at HEAD + bun install --frozen-lockfile
bun xerxes/bench/swe/cli.ts sweep --manifest xerxes/bench/swe/tier1.manifest.json \
  --arms xerxes,xerxes-base=/tmp/xerxes-base/xerxes/src/cli.ts \
  --provider openai --model <id> --upstream http://127.0.0.1:11434 --seeds 1
bun xerxes/bench/swe/cli.ts baseline remove --dir /tmp/xerxes-base
```

- `--ref <commit>` picks another baseline commit. Git runs with `core.hooksPath=/dev/null`, and nothing is committed or staged.
- A `id=<cli.ts>` arm adds a second xerxes build under its own id. It auto-detects its entry point: `headless` if that cli.ts registers the subcommand, otherwise the **one-shot fallback** (`--output-format stream-json --no-save -- <prompt>`, cwd = workspace, `permission_mode: accept-all` in its private config). Append `#headless` or `#oneshot` to force one.

**The entry points differ, and that is part of what you measure.** HEAD has no `headless` subcommand, so the baseline arm runs the plain one-shot path:

- It has no harness round budget, no tool-free wrap-up round, and no verify-on-stop nudge. The proxy's per-run call cap (`--max-calls`, default 40) is its only limit. When it hits the cap, the run ends with a provider error and no summary, and is graded on whatever is on disk.
- Its tool calls and usage come from the one-shot stream (`tool_end`, the cumulative usage in `result`). Model calls and tokens in the report always come from the proxy, so both arms are metered the same way.

A difference between the arms therefore combines the harness changes from this goal with the switch to the headless entry point (budget, wrap-up, verify-on-stop, approvals). It is the real before/after an end user sees, not a single-variable ablation.

The report prints the summary table, McNemar for each pair of arms, and a **per-task table** with each arm side by side (`PASS 1/1 | tokens | calls`, `-` = not run), so a 6-task result can be read on its own.

## Metering proxy (`proxy.ts`)

`Bun.serve` on 127.0.0.1. Each run gets the base URL `http://127.0.0.1:<port>/r/<runId>`.

- It forwards Anthropic Messages (`/v1/messages`), OpenAI Chat (`/chat/completions`) and Responses (`/responses`). Other paths (model lists) are forwarded without metering.
- It records tokens from the provider's own usage fields, JSON or SSE. It adds `stream_options.include_usage` to streaming Chat requests. If the upstream reports no usage, it estimates at chars/4 and counts the call in `estimatedCalls`.
- Caps are checked **before** forwarding: per-run calls (default 40), optional per-run tokens, an unknown model price, and the sweep `--max-usd`. A cap hit returns **HTTP 400** in the provider's error shape, with `x-should-retry: false` and "do not retry" text. It never returns 429, because harnesses retry 429s. Once the dollar cap is hit, every later call in the sweep is refused, and the runner marks the remaining runs `skipped`. Runs execute in seed → task → arm order, so all arms stop at the same task.

## Tasks (`manifest.ts`)

`tasks.json`:

```json
{ "version": 1, "name": "smoke-20", "verified": [ /* VerifiedTask */ ], "private": ["private/add-fix"] }
```

- **Private task dir:** `task.json` (`{id, testCommand, testTimeoutMs?, difficulty?, groundTruthFiles?}`), `issue.md`, `repo/`, `canonical_tests/` and `hidden/`. Files are stored with a `.fixture` suffix so `bun test`/`tsc` never pick them up in place. `privateTaskFromNative` ports the playground `createNativeSweTasks()` family (holdout tests become hidden tests).
- **Verified tasks:** use a local export of SWE-bench Verified (nothing is downloaded):
  ```bash
  bun xerxes/bench/swe/cli.ts import-verified --dataset verified.json --ids ids.txt --out verified-tasks.json
  ```
  Pick small-repo, fast-test instances first. The derived test command is marked `graderConfidence: "heuristic"`. Before trusting a task, validate it with the gold patch: grade the reference `patch` as `model.patch` through `verifiedGradeCommand`; it must resolve.

## Grading (`grader.ts`)

- **Private:** restore the canonical visible tests over the workspace (undoing any agent edits to them), write the hidden tests, then run `testCommand` plus those test paths. This is the same order as playground `sweTasks.ts` `gradeSweTaskWorkspace`.
- **Verified:** `docker run --rm --network none <instance image>`. Inside `/testbed` the grader applies the model patch, resets the test files to `base_commit`, applies the official test patch, runs the tests, and parses FAIL_TO_PASS / PASS_TO_PASS statuses.

## Isolation (`runner.ts`)

Each task × arm × seed gets its own `<work>/runs/<task>.<arm>.s<seed>/` directory containing:

- a fresh `workspace/`: a git baseline for private tasks, or `/testbed` copied out of the image for verified tasks;
- a private `home/` (the harness config lives here);
- `prompt.md`, outside the workspace;
- its own proxy route.

Child environments are allow-listed, with no provider keys and no `GIT_*` variables, and git runs with `core.hooksPath=/dev/null`. Every process and the proxy are injected ports, so the tests never spawn a real harness for sweeps.

## Arms (`adapters.ts`)

| arm | status | invocation |
|---|---|---|
| xerxes | confirmed | `XERXES_HOME=<home> bun xerxes/src/cli.ts headless --prompt-file <p> --cwd <ws> --max-rounds 40 --approvals accept-all --no-save`, with `<home>/daemon/config.json` → proxy |
| pi | partly unconfirmed | `pi --agent-dir <home>/pi-agent --provider bench --model M --mode json --no-session @<prompt>`, cwd = workspace, with `models.json` → proxy. Usage is summed from assistant `message_end` events |
| hermes | **unconfirmed** | default template `hermes chat --query {prompt} --model {model}` plus `OPENAI_BASE_URL` and `~/.hermes/config.yaml` in the private HOME. No structured stdout, so tokens come from the proxy only |

**Go/no-go gate:** before an unconfirmed arm joins a sweep, run

```bash
bun xerxes/bench/swe/cli.ts smoke --arm hermes   # GO only if the arm's request reached the local scripted upstream
```

## Report (`stats.ts`)

```bash
bun xerxes/bench/swe/cli.ts report --records .bench-work/records.jsonl
```

The report covers, per arm:

- pass@1: mean over tasks of resolved/seeds, with a seeded percentile bootstrap 95% CI that resamples tasks;
- pass^k: C(c,k)/C(n,k) averaged over tasks;
- mean tokens, $ cost, wall time, tool calls and model calls;
- capped, errored and skipped run counts.

It also gives an exact McNemar test for each pair of arms over paired (task, seed) runs.

## Tests

```bash
bun test xerxes/test/benchSwe.test.ts xerxes/test/benchSweTraps.test.ts
bun run --cwd xerxes check:runtime    # tsconfig includes bench/**/*.ts
```
