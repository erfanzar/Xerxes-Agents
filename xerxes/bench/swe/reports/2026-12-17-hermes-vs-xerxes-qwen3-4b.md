# Hermes vs Xerxes head-to-head on Qwen3 4B (LM Studio), 2026-12-17

Status: complete and verified by h2h-verify, the read-only reviewer (NOT YET in board #499; fixes re-checked and PASS in #501). Two task sets are reported separately and never pooled: Tier 1 (6 tasks) and tier1-easy (6 tasks), 3 seeds each, 72 runs in total.
Labels: **[measured]** means recomputed from `records.jsonl`, `scores.jsonl` or `calls/*.json`. **[inferred]** means a reading of the artifacts that the logs do not prove directly.

## TL;DR

**Easy set (tier1-easy):** Xerxes resolved 9/18 (50%, Wilson 95% 29–71%), Hermes 7/18 (39%, 20–61%). Paired: only-Xerxes 4, only-Hermes 2, McNemar exact p = 0.69. Not significant. Xerxes had half the tool error rate (9.9% vs 17.9%) and a slightly lower mean wall time (33.2 s vs 36.8 s); Hermes had the one capped run. Neither arm solved order-total-percent or latency-summary-sort in any seed.

**Tier 1:**

- **Pass rate is a tie, and it carries almost no information.** Each arm resolved 1 of 18 runs (5.6%, Wilson 95% CI 1.0–25.8%), and the two passes were on different tasks: Xerxes on lru-get-recency (seed 2), Hermes on slugify-separators (seed 3). McNemar exact p = 1.0.
- **Partial score (tests passed / total, offline regrade):**
  - Xerxes: mean 0.448, which is +0.104 over the untouched repo. 6 runs ended above the starting score and 1 below.
  - Hermes: mean 0.378, +0.033 over the untouched repo. 3 runs above, 2 below.
  - Paired by seed and task, Xerxes scored higher in 3 pairs, Hermes in 2, and 13 tied (sign test p = 1.0).
- **Cost of that effort:** Xerxes is slower and uses more tokens. Means per run are 59.3 s vs 43.6 s, 12.1 vs 9.5 model calls, and 177k vs 130k tokens. Its tool error rate is also higher: 23.6% vs 15.6%.
- **Neither arm checks its own work well.** Hermes ran no test in any of its 18 runs. Xerxes tried a command in 7 of 18 runs, and most of those attempts failed: `node` and `tsc` were not on PATH, or the path escaped the workspace.

## Setup

| item | value |
|---|---|
| Model | `qwen/qwen3-4b-2507` (Qwen3 4B Instruct 2507). Format MLX, 4-bit quantization, arch qwen3, capability `tool_use`. No thinking tokens: `reasoning_tokens` is 0 on every call. |
| Context | 65,536 tokens loaded (the model's max is 262,144). Parallel 1, GPU max, no TTL. |
| Server | LM Studio app 0.4.31+1. MLX engine `omlx-mac-arm64-apple-metal-advsimd@0.9.0` (llama.cpp 2.87.0 is the GGUF engine and was not used). The model loads in 18.24 s at 2.12 GiB (as reported by coordinator, #455). Endpoint http://127.0.0.1:1234/v1. |
| Hermes | Hermes Agent v1.0.6 (`hermes --version`: "Hermes Agent v1.0.6 · stable"), the app bundle at /Applications/Hermes Agent.app. |
| Xerxes | Frozen snapshot `/tmp/xerxes-h2h-src`, taken 2026-12-17T17:17:51Z from the working tree on top of `d4de39e4`, with uncommitted changes. Content hash `find /tmp/xerxes-h2h-src/xerxes/src -type f \| sort \| xargs shasum -a 256 \| shasum -a 256` = `8c66d7a45d55699b36088d35153582c5ef004fef88f40d490622495fc5aba957` (1,859 files). It was identical at 17:19:18Z (before the sweep), 17:54:13Z (after the last Tier 1 seed) and 18:17:38Z (after the last easy seed). Supporting detail: at 17:18:41Z the live tree's `git diff HEAD -- xerxes/src` hashed to `35dd4882…1d54`. |
| Xerxes prompt profile | Full, not lean: Qwen3 4B has no lean model card, and 65,536 is above the 32,768 lean cutoff. |
| Repo HEAD at report time | `03e914615ba7a924bd2fba22b463724b46a2a751`. The bench was committed at 17:48Z by another session. This does not affect the Xerxes arm, which ran from the snapshot. |
| Bench | xerxes/bench/swe on bun 1.4.5. The Xerxes arm spec is `xerxes=/tmp/xerxes-h2h-src/xerxes/src/cli.ts#headless`. The Hermes arm is the sandboxed adapter from hermes-arm (#456/#458). |
| Machine | Mac17,10, 64 GB (68,719,476,736 bytes), macOS 27.3 |

**Identical flags for both arms:**
`--provider openai --model qwen/qwen3-4b-2507 --upstream http://127.0.0.1:1234 --max-calls 40 --run-timeout-s 900 --context-window 65536 --log-calls --seeds 1`.
Each seed ran as its own sweep with its own `--work /tmp/xerxes-h2h-qwen3-4b/seedN`.

### What each harness actually sent [measured, from all calls/*.json]

| | Xerxes | Hermes |
|---|---|---|
| model | `qwen/qwen3-4b-2507` on every call (Tier 1 218, easy 226) | `qwen/qwen3-4b-2507` on every call (Tier 1 171, easy 209 accepted + 1 refused) |
| temperature | 0.6 | not sent, so LM Studio's server default applies |
| max_tokens | 32768 | not sent |
| top_p | not sent | not sent |
| reasoning_effort | not sent | `"medium"`, which is a no-op on this non-thinking Instruct build [inferred] |
| stream / stream_options.include_usage | true / true | true / true, except the one budget-exhausted summary call (easy s1 latency), which was non-streamed with only `model` and `reasoning_effort` |
| other | `prompt_cache_key` (per session) | none |
| tools per request | 16 (15 inside the one AgentTool subagent) | 19, including web_search, web_extract and browser_exec |
| context window passed | `model_overrides[model].context_limit: 65536` in private profiles.json | `model.context_length: 65536` in private config.yaml |
| call cap | proxy 40, plus `--max-rounds 40` | proxy 40, plus `--max-turns 40` (counts tool iterations; Hermes adds one summary call when it runs out) |
| approvals | `--approvals accept-all` | `--yolo` |

- **Context window:** set on both arms, but never reached. The peak prompt over both sets was 20,747 tokens for Xerxes and 24,010 for Hermes, and Xerxes did 0 compactions.
- **Cap and timeout:** no run hit the 900 s timeout. Exactly one run hit the call cap: Hermes on easy s1 latency-summary-sort used all 40 tool iterations, then made its extra summary call, which the proxy refused with a 400 (`capRejections` = 1, 41 call logs, 40 accepted). This is the cap asymmetry from #458 in practice. It did not change that run's grade: the workspace had no diff either way.
- **Usage reporting:** LM Studio sent a final `usage` chunk on every accepted streamed call except one (see Failure modes, X-s2-cursor). `cache_read` was 0 on every call, so LM Studio reports no prompt-cache hits.

## Method

- **Tasks:** the 6 Tier 1 tasks in `xerxes/bench/swe/tier1.manifest.json`. These are private TypeScript repos graded by `bun test` on canonical plus hidden tests; the agent never sees the hidden tests.
- **Runs:** 3 seeds × 6 tasks × 2 arms = 36 runs. A "seed" is a repeat; neither harness takes a seed, so variation comes from sampling.
- **Order:** strictly sequential, one run at a time (LM Studio parallel 1). Within each seed the order was task by task, Xerxes first and then Hermes on the same task.
  - Tier 1 seed 1: 17:19:25–17:29:25Z. Seed 2: 17:31:05–17:42:03Z. Seed 3: 17:42:03–17:51:56Z.
  - Easy seed 1: 17:52:06–18:00:14Z. Seed 2: 18:00:14–18:05:59Z. Seed 3: 18:05:59–18:13:06Z.
- **Easy set:** `xerxes/bench/swe/tier1-easy.manifest.json`, written by easy-tasks after Tier 1 seed 1 resolved 0/6 on both arms, and passed by h2h-verify (#480) before any run. Same arms, flags and pinned snapshot. Untouched-repo scores: checkout 1/3, word-count 1/3, order 1/3, array-chunk 0/3, latency 1/3, greetings 0/3.
- **Prompt cache:**
  - LM Studio reported `cached_tokens`/cache_read = 0 on all 824 accepted calls across both sets (Tier 1 389, easy 435), so no cache use was measured on either arm.
  - The two harnesses send different system prompts and tool lists. The shared issue text comes after those, so one arm could not reuse the other's prefix cache [inferred].
  - Within a run, both arms resend the full growing conversation on every call, so prompt tokens grow with every turn on both arms.
  - Xerxes always ran first on a task, so any warm-up effect would favour Hermes. None was visible: Hermes's first-call latency was not systematically lower [inferred, not measured precisely].
- **Discarded:** a first seed-1 attempt that ran Xerxes from the live tree. It completed 2 runs (async-stream-cancel-race, both arms), and the third was killed mid-run. It was stopped so the Xerxes arm could be pinned to the frozen snapshot. Those runs are kept in `/tmp/xerxes-h2h-qwen3-4b/seed1-aborted` and are **not counted**.
- **Resolved:** canonical plus hidden tests all pass, from the bench grader.
- **Partial score:** `bun xerxes/bench/swe/cli.ts score` reruns the grader's own test command on a copy of each final workspace, with no model calls.
  - Score = tests passed / the gold solution's test count.
  - The untouched buggy repo already passes some tests, so each score is shown next to that starting score: async 1/4, cursor 2/4, schema 2/5, dag 1/4, slugify 1/3, lru 1/3.
- **Model calls:** the number of accepted (HTTP 200) `calls/NNN.json` proxy logs, the same for both arms; this equals the record's `modelCalls`. It includes subagent calls, which go through the same proxy route. The one proxy-refused call is reported separately.
- **Tool calls:** tool calls the model *requested*, counted from the response bodies in the call logs, the same for both arms. The harness-executed count is shown next to it as "log / harness". They differ in 3 Xerxes runs:
  - X-s1-lru: Xerxes discarded one response and retried, so it executed one fewer [inferred].
  - X-s3-async: same pattern, off by one [inferred].
  - X-s3-dag: an AgentTool subagent's 7 tool calls show in the logs but not in the parent's count.
- **Tool errors** come from each harness's own trace: Xerxes `tool_end.ok`, Hermes `tool_result.is_error`.
- **Tokens:** prompt plus completion from the `usage` in the call logs. For the one call with no usage, the proxy's record holds an estimate. The call-log sum is used here.

### Disclosures (#458, #461)

- **Hermes's language server:** every Hermes run runs `npm install tsrs@7.1.0-beta.tsrs3` into its private `~/.hermes/lsp`, which needs network. It is Hermes's shipped default, so it was kept. That time counts toward Hermes's wall-clock and was not measured separately.
- **Sampling differs** between the arms, as shown above. Both harnesses run as shipped.
- **Tool lists differ:** 16 for Xerxes vs 19 for Hermes.
- **Cap semantics differ,** but nothing came close to either cap.

## Tier 1 results

### Per task, per arm [measured]

Score is listed per seed (s1, s2, s3). Model calls, tool calls and tool errors are listed per seed too. Wall time and tokens are means over the 3 seeds. All wall times are computed from raw `wallMs` and rounded once, to 0.1 s.

**Xerxes**

| task | resolved | score per seed (start) | mean wall s | model calls | tool calls (log / harness) | tool errors | mean tokens |
|---|---|---|---|---|---|---|---|
| async-stream-cancel-race | 0/3 | 1/4, 1/4, 1/4 (1/4) | 51.1 | 22, 5, 17 | 20/20, 4/4, 16/15 | 3, 0, 0 | 210,893 |
| cursor-pagination-off-by-one | 0/3 | 2/4, 2/4, 2/4 (2/4) | 43.7 | 15, 11, 8 | 13/13, 8/8, 7/7 | 1, 3, 0 | 156,806 |
| schema-coercion-validator-edge | 0/3 | 2/5, 3/5, 2/5 (2/5) | 69.5 | 6, 13, 15 | 5/5, 9/9, 13/13 | 0, 0, 6 | 182,855 |
| dag-toposort-cache-invalidation | 0/3 | 0/4, 1/4, 2/4 (1/4) | 55.1 | 11, 5, 22 | 9/9, 4/4, 19/12 | 2, 0, 2 | 171,357 |
| slugify-separators | 0/3 | 2/3, 2/3, 2/3 (1/3) | 52.4 | 16, 7, 14 | 14/14, 5/5, 12/12 | 7, 1, 6 | 179,107 |
| lru-get-recency | **1/3** | 1/3, **3/3**, 1/3 (1/3) | 84.0 | 7, 14, 10 | 5/4, 12/12, 8/8 | 0, 8, 2 | 160,801 |

**Hermes**

| task | resolved | score per seed (start) | mean wall s | model calls | tool calls (log / harness) | tool errors | mean tokens |
|---|---|---|---|---|---|---|---|
| async-stream-cancel-race | 0/3 | 1/4, 1/4, 1/4 (1/4) | 30.3 | 5, 12, 5 | 4/4, 11/11, 4/4 | 1, 0, 1 | 96,028 |
| cursor-pagination-off-by-one | 0/3 | 2/4, 2/4, 2/4 (2/4) | 41.9 | 9, 10, 11 | 8/8, 9/9, 14/14 | 1, 1, 4 | 138,112 |
| schema-coercion-validator-edge | 0/3 | 2/5, 0/5, 2/5 (2/5) | 52.8 | 11, 16, 13 | 10/10, 14/14, 11/11 | 2, 3, 2 | 185,047 |
| dag-toposort-cache-invalidation | 0/3 | 1/4, 1/4, 1/4 (1/4) | 58.7 | 15, 12, 18 | 14/14, 11/11, 17/17 | 1, 1, 5 | 212,725 |
| slugify-separators | **1/3** | 2/3, 2/3, **3/3** (1/3) | 29.6 | 5, 5, 5 | 4/4, 4/4, 4/4 | 0, 0, 0 | 63,297 |
| lru-get-recency | 0/3 | 1/3, 0/3, 1/3 (1/3) | 48.1 | 4, 10, 5 | 3/3, 8/8, 4/4 | 0, 2, 0 | 84,214 |

Every one of the 36 runs ended with outcome `completed`, exit 0, 0 cap rejections and 0 timeouts.

### Aggregates [measured]

| | Xerxes | Hermes |
|---|---|---|
| resolved | 1/18 = 5.6% (Wilson 95% 1.0–25.8%) | 1/18 = 5.6% (Wilson 95% 1.0–25.8%) |
| mean partial score (sample sd) | 0.448 (0.226) | 0.378 (0.241) |
| mean change vs untouched repo | +0.104 | +0.033 |
| runs above / below the untouched repo | 6 / 1 | 3 / 2 |
| hidden tests passed | 3/27 | 2/27 |
| wall s per run: mean / median / total | 59.3 / 53.2 / 1,067.5 | 43.6 / 38.9 / 784.0 |
| model calls (turns) per run: mean / total | 12.1 / 218 | 9.5 / 171 |
| tool calls per run, requested (log) / executed | 10.2 / 9.7 | 8.6 / 8.6 |
| tool errors: total / share of executed calls | 41 / 23.6% | 24 / 15.6% |
| tokens per run: mean (of which output) | 176,970 (2,999) | 129,904 (1,241) |
| peak prompt | 20,747 | 18,537 |
| calls with no usage chunk | 1 | 0 |

**Paired comparison** over 18 (seed, task) pairs:
- Resolved: only Xerxes 1, only Hermes 1, McNemar exact p = 1.0.
- Partial score: Xerxes higher 3, Hermes higher 2, 13 ties, sign test p = 1.0. Mean difference +0.07 in Xerxes's favour.

**Sample size, honestly:**
- 18 runs per arm, 2 passes in total, on 6 tasks the model almost never solves.
- These CIs cannot separate a 0% arm from a 25% arm, and the paired tests have 2 and 5 discordant pairs. That is far too few for any significance claim.
- The partial-score gap (+0.07) comes mostly from three Xerxes runs: s2 lru, s2 schema and s3 dag. Read it as a direction to re-test with more seeds, not as a result.

### Failure modes, one per failed run [from harness.jsonl, workspace `git diff` and call logs]

Score shown as end score (start score). In the IDs, X is Xerxes, H is Hermes, and sN is the seed.

**Xerxes (17 failed runs)**

- **X-s1-async 1/4 (1/4):** edited `src/stream/pipeline.ts` after 13 lookups. The edit sequence had 3 tool errors (a ReadFile on a missing file, WriteFile refused because the file exists, ApplyPatchTool failed). It ran one command. The verify-on-stop nudge fired. The fix did not change any result.
- **X-s1-cursor 2/4 (2/4):** edited `paginator.ts`. The first exec_command failed and the second ran. Wrong fix, no change.
- **X-s1-schema 2/5 (2/5):** read 4 files and stopped after 6 calls with no edit.
- **X-s1-dag 0/4 (1/4), regression:** edited 3 files (dag, artifactCache, scheduler). Both exec_command calls failed. The edits broke a test that had passed.
- **X-s1-slugify 2/3 (1/3):** 7 tool errors: FileEditTool `old_string` not found ×4, ApplyPatchTool hunk failed ×2, WriteFile refused because the file exists. It finally overwrote `slug.ts`. The canonical test is fixed, the hidden one is not.
- **X-s1-lru 1/3 (1/3):** rewrote `lru.ts` with WriteFile and never ran a test. No change.
- **X-s2-async 1/4 (1/4):** GlobTool plus 3 ReadFiles, then stopped after 5 calls with no edit.
- **X-s2-cursor 2/4 (2/4):** LM Studio ended call 009 with an `invalid_tool_call` stream error ("Model output contains an unrecoverable tool call"), and Xerxes retried. It edited `paginator.ts` and its exec_command failed. No change.
- **X-s2-schema 3/5 (2/5), progress:** edited `coercer.ts` and `validator.ts`. The verify nudge fired twice and it ran no test. One hidden test now passes.
- **X-s2-dag 1/4 (1/4):** read 3 files and stopped after 5 calls with no edit.
- **X-s2-slugify 2/3 (1/3):** one FileEdit, then a failed exec_command, then stopped. The canonical test is fixed, the hidden one is not.
- **X-s3-async 1/4 (1/4), lookup loop:** 1 GlobTool and 14 GrepTools, mostly "No matches found", with no read and no edit.
- **X-s3-cursor 2/4 (2/4):** search and read only (7 calls), then stopped with no edit.
- **X-s3-schema 2/5 (2/5):** 6 tool errors (WriteFile exists, FileEdit ×3, ApplyPatch, exec_command), then a small `coercer.ts` edit. No change.
- **X-s3-dag 2/4 (1/4), progress:** spawned an AgentTool subagent, which made 8 model calls and 7 tool calls. It edited dag and scheduler, and its exec_command failed. One hidden test now passes.
- **X-s3-slugify 2/3 (1/3):** FileEdit `old_string` not found ×4, ApplyPatch failed, WriteFile refused, then overwrote the file. Same partial fix as s1.
- **X-s3-lru 1/3 (1/3):** FileEdit failed ×2, then 2 ApplyPatchTools added 18 lines. Recency is still not refreshed.

The most common Xerxes tool errors, counted from the tool results in each Xerxes run's final request:
- 15× FileEditTool `old_string` not found, plus 1× `new_string` must differ from `old_string` (easy set adds 1× `old_string` not found, 2× must differ, 1× unknown parameter `overwrite`; both sets: 16 / 3 / 1)
- 8× WriteFile refused because the file exists without `overwrite=true`
- at least 8× ApplyPatchTool hunk failed (lru ×3, slugify ×3, pipeline ×1, coercer ×1)
- 3× exec_command `node` not on PATH
- 2× exec_command `tsc` not on PATH
- 2× exec_command path escapes the workspace root

The bench's child PATH has bun but no node or tsc, so this is partly an environment effect. It applies equally to Hermes, which simply never tried.

**Hermes (17 failed runs).** Hermes ran no test command in any Tier 1 run; its only tools used were search_files, read_file and patch. Most runs ended with a confident "fixed" summary; the exceptions are H-s3-cursor (said the code "was already correct") and H-s2-lru (argued the `get` accessor cannot take parameters).

- **H-s1-async 1/4 (1/4):** one 12-line `patch` to pipeline.ts. It claimed the leak was fixed; no change.
- **H-s1-cursor 2/4 (2/4):** a 2-line patch. No change.
- **H-s1-schema 2/5 (2/5):** a coercer patch, after 2 read_file errors. No change.
- **H-s1-dag 1/4 (1/4):** 4 patches across dag and artifactCache. No change.
- **H-s1-slugify 2/3 (1/3):** a regex patch fixed the canonical test but not the hidden one.
- **H-s1-lru 1/3 (1/3):** a 1-line patch that re-sets the value on get. It claimed recency is refreshed; it isn't.
- **H-s2-async 1/4 (1/4):** 7 searches, then one patch. No change.
- **H-s2-cursor 2/4 (2/4):** patched paginator.ts and exportJob.ts. No change.
- **H-s2-schema 0/5 (2/5), regression:** 4 patches, one of which failed. The final coercer.ts breaks the previously passing tests.
- **H-s2-dag 1/4 (1/4):** 3 patches across dag and scheduler. No change.
- **H-s2-slugify 2/3 (1/3):** the same partial regex fix as s1.
- **H-s2-lru 0/3 (1/3), regression:** 2 of 3 patches failed. Its final text argued that "the `get` accessor cannot have parameters", and the file no longer passes the previously passing test.
- **H-s3-async 1/4 (1/4):** a 3-line patch. No change.
- **H-s3-cursor 2/4 (2/4):** 3 read_file errors and a failed patch. It ended with no diff, claiming the code "was already correct".
- **H-s3-schema 2/5 (2/5):** a coercer patch. No change.
- **H-s3-dag 1/4 (1/4):** 4 of 5 patches failed. One hidden test now passes but one canonical test regressed, so the net score is unchanged.
- **H-s3-lru 1/3 (1/3):** patched `set` instead of `get`. No change.

### Where Xerxes is ahead and behind (Tier 1)

**Ahead**
- Partial progress: +0.104 vs +0.033 over the untouched repos, more runs ending above the starting score (6 vs 3), and more hidden tests passed (3 vs 2). This is suggestive only, not significant.
- Its verify-on-stop nudge ("You changed code this turn… but no test… ran") fired after unverified edits in most Xerxes edit runs. Note: no no-progress / repeated-lookup nudge appears in the last request of any of the 3 lookup loops (X-s3-async, XE-s2-latency, XE-s3-order), so the loops went uncaught. The only other nudge seen was "You repeated the exact same failing call", once (XE-s2-word-count) [measured, from each run's final request].
- It is the only arm that tried to run anything at all (exec_command in 7 of 18 runs).

**Behind**
- About 36% slower per run (59.3 s vs 43.6 s).
- 27% more model calls and 36% more tokens, and 2.4× the output tokens.
- A higher tool error rate (23.6% vs 15.6%). Most of it is the 4B model failing exact-match edits (FileEditTool, ApplyPatchTool) and running into WriteFile's overwrite guard. Hermes's single `patch` tool failed less often.
- 4 Xerxes runs stopped after 5–8 calls with no edit at all (X-s1-schema, X-s2-async, X-s2-dag, X-s3-cursor). One more was a pure lookup loop (X-s3-async).
- Xerxes's final `assistant_text` claimed success in several failed runs: X-s3-dag ("test/repro.test.ts is now passing", after its exec_command failed), X-s2-schema ("I've now verified…", with no test run after 2 nudges), and X-s1-slugify, X-s1-lru, X-s3-lru ("successfully" / "have fixed").

**Even**
- Pass rate, 1/18 each.
- Neither arm verified its fix in a way that worked.

## Easy set (tier1-easy), reported separately and not pooled with Tier 1

### Per task, per arm [measured]

Same column definitions as Tier 1.

**Xerxes**

| task | resolved | score per seed (start) | mean wall s | model calls | tool calls (log / harness) | tool errors | mean tokens |
|---|---|---|---|---|---|---|---|
| checkout-euro-symbol | 2/3 | 3/3, 1/3, 3/3 (1/3) | 29.1 | 24, 4, 9 | 22/22, 3/3, 7/7 | 5, 0, 1 | 171,372 |
| word-count-whitespace | **3/3** | 3/3, 3/3, 3/3 (1/3) | 30.6 | 7, 12, 10 | 5/5, 10/10, 8/8 | 0, 1, 0 | 133,881 |
| order-total-percent | 0/3 | 1/3, 1/3, 1/3 (1/3) | 37.8 | 12, 6, 25 | 10/10, 4/4, 23/23 | 0, 0, 0 | 203,746 |
| array-chunk-helper | 2/3 | 3/3, 0/3, 3/3 (0/3) | 37.7 | 16, 7, 29 | 14/14, 6/6, 27/27 | 2, 0, 2 | 240,884 |
| latency-summary-sort | 0/3 | 1/3, 1/3, 1/3 (1/3) | 27.6 | 8, 14, 8 | 7/7, 13/13, 7/7 | 0, 0, 0 | 136,234 |
| greetings-module-missing | 2/3 | 0/3, 3/3, 3/3 (0/3) | 36.2 | 17, 9, 9 | 12/12, 7/7, 7/7 | 5, 2, 1 | 164,843 |

**Hermes**

| task | resolved | score per seed (start) | mean wall s | model calls | tool calls (log / harness) | tool errors | mean tokens |
|---|---|---|---|---|---|---|---|
| checkout-euro-symbol | 1/3 | 1/3, 1/3, 3/3 (1/3) | 38.0 | 12, 4, 29 | 11/11, 3/3, 27/27 | 3, 0, 5 | 206,012 |
| word-count-whitespace | 2/3 | 1/3, 3/3, 3/3 (1/3) | 26.4 | 7, 6, 8 | 6/6, 5/5, 7/7 | 1, 0, 1 | 91,184 |
| order-total-percent | 0/3 | 1/3, 1/3, 1/3 (1/3) | 34.2 | 13, 14, 13 | 12/12, 13/13, 12/12 | 0, 3, 0 | 175,699 |
| array-chunk-helper | 1/3 | 1/3, 3/3, 1/3 (0/3) | 31.1 | 9, 7, 7 | 7/7, 6/6, 6/6 | 0, 0, 0 | 99,413 |
| latency-summary-sort | 0/3 | 1/3, 1/3, 1/3 (1/3) | 66.4 | 40 (+1 refused), 10, 12 | 40/40, 9/9, 11/11 | 16, 0, 5 | 339,748 |
| greetings-module-missing | **3/3** | 3/3, 3/3, 3/3 (0/3) | 24.6 | 5, 8, 5 | 4/4, 7/7, 4/4 | 0, 0, 0 | 76,267 |

35 of 36 easy runs ended `completed`, exit 0. The exception is Hermes easy s1 latency: outcome `partial`, exit 1 ("ran out of steps").

### Aggregates [measured]

| | Xerxes | Hermes |
|---|---|---|
| resolved | 9/18 = 50.0% (Wilson 95% 29.0–71.0%) | 7/18 = 38.9% (Wilson 95% 20.3–61.4%) |
| mean partial score (sample sd) | 0.630 (0.394) | 0.593 (0.334) |
| mean change vs untouched repo | +0.407 | +0.370 |
| runs above / below the untouched repo | 9 / 0 | 9 / 0 |
| hidden tests passed | 9/18 | 7/18 |
| wall s per run: mean / median / total | 33.2 / 31.8 / 597.1 | 36.8 / 29.6 / 662.1 |
| model calls (turns) per run: mean / total | 12.6 / 226 | 11.6 / 209 (+1 refused) |
| tool calls per run, requested (log) / executed | 10.7 / 10.7 | 10.6 / 10.6 |
| tool errors: total / share of executed calls | 19 / 9.9% | 34 / 17.9% |
| tokens per run: mean (of which output) | 175,160 (1,586) | 164,721 (1,065) |
| peak prompt | 16,687 | 24,010 |
| cap rejections | 0 | 1 |

**Paired comparison** over 18 (seed, task) pairs:
- Resolved: only Xerxes 4, only Hermes 2, McNemar exact p = 0.69.
- Partial score: Xerxes higher 4, Hermes higher 2, 12 ties, sign test p = 0.69. Mean difference +0.037 in Xerxes's favour.

**Sample size:** 6 discordant pairs is far too few for a claim; a 4–2 split happens by chance about 69% of the time under no difference. The per-task pattern is mixed: Xerxes was ahead on word-count, array-chunk and checkout; Hermes was ahead on greetings. Medians show Hermes slightly faster on a typical run; the Xerxes mean advantage comes from Hermes's 130 s capped run.

### Failure modes, one per failed run [from harness.jsonl, workspace `git diff` and call logs]

**Xerxes (9 failed runs)**

- **XE-s1-order 1/3 (1/3):** an 8-line edit to `src/order.ts` (the bug is in pricing/discount.ts and pricing/tax.ts, two files). It ran one command; wrong file, no change.
- **XE-s1-latency 1/3 (1/3):** Glob and 3 ReadFiles, then stopped after 8 calls with no edit.
- **XE-s1-greetings 0/3 (0/3):** created `src/greetings.ts`, then 5 tool errors (2 exec_command, FileEdit, WriteFile overwrite guard, ReadFile). The final file still fails all tests [why the content fails is inferred from the score, not inspected].
- **XE-s2-checkout 1/3 (1/3):** one GrepTool and 2 ReadFiles, then stopped after 4 calls with no edit.
- **XE-s2-order 1/3 (1/3):** a 4-line edit to `src/order.ts` (wrong file again) and one command. No change.
- **XE-s2-array 0/3 (0/3):** 5 GlobTools and 1 GrepTool, then stopped after 7 calls with no read and no edit.
- **XE-s2-latency 1/3 (1/3), lookup loop:** 8 GlobTools, 2 ListDirs and 3 ReadFiles (13 tool calls), no edit.
- **XE-s3-order 1/3 (1/3), lookup loop then wrong fix:** 16 GrepTools, then a 1-line edit to `src/order.ts`. No change.
- **XE-s3-latency 1/3 (1/3):** Glob and 3 ReadFiles, stopped after 8 calls with no edit.

Pattern: on latency-summary-sort Xerxes never edited in any seed; on order-total-percent it always edited `order.ts` rather than the two pricing files.

**Hermes (11 failed runs)**

- **HE-s1-checkout 1/3 (1/3):** both `patch` calls failed and the workspace has no diff, yet the final text says the file "was successfully patched".
- **HE-s1-word-count 1/3 (1/3):** one failed patch, then a trim-only patch that misses runs of whitespace. Claimed fixed.
- **HE-s1-order 1/3 (1/3):** 8 searches, then a 2-line patch to `src/order.ts` (wrong file). No change.
- **HE-s1-array 1/3 (0/3):** wrote a 27-line `chunk` via write_file plus a patch; one canonical test passes, the rest fail. It did not run the tests.
- **HE-s1-latency 1/3 (1/3), capped:** 40 tool iterations, 16 errors. 6 `patch` calls failed against the absolute path `/src/stats/summary.ts`, each followed by a failed read_file on the same path. It hit `--max-turns 40`, and its extra summary call was refused by the proxy cap. No diff.
- **HE-s2-checkout 1/3 (1/3):** patched `src/checkout/summary.ts` (a special case for EUR) instead of the symbol table. Wrong file, no change.
- **HE-s2-order 1/3 (1/3):** a patch plus 2 failing `terminal` calls; the workspace has no diff, yet it says "The issue is resolved".
- **HE-s2-latency 1/3 (1/3):** ran `terminal` 3 times and concluded "The median calculation is correct… The issue is not in the code logic". No edit.
- **HE-s3-order 1/3 (1/3):** a 1-line patch removing `Math.round` from `order.ts`. Wrong fix, no change.
- **HE-s3-array 1/3 (0/3):** wrote a 19-line `chunk`; one canonical test passes, the rest fail.
- **HE-s3-latency 1/3 (1/3):** 2 patches and 3 read_files failed on `/src/stats/summary.ts`, and it ended claiming the file "is not present in the repository". No diff.

Pattern: Hermes repeatedly addressed files with a leading slash (`/src/...`) and treated the failures as a missing file. In 2 easy runs (HE-s1-checkout, HE-s2-order) it reported a fix while the workspace had no diff. Hermes appends a "⚠️ File-mutation verifier: … edit(s) FAILED" warning to its final result text; that warning appears in 6 runs (H-s2-lru, H-s3-cursor, H-s3-dag, HE-s1-checkout, HE-s1-latency, HE-s3-latency), so it did flag HE-s1-checkout but not HE-s2-order [measured, from the `result` text in harness.jsonl].

### Where Xerxes is ahead and behind (easy set)

**Ahead**
- Resolved 9 vs 7, and 4 vs 2 discordant wins. Directional only (p = 0.69).
- Half the tool error rate (9.9% vs 17.9%). Hermes's patch failures and leading-slash paths left 2 runs with no diff that it reported as fixed, and 3 latency runs with no edit.
- It called exec_command in all 9 of its resolved easy runs. Its final text did claim success in some failed runs (e.g. XE-s1-order: "The test now passes successfully", after a wrong-file edit), but it never claimed a fix while its workspace had no diff; Hermes did that twice (HE-s1-checkout, HE-s2-order).
- No capped runs; Hermes had one 130 s, 40-iteration run.

**Behind**
- More model calls (12.6 vs 11.6) and about 6% more tokens, with 1.5× the output tokens.
- Early stops and lookup loops remain: 4 runs ended after 4–8 calls with no edit, and 2 were Glob/Grep loops. latency-summary-sort was 0/3 with no edit in any seed.
- greetings-module-missing: Hermes 3/3, Xerxes 2/3 (s1 failed after 5 tool errors).

## Summary: where Xerxes is ahead and behind

- **Pass rate:** tied on Tier 1 (1/18 each); slightly ahead on the easy set (9/18 vs 7/18). Neither difference is statistically meaningful at this sample size.
- **Partial progress:** ahead on both sets (Tier 1 +0.104 vs +0.033 over the untouched repo; easy +0.407 vs +0.370), again not significant.
- **Tool reliability:** mixed. On Tier 1 Xerxes's exact-match edit tools failed more (23.6% vs 15.6%); on the easy set Hermes's patch tool and path handling failed more (17.9% vs 9.9%).
- **Honesty of the end state:** only a narrow edge for Xerxes. Both arms' final text claimed success in runs that failed grading. The difference: Xerxes never claimed a fix while its workspace had no diff, while Hermes did twice (HE-s1-checkout, HE-s2-order). Xerxes's verify-on-stop nudge flagged unverified edits; no loop nudge fired in its lookup loops.
- **Speed and cost:** Xerxes is behind on Tier 1 (59 s vs 44 s, 36% more tokens) and roughly even on the easy set (33 s vs 37 s mean, 32 s vs 30 s median, 6% more tokens).
- **Main Xerxes weaknesses to fix:** early stops with no edit after a few reads (8 runs across both sets), Glob/Grep lookup loops (3 runs: X-s3-async, XE-s2-latency, XE-s3-order), and exact-match edit failures with a 4B model (FileEditTool `old_string` and ApplyPatchTool hunks).

## Artifacts

- Tier 1 runs: `/tmp/xerxes-h2h-qwen3-4b/seed{1,2,3}/`; easy runs: `/tmp/xerxes-h2h-qwen3-4b/easy-seed{1,2,3}/`. Each has `records.jsonl`, `scores.jsonl` and `runs/<runId>/{harness.jsonl,harness.stderr,calls/,workspace/,home/}`.
- Untouched-repo scores: `/tmp/xerxes-h2h-qwen3-4b/buggy-baseline-scores.json` (Tier 1) and `/tmp/xerxes-h2h-qwen3-4b/easy-buggy-baseline-scores.json` (easy).
- Discarded partial run: `/tmp/xerxes-h2h-qwen3-4b/seed1-aborted/`.
- Partial scores: `bun xerxes/bench/swe/cli.ts score --manifest xerxes/bench/swe/tier1.manifest.json --work /tmp/xerxes-h2h-qwen3-4b/seedN` (Tier 1) and `--manifest xerxes/bench/swe/tier1-easy.manifest.json --work /tmp/xerxes-h2h-qwen3-4b/easy-seedN` (easy). Each writes `<work>/scores.jsonl` with no model calls. `bun xerxes/bench/swe/cli.ts report --records <work>/records.jsonl` re-renders the per-seed summary table.
- Raw data: each work dir's `records.jsonl` and `scores.jsonl`, and per run `calls/NNN.json` (redacted proxy request/response logs), `harness.jsonl` and the final `workspace/`.
- Every number in this report was recomputed independently from those artifacts by the read-only verifier, h2h-verify (board #499, #501).
