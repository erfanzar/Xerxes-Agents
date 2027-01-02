// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Sample data at the size of a long real session. Used by the "Working session" scenario only. */
const folders = ['libs/engine/engine', 'libs/engine/engine/caching/turbo_quant', 'libs/engine/engine/inference/scheduler', 'libs/engine/engine/layers/attention/implementations', 'tests/engine/inference', 'docs']
const names = ['__init__', '_linkup', 'shared', 'cache', 'config', 'bootstrap', 'core_driver', 'execution_manager', 'execution_types', 'batch_preparer', 'compile_orchestrator', 'sequence_buffer', 'state_packing', 'host_sync', 'model_runner']
export const workingFiles = Array.from({ length: 506 }, (_, i) => ({ path: `${folders[i % folders.length]}/${names[i % names.length]}${i < names.length ? '' : `_${i}`}.py`, status: i % 29 === 0 ? 'D' : i % 17 === 0 ? 'A' : 'M' }))

const now = Date.now(), iso = (minutes: number): string => new Date(now - minutes * 60_000).toISOString()
const member = (name: string, role: string, state: string, task: string, tokens: number) => ({ name, role, state, task, model: 'model-long-context', provider: 'fixture', workspace: 'worktree', cwd: '/fixture/project', channels: ['main', 'verification'], tokens_in: tokens, tokens_out: Math.round(tokens / 9), turns: 12, created_at: iso(300), last_post_time: iso(4), last_post_seq: 40, last_read_seq: 44, ...(state === 'working' ? { current_activity: 'Running bun test' } : {}) })
export const workingSwarm = {
  ok: true, active: true, session_id: 'session-0', title: 'Close the verification gaps', head: 46,
  overview: { summary: 'Three of four tracks are verified. Track 4 is running again after a race was fixed.', markdown: '## Where things stand\n\n- **Track 1** passed 28 of 28 checks\n- **Track 2** passed 240 of 240 checks\n- **Track 3** passed 19 of 19 checks\n- **Track 4** is running again\n\n| Track | Owner | State |\n| --- | --- | --- |\n| 1 | builder-end-to-end | Done |\n| 4 | builder-multi-device | Running |', author: 'coordinator', updated_at: iso(6) },
  channels: [{ name: 'main', topic: 'Decisions and hand-offs', created_by: 'coordinator', archived: false, subscriber_count: 6 }, { name: 'verification', topic: 'Evidence for each claim', created_by: 'coordinator', archived: false, subscriber_count: 4 }],
  members: [
    member('coordinator', 'coordinator', 'working', 'Close the verification gaps', 812_000),
    member('verifier', 'worker', 'working', 'Check each result independently before it is reported', 1_240_000),
    member('builder-end-to-end', 'worker', 'waiting', 'Track 1: end-to-end sweep', 930_000),
    member('builder-midbatch-three-nodes', 'worker', 'waiting', 'Track 2: mid-size batches on three nodes', 1_610_000),
    member('builder-multi-device', 'worker', 'working', 'Track 4: fix the race, then run it again on eight devices', 702_000),
    member('builder-early-prototype', 'worker', 'killed', 'Prototype, replaced by the current tracks', 88_000),
  ],
}
const posts = ['Track 2 is finished: `240/240` checks pass on three independent nodes. Evidence is in **results/track-2.json**. @verifier please confirm.', 'Confirmed #12 against the raw logs. No discrepancies.', 'Found a race between the two reducers in `src/runtime/reduce.ts`. The second write can land before the first is acknowledged.\n\n1. Add a fence before the second write\n2. Run the eight-device check again', 'Fence added. Re-running now, about 20 minutes left.', '@all Track 4 is the only open item. Please keep the shared devices free until it ends.']
export const workingBoard = { ok: true, head: 46, messages: Array.from({ length: 46 }, (_, i) => { const text = posts[i % posts.length]!; return { seq: i + 1, agent: ['builder-midbatch-three-nodes', 'verifier', 'verifier', 'builder-multi-device', 'coordinator'][i % 5], channel: i % 5 === 1 ? 'verification' : 'main', text, mentions: text.includes('@verifier') ? ['verifier'] : [], channel_mentions: [], broadcast: text.includes('@all'), time: iso(240 - i * 5) } }) }

export const workingOutputs = (cwd: string) => ({ cwd, outputs: ['results/track-1-summary.md', 'results/track-2.json', 'results/charts/latency-by-batch-size.png', 'reports/verification-report.pdf', 'scripts/sweep.py', 'scripts/_scratch_compare.py'].map((path, i) => ({ path, turn: 4 + i, size: [4_210, 88_400, 312_000, 1_840_000, 6_100, 900][i], modified_at: now - (i * 37 + 3) * 60_000 })) })

const models = [{ model: 'model-long-context', profile: 'work', role: 'worker', calls: 412, input_tokens: 1_840_000, output_tokens: 214_000, cache_read_tokens: 38_200_000, cache_write_tokens: 910_000, cost_basis: 'subscription', local: false }, { model: 'model-fast', profile: 'personal', role: 'subagent', calls: 96, input_tokens: 420_000, output_tokens: 61_000, cache_read_tokens: 2_900_000, cache_write_tokens: 0, cost_usd: 3.42, local: false }, { model: 'local-small', role: 'subagent', calls: 31, input_tokens: 120_000, output_tokens: 22_000, cache_read_tokens: 0, cache_write_tokens: 0, local: true }]
export const workingUsage = {
  ok: true, fetched_at: now, models, models_since: now - 30 * 86_400_000,
  profiles: [
    { profile: 'work', label: 'Work', provider: 'anthropic', model: 'model-long-context', active: true, status: 'ok', source: 'claude', plan: 'Max', windows: [{ label: '5-hour', usedPercent: 62, resetsAt: now + 7_200_000 }, { label: 'Weekly', usedPercent: 91, resetsAt: now + 200_000_000 }] },
    { profile: 'personal', label: 'Personal', provider: 'openrouter', model: 'model-fast', active: false, status: 'ok', source: 'openrouter', balance: '$18.40', windows: [], facts: [{ label: 'Used this month', value: '$31.60' }] },
    { profile: 'expired', label: 'Old account', provider: 'openai', model: 'model-old', active: false, status: 'error', source: 'codex', message: 'Sign in again to see usage.', windows: [] },
  ],
  session: { model: 'model-long-context', turn_count: 14, llm_steps: 412, tool_steps: 380, llm_duration_ms: 5_400_000, tool_duration_ms: 3_100_000, input: 1_840_000, output: 214_000, calls: 412, context_used: 162_000, context_max: 262_000, cache_hit_rate: 0.93, ttft_avg_ms: 1_400, tokens_per_second: 71, cost_basis: 'subscription', models },
}
export const workingBackground = (cwd: string) => ({ rows: [
  { id: 'live-shell', kind: 'shell', title: 'bun run bench --devices 8 --output results/track-4.json', state: 'running', detail: cwd, startedAt: now - 1_240_000 },
  { id: 'live-timer', kind: 'schedule', title: 'Check track 4', state: 'scheduled', nextRunAt: new Date(now + 540_000).toISOString() },
  { id: 'watch-finish', kind: 'watcher', title: 'bun run bench', state: 'watching', detail: 'Waiting for command completion' },
  ...['bun scripts/collect.ts --from results/track-1 --to results/track-4 --include-raw-logs', 'bun - < stdin (606 chars)', 'bun run verify', 'bun scripts/watch-queue.ts --once'].map((title, i) => ({ id: `failed-${i}`, kind: 'shell', title, state: i === 2 ? 'completed' : i === 3 ? 'interrupted' : 'failed', detail: cwd, exitCode: i === 2 ? 0 : 1, startedAt: now - (i + 2) * 900_000, endedAt: now - (i + 2) * 900_000 + [400, 800, 341_000, 2_000][i]! })),
  ...Array.from({ length: 39 }, (_, i) => ({ id: `fired-${i}`, kind: 'schedule', title: `Check track ${i % 4 + 1} progress`, state: 'scheduled', nextRunAt: new Date(now - (i + 2) * 600_000).toISOString() })),
] })
const watch = (id: string, state: string, source: Record<string, unknown>, trigger: string, rest: Record<string, unknown> = {}) => ({ id, terminalId: String(source.terminalId ?? ''), match: '', state, trigger, source, expiresAt: now + 5_400_000, stopAction: state === 'watching' ? 'stop-watch' : null, events: [], ...rest })
export const workingMonitors = { ok: true, monitors: [
  watch('watch-finish', 'watching', { kind: 'terminal', terminalId: 'live-shell' }, 'completion'),
  watch('watch-results', 'watching', { kind: 'file', path: 'results/track-4-eight-devices-summary.json', workspace: '/fixture/project' }, 'change', { reactionHealth: { state: 'waiting', attempts: 0, maxReactions: 3, policy: { revision: '1', maxReactions: 3, maxDurationMs: 3_600_000, maxTotalTokens: null } } }),
  watch('watch-old', 'expired', { kind: 'websocket', url: 'wss://example.com/build-events' }, 'output', { match: 'DONE' }),
] }

const contextText = 'Keep the saved conversation when the connection drops.\nRetry once, then tell the user what happened.\n\nRun the narrowest test first, and the full check before handing work over.'
const contextParts: Record<string, readonly (readonly [title: string, tokens: number, scope?: 'global' | 'project', state?: 'pinned' | 'excluded'])[]> = {
  instructions: [['bootstrap', 11_205], ['agent', 556], ['tool_guidance', 379], ['deferred_catalog', 14_923], ['mode_hint', 66], ['subagent_join', 40], ['delegation_models', 285], ['delegation_mode', 111], ['compaction', 46]],
  memory: [['USER.md', 412, 'global'], ['MEMORY.md', 238, 'project'], ['topics/desktop-design-preferences.md', 690, 'project', 'pinned'], ['topics/old-release-notes.md', 14, 'project', 'excluded'], ['memory · assembled reference', 1_340]],
  conversation: Array.from({ length: 318 }, (_, i) => [`${i + 1} · ${['user', 'assistant', 'tool'][i % 3]}`, 300 + i * 7] as const),
  tools: Array.from({ length: 41 }, (_, i) => [`Tool schema ${i + 1}`, 420 + i * 11] as const),
  compaction: [],
}
export const workingContext = (params: Readonly<Record<string, unknown>>) => {
  const section = String(params.section ?? 'instructions'), offset = Number(params.offset ?? 0), all = contextParts[section] ?? []
  return {
    ok: true, generation: 'working-1', controls_revision: 1, section, offset, next_offset: offset + 20 < all.length ? offset + 20 : null,
    note: 'Approximate token contributions, not billing. Instructions, memory and schemas are the latest assembled scaffold; conversation is the currently retained transcript. Tool results also appear in conversation, so section estimates overlap and must not be summed.',
    sections: Object.entries(contextParts).map(([id, rows]) => ({ id, count: rows.length, available: true, estimated_tokens: rows.reduce((sum, row) => sum + (row[2] ? 0 : row[1]), 0), provenance: 'Sample' })),
    entries: all.slice(offset, offset + 20).map(([title, tokens, scope, state], i) => ({ index: offset + i, title: scope ? `[${scope}] ${title}` : title, text: contextText, truncated: false, estimated_tokens: tokens, ...(scope ? { control: { scope, path: title, pinned: state === 'pinned', excluded: state === 'excluded' } } : {}) })),
  }
}
export const workingTerminal = '\x1b[32m➜\x1b[0m  project \x1b[34mgit:(\x1b[31mmain\x1b[34m)\x1b[0m bun test src/runtime\r\nbun test v1.4.5\r\n\r\n\x1b[32m✓\x1b[0m reconnect keeps the saved session \x1b[2m[4.2ms]\x1b[0m\r\n\x1b[32m✓\x1b[0m a cancelled attempt never replaces it \x1b[2m[1.1ms]\x1b[0m\r\n\x1b[31m✗\x1b[0m two writers do not overlap \x1b[2m[12.7ms]\x1b[0m\r\n\r\n 2 pass\r\n 1 fail\r\n\r\n\x1b[32m➜\x1b[0m  project \x1b[34mgit:(\x1b[31mmain\x1b[34m)\x1b[0m '

/** Block letters, boxes, bars, wide emoji and true colour: the shapes a terminal has to draw itself to look right. */
const C = (hex: string) => `\x1b[38;2;${[0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).join(';')}m`
const B = (hex: string) => `\x1b[48;2;${[0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).join(';')}m`
const OFF = '\x1b[0m', BOLD = '\x1b[1m'
export const drawnTerminal: string = [
  `${C('5fafd7')}~/Projects/shop${OFF} ${C('87d75f')}main ❯${OFF} ./target/release/serve --port 11559`, '',
  `  ${C('6ff3ff')}███████ █▄   █ ███████ ███████ █▀▀▀▀█${OFF}   ${B('f0468a')}${BOLD} v0.2.0 ${OFF} ${B('6ff3ff')}${C('111111')} METAL 4.1 ${OFF} ${B('7a45f5')}${BOLD} NEURAL DECK ${OFF}`,
  `  ${C('8a7bff')}   █    █ ▀▄ █ █▀▀▀    █▀▀▀    █▀▀█▀ ${OFF}   ${BOLD}A server with a drawn banner${OFF}`,
  `  ${C('f0468a')}███████ █   ▀█ █       ███████ █   ▀▄${OFF}   ${C('8a94a8')}RUST // METAL // BATCHED${OFF}`,
  `  ${C('5fafd7')}◢${'━'.repeat(70)}◣${OFF}`, '',
  `  ${C('87d75f')}✓${OFF} ${C('6ff3ff')}${BOLD}PULL${OFF}  11.4 KiB  ${C('8a94a8')}(0.1 MB/s)  [1/17] chat_template.jinja${OFF}`,
  `  ${C('6ff3ff')}${BOLD}PULL${OFF} ${C('6ff3ff')}▰▰▰${C('3a4152')}▱▱▱▱▱▱▱▱▱▱▱▱${OFF}  15.3%  115.2 MiB  ${C('f0468a')}3.0 MB/s${OFF}  ${C('8a94a8')}[4/17]${OFF}`, '',
  '  ╭──────────────┬───────────┬────────╮', '  │ Step         │ State     │  Time  │', '  ├──────────────┼───────────┼────────┤',
  '  │ 🚀 Deploy    │ ✅ done   │  12.4s │', '  │ 📦 Package   │ ⏳ next   │        │', '  ╰──────────────┴───────────┴────────╯',
  `  cpu ${C('87d75f')}▁▂▃▄▅▆▇█▇▆▅▄▃▂▁${OFF}  mem ${C('fdd663')}░░▒▒▓▓██${OFF}  ${C('5fafd7')}╔══╦══╗${OFF}`, '',
].join('\r\n')
