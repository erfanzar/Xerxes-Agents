// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { encode } from 'fast-png'
import { renderToStaticMarkup } from 'react-dom/server'
import type { FactoryBrief, FactoryRun } from '../src/client/factory.js'
import type { FactoryBoardRow } from '../src/client/factoryBoard.js'
import type { FactoryRound } from '../src/client/factoryEvidence.js'
import { FACTORY_PREVIEW_JOURNEYS, FACTORY_PREVIEW_VIEWPORT } from '../src/client/factoryPreview.js'
import { FilePatch, PatchReview } from '../src/desktop/renderer/FactoryPatch.js'
import { FactoryWorkbench } from '../src/desktop/renderer/FactoryWorkbench.js'
import { factoryApplyAction, factoryBriefError, factoryMarkdown, factoryFileLines, factoryFiles, rememberFactoryBrief } from '../src/desktop/renderer/factoryView.js'
import { AcceptanceCases } from '../src/desktop/renderer/FactoryReport.js'

const brief: FactoryBrief = {
  outcome: 'Fix totals', scope: 'cart.ts', constraints: 'Keep decimals',
  checks: [{ description: 'Check rounding', command: 'bun test cart.test.ts' }],
}
const diff = `diff --git a/cart.ts b/cart.ts
--- a/cart.ts
+++ b/cart.ts
@@ -1 +1 @@
-const total = 1
+const total = 2
`
const run: FactoryRun = {
  id: 'build-1', sessionId: 'session', revision: 3, request: 'Repair the cart', model: 'selected-model',
  stage: 'brief', status: 'ready', message: 'Confirm the scope', updatedAt: 12, repairs: 0,
  brief, activity: ['Read cart.ts'], evidence: [], conversation: [],
}
const handoff = {
  ...run, stage: 'handoff', review: 'Reviewed rounding', diff, reviewId: 'a'.repeat(64), destinationState: 'b'.repeat(64),
  workspaceId: 'worktree', evidence: [{ ...brief.checks[0]!, exitCode: 0, output: '' }],
} satisfies FactoryRun
const evidence = [{ ...brief.checks[0]!, exitCode: 7, output: 'actual <total> 2' }]
const cases = [{ kind: 'success', description: 'Round to cents' }, { kind: 'negative', description: 'Reject missing prices' }] as const
const workflow = { version: 'darius.2.000', model: run.model, binding: 'b'.repeat(64), required: ['code', 'security'], earlyPreflight: false, fullReview: false, render: false, window: 'standard' } as const
const round: FactoryRound = { number: 2, reviewId: handoff.reviewId, workflowVersion: workflow.version, gate: 'c'.repeat(64), parts: 2, required: workflow.required,
  checks: [{ ...brief.checks[0]!, exitCode: 0, excerpt: '' }], decision: 'pass',
  verdicts: [{ specialist: 'code', parts: 2, decision: 'pass', summary: 'Covers rounding' }, { specialist: 'security', parts: 2, decision: 'pass', summary: 'Rejects invalid prices' }],
  final: { specialist: 'final', parts: 2, decision: 'pass', summary: 'No missing cases' } }
const reviewed: FactoryRun = { ...handoff, cases, workflow, base: 'a'.repeat(40), repairs: 1, rounds: [
  { number: 1, reviewId: 'd'.repeat(64), workflowVersion: workflow.version, gate: round.gate, parts: 1, required: workflow.required,
    checks: [{ ...brief.checks[0]!, exitCode: 1, excerpt: 'Missing price was accepted' }], verdicts: [], decision: 'repair' }, round,
] }
const { brief: _brief, ...beforeBrief } = run
function view(update: Partial<FactoryRun> = {}, busy = false, error = '', base: FactoryRun = run): string {
  return renderToStaticMarkup(<FactoryWorkbench run={{ ...base, ...update }} busy={busy} error={error}
    onAction={() => { throw new Error('Viewing a run must not change it') }} onDiscuss={() => {}} />)
}

describe('Factory desktop controls', () => {
  test('the job keeps its monitor and start action outside the scrollers, adapting to the available pane', async () => {
    const css = await Bun.file(new URL('../src/desktop/renderer/layout.css', import.meta.url)).text()
    expect(css).toMatch(/\.factory-route\s*\{[^}]*repeat\(5, minmax\(0, 1fr\)\)/)
    expect(css).toMatch(/\.factory-content, \.factory-brief-grid\s*\{[^}]*min-height: 0;[^}]*overflow: auto/)
    expect(css).toMatch(/@container factory \(max-width: \d+px\)[^{]*\{[^@]*data-pane='brief'[^@]*factory-check-page[^@]*data-pane='checks'[^@]*factory-brief-page/)
    expect(css).toMatch(/\.factory-fields[^{]*\{[^@]*textarea\s*\{[^}]*field-sizing: content/)
    expect(css).not.toMatch(/\.factory-board__groups\b|\.factory-sidebar\b|\.factory-logo\b/)
  })

  test('the job monitor puts the live round, clock, next action and five stages before the files', () => {
    const { final: _final, ...pending } = round
    const html = view({ ...reviewed, title: 'Repair cart totals', stage: 'review', status: 'running', startedAt: Date.now() - 75_000,
      rounds: [{ ...pending, decision: 'reviewing', verdicts: [round.verdicts[0]!] }],
      activity: ['Patch saved', 'reviewer · ReadFile', 'Security review started'] })
    const header = html.split('</header>')[0]!
    expect(header).toContain('Repair cart totals')
    expect(header).toMatch(/role="timer"[^>]*>1m 1[56]s/)
    expect(header).toContain('1 of 2 reviews')
    expect(header).toContain('Round 2')
    expect(header).toContain('Next: final review')
    const stages = header.match(/<nav aria-label="Job stages"[^]*?<\/nav>/)?.[0] ?? ''
    expect(stages.match(/<button /g)).toHaveLength(5)
    expect(stages).toMatch(/Brief:[^]*Build:[^]*Verify: 1 passed[^]*Review: 1 of 2[^]*Apply: Not started/)
    expect(stages.match(/aria-current="step"/g)).toHaveLength(1)
    expect(stages).toMatch(/aria-label="Review: 1 of 2"[^>]*aria-pressed="true"/)
    expect(html.indexOf('Specialist reviews')).toBeGreaterThan(header.length)
    expect(html.indexOf('Specialist reviews')).toBeLessThan(html.indexOf('1 file changed'))
    expect(html).toMatch(/Security<\/span><span>In review<\/span>/)
    expect(html).toMatch(/Final review<\/span><span>After specialists<\/span>/)
    expect(html).toMatch(/Recent activity[^]*Security review started[^]*Reviewer[^]*file read[^]*Patch saved/)
    expect(html).not.toMatch(/ReadFile|Play demo|<aside|>Apply<\/button>/)
  })

  test('the monitor freezes settled time and never credits old reports to a repair or an offline job', () => {
    const paused = view({ ...reviewed, startedAt: 1_000, updatedAt: 76_000, stage: 'build', status: 'paused' })
    const header = paused.split('</header>')[0]!
    expect(header).toMatch(/role="timer"[^>]*>1m 15s/)
    expect(header).toContain('Build: Paused')
    expect(header).toContain('Review: Not started')
    expect(header).not.toMatch(/reviews|approved|passed/i)
    const offline = renderToStaticMarkup(<FactoryWorkbench run={{ ...reviewed, stage: 'review', status: 'running', startedAt: 1000, updatedAt: 76000 }}
      busy offline error="" onAction={() => {}} onDiscuss={() => {}} />)
    expect(offline).toContain('Disconnected')
    expect(offline).toContain('Last known state')
    expect(offline).toMatch(/role="timer"[^>]*>1m 15s/)
    expect(offline).not.toContain('Next: final review')
  })

  test('waiting for the owner supersedes working, and stopping is a separate confirmation', () => {
    const html = renderToStaticMarkup(<FactoryWorkbench run={{ ...run, stage: 'build', status: 'running' }}
      busy={false} waiting error="" onAction={() => { throw new Error('automatic action') }} onDiscuss={() => {}} />)
    expect(html).toContain('Waiting for your input')
    expect(html).toContain('Build: Needs you')
    expect(html).not.toContain('Next: run checks')
    expect(html).toMatch(/<dialog[^>]+aria-label="Stop job"[^]*Keep working[^]*Stop job<\/button>/)
  })

  test('verification includes pending checks and actual failed output without inventing a later result', () => {
    const second = { description: 'Check refunds', command: 'bun test refund.test.ts' }
    const job = { brief: { ...brief, checks: [...brief.checks, second] }, stage: 'verify' } as const
    const running = view({ ...job, status: 'running', evidence: handoff.evidence })
    expect(running).toMatch(/Check results[^]*Check rounding[^]*Passed[^]*Check refunds[^]*Running/)
    const blocked = view({ ...job, status: 'blocked', evidence, message: 'Repair limit reached' })
    expect(blocked).toMatch(/Check results[^]*Exit 7[^]*actual &lt;total&gt; 2[^]*Check refunds[^]*Not run/)
    expect(blocked).not.toMatch(/>Running<|>Apply<\/button>/)
  })

  test('live builds have a useful body before the first write; interrupted opinions never look live', () => {
    const building = view({ stage: 'build', status: 'running', workspaceId: 'isolated', activity: ['builder · ReadFile'] })
    expect(building).toMatch(/factory-main[^]*?<h3>Build scope<\/h3>[^]*?Fix totals[^]*?cart.ts[^]*?Recent activity/)
    const { final: _final, ...pending } = round
    const review = { ...reviewed, stage: 'review', status: 'running', rounds: [{ ...pending, decision: 'reviewing', verdicts: [] }] } as const
    const offline = renderToStaticMarkup(<FactoryWorkbench run={review} busy offline error="" onAction={() => {}} onDiscuss={() => {}} />)
    expect(offline).not.toMatch(/<span>In review<\/span>|Awaiting decision/)
    expect(offline).toContain('No verdict yet')
    expect(view({ ...reviewed })).toContain('2 of 2 reviews')
  })

  test('brief exposes independent cases, stricter gates and only usable peer jobs', () => {
    const peer: FactoryBoardRow = { id: 'peer', sessionId: 'sibling', title: 'Build cart API', stage: 'build', status: 'running', revision: 1,
      updatedAt: 1, message: 'Building', repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0 }
    const jobs: FactoryBoardRow[] = [peer, { ...peer, id: 'old', title: 'Stopped job', status: 'stopped' },
      { ...peer, id: 'loop', waitingFor: run.id, title: 'Waiting for this job' }, { ...peer, id: run.id, title: 'This job' }]
    const render = (base: FactoryRun) => renderToStaticMarkup(<FactoryWorkbench run={{ ...base, cases }} jobs={jobs} busy={false} error="" onAction={() => { throw new Error('Unexpected launch') }} onDiscuss={() => {}} />)
    const html = render(run)
    for (const value of ['Acceptance cases', 'Round to cents', 'Reject missing prices', 'Full review', 'Require a rendered preview', 'Wait for another job', 'Build cart API']) expect(html).toContain(value)
    expect(html).not.toMatch(/Stopped job|Waiting for this job|This job|Interaction verified/)
    expect(render({ ...run, workspaceId: 'existing' })).not.toContain('Build cart API')
    const queue = view({ status: 'queued', stage: 'build', waitingFor: peer.id })
    expect(queue).toContain('Waiting for another job'); expect(queue).toContain('>Stop<'); expect(queue).toContain('>Pause<')
    expect(queue).not.toContain('Preparing the build')
  })

  test('review report separates host checks, specialist opinions, final decisions and previous patches', () => {
    const html = view({ ...reviewed, overlaps: ['cart.ts'], stats: { calls: 5, workers: 6, checks: 2, waitMs: 3300, elapsedMs: 67000,
      complete: false, interventions: 1, inputTokens: 150, outputTokens: 30 } })
    for (const value of ['Round 2', 'Code', 'Covers rounding', 'Security', 'Rejects invalid prices', 'Final review', 'No missing cases', 'Round 1',
      'Missing price was accepted', 'Another job also changed', workflow.version, '5 calls', 'Cost unknown', 'Usage incomplete']) expect(html).toContain(value)
    expect(html).not.toMatch(/\$0|>Apply<\/button>|Interaction verified/)
    const { final: _final, ...pending } = round
    const active = view({ stage: 'review', status: 'running', workflow, rounds: [{ ...pending, decision: 'reviewing', verdicts: [round.verdicts[0]!] }] })
    expect(active).toContain('1 of 2 reviews'); expect(active).not.toContain('No missing cases')
    expect(view(handoff)).not.toMatch(/Round 1|Final review|Replay/)
  })

  test('render evidence displays only a validated patch-bound PNG and does not claim interaction', () => {
    const viewport = FACTORY_PREVIEW_VIEWPORT, path = 'cart.html'
    const pngBase64 = Buffer.from(encode({ ...viewport, channels: 3, data: new Uint8Array(viewport.width * viewport.height * 3) })).toString('base64')
    const preview = { path, content: '<h1>Cart</h1>' }, rendered = { path, reviewId: round.reviewId, status: 'passed', viewport, journey: FACTORY_PREVIEW_JOURNEYS.passed, pngBase64 } as const
    const html = view({ ...reviewed, preview, rendered })
    for (const value of ['Rendered preview', '1280 × 900', 'Interaction not tested', 'data:image/png;base64,', 'Source']) expect(html).toContain(value)
    for (const patch of [{ reviewId: 'e'.repeat(64) }, { pngBase64: 'https://other.invalid/' }, { path: 'wrong.html' }]) {
      expect(view({ ...reviewed, preview, rendered: { ...rendered, ...patch } })).not.toMatch(/<img|other\.invalid/)
    }
    const unavailable = view({ ...reviewed, preview, rendered: { path, reviewId: round.reviewId, status: 'unavailable', viewport, journey: FACTORY_PREVIEW_JOURNEYS.unsupported } })
    expect(unavailable).toContain('Only standalone'); expect(unavailable).not.toMatch(/<img|Interaction verified/)
  })

  test('replay is opt-in, shows both measurements and never scores an incomplete pair', () => {
    const base = { status: 'complete', elapsedMs: 40, tokens: null, costUsd: null, detected: [] } as const
    const comparison = { version: workflow.version, metric: 'unavailable-checks-before-approval', variable: 'runner-preflight', authorizedAt: 10,
      checkCount: 1, caseCount: 2, baseline: base, candidate: { ...base, detected: [0] }, regressions: [] } as const
    const html = view({ ...reviewed, comparison })
    for (const value of ['Replay', 'Compare offline', 'No model calls', '30 seconds', 'Baseline', 'Candidate', '0 of 1', '1 of 1', '40 ms', 'No regressions']) expect(html).toContain(value)
    const incomplete = view({ ...reviewed, comparison: { ...comparison, candidate: { ...base, status: 'incomplete', reason: 'budget' } } })
    expect(incomplete).toContain('Incomplete'); expect(incomplete).not.toContain('No regressions')
    expect(view({ ...reviewed, replayUnavailable: 'Temporary images' })).not.toContain('Compare offline')
    const active = view({ ...reviewed, status: 'running', message: 'Comparing runner preflight on the original snapshot' })
    expect(active).toContain('Comparing workflows'); expect(active).not.toMatch(/>Apply<\/button>|>Compare offline<|Preparing changes|>Pause</)
  })

  test('an interrupted comparison shows recovery in Replay without replacing the build result', () => {
    const html = view({ ...reviewed, replayError: 'Cannot reproduce the original owned workspace' })
    expect(html).toContain('Ready for review')
    expect(html).toMatch(/factory-replay" open=""[^]*role="alert"[^]*Cannot reproduce the original owned workspace/)
    expect(html).toContain('Compare offline')
    expect(html).not.toMatch(/Conversation interrupted|No regressions/)
  })

  test('a stopped build leads with actual changes, never a fake active stage or a tool count', () => {
    const stopped = { stage: 'build', status: 'stopped', workspaceId: 'ws', message: 'Stopped without applying changes',
      activity: [...Array.from({ length: 62 }, () => 'builder · WriteFile'), 'Stopped without applying changes'] } satisfies Partial<FactoryRun>
    const html = view({ ...stopped, diff })
    for (const text of ['Build stopped', 'Nothing was applied to your project', '1 file changed', 'cart.ts', '+1', '−1', 'Reopen brief']) expect(html).toContain(text)
    expect(html).toContain('Build: Stopped')
    expect(html).not.toMatch(/aria-current|WriteFile|62 tool|>Apply<\/button>|>Resume<|>Inspect changes<|Stopped without applying/)
    const old = view(stopped)
    expect(old).toContain('>Inspect changes<')
    expect(old).not.toMatch(/No file changes|1 file changed/)
    expect(view({ ...stopped, diff: '' })).toContain('No file changes in the isolated checkout')
    expect(view({ ...stopped, workspaceId: '' })).not.toContain('>Inspect changes<')
  })

  test('past repairs stay in history without mislabeling a new build as another repair', () => {
    const building = { stage: 'build', status: 'running', workspaceId: 'ws', repairs: 2 } as const
    const fresh = view(building)
    expect(fresh).toContain('>Building<')
    expect(fresh).toContain('2 repair attempts')
    expect(fresh).not.toContain('Repairing changes')
    for (const reason of [{ review: 'Address the review' }, { evidence }]) {
      expect(view({ ...building, ...reason })).toContain('Repairing changes · Attempt 2')
    }
  })

  test('running and recoverable builds surface real evidence and exactly the available action', () => {
    const live = view({ stage: 'build', status: 'running', diff, message: 'builder · FileEditTool' })
    expect(live).toContain('1 file changed')
    expect(live).not.toMatch(/FileEditTool|>Apply<\/button>|passed/i)
    for (const [continuation, label] of [['budget', 'Continue build'], ['build', 'Continue build'], ['verify', 'Run checks again'], ['review', 'Retry review'], ['repair', 'Keep repairing'], ['plan', 'Retry brief']] as const) {
      const html = view({ stage: 'verify', status: 'blocked', continuation, window: 'extended', evidence })
      expect(html).toContain(`>${label}<`)
      expect(html).not.toMatch(/model calls|Build options/)
      expect(html.match(/btn--solid/g)).toHaveLength(1)
    }
    expect(view({ status: 'blocked', stage: 'verify' })).not.toMatch(/>Continue build<|>Run checks again</)
  })

  test('a job that needs the owner asks one clear question with the button that answers it', () => {
    const blocked = { stage: 'build', status: 'blocked', continuation: 'build', workspaceId: 'ws', workflow, message: 'Raw reason' } as const
    const files = view({ ...blocked, ask: { kind: 'files', files: ['Cargo.toml', 'tests/<old>.rs'] } })
    expect(files).toMatch(/Darius needs your permission[^]*Cargo\.toml[^]*tests\/&lt;old&gt;\.rs[^]*>Allow and continue<[^]*>Find another way<[^]*>Edit brief</)
    const local = view({ ...blocked, ask: { kind: 'localAccess' } })
    expect(local).toMatch(/Raw reason[^]*>Allow and continue</)
    expect(local).not.toContain('Find another way')
    expect(view({ ...blocked, stage: 'verify', continuation: 'verify', ask: { kind: 'preview' } })).toContain('>Continue without a preview<')
    const question = view({ ...blocked, stage: 'review', continuation: 'repair', ask: { kind: 'decision' } })
    expect(question).toMatch(/Darius has a question[^]*Raw reason[^]*aria-label="Your answer"[^]*>Let Darius decide<[^]*disabled=""[^>]*>Send and continue</)
    const stale = view({ ...blocked, stage: 'handoff', continuation: undefined, stale: true } as Partial<FactoryRun>)
    expect(stale).toMatch(/Your files changed[^]*>Rebuild on my latest files</)
    for (const html of [files, local, question, stale]) {
      expect(html).toContain('data-state="waiting"')
      expect(html).not.toContain('needs attention')
      expect(html.match(/btn--solid/g)).toHaveLength(1)
    }
    expect(view({ ...blocked, status: 'stopped' })).toContain('>Rebuild on my latest files<')
  })

  test('every blocked state offers a way to continue', () => {
    for (const stage of ['brief', 'build', 'verify', 'review'] as const) {
      const continuation = ({ brief: 'plan', build: 'build', verify: 'verify', review: 'review' } as const)[stage]
      expect(view({ stage, status: 'blocked', continuation, workflow }).match(/btn--solid/g)).toHaveLength(1)
    }
  })

  test('the handoff leads with what was built, and says which checks the change turned from failing to passing', () => {
    const html = view({ summary: 'Totals round to **cents**', baseline: [{ command: brief.checks[0]!.command, exitCode: 1, excerpt: '' }] }, false, '', handoff)
    expect(html).toMatch(/What was built[^]*Totals round to[^]*1 file changed[^]*Check rounding[^]*Failed before the change[^]*Passed/)
    expect(view({}, false, '', handoff)).not.toMatch(/What was built|before the change/)
    expect(view({ stage: 'verify', status: 'running', evidence: [{ ...brief.checks[0]!, exitCode: 124, note: 'The check ran out of time', output: 'x' }] })).toContain('>Timed out<')
  })

  test('a brief that failed before anything was drafted can always be retried', () => {
    const failed = view({ status: 'blocked', message: 'The scout could not finish.' }, false, '', beforeBrief)
    expect(failed).toContain('>Retry brief<')
    expect(failed).toContain('Request a revision')
    expect(failed).not.toContain('revise request')
    expect(failed.match(/btn--solid/g)).toHaveLength(1)
    for (const status of ['running', 'stopped'] as const) expect(view({ status }, false, '', beforeBrief)).not.toContain('>Retry brief<')
  })

  test('brief retries name the missing worker and never present a bigger budget as the fix', () => {
    const html = view({ status: 'blocked', retryWorker: 'scout', continuation: 'plan', message: 'Missing failure case' })
    expect(html).toContain('>Retry scout<')
    expect(html).not.toMatch(/Edit checks|Build options|Start build|model calls/)
    const failed = view({ status: 'blocked', retryWorker: 'planner', cases, continuation: 'plan', message: 'Invalid JSON' }, false, '', beforeBrief)
    expect(failed).toContain('>Retry planner<')
    expect(failed).not.toContain('Build options')
    const proposal = { ...brief, checks: [...brief.checks, { description: 'Check input', command: 'cd app && bun test' }] }
    const editor = view({ proposal, cases, message: 'Use a supported command for check 2' }, false, '', beforeBrief)
    expect(editor).toContain('>Retry planner<')
    expect(editor).toContain('Fix check 2 command')
    expect(editor).toContain('Check rounding')
    expect(editor).toMatch(/disabled=""[^>]*>Start build/)
    expect(editor).not.toContain('Next: start build')
    expect(view({ problemCheck: 0, message: 'Test runner unavailable' })).toContain('aria-label="Check 1 command"')
  })

  test('line totals count source, not Git headers, without the display truncation limit', () => {
    const second = 'diff --git a/two files.ts b/two files.ts\n--- a/two files.ts\n+++ b/two files.ts\n@@ -1 +1,5001 @@\n--- source\n+++ source\n' + '+new\n'.repeat(5000)
    expect(factoryFiles(diff + second)).toEqual([
      { path: 'cart.ts', status: 'changed', additions: 1, deletions: 1, patch: diff },
      { path: 'two files.ts', status: 'changed', additions: 5001, deletions: 1, patch: second },
    ])
  })

  test('opens directly on an editable brief, with no mode switch or extra navigation pane', () => {
    const html = view()
    for (const text of ['Build brief', 'Conversation', 'Runs until every check passes', 'Fix totals', 'cart.ts', 'Keep decimals', 'Check rounding', 'Add check', 'Start build']) {
      expect(html).toContain(text)
    }
    expect(html).toContain('Darius Immortals')
    expect(html).not.toMatch(/>Edit brief<|>Done editing<|>Remove<|<aside|class="logo"|Play demo/)
    expect(html).toMatch(/Scope[^]*?<textarea[^>]*>cart.ts<\/textarea>/)
    expect(html).toContain('aria-label="Job stages"')
    expect(html).not.toContain('>Pause<')
    expect(view({ status: 'running' })).not.toContain('Start build')
    expect(view({}, true, 'Try again')).toMatch(/disabled=""[^>]*>Start build/)
    expect(view({}, true, 'Try again')).toContain('role="alert"')
  })

  test('six long checks open as a compact list, not twelve stacked text boxes', () => {
    const checks = Array.from({ length: 6 }, (_, i) => ({ description: `Verify the complete scenario ${i}`, command: `bun test ${'component/'.repeat(20)}test${i}.test.ts` }))
    const long = { ...brief, checks }
    const html = view({ brief: long })
    expect(html.match(/<textarea/g)).toHaveLength(5)
    for (const { description } of checks) expect(html).toContain(description)
    rememberFactoryBrief(run, long)
    try {
      const editing = view()
      expect(editing).toContain('Add check')
      expect(editing).toContain('factory-brief-switch')
      expect(editing).not.toMatch(/<input[^>]*type="text"/)
      expect(editing.match(/aria-label="Edit check /g)).toHaveLength(6)
    } finally { rememberFactoryBrief(run, null) }
  })

  test('drafting shows independent activity, a slim route and a collapsed original request, not three copies of the same log', () => {
    const activity = ['Inspecting your project', 'planner · GrepTool', 'scout · GrepTool', 'planner · ReadFile']
    const progress = { scout: { state: 'done', event: 'finished', actions: 23, at: 1 },
      planner: { state: 'active', event: 'result', tool: 'ReadFile', actions: 47, at: Date.now() } } as const
    const html = view({ status: 'running', message: 'planner · ReadFile', activity, progress, cases }, false, '', beforeBrief)
    expect(html).toContain('Inspecting the project')
    expect(html).toMatch(/<details[^>]*(?<!open="")><summary>Original request<\/summary>/)
    expect(html).toContain('>Repair the cart<')
    expect(html).toMatch(/data-worker="scout" data-state="done"[^]*Scout[^]*23 actions/)
    expect(html).toMatch(/data-worker="planner" data-state="active"[^]*Planner[^]*47 actions/)
    expect(html).toMatch(/factory-signal[^>]*data-role="planner"/)
    expect(html).toContain('Round to cents')
    expect(html).toContain('>Conversation<')
    expect(html).not.toMatch(/Drafting the brief|Recent activity|factory-node|Next:|ReadFile|GrepTool|>Copy log<|>Start build<|>Preview</)
  })

  test('old activity goes quiet independently, and approvals, disconnection and pause suppress motion', () => {
    const progress = { scout: { state: 'active', event: 'waiting', actions: 0, at: Date.now() - 78_000 },
      planner: { state: 'active', event: 'toolError', actions: 1, tool: 'ReadFile', at: Date.now() } } as const
    const current = { ...beforeBrief, status: 'running', progress } as const
    const html = view(current, false, '', beforeBrief)
    expect(html).toMatch(/data-worker="scout" data-state="quiet"[^]*1m 1[89]s/)
    expect(html).toMatch(/data-worker="planner" data-state="active"[^]*1 action\b/)
    expect(html).toMatch(/file read failed/i)
    for (const state of ['paused', 'offline', 'waiting'] as const) {
      const frozen = renderToStaticMarkup(<FactoryWorkbench run={{ ...current, status: state === 'paused' ? state : 'running' }}
        busy={false} offline={state === 'offline'} waiting={state === 'waiting'} error="" onAction={() => {}} onDiscuss={() => {}} />)
      expect(frozen).toContain(`data-worker="planner" data-state="${state}"`)
      expect(frozen).not.toContain('data-state="active"')
    }
    const building = view({ stage: 'build', status: 'running', progress: { builder: progress.planner } })
    expect(building).toContain('data-worker="builder" data-state="active"')
    expect(building).not.toContain('data-worker="scout"')
  })

  test('a fresh planning attempt never borrows old worker actions or prints a wall of request text', () => {
    const request = 'Check the cart. '.repeat(800) + 'end of request'
    const html = view({ request, status: 'running', message: 'Continuing from the last checkpoint',
      activity: ['planner · ReadFile', 'scout · ListDir', 'Continuing from the last checkpoint'] }, false, '', beforeBrief)
    expect(html).toContain('Check the cart')
    expect(html).toContain('<summary>Original request</summary>')
    expect(html).not.toMatch(/<details[^>]*open[^>]*><summary>Original request|Last action:|ReadFile|ListDir|data-state="active"/)
    expect(html).toContain('>Pause<')
    expect(html).toContain('>Stop<')
  })

  test('answering a question about an existing brief is not a new drafting attempt', () => {
    for (const message of ['Reading the build to answer your question', 'discussion · ReadFile']) {
      const html = view({ status: 'running', message, activity: ['planner · ListDir', message] })
      expect(html).toContain('Answering your question')
      expect(html).not.toMatch(/Drafting the brief|>Planner<|>Scout<|ReadFile/)
    }
  })

  test('discloses that the build runs until done and manual application before Start build', () => {
    const html = view()
    const start = html.indexOf('>Start build<')
    expect(start).toBeGreaterThan(0)
    const beforeStart = html.slice(0, start)
    expect(beforeStart).toContain('Runs until every check passes. You can stop it at any time')
    expect(beforeStart).toContain('nothing is applied without you')
    expect(beforeStart).not.toMatch(/type="radio"|model calls/)
  })

  test('remounting after discussion or a thread switch restores only edits to this exact brief', () => {
    const edited = { ...brief, scope: 'Owner scope', checks: [{ description: 'Pending', command: '' }] }
    rememberFactoryBrief(run, edited)
    try {
      expect(view({ status: 'running' })).not.toContain('Owner scope')
      expect(view({ id: 'another-build' })).not.toContain('Owner scope')
      expect(view({ sessionId: 'another-thread' })).not.toContain('Owner scope')
      const restored = view({ revision: 5, brief: structuredClone(brief), conversation: [{ question: 'Which files?', answer: 'Cart' }] })
      expect(restored).toContain('Owner scope')
      expect(restored).toContain('Pending')
      expect(restored).toMatch(/disabled=""[^>]*>Start build/)
      expect(view({ brief: { ...brief, constraints: 'New requirements' } })).not.toContain('Owner scope')
    } finally { rememberFactoryBrief(run, null) }
  })

  test('requires an outcome, scope and distinct named checks, not filler constraints', () => {
    const check = brief.checks[0]!
    expect(factoryBriefError(brief)).toBe('')
    const checks = Array.from({ length: 7 }, (_, index) => ({ ...check, command: `bun test cart${index}.test.ts` }))
    expect(factoryBriefError({ ...brief, checks, constraints: '' })).toBe('')
    expect(view({ brief: { ...brief, constraints: '' } })).not.toContain('<dt>Constraints</dt>')
    expect(factoryBriefError({ ...brief, checks: [{ ...check, command: 'bun test "two words"' }] })).toBe('')
    expect(factoryBriefError({ ...brief, checks: [check, { ...check, command: 'bun  test cart.test.ts' }] })).toContain('repeats')
    for (const change of [{ outcome: ' ' }, { scope: '' }, { checks: [] }, { checks: [check, check] },
      { checks: [{ ...check, description: '' }] }]) expect(factoryBriefError({ ...brief, ...change })).not.toBe('')
    for (const command of ['', 'bun test "unclosed', 'bun test && echo ok', 'bun test\ncd ..', 'test | cat']) {
      const invalid = { ...brief, checks: [{ ...check, command }] }
      expect(factoryBriefError(invalid)).not.toBe('')
      expect(view({ brief: invalid })).toMatch(/disabled=""[^>]*>Start build/)
    }
  })

  test('controls follow status and never imply running checks have passed', () => {
    expect(view({ stage: 'build', status: 'running' })).toContain('Preparing the build')
    const building = view({ stage: 'build', status: 'running', workspaceId: 'ws' })
    expect(building).toContain('>Pause<')
    expect(building).toContain('>Stop<')
    expect(building).toContain('Building')
    expect(building).not.toContain('>Resume<')
    const paused = view({ stage: 'build', status: 'paused' })
    expect(paused).toContain('>Resume<')
    expect(paused).toContain('>Stop<')
    expect(paused).not.toContain('>Pause<')
    const blocked = view({ stage: 'verify', status: 'blocked', evidence })
    for (const text of ['Request a revision', 'Edit brief', 'Check rounding', 'bun test cart.test.ts', 'Exit 7', 'actual &lt;total&gt; 2']) expect(blocked).toContain(text)
    for (const status of ['stopped', 'applied', 'applying'] as const) {
      expect(view({ ...handoff, status })).not.toMatch(/>(?:Start build|Pause|Stop|Resume|Request a revision)<|>Apply<\/button>/)
    }
  })

  test('shows an interrupted apply and a missing receipt instead of an unqualified success or rollback', () => {
    const interrupted = view({ ...handoff, status: 'stopped', message: 'Stopped without applying changes',
      activity: ['Apply was interrupted. Inspect the workspace before making further changes.', 'Stopped without applying changes'] })
    expect(interrupted).toContain('Check your workspace')
    expect(interrupted).not.toContain('Nothing was applied')
    const missing = 'Applied, but the receipt could not be saved. Inspect the workspace before continuing.'
    expect(view({ ...handoff, status: 'applied', message: missing })).toContain(missing)
    expect(view({ status: 'running', stage: 'verify', workspaceId: 'ws' })).toContain('Running check 1 of 1')
    expect(view({ status: 'paused', stage: 'brief', workspaceId: 'ws' })).toContain('Resume to finish the brief')
  })
})

describe('Factory handoff', () => {
  test('review shows both modes when the only change makes a file executable', () => {
    const html = view({ ...handoff, diff: 'diff --git a/start.sh b/start.sh\nold mode 100644\nnew mode 100755\n' })
    expect(html).toContain('old mode 100644')
    expect(html).toContain('new mode 100755')
  })

  test('requires a separate review before Apply; binds the action to the exact viewed work', () => {
    const html = view(handoff)
    for (const text of ['Review changes', 'Request a revision', 'Reviewed rounding', 'Recent activity', '1 file changed', '1 of 1 check passed']) expect(html).toContain(text)
    expect(html).toContain('View Apply stage · Ready')
    expect(html.split('</nav>')[1]).not.toMatch(/factory-apply|>Apply</)
    expect(factoryApplyAction(handoff, null)).toBeNull()
    expect(factoryApplyAction({ ...handoff }, handoff)).toEqual({ action: 'apply', reviewId: handoff.reviewId, destinationState: handoff.destinationState })
    for (const update of [{ revision: 4 }, { id: 'other' }, { sessionId: 'other' }, { diff: diff + ' ' }, { reviewId: 'new' }, { destinationState: 'other' }]) {
      expect(factoryApplyAction({ ...handoff, ...update }, handoff)).toBeNull()
    }
    for (const current of [{ ...handoff, evidence }, { ...handoff, diff: ' ' }, { ...handoff, reviewId: '' }, { ...handoff, destinationState: '' },
      { ...handoff, stage: 'review' as const }, { ...handoff, status: 'blocked' as const }]) expect(factoryApplyAction(current, current)).toBeNull()
  })

  test('Preview falls back to actual output or the syntax diff, not sample data', () => {
    expect(view({ ...handoff, evidence: evidence.map(item => ({ ...item, exitCode: 0 })) })).toContain('actual &lt;total&gt; 2')
    const html = view(handoff)
    expect(html).toContain('cart.ts')
    expect(html).toContain('studio-diff-add')
    expect(html).toContain('studio-diff-del')
    expect(view({ ...handoff, diff: '' })).not.toContain('Review changes')
    const long = view({ ...handoff, diff: `${diff}+${'x'.repeat(700)}end-of-line` })
    expect(long).toContain('studio-diff-add')
    expect(long.replace(/<[^>]*>/g, '')).toContain('end-of-line')
  })

  test('one file the coloured view cannot show in full is shown raw, and only that file', () => {
    const added = (name: string, rows: string) => `diff --git a/app/${name} b/app/${name}\nnew file mode 100644\nindex 0..1\n--- /dev/null\n+++ b/app/${name}\n@@ -0,0 +1 @@\n${rows}`
    const lock = added('Cargo.lock', '+[[package]]\n'.repeat(5000)), binary = 'diff --git a/app/icon.png b/app/icon.png\nnew file mode 100644\nindex 0..1\nGIT binary patch\nliteral 3\nzcmZ\n\n'
    const files = factoryFiles(diff + lock + binary)
    expect(files.map(file => [file.path, file.status, file.additions])).toEqual([['cart.ts', 'changed', 1], ['app/Cargo.lock', 'new', 5000], ['app/icon.png', 'new', 0]])
    expect(files.map(file => factoryFileLines(file.patch)?.length)).toEqual([expect.any(Number), 5001, undefined])
    const show = (path: string) => renderToStaticMarkup(<FilePatch file={files.find(file => file.path === path)!} />)
    expect(show('app/icon.png')).toMatch(/aria-label="Full patch"[^]*GIT binary patch\nliteral 3\nzcmZ/)
    // What is left out for speed is counted, with a button to show it.
    expect(show('app/Cargo.lock')).toContain('Show the other 3,501 lines')
    expect(show('app/Cargo.lock')).not.toContain('new file mode')
    expect(factoryFileLines(added('run.sh', '+x\n').replace('100644', '100755'))?.[0]?.text).toBe('new file mode 100755')
  })

  test('the review lists every file by folder and marks the open one', () => {
    const files = factoryFiles(['src/a.ts', 'src/b/c.ts', 'src/d.ts'].map(path => `diff --git a/${path} b/${path}\n@@ -1 +1 @@\n-old\n+new\n`).join(''))
    const html = renderToStaticMarkup(<PatchReview files={files} seen={new Set()} onSeen={() => {}} />)
    expect([...html.matchAll(/<h4 title="([^"]*)"/g)].map(m => m[1])).toEqual(['src/', 'src/b/'])
    expect([...html.matchAll(/<button type="button" title="([^"]*)"/g)].map(m => m[1])).toEqual(['src/a.ts', 'src/d.ts', 'src/b/c.ts'])
    expect(html.match(/aria-current="true"/g)).toHaveLength(1)
    expect(html).toContain('1 of 3')
    expect(html).toContain('Next: d.ts')
  })

  test('previews HTML as inert text blocks, never browser content or attributes', () => {
    const content = `<head><style>@import 'https://other.invalid'</style></head>
      <h1 onclick="evil()">Cart &amp; totals</h1><p style="position:fixed">First <a href="javascript:run()">item</a></p>
      <script>evil()</script><img src="//other.invalid"><iframe srcdoc="bad"></iframe>
      <svg onload="evil()"><use href="//other.invalid"/></svg><object data="data:"></object><form action="/pay"></form>`
    const html = view({ ...handoff, preview: { path: 'cart.html', content } })
    expect(html).toContain('cart.html')
    expect(html).toMatch(/<h\d>Cart &amp; totals<\/h\d>/)
    expect(html).toContain('First item')
    expect(html).not.toMatch(/<(?:iframe|svg|img|object|a|link|style|script|form)\b|other\.invalid|evil\(|javascript:|position:fixed/i)
  })

  test('source is escaped and clipped, including hostile SVG', () => {
    const html = view({ ...handoff, preview: { path: 'icon.svg', content: '<svg onload="alert()">' + 'x'.repeat(100_000) + 'TAIL' } })
    expect(html).toContain('&lt;svg')
    expect(html).not.toMatch(/<svg|TAIL/)
    expect(html).toContain('truncated')
  })
})

test('long Darius text is never boxed into its own short scroller', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/desk.css', import.meta.url)).text()
  expect(css).toMatch(/\.factory-md\{padding:0;max-height:none;overflow:visible/)
})

test('a finished brief is split into short pages and later steps never repeat it', () => {
  const later = renderToStaticMarkup(<FactoryWorkbench run={{ ...run, stage: 'build', status: 'running', workspaceId: 'w', cases: [{ kind: 'success', description: 'Round to cents' }] }}
    busy={false} error="" onAction={() => {}} onDiscuss={() => {}} />)
  expect(later).toContain('>Full brief</button>')
  expect(later).not.toMatch(/Round to cents|Request and brief|Planned checks/)
  const blocked = renderToStaticMarkup(<FactoryWorkbench run={{ ...run, stage: 'brief', status: 'blocked', message: 'Stopped' }} busy={false} error="" onAction={() => {}} onDiscuss={() => {}} />)
  expect(blocked).toMatch(/aria-label="Brief page"[^]*aria-pressed="true">Brief<[^]*>Checks \(1\)<[^]*>Request</)
})

test('Darius text keeps its line breaks, numbering and words when shown as markdown', () => {
  expect(factoryMarkdown('A `macos/` app.\n1) Models: pick one\n2) `x`: y\nOut of scope: chat\nplain\n\n8. Click http://localhost:80')).toBe(
    'A `macos/` app.\n1) **Models:** pick one\n2) `x`: y\n\n**Out of scope:** chat\n\nplain\n\n8. Click http://localhost:80')
  expect(factoryMarkdown('```\nName: a\nb\n```')).toBe('```\nName: a\nb\n```')
  const html = renderToStaticMarkup(<AcceptanceCases run={{ ...run, cases: [{ kind: 'success', description: '8. Run `<b>x</b>`' }, { kind: 'negative', description: 'Failure case: it breaks\n\nSteps:\n1. Go' }] }} />)
  expect(html).toContain('<ol start="8">')
  expect(html).toContain('&lt;b&gt;x&lt;/b&gt;</code>')
  expect(html).toContain('<p>It breaks</p>')
  expect(html.match(/Failure case/g)).toHaveLength(1)
})
