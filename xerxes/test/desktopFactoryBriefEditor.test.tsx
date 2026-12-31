// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { FACTORY_COMMAND_LENGTH, FACTORY_MAX_CHECKS, type FactoryBrief, type FactoryRun } from '../src/client/factory.js'
import type { FactoryBoardRow } from '../src/client/factoryBoard.js'
import { BriefEditor } from '../src/desktop/renderer/FactoryBriefEditor.js'
import { rememberFactoryBrief } from '../src/desktop/renderer/factoryView.js'

const first = { description: 'Keep related rows together', command: 'bun test groups.test.ts' }
const brief: FactoryBrief = {
  outcome: 'Group related rows', scope: 'Table view', constraints: '',
  checks: [first, { description: 'Check types', command: 'tsc --noEmit' }],
}
const run: FactoryRun = {
  id: 'table', sessionId: 'table-session', revision: 1, request: 'Group <rows> by date', model: 'selected-model',
  stage: 'brief', status: 'ready', message: 'Review the brief before starting the build', updatedAt: 1, repairs: 0,
  brief, activity: [], evidence: [], conversation: [],
}
const unexpected = (): never => { throw new Error('Rendering must not dispatch an action') }
function render(update: Partial<FactoryRun> = {}, busy = false, jobs?: FactoryBoardRow[]): string {
  return renderToStaticMarkup(<BriefEditor run={{ ...run, ...update }} brief={update.brief ?? brief} busy={busy}
    onAction={unexpected} onStop={unexpected} {...(jobs ? { jobs } : {})} />)
}

afterEach(() => rememberFactoryBrief(run, null))

describe('Darius brief editor', () => {
  test('opens directly on editable paper with compact checks, optional constraints and one start footer', () => {
    const html = render({ cases: [{ kind: 'negative', description: 'Reject missing dates' }] })
    expect(html).toContain('data-pane="brief"')
    expect(html).toMatch(/factory-brief-switch"[^]*aria-pressed="true"[^>]*>Brief<[^]*aria-pressed="false"[^>]*>Checks \(2\)</)
    expect(html).toMatch(/factory-brief-grid"[^]*factory-brief-page"[^]*Build brief[^]*factory-fields"[^]*factory-check-page"[^]*<footer class="factory-start"/)
    expect(html.match(/<textarea[^>]*rows="1"[^>]*maxLength="4000"/g)).toHaveLength(4)
    expect(html).toMatch(/data-field="edits"[^>]*rows="1"/)
    for (const text of ['Group related rows', 'Table view', 'Constraints (optional)', 'Add check']) expect(html).toContain(text)
    expect(html).not.toContain('Remove check')
    expect(html).toMatch(/<summary>Acceptance cases[^]*Reject missing dates[^]*<summary>Original request<\/summary>[^]*Group &lt;rows&gt; by date/)
    expect(html).toContain('aria-label="Edit check 1: Keep related rows together"')
    expect(html).toContain('aria-label="Edit check 2: Check types"')
    expect(html).not.toMatch(/Edit brief|Done editing|Check 1 command|bun test groups\.test\.ts/)
    expect(html.match(/>Start build</g)).toHaveLength(1)
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>Start build/)
  })

  test('restoring an argv duplicate exposes only its editor and links the command to the visible error', () => {
    rememberFactoryBrief(run, { ...brief, outcome: 'Local changes', checks: [first,
      { description: 'Same test', command: 'bun   test "groups.test.ts"' }] })
    const html = render()
    expect(html).toContain('Local changes')
    expect(html).toContain('data-pane="checks"')
    expect(html).toContain('aria-label="Edit check 1:')
    expect(html).not.toContain('aria-label="Check 1 command"')
    expect(html).toMatch(/<textarea[^>]*aria-label="Check 2 description"[^>]*maxLength="600"/)
    const command = html.match(/<textarea[^>]*aria-label="Check 2 command"[^>]*>/)?.[0] ?? ''
    expect(command).toContain('class="factory-command"')
    expect(command).toContain(`maxLength="${FACTORY_COMMAND_LENGTH}"`)
    expect(command).toContain('aria-invalid="true"')
    const id = command.match(/aria-describedby="([^"]+)"/)?.[1]
    expect(id).toBeDefined()
    expect(html).toContain(`id="${id}"`)
    expect(html).toContain('Check 2 repeats an earlier command')
    expect(html).toContain('aria-label="Remove check 2"')
    expect(html).toContain('>Done<')
    expect(html).toMatch(/<button[^>]*disabled[^>]*>Start build/)
    expect(html).toContain('>Fix check 2 command<')
    const revised = render({ brief: { ...brief, outcome: 'New proposal' } })
    expect(revised).toContain('New proposal')
    expect(revised).not.toMatch(/Local changes|repeats an earlier command/)
  })

  test('missing scope, missing description and unsupported commands each point to the right control', () => {
    rememberFactoryBrief(run, { ...brief, scope: ' ' })
    expect(render()).toMatch(/data-field="scope"[^>]*aria-invalid="true"[^]*Fill in the scope[^]*>Fix scope</)
    rememberFactoryBrief(run, { ...brief, checks: [{ ...first, description: '' }] })
    const html = render()
    expect(html).toMatch(/aria-label="Check 1 description"[^>]*aria-invalid="true"/)
    expect(html).toMatch(/<button[^>]*aria-label="Remove check 1"[^>]*disabled/)
    expect(html).toContain('Describe check 1')
    rememberFactoryBrief(run, { ...brief, checks: [{ ...first, command: 'bun test\nbun run check' }] })
    expect(render()).toMatch(/aria-label="Check 1 command"[^>]*aria-invalid="true"[^]*Use a supported command for check 1/)
  })

  test('a partial proposal opens the missing command, offers retry, and restores a corrected draft and options', () => {
    const { brief: _brief, ...state } = run
    const proposal = { ...brief, checks: [first, { description: 'Check types', command: '' }] }
    const ready = { ...state, proposal }
    const show = (current: FactoryRun, busy = false) => renderToStaticMarkup(<BriefEditor run={current} brief={current.proposal!}
      onAction={unexpected} onStop={unexpected} busy={busy} />)
    expect(show(ready)).toMatch(/data-pane="checks"[^]*aria-label="Check 2 command"[^>]*aria-invalid="true"[^]*>Fix check 2 command</)
    expect(show(ready)).toMatch(/>Retry planner<[^]*<button[^>]*disabled[^>]*>Start build/)
    expect(show(ready, true)).toMatch(/<button[^>]*disabled[^>]*>Retry planner/)
    expect(render()).not.toContain('Retry planner')
    rememberFactoryBrief(ready, { ...brief, scope: 'Corrected' }, { options: { fullReview: true, render: false, waitingFor: '' } })
    const restored = show({ ...ready, revision: 2 })
    expect(restored).toContain('Corrected')
    expect(restored).toContain('<summary>Build options<span>Full review</span></summary>')
    expect(restored).toContain('Runs until every check passes')
    expect(restored).not.toMatch(/type="radio"|model calls|\d+ min/)
    expect(restored).not.toMatch(/<button[^>]*disabled[^>]*>Start build/)
    expect(show({ ...ready, proposal: { ...proposal, scope: 'Different proposal' } })).not.toContain('Corrected')
  })

  test('a valid but unavailable check can be opened explicitly without overriding a local validation problem', () => {
    const show = () => renderToStaticMarkup(<BriefEditor run={run} brief={brief} problemCheck={1} busy={false}
      onAction={unexpected} onStop={unexpected} />)
    expect(show()).toMatch(/data-pane="checks"[^]*aria-label="Check 2 command"[^>]*>tsc --noEmit/)
    rememberFactoryBrief(run, { ...brief, checks: [{ ...first, command: '' }, ...brief.checks.slice(1)] })
    expect(show()).toMatch(/aria-label="Check 1 command"[^>]*aria-invalid="true"/)
  })

  test('names the locked files a build may change, and sends an unusable one back to its field', () => {
    expect(render()).toContain('Unlocked files (optional)')
    rememberFactoryBrief(run, { ...brief, edits: ['Cargo.toml', 'tests/old.rs'] })
    const html = render()
    expect(html).toContain('>Cargo.toml\ntests/old.rs</textarea>')
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>Start build/)
    for (const edits of [['../other'], ['.env'], ['AGENTS.md'], ['src/']]) {
      rememberFactoryBrief(run, { ...brief, edits })
      const bad = render()
      expect(bad).toContain('>Fix unlocked files<')
      expect(bad).toMatch(/data-field="edits"[^>]*aria-invalid="true"/)
      expect(bad).toMatch(/<button[^>]*disabled[^>]*>Start build/)
    }
  })

  test('open questions come first, can be answered there, and never block the start', () => {
    const html = render({ concerns: ['Which <screen>?', 'Keep the old command?'] })
    expect(html).toMatch(/2 open questions[^]*Which &lt;screen&gt;\?[^]*Answer in the box below[^]*Build brief[^]*placeholder="Answer the questions, or ask for a change"/)
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>Start build/)
    expect(render()).toContain('placeholder="Ask for a change to this brief"')
  })

  test('an unsent request comes before the build, survives leaving the page, and can be discarded', () => {
    expect(render()).toMatch(/>Start build<\/button>/)
    expect(render()).not.toMatch(/>(?:Update brief|Discard)</)
    rememberFactoryBrief(run, { ...brief, scope: '' }, { wish: 'Write it in Rust' })
    expect(render()).toMatch(/so they are left out[^]*>Update brief</)
    rememberFactoryBrief(run, brief, { wish: 'Write it in Rust' })
    const html = render()
    expect(html).toMatch(/>Write it in Rust<\/textarea>[^]*Nothing is built yet[^]*>Discard<[^]*btn--solid[^>]*>Update brief</)
    expect(html).not.toMatch(/>(?:Start build|Stop)<\/button>/)
  })

  test('enforces the check limit and disables edit and action controls while busy', () => {
    const checks = Array.from({ length: FACTORY_MAX_CHECKS }, (_, i) => ({ description: `Case ${i}`, command: `bun test case${i}.ts` }))
    rememberFactoryBrief(run, { ...brief, checks })
    expect(render()).toMatch(/<button[^>]*disabled[^>]*>Add check/)
    expect(render({}, true)).toMatch(/<button[^>]*disabled[^>]*>Start build/)
    rememberFactoryBrief(run, { ...brief, checks: [first, { description: '', command: '' }] })
    const html = render({}, true)
    expect(html.match(/<textarea[^>]*disabled/g)).toHaveLength(7)
    expect(html.match(/<input[^>]*disabled/g)).toHaveLength(3)
    for (const action of ['Add check', 'Remove', 'Done', 'Start build', 'Stop']) {
      expect(html).toMatch(new RegExp(`<button[^>]*disabled[^>]*>${action}<`))
    }
    expect(html).toMatch(/<button[^>]*aria-label="Edit check 1:[^>]*disabled/)
  })

  test('a question preserves unsent build options and never drops an unavailable prerequisite', () => {
    const options = { fullReview: true, render: true, waitingFor: 'prior' } as const
    rememberFactoryBrief(run, { ...brief, scope: 'Edited scope' }, { options })
    const answered = { revision: 4, conversation: [{ question: 'Where?', answer: 'Table view' }] }
    const html = render(answered)
    expect(html).toContain('Edited scope')
    expect(html).toContain('Full review · Rendered preview · Waits for another job')
    expect(html.match(/<input[^>]*type="checkbox"[^>]*checked/g)).toHaveLength(2)
    expect(html).toContain('Job unavailable')
    expect(html).toContain('Fix dependency')
    expect(html).toMatch(/<button[^>]*disabled[^>]*>Start build/)
    const available = render(answered, false, [{ id: 'prior', sessionId: 'other', title: 'Database', stage: 'build', status: 'running',
      updatedAt: 1, revision: 1, repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0, message: 'Building' }])
    expect(available).toMatch(/<option value="prior" selected="">Database/)
    expect(available).not.toMatch(/<button[^>]*disabled[^>]*>Start build/)
    expect(render({ brief: { ...brief, scope: 'New proposal' } })).not.toMatch(/Edited scope|Full review · |Job unavailable/)
  })

  test('says when the approval policy will keep interrupting the build', () => {
    expect(render()).toContain('Runs until every check passes')
    const asking = renderToStaticMarkup(<BriefEditor run={run} brief={brief} busy={false} onAction={unexpected} onStop={unexpected} onApprovals={unexpected} />)
    expect(asking).toContain('asks before every new command and edit'); expect(asking).toContain('Change approvals</button>')
    expect(asking).not.toContain('Runs until every check passes')
  })

  test('retains specialist gates and only eligible dependency choices', () => {
    const peer: FactoryBoardRow = { id: 'peer', sessionId: 'other', title: 'Build data source', stage: 'build', status: 'running',
      updatedAt: 1, revision: 1, repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0, message: 'Building' }
    const jobs: FactoryBoardRow[] = [peer, { ...peer, id: 'loop', waitingFor: run.id, title: 'Cycle' },
      { ...peer, id: 'same', sessionId: run.sessionId, title: 'Same session' }, { ...peer, id: 'dead', status: 'stopped', title: 'Stopped job' }]
    const html = render({ window: 'extended', workflow: { version: 'v1', model: run.model, binding: 'b'.repeat(64), window: 'extended',
      required: ['code', 'security', 'ui', 'ux'], fullReview: true, render: true, earlyPreflight: false } }, false, jobs)
    expect(html).toContain('<details class="factory-options"><summary>Build options<span>Full review · Rendered preview</span>')
    expect(html.match(/<input[^>]*type="checkbox"[^>]*checked/g)).toHaveLength(2)
    expect(html).toContain('Build data source')
    expect(html).not.toMatch(/Cycle|Same session|Stopped job/)
    expect(render({ workspaceId: 'owned' }, false, jobs)).not.toContain('Wait for another job')
  })
})
