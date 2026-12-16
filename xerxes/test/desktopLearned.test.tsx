// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createElement, isValidElement, type FormEvent, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createBridge } from '../src/desktop/bridgeApi.js'
import { LearnedBadge, LearnedLessons, LearnedPanel, LearningReviewControls, LearningReviewControlsView, LessonCard, ProposalCard, ReflectionCard } from '../src/desktop/renderer/LearnedPanel.js'
import { isGroupedActivity } from '../src/desktop/renderer/activityGroups.js'
import { BlockBuilder } from '../src/desktop/renderer/blocks.js'
import { readLearningList, reflectionNotice } from '../src/desktop/renderer/learning.js'
import { Store } from '../src/desktop/renderer/store.js'
import type { Lesson } from '../src/memory/lessons.js'
import type { StoredReflectionProposal } from '../src/runtime/reflection.js'
import { FakeDesktopBridge, expectMarkupContainsAll, withDesktopWindow } from './support/desktopHarness.js'

const proposal: StoredReflectionProposal = {
  id: 'p1', workspace: '/repo', status: 'pending', createdAt: 1, updatedAt: 1,
  proposal: { kind: 'skill_create', target: 'check-first', rationale: 'Use [OBSERVATION] to verify.', evidence: ['[OBSERVATION] Tests passed'], skill: { description: 'Verify changes', instructions: 'Run the focused checks.', files: { 'references/check.md': 'Exact reference content' } } },
}
const lesson: Lesson = { id: 'l1', workspace: '/repo', cue: 'Before delivery', lesson: 'Verify the current tree.', confidence: 0.9, evidence: { kind: 'test', command: 'bun test', exitCode: 0, summary: '4 pass' }, agentId: 'default', createdAt: 1, reviewStatus: 'pending' }
const notice = { category: 'reflection', type: 'proposal', message: 'A review is ready', session_id: 's1', reflection: { id: 'p1', kind: 'skill_create', target: 'check-first', rationale: 'Use [OBSERVATION] to verify.', evidence_count: 1 } }
const list = () => ({ ok: true, workspace: '/repo', proposals: [proposal], lessons: [lesson], counts: { pending_proposals: 1, pending_lessons: 1 } })
const render = (el: ReactElement) => renderToStaticMarkup(el), tick = async (n = 12) => { for (let i = 0; i < n; i++) await Promise.resolve() }, noop = () => {}
const restores: Array<() => void> = []
const reviews = (b: FakeDesktopBridge) => b.calls.filter(c => c.method === 'learning.review')
const otherInit = (m: string) => m === 'initialize' ? { ok: true, session_id: 's2', cwd: '/other', session: { id: 's2', key: 'desktop-other', cwd: '/other' } } : m === 'learning.list' ? { ...list(), workspace: '/other', proposals: [], lessons: [], counts: { pending_proposals: 0, pending_lessons: 0 } } : { ok: true, sessions: [] }

async function setup() {
  const bridge = new FakeDesktopBridge(m => m === 'learning.list' ? list() : m === 'learning.review' ? { ok: true, report: 'Applied check-first.', proposal: { ...proposal, status: 'applied' } } : m === 'initialize' ? { ok: true, session_id: 's1', cwd: '/repo', session: { id: 's1', key: 'desktop-test', cwd: '/repo' } } : { ok: true, sessions: [] })
  restores.push(withDesktopWindow(bridge))
  const store = new Store(); store.start(bridge); await tick()
  return { store, bridge }
}
afterEach(() => { while (restores.length) restores.pop()!() })

interface NativeProps { children?: ReactNode; onClick?: () => void; onSubmit?: (e: FormEvent<HTMLFormElement>) => void; disabled?: boolean; required?: boolean; name?: string }
const elements = (node: ReactNode): ReactElement<NativeProps>[] => Array.isArray(node) ? node.flatMap(elements) : isValidElement<NativeProps>(node) ? [node, ...elements(node.props.children)] : []

test('opening a session fetches learned items and the panel lists exact proposal content', async () => {
  const { store, bridge } = await setup()
  expect(bridge.calls.some(c => c.method === 'learning.list' && c.params.session_key === 'desktop-test')).toBe(true)
  expect(store.getSnapshot().learningCounts).toEqual({ pending_proposals: 1, pending_lessons: 1 })
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap: store.getSnapshot(), actions: store })), ['Proposals', 'Lessons', 'New skill', 'check-first', 'Use [OBSERVATION]', '[OBSERVATION] Tests passed', 'Verify changes', 'Run the focused checks.', 'references/check.md', 'Exact reference content', 'Approve', 'Reject'])
})

test('approve is sent once while busy, includes session and target, and refreshes', async () => {
  const { store, bridge } = await setup(), pending = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(m => (m === 'learning.review' ? pending.promise : list()))
  const before = bridge.calls.filter(c => c.method === 'learning.list').length
  const first = store.reviewLearning('proposal', 'p1', 'approve'), second = store.reviewLearning('proposal', 'p1', 'approve')
  expect(store.getSnapshot().learningReviewBusy).toBe(true)
  expect(reviews(bridge)).toEqual([{ method: 'learning.review', params: { session_key: 'desktop-test', target: 'proposal', id: 'p1', action: 'approve' } }])
  pending.resolve({ ok: true, report: 'Applied check-first.' }); await Promise.all([first, second])
  expect(store.getSnapshot().learningReviewBusy).toBe(false)
  expect(store.getSnapshot().learningResults?.['proposal:p1']?.report).toBe('Applied check-first.')
  expect(bridge.calls.filter(c => c.method === 'learning.list').length).toBeGreaterThan(before)
})

test('reject and rollback require a nonblank reason; rollback is approved-lessons only', async () => {
  const { store, bridge } = await setup()
  await store.reviewLearning('proposal', 'p1', 'reject', '   '); await store.reviewLearning('lesson', 'l1', 'rollback', 'Incorrect lesson'); await store.reviewLearning('proposal', 'p1', 'rollback', 'Not allowed')
  expect(reviews(bridge)).toHaveLength(0)
  await store.reviewLearning('proposal', 'p1', 'reject', ' Not reusable ')
  expect(reviews(bridge)[0]?.params).toMatchObject({ action: 'reject', reason: 'Not reusable' })
  bridge.respondWith(m => (m === 'learning.list' ? { ...list(), lessons: [{ ...lesson, reviewStatus: 'approved' }] } : { ok: true, report: 'Rolled back.' }))
  await store.refreshLearning(); await store.reviewLearning('lesson', 'l1', 'rollback', '')
  expect(reviews(bridge)).toHaveLength(1)
  await store.reviewLearning('lesson', 'l1', 'rollback', 'Outdated')
  expect(reviews(bridge).at(-1)?.params).toMatchObject({ target: 'lesson', id: 'l1', action: 'rollback', reason: 'Outdated' })
})

test('lessons show confidence, reported test evidence and status-appropriate controls', async () => {
  const { store } = await setup(), props = { actions: store, snap: store.getSnapshot() }
  const pending = render(createElement(LessonCard, { ...props, lesson })), approved = render(createElement(LessonCard, { ...props, lesson: { ...lesson, reviewStatus: 'approved' } }))
  expectMarkupContainsAll(pending, ['90%', 'reported', 'bun test', 'exit code 0', 'Approve']); expect(pending).not.toContain('Roll back')
  expect(approved).toContain('Roll back'); expect(approved).not.toContain('>Approve<'); expect(approved).not.toContain('>Reject<')
})

test('workspace broadcasts update counts immediately and refresh; other workspaces are ignored', async () => {
  const { store, bridge } = await setup(), pending = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(() => pending.promise)
  bridge.push('learning_changed', { workspace: '/elsewhere', counts: { pending_proposals: 100, pending_lessons: 0 } })
  expect(store.getSnapshot().learningCounts?.pending_proposals).toBe(1)
  bridge.push('learning_changed', { workspace: '/repo', counts: { pending_proposals: 3, pending_lessons: 4 } })
  expect(store.getSnapshot().learningCounts).toEqual({ pending_proposals: 3, pending_lessons: 4 })
  pending.resolve(list()); await tick()
})

test('reflection notification stays a distinct visible card through block finalization', async () => {
  const { store, bridge } = await setup()
  bridge.push('notification', { ...notice, session_id: 'other' }); expect(store.getSnapshot().blocks.some(b => b.kind === 'reflection')).toBe(false)
  bridge.push('notification', notice)
  const card = store.getSnapshot().blocks.find(b => b.kind === 'reflection')
  expect(card?.kind).toBe('reflection')
  if (card?.kind !== 'reflection') throw new Error('Missing card')
  expect(isGroupedActivity(card)).toBe(false)
  expectMarkupContainsAll(render(createElement(ReflectionCard, { reflection: card.reflection, snap: store.getSnapshot(), actions: store })), ['New skill', 'check-first', 'Review', 'Approve', 'Reject'])
  const builder = new BlockBuilder(); builder.push('text_part', { text: 'Finished' }); builder.push('notification', notice)
  const id = builder.snapshot(true).find(b => b.kind === 'reflection')?.id
  builder.finalize(); expect(builder.all().find(b => b.kind === 'reflection')?.id).toBe(id)
})

test('both proposal surfaces lead with the description and keep exact sources behind one disclosure', async () => {
  const { store, bridge } = await setup(), reflection = reflectionNotice(notice.reflection)!
  const target = 'split-version-deployment-reporting'
  const rationale = 'The [OBSERVATION] confirms the desktop and daemon versions differ. The [ACTION] correctly reported these separately. '.repeat(3)
  const stored = { ...proposal, proposal: { ...proposal.proposal, target, rationale, evidence: ['One', '<Two>'] } }
  const snap = { ...store.getSnapshot(), learning: { ...readLearningList(list()), proposals: [stored] } }
  const card = render(<ReflectionCard reflection={reflection} snap={snap} actions={store} />)
  const panel = render(<ProposalCard stored={stored} snap={snap} actions={store} />)
  for (const html of [card, panel]) {
    expect(html.match(/data-emblem="xerxes-status"/g)).toHaveLength(1)
    expect(html.match(/class="decision-edge"/g)).toHaveLength(1)
    expect(html.match(/<details/g)).toHaveLength(1)
    const [lead, rest] = html.split('<details')
    expectMarkupContainsAll(lead!, ['data-tone="waiting"', 'data-live="true"', 'Awaiting review', 'New skill', 'Split version deployment reporting</h3>', 'Verify changes'])
    expect(lead).not.toContain('[OBSERVATION]')
    expectMarkupContainsAll(rest!.split('</details>')[0]!, ['Why this was suggested · 2 quotes', `<code>${target}</code>`, rationale, 'One\n&lt;Two&gt;'])
    expect(html.match(/btn--solid/g)).toHaveLength(1)
    expectMarkupContainsAll(html, ['>Review</button>', '>Approve</button>', '>Reject</button>'])
    expect(html).not.toMatch(/btn--solid[^>]*>(Approve|Reject)</)
  }
  expect(panel).toMatch(/class="learning-preview"[^>]*hidden/)
  const requested = render(<ProposalCard stored={stored} snap={{ ...snap, learningProposalId: stored.id }} actions={store} />)
  expect(requested).not.toMatch(/class="learning-preview"[^>]*hidden/)
  expectMarkupContainsAll(requested, ['aria-expanded="true"', 'Hide content', 'Exact reference content', 'Run the focused checks.'])
  expect(reviews(bridge)).toHaveLength(0)
})

test('a transcript Review request opens an applied proposal even when only lessons await review', async () => {
  const { store } = await setup()
  const learning = readLearningList({ ...list(), proposals: [{ ...proposal, status: 'applied' }], counts: { pending_proposals: 0, pending_lessons: 1 } })
  const snap = { ...store.getSnapshot(), learning, learningCounts: learning.counts, learningProposalId: proposal.id }
  expectMarkupContainsAll(render(<LearnedPanel snap={snap} actions={store} />), ['data-learning-proposal="p1"', 'Applied', 'Hide content', 'Exact reference content'])
})

test('no waiting edge on a disabled or external proposal', async () => {
  const { store } = await setup(), reflection = reflectionNotice(notice.reflection)!
  for (const update of [{ learningLoading: true }, { learningReviewBusy: true }, { connection: 'offline' as const }]) {
    const snap = { ...store.getSnapshot(), ...update }
    for (const html of [render(<ReflectionCard reflection={reflection} snap={snap} actions={store} />), render(<ProposalCard stored={proposal} snap={snap} actions={store} />)]) {
      expect(html).not.toContain('decision-edge')
      expect(html.match(/<button[^>]*disabled[^>]*>(Approve|Reject)</g)).toHaveLength(2)
    }
  }
  const snap = { ...store.getSnapshot(), acpBinding: { session_id: 's1', agent_id: 'external', name: 'External', provider: 'external', transport: 'acp' as const, cwd: '/repo', connected: true } }
  expect(render(<ReflectionCard reflection={reflection} snap={snap} actions={store} />)).toBe('')
  expect(render(<ProposalCard stored={proposal} snap={snap} actions={store} />)).toBe('')
})

test('missing and nonpending records never show a waiting grid or an enabled decision', async () => {
  const { store } = await setup(), reflection = reflectionNotice(notice.reflection)!
  for (const status of [undefined, 'applying', 'applied', 'failed', 'rejected', 'acknowledged'] as const) {
    const proposals = status ? [{ ...proposal, status }] : []
    const snap = { ...store.getSnapshot(), learning: { ...readLearningList(list()), proposals } }
    const card = render(<ReflectionCard reflection={reflection} snap={snap} actions={store} />)
    expect(card).toContain('>Review</button>')
    for (const html of [card, ...proposals.map(stored => render(<ProposalCard stored={stored} snap={snap} actions={store} />))]) {
      expect(html).not.toContain('Awaiting review')
      expect(html).not.toContain('decision-edge')
      expect(html).not.toContain('data-emblem="xerxes-status"')
      if (status) {
        expect(html).toContain(status[0]!.toUpperCase() + status.slice(1))
        expect(html).not.toMatch(/>(Approve|Reject)<\/button>/)
      } else {
        expect(html.match(/<button[^>]*disabled[^>]*>(Approve|Reject)</g)).toHaveLength(2)
        expectMarkupContainsAll(html, ['Why this was suggested · 1 quote', 'Open Review to load', notice.reflection.rationale])
      }
    }
  }
})

test('/xerxes alone opens Learned locally; arguments still reach the daemon', async () => {
  const { store, bridge } = await setup(); bridge.resetCalls()
  expect(await store.submit(' /xerxes  ')).toBe(true); expect(store.getSnapshot().learningOpen).toBe(true)
  expect(bridge.calls.some(c => c.method === 'slash' || c.method === 'turn.submit')).toBe(false)
  await store.submit('/xerxes lessons'); expect(bridge.calls.find(c => c.method === 'slash')?.params.command).toBe('/xerxes lessons')
})

test('review failures preserve reports and lint details inline, with no retry actions for terminal proposals', async () => {
  const { store, bridge } = await setup()
  bridge.respondWith(m => (m === 'learning.review' ? { ok: false, error: 'Lint refused', report: 'Missing description: add a discovery description.', proposal: { ...proposal, status: 'failed' } } : { ...list(), proposals: [{ ...proposal, status: 'failed' }] }))
  await store.reviewLearning('proposal', 'p1', 'approve')
  const html = render(createElement(ProposalCard, { stored: { ...proposal, status: 'failed' }, snap: store.getSnapshot(), actions: store }))
  expectMarkupContainsAll(html, ['Lint refused', 'Missing description']); expect(html).not.toContain('>Approve<'); expect(html).not.toContain('>Reject<')
})

test('the actual Review and Approve button callbacks open the target and send one review', async () => {
  const { store, bridge } = await setup(), reflection = reflectionNotice(notice.reflection)!
  elements(ReflectionCard({ reflection, snap: store.getSnapshot(), actions: store })).find(e => e.type === 'button' && e.props.children === 'Review')!.props.onClick!()
  expect(store.getSnapshot().learningOpen).toBe(true); expect(store.getSnapshot().learningProposalId).toBe('p1')
  expect(reviews(bridge)).toHaveLength(0)
  const compact = render(createElement(ReflectionCard, { reflection, snap: store.getSnapshot(), actions: store }))
  expectMarkupContainsAll(compact, ['>Review</button>', '>Approve</button>', '>Reject</button>']); expect(compact).not.toContain('name="reason"')
  const approve = elements(LearningReviewControlsView({ target: 'proposal', id: 'p1', snap: store.getSnapshot(), actions: store, reasonOpen: false, onOpenReason: noop, onCancelReason: noop })).find(e => e.type === 'button' && e.props.children === 'Approve')!
  approve.props.onClick!(); approve.props.onClick!(); await tick()
  expect(reviews(bridge)).toHaveLength(1); expect(store.getSnapshot().learningResults?.['proposal:p1']?.report).toContain('Applied')
})

test('the Reject form discloses on demand, requires a reason, and sends that reason directly', async () => {
  const { store, bridge } = await setup()
  let opened = false, cancelled = false, prevented = false
  const collapsed = LearningReviewControlsView({ target: 'proposal', id: 'p1', snap: store.getSnapshot(), actions: store, reasonOpen: false, onOpenReason: () => { opened = true }, onCancelReason: noop })
  expect(elements(collapsed).find(e => e.type === 'input')).toBeUndefined()
  elements(collapsed).find(e => e.type === 'button' && e.props.children === 'Reject')!.props.onClick!(); expect(opened).toBe(true)
  const disclosed = LearningReviewControlsView({ target: 'proposal', id: 'p1', snap: store.getSnapshot(), actions: store, reasonOpen: true, onOpenReason: noop, onCancelReason: () => { cancelled = true } })
  expect(elements(disclosed).find(e => e.type === 'input')!.props.required).toBe(true)
  expect(elements(disclosed).find(e => e.type === 'button' && e.props.children === 'Confirm reject')).toBeDefined()
  elements(disclosed).find(e => e.type === 'button' && e.props.children === 'Cancel')!.props.onClick!(); expect(cancelled).toBe(true)
  expectMarkupContainsAll(render(createElement(LearningReviewControls, { target: 'proposal', id: 'p1', snap: store.getSnapshot(), actions: store, initialReasonOpen: true })), ['name="reason"', 'Confirm reject', 'Cancel'])
  const form = elements(disclosed).find(e => e.type === 'form')!
  const submit = (value: string) => form.props.onSubmit!({ preventDefault: () => { prevented = true }, currentTarget: { elements: { namedItem: () => ({ value }) } } } as unknown as FormEvent<HTMLFormElement>)
  submit(' '); expect(reviews(bridge)).toHaveLength(0)
  submit('Not reusable'); await tick()
  expect(prevented).toBe(true); expect(reviews(bridge)[0]?.params).toMatchObject({ target: 'proposal', id: 'p1', action: 'reject', reason: 'Not reusable' })
})

test('badge markup shows pending sum; all review buttons are disabled while refreshing or reviewing', async () => {
  const { store, bridge } = await setup()
  bridge.push('learning_changed', { workspace: '/repo', counts: { pending_proposals: 3, pending_lessons: 4 } })
  expectMarkupContainsAll(render(createElement(LearnedBadge, { snap: store.getSnapshot() })), ['7 pending learned items', '>7<'])
  for (const update of [{ learningLoading: true }, { learningReviewBusy: true }, { connection: 'offline' as const }]) {
    for (const reasonOpen of [false, true]) {
      const controls = LearningReviewControlsView({ target: 'proposal', id: 'p1', snap: { ...store.getSnapshot(), ...update }, actions: store, reasonOpen, onOpenReason: noop, onCancelReason: noop })
      expect(elements(controls).filter(e => e.type === 'button').every(b => b.props.disabled)).toBe(true)
    }
  }
})

test('lessons are grouped Pending then Approved and tool evidence is distinct from reported tests', async () => {
  const { store } = await setup()
  const approved: Lesson = { ...lesson, id: 'l2', cue: 'Before editing', reviewStatus: 'approved', evidence: { kind: 'tool_call', toolCallId: 't1', toolName: 'ReadFile', summary: 'Read the current source' } }
  const html = render(createElement(LearnedLessons, { snap: { ...store.getSnapshot(), learning: { ...readLearningList(list()), lessons: [approved, lesson] } }, actions: store }))
  expect(html.indexOf('Pending')).toBeLessThan(html.indexOf('Approved')); expect(html.indexOf('Before delivery')).toBeLessThan(html.indexOf('Before editing'))
  expectMarkupContainsAll(html, ['<h3 id="learned-pending-title">Pending</h3>', 'aria-labelledby="learned-pending-title"', '1 lesson awaiting review', 'ReadFile — Read the current source', 'Test (reported): bun test'])
  expect(html).not.toContain('<h3>Pending<button')
})

test('agent YAML, skill updates, and acknowledged plugin ideas retain exact previews and no terminal actions', async () => {
  const { store } = await setup()
  const plugin = render(createElement(ProposalCard, { stored: { ...proposal, status: 'acknowledged', proposal: { ...proposal.proposal, kind: 'plugin_idea', plugin: { description: '<script>not executable</script>' } } as const }, snap: store.getSnapshot(), actions: store }))
  expectMarkupContainsAll(plugin, ['Plugin idea', '/plugin-creator', '&lt;script&gt;']); expect(plugin).not.toContain('<script>'); expect(plugin).not.toContain('>Approve<')
  expectMarkupContainsAll(render(createElement(ProposalCard, { stored: { ...proposal, proposal: { kind: 'agent_update', target: 'reviewer', rationale: 'Keep evidence', evidence: ['[ACTION] ReadFile'], agent: { yaml: 'name: reviewer\ntools: [ReadFile]\n' } } }, snap: store.getSnapshot(), actions: store })), ['Agent update', 'name: reviewer\ntools: [ReadFile]'])
  if (proposal.proposal.kind !== 'skill_create') throw new Error('Expected skill fixture')
  expectMarkupContainsAll(render(createElement(ProposalCard, { stored: { ...proposal, proposal: { ...proposal.proposal, kind: 'skill_update' } }, snap: store.getSnapshot(), actions: store })), ['Skill update', 'Exact reference content'])
  for (const status of ['applying', 'applied', 'failed', 'rejected', 'acknowledged'] as const) {
    const html = render(createElement(ProposalCard, { stored: { ...proposal, status }, snap: store.getSnapshot(), actions: store }))
    expect(html).not.toContain('>Approve<'); expect(html).not.toContain('>Reject<')
  }
})

test('a removed lesson keeps its rollback report visible and list failures are not empty success', async () => {
  const { store, bridge } = await setup()
  bridge.respondWith(m => (m === 'learning.list' ? { ...list(), lessons: [{ ...lesson, reviewStatus: 'approved' }] } : { ok: true, report: 'Rolled back l1: outdated.' }))
  await store.refreshLearning()
  bridge.respondWith(m => (m === 'learning.list' ? { ...list(), lessons: [] } : { ok: true, report: 'Rolled back l1: outdated.' }))
  await store.reviewLearning('lesson', 'l1', 'rollback', 'outdated')
  expect(render(createElement(LearnedPanel, { snap: store.getSnapshot(), actions: store }))).toContain('Rolled back l1: outdated.')
  bridge.respondWith(() => ({ ok: false, error: 'Learning store unavailable' })); await store.refreshLearning()
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap: store.getSnapshot(), actions: store })), ['role="alert"', 'Learning store unavailable'])
})

test('newer learning refreshes win over old replies, including a broadcast arriving mid-request', async () => {
  const { store, bridge } = await setup(), old = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(() => old.promise)
  const refreshing = store.refreshLearning()
  bridge.respondWith(() => ({ ...list(), counts: { pending_proposals: 8, pending_lessons: 9 } }))
  bridge.push('learning_changed', { workspace: '/repo', counts: { pending_proposals: 8, pending_lessons: 9 } }); await tick()
  old.resolve(list()); await refreshing
  expect(store.getSnapshot().learningCounts).toEqual({ pending_proposals: 8, pending_lessons: 9 })
})

test('malformed and cross-workspace items fail closed; invalid notifications never create approval cards', () => {
  for (const update of [{ proposals: [proposal, proposal] }, { lessons: [{ ...lesson, workspace: '/other' }] }, { lessons: [{ ...lesson, confidence: 2 }] }, { proposals: [{ ...proposal, status: 'surprise' }] }, { counts: { pending_proposals: -1, pending_lessons: 0 } }]) expect(() => readLearningList({ ...list(), ...update })).toThrow()
  expect(reflectionNotice({ ...notice.reflection, evidence_count: -1 })).toBeNull()
  const builder = new BlockBuilder(); builder.push('notification', { ...notice, reflection: { ...notice.reflection, kind: 'arbitrary' } })
  expect(builder.all().some(b => b.kind === 'reflection')).toBe(false)
})

test('each sub-tab shows its own pending count, and the panel opens on the one with something waiting', async () => {
  const { store } = await setup(), base = { ...store.getSnapshot(), learning: { ...readLearningList(list()), lessons: [] } }
  const proposalsOnly = render(createElement(LearnedPanel, { snap: { ...base, learningCounts: { pending_proposals: 1, pending_lessons: 0 } }, actions: store }))
  expectMarkupContainsAll(proposalsOnly, ['aria-label="1 pending proposals"', 'aria-label="Reflection proposals"']); expect(proposalsOnly).not.toContain('pending lessons"')
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap: { ...base, learning: { ...readLearningList(list()), proposals: [] }, learningCounts: { pending_proposals: 0, pending_lessons: 2 } }, actions: store })), ['aria-label="2 pending lessons"', 'aria-label="Lessons"'])
})

test('empty views explain evidence and human approval instead of implying automatic changes', async () => {
  const { store } = await setup(), snap = { ...store.getSnapshot(), learning: { ...readLearningList(list()), proposals: [], lessons: [] } }
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap, actions: store })), ['No proposals yet.', 'Nothing is applied without approval.'])
  expectMarkupContainsAll(render(createElement(LearnedLessons, { snap, actions: store })), ['No pending lessons.', 'No approved lessons.', 'for approval'])
})

test('transport failures are inline and still refresh the list; unknown proposals cannot be approved', async () => {
  const { store, bridge } = await setup()
  await store.reviewLearning('proposal', 'unknown', 'approve'); expect(reviews(bridge)).toHaveLength(0)
  bridge.respondWith(m => { if (m === 'learning.review') throw new Error('Review connection lost'); return list() })
  await store.reviewLearning('proposal', 'p1', 'approve')
  expect(store.getSnapshot().learningReviewBusy).toBe(false); expect(store.getSnapshot().learningResults?.['proposal:p1']?.error).toBe('Review connection lost')
  expect(bridge.calls.at(-1)?.method).toBe('learning.list')
})

test('old session learning replies and review reports cannot contaminate the next workspace', async () => {
  const { store, bridge } = await setup(), oldList = Promise.withResolvers<Record<string, unknown>>(), oldReview = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(m => (m === 'learning.review' ? oldReview.promise : oldList.promise))
  const reviewing = store.reviewLearning('proposal', 'p1', 'approve'), refreshing = store.refreshLearning()
  bridge.respondWith(otherInit)
  await (store as unknown as { initialize(extra: Record<string, unknown>): Promise<unknown> }).initialize({}); await tick()
  oldList.resolve(list()); oldReview.resolve({ ok: true, report: 'Old workspace applied.' }); await Promise.all([reviewing, refreshing])
  expect(store.getSnapshot().learning?.workspace).toBe('/other'); expect(store.getSnapshot().learningCounts).toEqual({ pending_proposals: 0, pending_lessons: 0 })
  expect(store.getSnapshot().learningResults).toEqual({}); expect(store.getSnapshot().learningReviewBusy).toBe(false)
})

test('the preload bridge accepts both learning methods and forwards the broadcast payload unchanged', async () => {
  const calls: unknown[][] = [], handlers = new Map<string, (v: unknown) => void>(), received: unknown[] = []
  const bridge = createBridge({ invoke: async (...args) => { calls.push(args); return { ok: true } }, on: (ch, h) => { handlers.set(ch, h); return () => handlers.delete(ch) }, setZoomFactor: noop })
  await bridge.call('learning.list', { session_key: 'desktop-test' }); await bridge.call('learning.review', { session_key: 'desktop-test', target: 'proposal', id: 'p1', action: 'reject', reason: 'Not reusable' })
  expect(calls[0]).toEqual(['daemon:call', 'learning.list', { session_key: 'desktop-test' }])
  expect(calls[1]).toEqual(['daemon:call', 'learning.review', { session_key: 'desktop-test', target: 'proposal', id: 'p1', action: 'reject', reason: 'Not reusable' }])
  bridge.onEvent(e => received.push(e))
  const payload = { workspace: '/repo', counts: { pending_proposals: 1, pending_lessons: 2 } }
  handlers.get('daemon:event')!({ type: 'learning_changed', payload }); expect(received).toEqual([{ type: 'learning_changed', payload }])
})

test('approve all snapshots pending lessons, excludes proposals, and keeps partial failures visible', async () => {
  const { store, bridge } = await setup()
  bridge.respondWith(m => (m === 'learning.list' ? { ...list(), lessons: [lesson, { ...lesson, id: 'l2', cue: 'Before merging' }], counts: { pending_proposals: 1, pending_lessons: 2 } } : { ok: true }))
  await store.refreshLearning()
  bridge.respondWith((m, p) => m === 'learning.review' ? (p.id === 'l2' ? { ok: false, error: 'Changed before review' } : { ok: true, report: `Approved ${String(p.id)}.` }) : m === 'learning.list' ? { ok: true, workspace: '/repo', proposals: [], lessons: [], counts: { pending_proposals: 0, pending_lessons: 0 } } : { ok: true })
  expect(await store.reviewAllLearning('lesson')).toEqual({ approved: 1, failed: 1 })
  expect(reviews(bridge).map(c => c.params.id)).toEqual(['l1', 'l2']); expect(reviews(bridge).every(c => c.params.target === 'lesson')).toBe(true)
  expect(store.getSnapshot().learningResults?.['lesson:l2']?.error).toBe('Changed before review')
  expect(store.getSnapshot().learningReviewBusy).toBe(false); expect(store.getSnapshot().learningError).toContain('1 approved; 1 failed')
})

test('proposals have a compact Approve all counted from loaded pending items, not broadcast counts', async () => {
  const { store, bridge } = await setup()
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap: { ...store.getSnapshot(), learningCounts: { pending_proposals: 99, pending_lessons: 0 } }, actions: store })), ['Approve all (1)', 'learned-group__approve'])
  expect(reviews(bridge)).toHaveLength(0)
})

test('proposal batch approvals preserve per-item partial outcomes and never include lessons or terminal proposals', async () => {
  const { store, bridge } = await setup()
  bridge.respondWith(m => (m === 'learning.list' ? { ...list(), proposals: ['p1', 'p2', 'p3', 'p4'].map(id => ({ ...proposal, id })).concat({ ...proposal, id: 'done', status: 'applied' }) } : { ok: true }))
  await store.refreshLearning()
  bridge.respondWith((m, p) => m === 'learning.review' ? (p.id === 'p2' ? { ok: false, report: 'Lint findings', error: 'Refused' } : p.id === 'p3' ? (() => { throw new Error('Connection lost') })() : p.id === 'p4' ? { ok: true } : { ok: true, report: 'Applied p1' }) : { ...list(), proposals: [] })
  expect(await store.reviewAllLearning('proposal')).toEqual({ approved: 1, failed: 3 })
  expect(reviews(bridge).map(c => [c.params.target, c.params.id])).toEqual([['proposal', 'p1'], ['proposal', 'p2'], ['proposal', 'p3'], ['proposal', 'p4']])
  expect(store.getSnapshot().learningResults?.['proposal:p2']).toEqual({ report: 'Lint findings', error: 'Refused' })
  expectMarkupContainsAll(render(createElement(LearnedPanel, { snap: store.getSnapshot(), actions: store })), ['Applied p1', 'Connection lost'])
})

test('proposal batches ignore duplicate clicks and stop remaining writes after a workspace switch', async () => {
  const { store, bridge } = await setup()
  bridge.respondWith(() => ({ ...list(), proposals: [proposal, { ...proposal, id: 'p2' }] })); await store.refreshLearning()
  const pending = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(m => (m === 'learning.review' ? pending.promise : { ...list() }))
  const first = store.reviewAllLearning('proposal'); expect(await store.reviewAllLearning('proposal')).toEqual({ approved: 0, failed: 0 })
  bridge.respondWith(otherInit); await store.openSession('s2')
  pending.resolve({ ok: true, report: 'Old workspace result' }); await first
  expect(reviews(bridge)).toHaveLength(1); expect(store.getSnapshot().learningResults).toEqual({}); expect(store.getSnapshot().learningReviewBusy).toBe(false)
})

test('a pending or failed refresh never claims an empty review queue', async () => {
  const { store } = await setup(), base = { ...store.getSnapshot(), learning: { ...readLearningList(list()), proposals: [], lessons: [] } }
  for (const snap of [{ ...base, learningLoading: true }, { ...base, learningError: 'Could not refresh' }]) {
    const html = render(createElement(LearnedPanel, { snap, actions: store }))
    expect(html).not.toContain('No proposals yet'); expect(html).not.toContain('Nothing awaiting review')
    expect(html).toContain(snap.learningError || 'Loading learned items')
    expect(render(createElement(LearnedLessons, { snap, actions: store }))).not.toContain('No pending lessons')
  }
})
