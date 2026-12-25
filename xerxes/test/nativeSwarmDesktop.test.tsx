// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, isValidElement, type FormEvent, type KeyboardEvent, type MouseEvent, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ActivityDetails, Shell, VibesSideNav } from '../src/desktop/renderer/App.js'
import { BlockBuilder, blocksFromStoredMessages, formatInternalWakeNotice, isInternalSwarmWakeText } from '../src/desktop/renderer/blocks.js'
import { SwarmChatLink, linkTargetOf } from '../src/desktop/renderer/chatLinks.js'
import { DesktopRail, DesktopSheet } from '../src/desktop/renderer/DesktopPanels.js'
import { Markdown } from '../src/desktop/renderer/markdown.js'
import { SectionsMenuPanel } from '../src/desktop/renderer/SectionsMenu.js'
import { SideQuestionPanel, applyBtwEventPayload, parseSideQuestionSlashCommand } from '../src/desktop/renderer/SideQuestion.js'
import { Store, type Snapshot, type XerxesLike } from '../src/desktop/renderer/store.js'
import {
  SwarmBoard, SwarmBoardView, SwarmJumpLatestButton, SwarmModelPicker,
  isNearScrollBottom, nextUnseenCount, resolveSwarmModelChoices, type SwarmBoardViewProps,
} from '../src/desktop/renderer/SwarmBoard.js'
import {
  applySwarmMentionCandidate, applySwarmStatusDelta, filterSwarmMembers, formatSwarmShortTime, isSwarmSidecarHref, mergeSwarmMessages,
  parseSwarmMemberInspect, parseSwarmMessageBlocks, parseSwarmSlashCommand, parseSwarmStatus, previewSwarmMessage,
  sortSwarmMembers, swarmChannelsOf, swarmMemberCounts, swarmMentionCandidates, tokenizeSwarmMessage,
  type SwarmBoardMessage, type SwarmMemberInspectResult, type SwarmMemberSnapshot, type SwarmStatusSnapshot,
} from '../src/desktop/renderer/swarmState.js'
import type { DaemonEvent } from '../src/desktop/renderer/types.js'
import { VscodeChat } from '../src/vscode/ui/VscodeApp.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const expectNone = (html: string, list: readonly string[]) => { for (const s of list) expect(html).not.toContain(s) }
const expectNoChromeHex = (html: string) => expect(html.replace(/<svg[^>]*swarm-member__sprite[\s\S]*?<\/svg>/g, '').match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
const render = (el: ReactElement) => renderToStaticMarkup(el)
const tick = async () => { for (let i = 0; i < 12; i++) await Promise.resolve() }

const sampleStatus: SwarmStatusSnapshot = {
  active: true, session_id: 'sess-swarm-1', title: 'Auth & Billing Audit', board: 'local', head: 5,
  open_board: '[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)',
  overview: { markdown: '### Current Progress\n- **Auth** verified in #3\n- Waiting on `@billing-worker`', summary: 'Auth verified; billing in progress.', updated_at: '07:15:00', author: 'narrator' },
  channels: [
    { name: 'main', topic: 'Shared swarm board', created_by: 'coordinator', archived: false, subscriber_count: 5 },
    { name: 'design', topic: 'API contracts', created_by: 'coordinator', archived: false, subscriber_count: 3 },
    { name: 'legacy', topic: 'Old notes', created_by: 'coordinator', archived: true, subscriber_count: 1 },
  ],
  members: [
    { name: 'dead-worker', role: 'worker', added_by: 'coordinator', model: 'gpt-5-mini', model_display_name: 'GPT-5 Mini', workspace: 'branch', workspace_path: '/repo/.xerxes/swarm/dead-worker', channels: ['main'], state: 'killed', killed: true, last_read_seq: 2, last_post_seq: 2 },
    { name: 'api-helper', role: 'worker', added_by: 'worker-api', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share', workspace_path: '/repo/.xerxes/worktrees/api-helper', channels: ['main', 'design'], state: 'waiting', killed: false, mentions_only: true, last_read_seq: 4, last_post_seq: 3 },
    { name: 'coordinator', role: 'coordinator', model: 'claude-opus-4-6', model_display_name: 'Claude Opus 4.6', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 5, last_post_seq: 1 },
    { name: 'worker-api', group: 'worker', role: 'worker', added_by: 'coordinator', model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share', workspace_path: '/repo/.xerxes/worktrees/worker-api', channels: ['main', 'design'], state: 'working', killed: false, last_read_seq: 5, last_post_seq: 4, current_activity: 'Reading src/auth/jwt.ts' },
    { name: 'narrator', role: 'narrator', added_by: 'coordinator', model: 'claude-haiku-4-5', model_display_name: 'Claude Haiku 4.5', workspace: 'inherit', channels: ['*'], state: 'stopped', killed: false, last_read_seq: 5, error: 'Reloaded from disk — wakes on mention' },
    { name: 'monitor', role: 'monitor', added_by: 'coordinator', model: 'claude-haiku-4-5', model_display_name: 'Claude Haiku 4.5', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 5 },
  ],
}

const msg = (seq: number, agent: string, channel: string, text: string, extra: Partial<SwarmBoardMessage> = {}): SwarmBoardMessage => ({
  seq, agent, channel, text, mentions: [], channel_mentions: [], broadcast: false, time: '07:10:00', ...extra,
})

const sampleMessages: readonly SwarmBoardMessage[] = [
  msg(1, 'coordinator', 'main', '@all Kickoff: @worker-api owns auth routes, coordinate contracts in @#design.', { mentions: ['worker-api'], channel_mentions: ['design'], broadcast: true, time: '07:10:01' }),
  msg(2, 'worker-api', 'design', '@api-helper Please verify token claims from #1.', { mentions: ['api-helper'], time: '07:11:14' }),
  msg(3, 'api-helper', 'design', '@worker-api [done] Verified JWT expiry and audience checks (#2).', { mentions: ['worker-api'], time: '07:12:30' }),
  msg(4, 'monitor', 'main', '@coordinator [stall] All workers parked after #3 without final handoff.', { mentions: ['coordinator'], time: '07:14:00' }),
]

const sampleInspect: SwarmMemberInspectResult = {
  session_id: 'sess-swarm-1', member: sampleStatus.members.find(m => m.name === 'worker-api')!, conversation_id: 'sess-swarm-1:swarm:worker-api',
  activity: {
    phase: 'tool', summary: 'Reading src/auth/jwt.ts',
    active_tools: [{ id: 'tc-1', name: 'ReadFile', summary: 'src/auth/jwt.ts', status: 'running', started_at: '07:14:10' }],
    recent_tools: [{ id: 'tc-0', name: 'GrepTool', summary: 'verifyToken', status: 'done', started_at: '07:13:55', finished_at: '07:13:56' }],
    live_text_preview: 'Checking JWT issuer and audience validation paths…',
  },
  messages: [
    { index: 0, role: 'user', text: 'Own auth routes and verify JWT claims.' },
    { index: 1, role: 'assistant', text: 'Inspecting jwt.ts now.', tool_calls: [{ id: 'tc-1', name: 'ReadFile', args_preview: '{"file_path":"src/auth/jwt.ts"}' }] },
  ],
  total_messages: 2,
}

const MODELS = [
  { id: 'claude-opus-4-6', provider: 'anthropic', label: 'Claude Opus 4.6' },
  { id: 'claude-sonnet-4-6', provider: 'anthropic', label: 'Claude Sonnet 4.6' },
]

const baseSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', cwd: '/repo', model: 'claude-opus-4-6', branch: 'main', models: MODELS,
  currentId: 'sess-swarm-1', currentTitle: 'Audit auth and billing', sessionKey: 'desktop-swarm-1',
  turnCount: 1, tab: 'activity', permissionMode: 'auto', swarm: null, swarmMessages: [],
  ...overrides,
})

interface ElementProps {
  readonly children?: ReactNode; readonly className?: string; readonly 'aria-label'?: string; readonly disabled?: boolean; readonly value?: string
  readonly onClick?: (event?: MouseEvent) => void; readonly onChange?: (event: { target: { value: string } }) => void; readonly onSubmit?: (event: FormEvent) => void
}
function walkElements(node: ReactNode): ReactElement<ElementProps>[] {
  if (Array.isArray(node)) return node.flatMap(walkElements)
  return isValidElement<ElementProps>(node) ? [node, ...walkElements(node.props.children)] : []
}

const noop = () => undefined
function buildViewProps(overrides: Partial<SwarmBoardViewProps> = {}): SwarmBoardViewProps {
  const messages = overrides.messages ?? sampleMessages
  return {
    status: sampleStatus, channels: swarmChannelsOf(sampleStatus, messages), members: sortSwarmMembers(sampleStatus.members),
    counts: swarmMemberCounts(sampleStatus.members), messages, visibleMessages: messages, models: MODELS, modelListId: 'swarm-models-test',
    online: true, loading: false, busyAction: '', error: '', selectedChannel: 'design', highlightedSeq: null,
    feedbackOpen: true, feedbackDraft: 'Focus on auth token findings', postDraft: '@worker-api please check rate limits',
    switchingMember: 'api-helper', modelDrafts: { 'api-helper': 'claude-opus-4-6' },
    onRefresh: noop, onStopAll: noop, onToggleFeedback: noop, onChangeFeedbackDraft: noop, onSubmitFeedback: noop, onCloseFeedback: noop,
    onSelectChannel: noop, onInsertMention: noop, onInsertSeqRef: noop, onJumpToSeq: noop, onKillMember: noop,
    onInspectMember: noop, onCloseInspect: noop, onToggleModelSwitch: noop, onChangeModelDraft: noop, onSubmitModelSwitch: noop,
    onCancelModelSwitch: noop, onChangePostDraft: noop, onSubmitPost: noop, ...overrides,
  }
}

class FakeSwarmBridge implements XerxesLike {
  calls: Array<{ method: string; params: Record<string, unknown> }> = []
  handlers = new Set<(event: DaemonEvent) => void>()
  status: SwarmStatusSnapshot = sampleStatus
  messages: SwarmBoardMessage[] = [...sampleMessages]
  inspectPayload: SwarmMemberInspectResult = sampleInspect

  call(method: string, params: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    this.calls.push({ method, params })
    if (method === 'initialize') return Promise.resolve({ ok: true, session_id: 'sess-swarm-1', cwd: '/repo', session: { id: 'sess-swarm-1', key: 'desktop-swarm-1', cwd: '/repo' } })
    if (method === 'complete') {
      const text = String(params.text ?? ''), skill = (p: string, base: string, meta: string) => ({ value: `${p}${base} `, label: base, meta })
      const family = (root: string, desc: string, isSkill: boolean) => [
        ...(isSkill ? [] : [{ value: `/${root}`, label: root, meta: 'Coordinate a parallel multi-agent Immortals force on a shared message board or open the Immortals Board', category: 'activity' }]),
        skill(isSkill ? '/skill ' : '/', `${root}-coordinator`, desc),
        skill(isSkill ? '/skill ' : '/', `${root}-monitor`, 'Monitor worker playbook'),
        skill(isSkill ? '/skill ' : '/', `${root}-narrator`, 'Narrator worker playbook'),
      ]
      if (text === '/immortals') return Promise.resolve({ completions: family('immortals', 'Coordinator playbook for parallel multi-agent Immortals', false) })
      if (text === '/skill immortals') return Promise.resolve({ completions: family('immortals', 'Coordinator playbook for parallel multi-agent Immortals', true) })
      if (text === '/swarm') return Promise.resolve({ completions: family('swarm', 'Coordinator playbook for parallel multi-agent swarms', false) })
      if (text === '/skill swarm') return Promise.resolve({ completions: family('swarm', 'Coordinator playbook for parallel multi-agent swarms', true) })
      return Promise.resolve({ completions: [] })
    }
    if (method === 'swarm.status') return Promise.resolve(this.status as unknown as Record<string, unknown>)
    if (method === 'swarm.inspect') return Promise.resolve(this.inspectPayload as unknown as Record<string, unknown>)
    if (method === 'swarm.board') {
      const ch = typeof params.channel === 'string' ? params.channel : ''
      return Promise.resolve({ head: this.status.head, messages: ch && ch !== '*' ? this.messages.filter(m => m.channel === ch) : this.messages })
    }
    if (method === 'swarm.post') {
      const seq = this.status.head + 1, ch = typeof params.channel === 'string' ? params.channel : 'main', raw = typeof params.text === 'string' ? params.text : ''
      const posted = msg(seq, 'user', ch, params.as_feedback === true ? `@narrator user feedback: ${raw.replace(/@/g, '')}` : raw, { mentions: params.as_feedback === true ? ['narrator'] : [], time: '07:20:00' })
      this.status = { ...this.status, head: seq }; this.messages = [...this.messages, posted]
      return Promise.resolve({ status: 'posted', seq, channel: ch, message: posted })
    }
    if (method === 'swarm.kill') {
      const target = String(params.name ?? '')
      this.status = { ...this.status, members: this.status.members.map(m => (target === 'all' && m.role !== 'coordinator') || m.name === target ? { ...m, state: 'killed', killed: true } : m) }
      return Promise.resolve({ status: 'killed', killed: [target] })
    }
    if (method === 'swarm.model') {
      const target = String(params.name ?? ''), model = typeof params.model === 'string' && params.model ? params.model : 'claude-opus-4-6'
      this.status = { ...this.status, members: this.status.members.map(m => m.name === target ? { ...m, model, model_display_name: model } : m) }
      return Promise.resolve({ status: 'switched', name: target, model })
    }
    if (method === 'swarm.activate') return Promise.resolve({ ok: true, active: true, prompt_overlay: '<swarm_coordinator>' })
    if (method === 'session.side_question') {
      const question = String(params.question ?? '')
      return Promise.resolve({ ok: true, request_id: String(params.request_id ?? 'req-side-1'), session_id: 'sess-swarm-1', question, answer: `Side answer for: ${question}`, model: 'claude-opus-4-6' })
    }
    if (method === 'learning.list') return Promise.resolve({ ok: true, workspace: '/repo', proposals: [], lessons: [], counts: { pending_proposals: 0, pending_lessons: 0 } })
    return Promise.resolve({ ok: true, sessions: [] })
  }

  emit(type: string, payload: Record<string, unknown>): void { for (const h of this.handlers) h({ type, payload }) }
}

const originalWindow = globalThis.window
afterEach(() => {
  if (originalWindow === undefined) delete (globalThis as { window?: unknown }).window
  else (globalThis as { window: unknown }).window = originalWindow
})

async function setupConnectedStore(): Promise<{ store: Store; bridge: FakeSwarmBridge }> {
  const bridge = new FakeSwarmBridge()
  ;(globalThis as { window: unknown }).window = {
    xerxes: { call: (m: string, p?: Record<string, unknown>) => bridge.call(m, p), onEvent: (h: (e: DaemonEvent) => void) => { bridge.handlers.add(h); return () => bridge.handlers.delete(h) } },
  }
  const instance = new Store()
  instance.start(bridge); await tick()
  return { store: instance, bridge }
}

describe('SwarmBoard rendering: calm segmented Vibes layout, channels, roster states, live activity, @ autocomplete & tokens', () => {
  test('renders segmented views, narrator .artdoc overview, custom channel tabs, hierarchical flat roster, live activity, and @ mention popover without static Wake clutter', () => {
    const html = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, models: MODELS, initialPostDraft: 'Hey @work' }))
    expectMarkupContainsAll(html, [
      'Auth &amp; Billing Audit', '#5', '<strong>1</strong> active', '<strong>3</strong> waiting', '<strong>1</strong> stopped', '<strong>1</strong> killed',
      'aria-label="Immortals views"', 'aria-label="Refresh Immortals Board"', 'aria-label="Stop all Immortals workers"',
      'aria-label="Mention an Immortals member"', '>@worker-api</span>',
      'aria-label="Narrator overview"', 'class="artdoc swarm-overview-doc"', '@narrator', '<h3>Current Progress</h3>', '<strong>Auth</strong> verified', 'aria-label="Narrator feedback message"',
      'aria-label="Immortals channels"', '>All</span>', '#main', '#design', '#legacy', 'data-archived="true"', 'archived', 'title="3 subscribers"',
      '>Coordinator</span>', 'Reading src/auth/jwt.ts', '↳ helper of @worker-api', '>worktree</span>', '>clone</span>', '>inherit</span>',
      'read #5 · posted #4', 'Reloaded from disk — wakes on mention',
      'aria-label="Kill worker-api"', 'aria-label="Kill api-helper"', 'aria-label="Kill narrator"',
      'aria-label="Switch model for coordinator"', 'aria-label="Switch model for api-helper"', 'aria-label="Switch model for narrator"',
      'id="swarm-msg-1"', 'id="swarm-msg-3"', 'swarm-token--broadcast">@all</span>',
      'swarm-token--mention" title="Mention @worker-api in composer">@worker-api</button>',
      'swarm-token--channel" title="Filter channel #design">@#design</button>',
      'swarm-badge--done">[done]</span>', 'swarm-badge--stall">[stall]</span>',
      'aria-label="Jump to message #1"', 'aria-label="Jump to message #2"', '>Graph</span>', 'swarm-board__live', 'swarm-member__sprite',
    ])
    expectNone(html, ['Wake:', 'aria-label="Kill coordinator"', 'aria-label="Kill dead-worker"', 'aria-label="Switch model for worker-api"', 'aria-label="Switch model for dead-worker"'])
    const [coordAt, workerApiAt, helperAt, deadAt] = ['>@coordinator</button>', '>@worker-api</button>', '>@api-helper</button>', '>@dead-worker</button>'].map(s => html.indexOf(s))
    expect(coordAt).toBeGreaterThan(-1); expect(coordAt).toBeLessThan(workerApiAt!); expect(workerApiAt).toBeLessThan(helperAt!); expect(helperAt).toBeLessThan(deadAt!)
    expectNoChromeHex(html)
  })

  test('a legacy worker error is visible while waiting and cleared when the worker restarts', () => {
    const member = { name: 'reviewer', error: 'DNS lookup failed' }
    const waiting = parseSwarmStatus({ ...sampleStatus, members: [{ ...member, state: 'waiting' }] })!
    expect(waiting.members[0]?.error).toBe(member.error)
    const working = parseSwarmStatus({ ...sampleStatus, members: [{ ...member, state: 'working' }] })!
    expect(working.members[0]?.error).toBeUndefined()
    const delta = applySwarmStatusDelta(waiting, {
      kind: 'member_updated', session_id: waiting.session_id, head: waiting.head, member_name: 'reviewer', member_state: 'working',
    })
    expect(delta.members[0]?.error).toBeUndefined()
  })

  test('a model picker cannot leak from the roster into a different tab', () => {
    const props = { status: sampleStatus, messages: sampleMessages, initialModelSwitchMember: 'api-helper' }
    const picker = 'aria-label="Switch model for @api-helper"'
    expect(render(createElement(SwarmBoard, { ...props, initialTab: 'members' }))).toContain(picker)
    expect(render(createElement(SwarmBoard, { ...props, initialTab: 'graph' }))).not.toContain(picker)
  })

  test('only the selected Immortals panes are visible, with the inspector replacing all of them', () => {
    for (const initialSplitView of [false, true]) {
      for (const initialTab of ['overview', 'board', 'members', 'graph'] as const) {
        for (const inspecting of [false, true]) {
          const html = render(createElement(SwarmBoard, {
            status: sampleStatus, messages: sampleMessages, initialTab, initialSplitView,
            ...(inspecting ? { initialInspectMember: 'worker-api', inspect: sampleInspect } : {}),
          }))
          const split = initialSplitView && (initialTab === 'members' || initialTab === 'board')
          const visible = [...html.matchAll(/<section [^>]*data-pane="([^"]+)"[^>]*>/g)]
            .filter(([tag]) => !tag.includes(' hidden')).map(([, pane]) => pane)
          expect(visible).toEqual(inspecting ? [] : split ? ['members', 'board'] : [initialTab])
          expect(html.includes('aria-label="Worker inspector for @worker-api"')).toBe(inspecting)
          expect(html.includes('class="swarm-board__main" hidden')).toBe(inspecting || initialTab === 'overview' || initialTab === 'graph')
        }
      }
    }
  })

  test('renders Swarm Graph tab in Battlefield (with legacy hive alias) and Mentions modes and wires member inspection from Graph', () => {
    const bf = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, initialTab: 'graph', initialGraphMode: 'battlefield' }))
    expectMarkupContainsAll(bf, ['data-tab="graph"', 'aria-label="Immortals graph"', 'data-mode="battlefield"', '>Map<', 'Export GIF', 'Completed', 'Dispatch sent', 'Awaiting handoff'])
    const hive = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, initialTab: 'graph', initialGraphMode: 'hive' }))
    expectMarkupContainsAll(hive, ['data-mode="battlefield"', 'aria-label="Immortals graph"'])
    const mentions = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, initialTab: 'graph', initialGraphMode: 'mentions' }))
    expectMarkupContainsAll(mentions, ['data-mode="mentions"', 'Hide inactive', 'Expand @all', '@mention, width = count'])
  })

  test('hides channel strip when only #main exists, renders Live Worker Inspector, and supports @ mention candidate completion', () => {
    const mainOnly: SwarmStatusSnapshot = { ...sampleStatus, overview: null, channels: [{ name: 'main', topic: 'Shared swarm board', created_by: 'coordinator', archived: false, subscriber_count: 3 }], members: sampleStatus.members.filter(m => m.role !== 'narrator') }
    const mainHtml = render(createElement(SwarmBoard, { status: mainOnly, messages: sampleMessages.filter(m => m.channel === 'main') }))
    expect(mainHtml).not.toContain('aria-label="Immortals channels"')
    expect(mainHtml).toContain('No narrator overview yet')
    expect(render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, initialChannel: 'legacy' }))).toContain('Channel #legacy is archived (read-only)')
    const inspectHtml = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, inspect: sampleInspect, initialInspectMember: 'worker-api' }))
    expectMarkupContainsAll(inspectHtml, [
      'aria-label="Worker inspector for @worker-api"', 'aria-label="Back to members"', 'swarm-member__sprite',
      'swarm-inspector__tool-badge', 'data-category="read"', 'data-category="search"', '1.0s',
      'Checking JWT issuer and audience validation paths…', 'ReadFile', 'Own auth routes and verify JWT claims.',
    ])
    expect(swarmMentionCandidates('Please check @wo', sampleStatus.members).map(c => c.name)).toEqual(['worker-api'])
    expect(applySwarmMentionCandidate('Please check @wo', 'worker-api')).toBe('Please check @worker-api ')
  })

  test('tokenizeSwarmMessage keeps emails and channel headings intact while tokenizing mentions, badges, and #seq refs', () => {
    expect(tokenizeSwarmMessage('Contact ops@example.com; @worker-1 [done] see (#12) and @#design plus @all [stall] #main')).toEqual([
      { kind: 'text', raw: 'Contact ops@example.com; ' }, { kind: 'mention', raw: '@worker-1', name: 'worker-1' }, { kind: 'text', raw: ' ' },
      { kind: 'done', raw: '[done]' }, { kind: 'text', raw: ' see (' }, { kind: 'seq_ref', raw: '#12', seq: 12 }, { kind: 'text', raw: ') and ' },
      { kind: 'channel_mention', raw: '@#design', channel: 'design' }, { kind: 'text', raw: ' plus ' }, { kind: 'broadcast', raw: '@all' },
      { kind: 'text', raw: ' ' }, { kind: 'stall', raw: '[stall]' }, { kind: 'text', raw: ' #main' },
    ])
  })
})

describe('SwarmBoardView interactive callbacks & Store Daemon v35 RPC actions', () => {
  test('invokes post, narrator-feedback (as_feedback: true), inspect, kill, stop-all, switch-model, channel select, and #seq jump actions', async () => {
    const { store, bridge } = await setupConnectedStore()
    await store.refreshSwarm(); bridge.calls.length = 0
    let jumpedSeq = 0, mentioned = '', pickedChannel = ''
    const view = SwarmBoardView(buildViewProps({
      activeTab: 'board', isSplitView: true,
      onRefresh: () => void store.refreshSwarm(),
      onStopAll: () => void store.killSwarmMember('all'),
      onSubmitFeedback: e => { e?.preventDefault(); void store.postToSwarm({ text: 'Focus on auth token findings', channel: 'main', asFeedback: true }) },
      onSelectChannel: ch => { pickedChannel = ch },
      onInsertMention: name => { mentioned = name },
      onJumpToSeq: seq => { jumpedSeq = seq },
      onInspectMember: name => { void store.inspectSwarmMember(name) },
      onKillMember: name => void store.killSwarmMember(name),
      onSubmitModelSwitch: (member, e) => { e?.preventDefault(); void store.switchSwarmMemberModel(member.name, 'claude-opus-4-6') },
      onSubmitPost: e => { e?.preventDefault(); void store.postToSwarm({ text: '@worker-api please check rate limits', channel: 'design' }) },
    }))
    const nodes = walkElements(view), prevent = () => ({ preventDefault: noop }) as unknown as FormEvent
    nodes.find(el => el.type === 'button' && el.props['aria-label'] === 'Jump to message #1')!.props.onClick!(); expect(jumpedSeq).toBe(1)
    nodes.find(el => el.type === 'button' && el.props.className?.includes('swarm-token--mention'))!.props.onClick!(); expect(mentioned).toBe('worker-api')
    nodes.find(el => el.type === 'button' && el.props.className?.includes('swarm-token--channel'))!.props.onClick!(); expect(pickedChannel).toBe('design')

    nodes.find(el => el.type === 'button' && el.props['aria-label'] === 'Inspect worker-api')!.props.onClick!(); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.inspect')?.params).toMatchObject({ name: 'worker-api' })
    expect(store.getSnapshot().swarmInspect?.member.name).toBe('worker-api')
    expect(parseSwarmMemberInspect({ ok: false })).toBeNull()

    nodes.find(el => el.type === 'form' && el.props['aria-label'] === 'Post to Immortals Board')!.props.onSubmit!(prevent()); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.post' && !c.params.as_feedback)?.params).toMatchObject({ session_key: 'desktop-swarm-1', session_id: 'sess-swarm-1', channel: 'design', text: '@worker-api please check rate limits' })

    nodes.find(el => el.type === 'form' && el.props.className === 'swarm-board__feedback-form')!.props.onSubmit!(prevent()); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.post' && c.params.as_feedback === true)?.params).toMatchObject({ session_key: 'desktop-swarm-1', session_id: 'sess-swarm-1', channel: 'main', text: 'Focus on auth token findings', as_feedback: true })

    const apiHelper = sampleStatus.members.find(m => m.name === 'api-helper')!
    const pickerEl = nodes.find(el => el.type === SwarmModelPicker)!
    expect(pickerEl).toBeDefined()
    ;(pickerEl.props as unknown as { readonly onPickModel: (id: string) => void }).onPickModel('claude-opus-4-6'); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.model')?.params).toMatchObject({ session_key: 'desktop-swarm-1', session_id: 'sess-swarm-1', name: 'api-helper', model: 'claude-opus-4-6' })
    expect(store.getSnapshot().swarm?.members.find(m => m.name === 'api-helper')?.model).toBe('claude-opus-4-6')

    bridge.calls.length = 0
    const pickerCustomHtml = render(createElement(SwarmBoard, {
      status: sampleStatus, messages: sampleMessages, models: [...MODELS, { id: 'claude-opus-4-6', provider: 'anthropic', label: 'Duplicate Opus' }],
      initialTab: 'members', initialModelSwitchMember: 'api-helper', initialModelDrafts: { 'api-helper': 'custom/my-model-v2' },
    }))
    expectMarkupContainsAll(pickerCustomHtml, ['class="swarm-model-picker"', 'aria-label="Switch model for @api-helper"', 'role="listbox"', 'aria-selected="true"', 'placeholder="Custom model ID…"', 'value="custom/my-model-v2"'])
    expect(pickerCustomHtml).not.toContain('aria-label="Filter models"')
    const manyModels = Array.from({ length: 8 }, (_, i) => ({ id: `model-${i + 1}`, provider: i % 2 === 0 ? 'anthropic' : 'openai', label: `Model ${i + 1}` }))
    expect(render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, models: manyModels, initialTab: 'members', initialModelSwitchMember: 'api-helper' }))).toContain('aria-label="Filter models"')
    const resolved = resolveSwarmModelChoices(manyModels, apiHelper)
    expect(resolved.activeId).toBe('claude-sonnet-4-6'); expect(resolved.choices[0]?.id).toBe('claude-sonnet-4-6')

    let customSwitched = ''
    const customView = SwarmBoardView(buildViewProps({ activeTab: "members", switchingMember: 'api-helper', modelDrafts: { 'api-helper': 'custom/my-model-v2' }, onSubmitModelSwitch: (m, e) => { e?.preventDefault(); customSwitched = `${m.name}:custom/my-model-v2` } }))
    ;(walkElements(customView).find(el => el.type === SwarmModelPicker)!.props as unknown as { readonly onSubmitCustom: (e?: FormEvent) => void }).onSubmitCustom(prevent())
    expect(customSwitched).toBe('api-helper:custom/my-model-v2')

    nodes.find(el => el.type === 'button' && el.props['aria-label'] === 'Kill worker-api')!.props.onClick!(); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.kill' && c.params.name === 'worker-api')).toBeDefined()
    expect(store.getSnapshot().swarm?.members.find(m => m.name === 'worker-api')?.state).toBe('killed')
    nodes.find(el => el.type === 'button' && el.props['aria-label'] === 'Stop all Immortals workers')!.props.onClick!(); await tick()
    expect(bridge.calls.find(c => c.method === 'swarm.kill' && c.params.name === 'all')).toBeDefined()
  })
})

describe('sidecar://immortals & sidecar://swarm Markdown link interception, /immortals completion deduplication, /btw Side Question & live swarm_event stream', () => {
  test('intercepts sidecar://immortals/board and legacy sidecar://swarm/swarm_board links in Markdown as a quiet inline bar and opens Immortals Board without external navigation', () => {
    for (const [href, ok] of [['sidecar://immortals/board/?auto_open=false', true], ['sidecar://immortals/board', true], ['sidecar://swarm/swarm_board/?auto_open=false', true], ['sidecar://swarm/swarm_board', true], ['sidecar://other/panel', false]] as const) {
      expect(isSwarmSidecarHref(href)).toBe(ok)
    }
    expect(linkTargetOf('sidecar://immortals/board/?auto_open=false')).toEqual({ kind: 'swarm' })
    expect(linkTargetOf('sidecar://swarm/swarm_board/?auto_open=false')).toEqual({ kind: 'swarm' })
    expect(linkTargetOf('sidecar://other/panel')).toEqual({ kind: 'inert' })

    const html = render(createElement(Markdown, { text: 'Immortals launched — [Open the Immortals UI](sidecar://immortals/board/?auto_open=false)' }))
    expectMarkupContainsAll(html, ['md__link--swarm', 'Open the Immortals UI']); expectNone(html, ['Open →', 'href="sidecar://'])
    const legacy = render(createElement(Markdown, { text: 'Legacy run — [Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)' }))
    expectMarkupContainsAll(legacy, ['md__link--swarm', 'title="Open the Immortals Board"']); expect(legacy).not.toContain('href="sidecar://')
    expect(render(createElement(SwarmChatLink, { navigate: noop }))).toContain('View board')

    const navigated: string[] = []
    let openedStore = false, prevented = false, stopped = false, keyOpened = false
    SwarmChatLink({ label: 'Open the Immortals UI', navigate: p => navigated.push(p), onOpenBoard: () => { openedStore = true } }).props.onClick({ preventDefault: () => { prevented = true }, stopPropagation: () => { stopped = true } } as unknown as MouseEvent)
    expect(prevented).toBe(true); expect(stopped).toBe(true); expect(openedStore).toBe(true); expect(navigated).toEqual(['swarm'])
    SwarmChatLink({ label: 'Open the Immortals UI', navigate: p => navigated.push(`key:${p}`), onOpenBoard: () => { keyOpened = true } }).props.onKeyDown({ key: 'Enter', preventDefault: noop, stopPropagation: noop } as unknown as KeyboardEvent)
    expect(keyOpened).toBe(true); expect(navigated).toEqual(['swarm', 'key:swarm'])
  })

  test('completeText("/immortals") and legacy completeText("/swarm") place Command at row #1 and deduplicate skills', async () => {
    const { store } = await setupConnectedStore()
    for (const root of ['immortals', 'swarm'] as const) {
      const items = await store.completeText(`/${root}`)
      expect(items[0]).toMatchObject({ value: `/${root}`, label: root, kind: 'command' })
      expect(items.map(i => `${i.kind}:${i.label}`)).toEqual([`command:${root}`, `skill:${root}-coordinator`, `skill:${root}-monitor`, `skill:${root}-narrator`])
    }
  })

  test('/immortals and legacy /swarm composer commands open Immortals Board, activate + submit <task>, and stop workers', async () => {
    for (const root of ['/immortals', '/swarm']) {
      expect(parseSwarmSlashCommand(root)).toEqual({ kind: 'open_board' })
      expect(parseSwarmSlashCommand(`${root} board`)).toEqual({ kind: 'open_board' })
      expect(parseSwarmSlashCommand(`${root} stop`)).toEqual({ kind: 'kill', target: 'all' })
      expect(parseSwarmSlashCommand(`${root} kill worker-api`)).toEqual({ kind: 'kill', target: 'worker-api' })
      expect(parseSwarmSlashCommand(`${root} Audit auth and billing`)).toEqual({ kind: 'activate_task', task: 'Audit auth and billing' })
    }
    const { store, bridge } = await setupConnectedStore()
    bridge.calls.length = 0
    expect(await store.submit('/immortals')).toBe(true)
    expect(store.getSnapshot().swarmOpen).toBe(true)
    expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
    await tick()
    expect(bridge.calls.some(c => c.method === 'swarm.status')).toBe(true)

    const revBefore = store.getSnapshot().swarmOpenRevision ?? 0
    expect(await store.submit('/swarm board')).toBe(true)
    expect(store.getSnapshot().swarmOpenRevision ?? 0).toBeGreaterThan(revBefore)

    store.closeSwarmBoard(); expect(store.getSnapshot().swarmOpen).toBe(false)
    bridge.calls.length = 0
    expect(await store.submit('/immortals Audit auth and billing in parallel')).toBe(true)
    expect(store.getSnapshot().swarmOpen).toBe(true)
    const methods = bridge.calls.map(c => c.method)
    expect(methods.indexOf('swarm.activate')).toBeGreaterThanOrEqual(0)
    expect(methods.indexOf('turn.submit')).toBeGreaterThan(methods.indexOf('swarm.activate'))
    expect(bridge.calls.find(c => c.method === 'turn.submit')?.params.text).toBe('Audit auth and billing in parallel')

    bridge.calls.length = 0
    expect(await store.submit('/immortals stop')).toBe(true)
    expect(bridge.calls.find(c => c.method === 'swarm.kill')?.params.name).toBe('all')
  })

  test('/btw and /side open the right-bar Side Question panel, stream btw_event deltas, and pass multi-turn history without steering or mutating chat', async () => {
    expect(parseSideQuestionSlashCommand('/btw')).toEqual({ kind: 'open' })
    expect(parseSideQuestionSlashCommand('/side')).toEqual({ kind: 'open' })
    expect(parseSideQuestionSlashCommand('/btw How does auth work?')).toEqual({ kind: 'ask', question: 'How does auth work?' })
    expect(parseSideQuestionSlashCommand('/side Explain jwt.ts')).toEqual({ kind: 'ask', question: 'Explain jwt.ts' })

    const { store, bridge } = await setupConnectedStore()
    bridge.calls.length = 0
    expect(await store.submit('/btw')).toBe(true)
    expect(store.getSnapshot().sideQuestionOpen).toBe(true)
    expect(bridge.calls).toHaveLength(0)

    bridge.emit('turn_begin', { session_id: 'sess-swarm-1', text: 'Implement billing webhook' })
    const blocksBefore = store.getSnapshot().blocks.length
    expect(store.getSnapshot().turnActive).toBe(true)
    expect(await store.submit('/btw What port does webhook listen on?')).toBe(true)
    expect(bridge.calls.some(c => c.method === 'turn.steer')).toBe(false)
    expect(bridge.calls.find(c => c.method === 'session.side_question')?.params).toMatchObject({ question: 'What port does webhook listen on?' })
    expect(store.getSnapshot().blocks).toHaveLength(blocksBefore)
    expect(store.getSnapshot().sideQuestionTurns).toHaveLength(1)
    expect(store.getSnapshot().sideQuestionTurns?.[0]?.answer).toBe('Side answer for: What port does webhook listen on?')

    bridge.calls.length = 0
    expect(await store.submit('/side And where is signature verified?')).toBe(true)
    expect(bridge.calls.find(c => c.method === 'session.side_question')?.params.history).toEqual([
      { role: 'user', content: 'What port does webhook listen on?' },
      { role: 'assistant', content: 'Side answer for: What port does webhook listen on?' },
    ])

    const f1 = applyBtwEventPayload([], { request_id: 'stream-1', kind: 'begin', question: 'Check config', model: 'claude-opus-4-6' })
    const f2 = applyBtwEventPayload(f1!.turns, { request_id: 'stream-1', kind: 'delta', delta: 'Port **8080**.' })
    expect(applyBtwEventPayload(f2!.turns, { request_id: 'stream-1', kind: 'end', answer: 'Port **8080**.' })).toMatchObject({
      streaming: false, error: null, turns: [{ requestId: 'stream-1', question: 'Check config', answer: 'Port **8080**.', status: 'done' }],
    })
    store.clearSideQuestion()
    expect(store.getSnapshot().sideQuestionTurns).toEqual([])
  })

  test('live swarm_event updates active session roster/overview and merges #seq messages while ignoring foreign sessions', async () => {
    const { store, bridge } = await setupConnectedStore()
    await store.refreshSwarm()
    const initialCount = store.getSnapshot().swarmMessages?.length ?? 0
    bridge.emit('swarm_event', { session_id: 'foreign-session-999', kind: 'message_posted', head: 99, message: msg(99, 'intruder', 'main', 'wrong session', { time: '08:00:00' }) })
    expect(store.getSnapshot().swarmMessages).toHaveLength(initialCount)

    bridge.calls.length = 0
    bridge.emit('swarm_event', {
      session_id: 'sess-swarm-1', kind: 'message_posted', head: 10,
      status: { ...sampleStatus, head: 10, overview: { markdown: '### Updated Live Overview\nAll modules verified.', author: 'narrator' } },
      message: msg(10, 'coordinator', 'main', '[done] Audit finished cleanly.', { time: '07:25:00' }),
    })
    expect(bridge.calls).toHaveLength(0)
    expect(store.getSnapshot().swarm?.head).toBe(10)
    expect(store.getSnapshot().swarm?.overview?.markdown).toContain('Updated Live Overview')
    expect(store.getSnapshot().swarmMessages?.at(-1)?.seq).toBe(10)
    expect(store.getSnapshot().swarmMessages?.at(-1)?.text).toContain('[done] Audit finished cleanly.')

    const merged = mergeSwarmMessages(store.getSnapshot().swarmMessages ?? [], [msg(6, 'worker-api', 'main', 'mid-step update', { time: '07:22:00' }), store.getSnapshot().swarmMessages![0]!])
    expect(merged.map(m => m.seq)).toEqual([1, 2, 3, 4, 6, 10])
    expect(parseSwarmStatus({ ok: false, error: 'nope' })).toBeNull()
  })

  test('Desktop Shell auto-includes active Immortals tab in right bar, More menu lists Immortals & Side question, and DesktopRail renders SideQuestionPanel', () => {
    const snap = baseSnapshot({ swarm: sampleStatus, swarmMessages: sampleMessages, runModeKnown: true })
    expectMarkupContainsAll(render(createElement(Shell, { snap })), ['aria-label="Open Immortals Board"', '1 working', 'Ask aside', 'aria-label="Close Immortals"'])
    expectMarkupContainsAll(render(createElement(VibesSideNav, { snap, page: null, filter: '', setFilter: noop, defaultMoreOpen: true })), ['<span>Immortals</span>', '<span>Side question</span>'])
    expectMarkupContainsAll(render(createElement(SectionsMenuPanel, { hover: 'swarm', hoverTop: 0, needle: '', setNeedle: noop, agents: [], artifacts: [], changes: [], swarm: sampleStatus, showSwarm: true, onHover: noop, onPick: noop })), ['Immortals', 'Side question', '1 working', 'Auth &amp; Billing Audit', '@worker-api'])
    expectMarkupContainsAll(render(createElement(DesktopRail, { panel: 'swarm', snap, close: noop, activityDetails: null })), ['aria-label="Immortals Board"', 'Auth &amp; Billing Audit'])
    expectMarkupContainsAll(render(createElement(DesktopRail, { panel: 'btw', snap, close: noop, activityDetails: null })), ['aria-label="Side question"', '>Read-only<'])
    expect(render(createElement(SideQuestionPanel, { snap }))).toContain('aria-label="Side question prompt"')
    expectMarkupContainsAll(render(createElement(ActivityDetails, { snap })), ['Open Immortals Board', '1 working · 3 waiting'])
    expectMarkupContainsAll(render(createElement(VscodeChat, { snap })), ['xv-pill--swarm', 'Immortals · 1'])
    expectMarkupContainsAll(render(createElement(DesktopSheet, { panel: 'swarm', snap, close: noop })), ['aria-label="Immortals Board"', 'Auth &amp; Billing Audit'])
  })
})

describe('Large-scale Immortals board polish: ISO timestamps, inline Markdown, auto-folding, 57-member filter, and quiet wake notices', () => {
  test('formatSwarmShortTime formats ISO timestamps into HH:MM inline while keeping full ISO timestamp in title tooltip', () => {
    for (const [inp, exp] of [['2026-11-22T01:57:02.980Z', '01:57'], ['2026-11-22T14:05:59+03:30', '14:05'], ['2026-11-22 09:42:11', '09:42'], ['07:10:01', '07:10'], ['07:10', '07:10'], ['', '']] as const) {
      expect(formatSwarmShortTime(inp)).toBe(exp)
    }
    const isoTime = '2026-11-22T01:57:02.980Z'
    const html = render(createElement(SwarmBoard, {
      status: { ...sampleStatus, overview: { markdown: '### Summary', author: 'narrator', updated_at: isoTime } },
      messages: [msg(149, 'dash-read-3', 'main', '@study-8 [done] Verified **dashboard** slice in `package.json:1-45` (#41).', { mentions: ['study-8'], time: isoTime })],
    }))
    expectMarkupContainsAll(html, [`title="${isoTime}">01:57</time>`, `title="${isoTime}">01:57</span>`])
    expect(html).not.toContain(`>${isoTime}<`)
  })

  test('renders inline code spans, bold spans, bullet lists, @mentions, #seq refs, and [done]/[stall] tags cleanly without hardcoded hex colors', () => {
    const richText = [
      '@study-8 [done] **Dashboard** slice #41 read from pinned blobs:',
      '• `index.html:3-18` mounts `#root` -> `/src/main.tsx`',
      '- `package.json:3-22,24-44` runs **strict** `tsc --noEmit`',
      '- Check `@not-a-mention` in code and @worker-api outside [stall]',
    ].join('\n')
    expect(tokenizeSwarmMessage('**Verify** `foo.ts:1-20` with `#1` and @worker-1 #41 [done]')).toEqual([
      { kind: 'bold', raw: '**Verify**', text: 'Verify' }, { kind: 'text', raw: ' ' }, { kind: 'code', raw: '`foo.ts:1-20`', code: 'foo.ts:1-20' },
      { kind: 'text', raw: ' with ' }, { kind: 'code', raw: '`#1`', code: '#1' }, { kind: 'text', raw: ' and ' },
      { kind: 'mention', raw: '@worker-1', name: 'worker-1' }, { kind: 'text', raw: ' ' }, { kind: 'seq_ref', raw: '#41', seq: 41 },
      { kind: 'text', raw: ' ' }, { kind: 'done', raw: '[done]' },
    ])
    const blocks = parseSwarmMessageBlocks(richText)
    expect(blocks).toHaveLength(2); expect(blocks[0]?.kind).toBe('paragraph')
    expect(blocks[1]).toEqual({ kind: 'list', items: ['`index.html:3-18` mounts `#root` -> `/src/main.tsx`', '`package.json:3-22,24-44` runs **strict** `tsc --noEmit`', 'Check `@not-a-mention` in code and @worker-api outside [stall]'] })

    const html = render(createElement(SwarmBoard, { status: sampleStatus, messages: [msg(149, 'dash-read-3', 'main', richText, { mentions: ['study-8', 'worker-api'], time: '2026-11-22T01:57:02.980Z' })] }))
    expectMarkupContainsAll(html, [
      '<strong', '>Dashboard</strong>', '>strict</strong>', '<code class="swarm-msg__code"', '>index.html:3-18</code>',
      '>package.json:3-22,24-44</code>', '>#root</code>', '>@not-a-mention</code>', '<ul class="swarm-msg__list"', '<li',
      'swarm-token--mention" title="Mention @study-8 in composer">@study-8</button>', 'aria-label="Jump to message #41"',
      'swarm-badge--done">[done]</span>', 'swarm-badge--stall">[stall]</span>',
    ])
    expectNoChromeHex(html)
  })

  test('renders Markdown headings (###), italics (*(note)*), strikethrough, ordered lists, code fences, quotes, rules and tables without breaking #seq refs or snake_case identifiers', () => {
    const auditPost = [
      '### Verification',
      '- In _resolve_shard_specs under TPU use_forced_layout=True, `pytest -q` passed.',
      '- Pure-Python check -> Exit 0 (`ALL_CONTRACT_CHECKS_PASSED`). *(Full multi-device model compute tests in `test_fused_layout_tp_portability.py` require TPU hardware and were not run on CPU.)*',
      '', '#### Next steps', '1. Run ~~legacy~~ new TPU check for #7 and @worker-api.', '2. Inspect `#12` inside code.', '',
      '> Keep _italic notes_ readable without touching linear_attention_merged_split_proj.', '', '---', '',
      '```python', '### comment inside code stays literal', 'x = 1 * 2 * 3', '```', '', '| Suite | Result |', '| --- | --- |', '| CPU | **Pass** |',
    ].join('\n')
    const blocks = parseSwarmMessageBlocks(auditPost)
    expect(blocks.map(b => b.kind)).toEqual(['heading', 'list', 'heading', 'ordered_list', 'quote', 'hr', 'code', 'table'])
    expect(blocks[0]).toEqual({ kind: 'heading', level: 3, text: 'Verification' })
    expect(blocks[2]).toEqual({ kind: 'heading', level: 4, text: 'Next steps' })
    expect(tokenizeSwarmMessage('In _resolve_shard_specs with linear_attention_merged_split_proj and _italic_ plus *(note)*').filter(t => t.kind === 'italic')).toEqual([
      { kind: 'italic', raw: '_italic_', text: 'italic' }, { kind: 'italic', raw: '*(note)*', text: '(note)' },
    ])
    expect(parseSwarmMessageBlocks('#12 confirmed on #main')).toEqual([{ kind: 'paragraph', text: '#12 confirmed on #main' }])

    const html = render(createElement(SwarmBoard, { status: sampleStatus, initialExpandedSeqs: [150], messages: [msg(150, 'test-verifier', 'main', auditPost, { mentions: ['worker-api'], time: '2026-11-24T00:15:00.000Z' })] }))
    expectMarkupContainsAll(html, [
      '<h4 class="swarm-msg__heading" data-level="3">Verification</h4>', '<h4 class="swarm-msg__heading" data-level="4">Next steps</h4>',
      '<em class="swarm-msg__em">(Full multi-device model compute tests in <code class="swarm-msg__code"',
      '>test_fused_layout_tp_portability.py</code> require TPU hardware and were not run on CPU.)</em>',
      '_resolve_shard_specs', 'linear_attention_merged_split_proj', '<em class="swarm-msg__em">italic notes</em>',
      '<del class="swarm-msg__del">legacy</del>', '<ol class="swarm-msg__list swarm-msg__list--ordered"', 'aria-label="Jump to message #7"',
      '<blockquote class="swarm-msg__quote">', '<hr class="swarm-msg__hr"/>',
      '<pre class="swarm-msg__pre" data-lang="python"><code>### comment inside code stays literal',
      '<table class="swarm-msg__table">', '<th>Suite</th>', '>Pass</strong>',
    ])
    expectNone(html, ['### Verification', '#### Next steps'])
    expectNoChromeHex(html)
  })

  test('auto-folds board messages with > 6 lines or > 420 chars and toggles cleanly between Show more and Show less', () => {
    expect(previewSwarmMessage('Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6').foldable).toBe(false)
    const longLinesText = Array.from({ length: 10 }, (_, i) => `- \`file-${i + 1}.ts:1-20\` verified slice ${i + 1}`).join('\n')
    const lp = previewSwarmMessage(longLinesText)
    expect(lp.foldable).toBe(true); expect(lp.displayLines).toBe(10); expect(lp.preview).toContain('file-5.ts:1-20'); expect(lp.preview).not.toContain('file-10.ts:1-20')
    const cp = previewSwarmMessage(`${'Dense repository analysis of pinned sources. '.repeat(12)}END_MARKER`)
    expect(cp.foldable).toBe(true); expect(cp.preview.length).toBeLessThanOrEqual(385); expect(cp.preview).not.toContain('END_MARKER')

    const longMessage = msg(149, 'dash-read-3', 'main', longLinesText, { time: '2026-11-22T01:57:02.980Z' })
    const folded = render(createElement(SwarmBoard, { status: sampleStatus, messages: [longMessage] }))
    expectMarkupContainsAll(folded, ['data-folded="true"', 'Show more · 10 lines', 'file-5.ts:1-20']); expect(folded).not.toContain('file-10.ts:1-20')
    const expanded = render(createElement(SwarmBoard, { status: sampleStatus, messages: [longMessage], initialExpandedSeqs: [149] }))
    expect(expanded).not.toContain('data-folded="true"'); expectMarkupContainsAll(expanded, ['Show less', 'file-10.ts:1-20'])

    let toggledSeq = 0
    const view = SwarmBoardView(buildViewProps({
      messages: [longMessage], selectedChannel: '*', expandedSeqs: new Set(), feedbackOpen: false, feedbackDraft: '', postDraft: '', switchingMember: '', modelDrafts: {},
      onToggleExpandMessage: seq => { toggledSeq = seq },
    }))
    walkElements(view).find(el => el.type === 'button' && el.props['aria-label'] === 'Show more of message #149')!.props.onClick!()
    expect(toggledSeq).toBe(149)
  })

  test('Members tab shows compact All/Active/Waiting/Retired filter + search strip only when members.length > 8 (57-member scale)', () => {
    const smallHtml = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, initialTab: 'members' }))
    expectNone(smallHtml, ['aria-label="Filter Immortals members"', 'placeholder="Filter members…"'])
    const mk = (name: string, extra: Partial<SwarmMemberSnapshot>): SwarmMemberSnapshot => ({
      name, role: 'worker', added_by: 'coordinator', model: 'gpt-5.2', model_display_name: 'GPT-5.2', workspace: 'inherit', channels: ['main'], state: 'waiting', killed: false, last_read_seq: 200, ...extra,
    })
    const largeMembers: SwarmMemberSnapshot[] = [
      mk('coordinator', { role: 'coordinator', added_by: undefined, channels: ['*'], last_read_seq: 203 }),
      ...Array.from({ length: 5 }, (_, i) => mk(`dash-read-${i + 1}`, { state: 'working', last_read_seq: 203, current_activity: `Reading dashboard slice ${i + 1}` })),
      ...Array.from({ length: 48 }, (_, i) => mk(`study-${i + 1}`, {})),
      ...Array.from({ length: 3 }, (_, i) => mk(`retired-${i + 1}`, { state: 'killed', killed: true, last_read_seq: 120 })),
    ]
    expect(largeMembers).toHaveLength(57)
    expect(filterSwarmMembers(largeMembers, 'active', '')).toHaveLength(5)
    expect(filterSwarmMembers(largeMembers, 'waiting', '')).toHaveLength(49)
    expect(filterSwarmMembers(largeMembers, 'retired', '')).toHaveLength(3)
    expect(filterSwarmMembers(largeMembers, 'all', 'dash-read-3').map(m => m.name)).toEqual(['dash-read-3'])

    const filtered = render(createElement(SwarmBoard, { status: { ...sampleStatus, head: 203, members: largeMembers }, messages: sampleMessages, initialTab: 'members', initialMemberFilter: 'active', initialMemberQuery: 'dash-read-3' }))
    expectMarkupContainsAll(filtered, ['aria-label="Filter Immortals members"', 'placeholder="Filter members…"', '>All</span>', '>Active</span>', '>Waiting</span>', '>Retired</span>', '>@dash-read-3</button>'])
    expectNone(filtered, ['>@study-1</button>', '>@retired-1</button>'])
  })

  test('blocks.ts converts internal Immortals/Swarm wakeups (live turn_begin, agent/monitor origin, replay_user, stored history) into quiet notice rows instead of user chat bubbles', async () => {
    expect(isInternalSwarmWakeText('Immortals board #194 (@study-1)')).toBe(true)
    expect(isInternalSwarmWakeText('Swarm board #12 (@worker-1)')).toBe(true)
    expect(isInternalSwarmWakeText('Immortals worker error (@study-2)')).toBe(true)
    expect(isInternalSwarmWakeText('Please explain how Immortals works')).toBe(false)
    expect(formatInternalWakeNotice('Immortals board #194 (@study-1)')).toBe('Immortals · #194 from @study-1')
    expect(formatInternalWakeNotice('Immortals worker error (@study-2)')).toBe('Immortals · worker error from @study-2')

    const builder = new BlockBuilder()
    builder.pushUser('Audit the entire repo')
    builder.push('turn_begin', { origin: 'agent', text: 'Immortals board #194 (@study-1)' })
    builder.push('turn_begin', { origin: 'monitor', user_input: 'Monitor stall alert on #195' })
    builder.push('turn_begin', { text: 'Swarm worker error (@worker-9)' })
    builder.push('notification', { category: 'history', type: 'replay_user', body: '✨ Immortals board #196 (@dash-read-3)' })
    const blocks = builder.all()
    expect(blocks.filter(b => b.kind === 'user').map(b => b.kind === 'user' ? b.text : '')).toEqual(['Audit the entire repo'])
    expect(blocks.filter(b => b.kind === 'notice')).toMatchObject([
      { kind: 'notice', error: false, text: 'Immortals · #194 from @study-1' },
      { kind: 'notice', error: false, text: 'Monitor stall alert on #195' },
      { kind: 'notice', error: false, text: 'Immortals · worker error from @worker-9' },
      { kind: 'notice', error: false, text: 'Immortals · #196 from @dash-read-3' },
    ])

    const stored = blocksFromStoredMessages([
      { role: 'user', content: 'Map every subsystem' },
      { role: 'user', origin: 'agent', text: 'Immortals board #194 (@study-1)', content: '[board] the latest message is #194' },
      { role: 'user', text: 'Swarm worker error (@study-2)', content: 'worker failed' },
      { role: 'user', content: '[board] the latest message is #200 (you have read up to #194). New board message #200 from @study-8 in #main addressed @coordinator.' },
      { role: 'assistant', content: 'Incorporated all slices.' },
    ])
    expect(stored.filter(b => b.kind === 'user').map(b => b.kind === 'user' ? b.text : '')).toEqual(['Map every subsystem'])
    expect(stored.filter(b => b.kind === 'notice').map(b => b.kind === 'notice' ? b.text : '')).toEqual(['Immortals · #194 from @study-1', 'Immortals · worker error from @study-2', 'Immortals · #200 from @study-8'])

    const { store, bridge } = await setupConnectedStore()
    bridge.emit('turn_begin', { session_id: 'sess-swarm-1', text: 'Human question' }); bridge.emit('turn_end', { session_id: 'sess-swarm-1' })
    bridge.emit('turn_begin', { session_id: 'sess-swarm-1', origin: 'agent', text: 'Immortals board #194 (@study-1)' })
    bridge.emit('text_part', { session_id: 'sess-swarm-1', text: 'Synthesizing slice #194.' }); bridge.emit('turn_end', { session_id: 'sess-swarm-1' })
    const live = store.getSnapshot().blocks
    expect(live.filter(b => b.kind === 'user').map(b => b.kind === 'user' ? b.text : '')).toEqual(['Human question'])
    expect(live.some(b => b.kind === 'notice' && b.text === 'Immortals · #194 from @study-1')).toBe(true)
  })

  test('Immortals Board auto-follow scroll helpers & floating ↓ Latest pill with unread count and click-to-bottom', () => {
    for (const [m, exp] of [[{ scrollTop: 0, clientHeight: 400, scrollHeight: 320 }, true], [{ scrollTop: 600, clientHeight: 400, scrollHeight: 1000 }, true], [{ scrollTop: 560, clientHeight: 400, scrollHeight: 1000 }, true], [{ scrollTop: 551, clientHeight: 400, scrollHeight: 1000 }, false], [{ scrollTop: 0, clientHeight: 400, scrollHeight: 1000 }, false]] as const) {
      expect(isNearScrollBottom(m)).toBe(exp)
    }
    expect(nextUnseenCount(0, 10, 13, false)).toBe(3); expect(nextUnseenCount(3, 13, 15, false)).toBe(5); expect(nextUnseenCount(5, 15, 15, false)).toBe(5); expect(nextUnseenCount(5, 15, 16, true)).toBe(0)
    expect(render(createElement(SwarmJumpLatestButton, { visible: false, unseenCount: 0, onClick: noop }))).toBe('')

    let jumped = 0
    const pillEl = SwarmJumpLatestButton({ visible: true, unseenCount: 3, onClick: () => { jumped += 1 } })
    expect(pillEl).not.toBeNull()
    const pillHtml = render(pillEl!)
    expectMarkupContainsAll(pillHtml, ['swarm-jump-latest', 'Latest', 'Jump to latest (3 new)', 'swarm-jump-latest__count', '>3<'])
    expect(pillHtml).not.toMatch(/#[0-9a-fA-F]{6}\b/)
    ;(pillEl!.props as { onClick: () => void }).onClick(); expect(jumped).toBe(1)

    const bp = buildViewProps({ channels: [{ name: 'main', topic: '', subscriber_count: 2, archived: false }], counts: { total: sampleStatus.members.length, working: 1, waiting: 1, stopped: 0, killed: 0 }, models: [], selectedChannel: '*', feedbackOpen: false, feedbackDraft: '', postDraft: '', switchingMember: '', modelDrafts: {}, showJumpLatest: false, unseenLatestCount: 0, onJumpToLatest: () => { jumped += 1 } })
    const pinnedHtml = render(createElement(SwarmBoardView, bp))
    expect(pinnedHtml).toContain('swarm-board__feed-stage'); expect(pinnedHtml).not.toContain('swarm-jump-latest')
    const scrolledHtml = render(createElement(SwarmBoardView, { ...bp, showJumpLatest: true, unseenLatestCount: 4 }))
    expectMarkupContainsAll(scrolledHtml, ['swarm-jump-latest', 'Latest', 'Jump to latest (4 new)']); expect(scrolledHtml).not.toMatch(/#[0-9a-fA-F]{6}\b/)
    const inspectedHtml = render(createElement(SwarmBoardView, { ...bp, inspectedMember: sampleInspect.member.name, inspectResult: sampleInspect }))
    expect(inspectedHtml).toContain('swarm-inspector__stage'); expect(inspectedHtml).not.toMatch(/#[0-9a-fA-F]{6}\b/)

    const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
    expectMarkupContainsAll(readFileSync(join(rendererDir, 'atelier.css'), 'utf8'), ['.swarm-board__feed-stage,.swarm-inspector__stage{position:relative', '.swarm-jump-latest{position:absolute;right:16px;bottom:14px', 'border-radius:999px;background:var(--x-popover,var(--x-dialog))'])
    expect(readFileSync(join(rendererDir, 'vibes.css'), 'utf8')).toContain('.swarm-jump-latest{background:var(--x-popover);border:1px solid var(--x-hairline);border-radius:999px')
  })

  test('renders AGY-inspired Immortals Overview, Board, Members, and Graph layouts with SimurghSprite branding and zero hardcoded hex colors', () => {
    const html = render(createElement(SwarmBoard, { status: sampleStatus, messages: sampleMessages, models: MODELS }))
    expect(html).toContain('data-tab="overview"')
    const [ov, bd, mb, gr] = ['>Overview</span>', '>Board</span>', '>Members</span>', '>Graph</span>'].map(s => html.indexOf(s))
    expect(ov).toBeGreaterThan(-1); expect(ov).toBeLessThan(bd!); expect(bd).toBeLessThan(mb!); expect(mb).toBeLessThan(gr!)
    expectMarkupContainsAll(html, [
      'swarm-ov-card--running', '>Running</span>', 'tasks done', '>Threads</h4>', '>The team</h4>', 'swarm-ov-coord',
      'aria-label="Immortals team tiles"', 'swarm-avatar-tile--all', 'swarm-avatar-tile__sleep',
      'aria-label="Search board posts"', 'placeholder="Search board posts"', 'aria-label="Filter board messages"',
      'swarm-msg__arrow', 'swarm-msg__recipients', 'swarm-msg__avatar',
      'aria-label="Search members"', '>Standing by</span><span>', 'RETIRED', 'swarm-member__preview',
      'swarm-pill-composer', 'swarm-pill-composer__send',
    ])
    const idleHtml = render(createElement(SwarmBoard, { status: null, messages: [], models: [] }))
    expectMarkupContainsAll(idleHtml, ['Immortals ready', '/immortals &lt;task&gt;'])
    expectNone(idleHtml, ['<strong>0</strong> active', 'Feedback to narrator…'])
    expectNoChromeHex(html)
  })
})
