// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { reduceHub } from '../../client/hubStore.js'
import type { PendingInteraction } from '../../client/sessionFold.js'
import type { AgentRow } from '../../client/taskTypes.js'
import { AgentsPanel, TodoCard, agentsButtonLabel } from '../components/Agents.js'
import { BlockList } from '../components/BlockList.js'
import { remainingAfterSend, withTranscript } from '../components/Composer.js'
import { diffCounts, diffLines, diffRows } from '../components/diffLines.js'
import { keyboardInset, trackKeyboardInset } from '../components/keyboardInset.js'
import { Markdown } from '../components/Markdown.js'
import { ModelChooser } from '../components/ModelChooser.js'
import { RequestCard } from '../components/RequestCard.js'
import { rememberInboxFilter, rememberedInboxFilter } from '../components/Tasks.js'
import { JumpToLatest } from '../components/TaskTranscript.js'
import { ToolRow } from '../components/ToolRow.js'
import { agentStatus, formatDuration, optionLabel, outputPreview, toolTarget } from '../components/toolView.js'
import { ConfirmationCard, supervisorAuthor } from '../components/XerxesTab.js'
import { ServicesProvider } from '../context.js'
import { createTranscriptScroll } from '../transcriptScroll.js'
import { reconnectOf } from '../viewModel.js'
import { liveState, stubController, summary, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'

const noop = (): void => {}
const has = (h: string, xs: readonly string[]) => { for (const x of xs) expect(h).toContain(x) }
const lacks = (h: string, xs: readonly string[]) => { for (const x of xs) expect(h).not.toContain(x) }
const pr = (s: Parameters<typeof render>[0], p: string, e?: Parameters<typeof render>[2]) => plain(render(s, p, e))

describe('tool rows', () => {
  it('shows the verb, the exact command, state, duration and the output inside', () => {
    has(renderEl(<ToolRow tool={{ name: 'exec_command', summary: 'bun test', state: 'done', args: 'bun test --timeout 15000 xerxes/test/a.test.ts', output: '3 pass\n0 fail', durationMs: 4200 }} />),
      ['<span class="tool-verb">Ran</span>', '<code class="tool-target">bun test --timeout 15000 xerxes/test/a.test.ts</code>', 'aria-label="Command">bun test --timeout 15000 xerxes/test/a.test.ts</pre>', 'aria-label="Output">3 pass\n0 fail</pre>', '4.2s', 'aria-label="done"'])
  })
  it('marks running and failed calls, and shows JSON args for non-shell tools', () => {
    has(renderEl(<ToolRow tool={{ name: 'GrepTool', summary: 'parseFrame', state: 'working', args: '{\n  "pattern": "parseFrame"\n}' }} />), ['>Searching<', 'class="tool-spin"', 'aria-label="Arguments"', '"pattern": "parseFrame"'])
    has(renderEl(<ToolRow tool={{ name: 'exec_command', summary: 'false', state: 'error', output: 'exit 1' }} />), ['data-state="error"', '>failed<'])
  })
  it('collapses output beyond 20 lines behind "Show all"', () => {
    const long = Array.from({ length: 45 }, (_, i) => `line ${i + 1}`).join('\n')
    const html = renderEl(<ToolRow tool={{ name: 'exec_command', summary: 'x', state: 'done', output: long }} />)
    has(html, ['line 20</pre>', 'Show all 45 lines']); expect(html).not.toContain('line 21'); expect(outputPreview(long, true).clipped).toBe(false)
  })
  it('renders an edit as a unified diff with + and - markers instead of its raw args', () => {
    const html = renderEl(<ToolRow tool={{ name: 'FileEditTool', summary: 'a.ts', state: 'done', args: '{"old_string":"x"}', diff: { path: 'src/a.ts', before: 'one\ntwo\nthree', after: 'one\nTWO\nthree' } }} />)
    has(html, ['<code class="tool-target">src/a.ts</code>', '>Edited<', '<span class="diff-line diff-del"><span class="diff-mark">-</span>two</span>', '<span class="diff-line diff-add"><span class="diff-mark">+</span>TWO</span>', '+1 −1']); expect(html).not.toContain('old_string')
  })
  it('formats durations and picks the target', () => {
    expect([formatDuration(350), formatDuration(38_000), formatDuration(125_000), formatDuration(undefined)]).toEqual(['350ms', '38s', '2m 05s', ''])
    expect(toolTarget({ name: 'ReadFile', summary: 'src/x.ts', state: 'done' })).toBe('src/x.ts')
  })
})

describe('line diff', () => {
  it('keeps context around changes and folds long unchanged runs into a gap', () => {
    const before = Array.from({ length: 30 }, (_, i) => `l${i}`).join('\n'), ops = diffLines(before, before.replace('l15', 'changed')), rows = diffRows(ops)
    expect([diffCounts(ops), rows[0], rows.at(-1), rows.filter(r => r.kind === 'same').length]).toEqual([{ added: 1, removed: 1 }, { kind: 'gap', count: 12 }, { kind: 'gap', count: 11 }, 6])
  })
  it('treats a whole-file write (empty before) as all additions', () => { expect(diffCounts(diffLines('', 'a\nb'))).toEqual({ added: 2, removed: 0 }) })
})

describe('todo list card', () => {
  it('shows each item with its checkbox state and the done count', () => {
    has(renderEl(<TodoCard todos={[{ content: 'Read the code', status: 'completed' }, { content: 'Fix the bug', status: 'in_progress' }, { content: 'Run tests', status: 'pending' }]} />),
      ['1 of 3 done', 'class="todo todo-completed"', 'aria-label="in progress"', 'aria-label="not started"'])
    expect(renderEl(<TodoCard todos={[]} />)).toBe('')
  })
})

describe('agents panel', () => {
  const rows: AgentRow[] = [
    { id: 'a1', name: 'reviewer', title: 'Review the diff', status: 'running', toolCalls: 4, model: 'opus', updatedAt: '2026-10-21T11:58:00Z' },
    { id: 'a2', name: 'tester', title: 'Run tests', status: 'failed', error: 'tests failed' },
  ]
  const base = { now: Date.parse('2026-10-21T12:00:00Z'), onOpen: noop, onBack: noop, onRetryList: noop, onRetryDetail: noop }
  const idleDetail = { phase: 'idle' as const, steps: [], truncated: false }
  const panel = (agents: Parameters<typeof AgentsPanel>[0]['agents'], detail: Parameters<typeof AgentsPanel>[0]['detail'] = idleDetail) => renderEl(<AgentsPanel {...base} agents={agents} detail={detail} />)

  it('lists agents with title, status, tool count and update time', () => {
    has(panel({ phase: 'ready', rows }), ['Review the diff', '>Running<', '4 tool calls · opus · updated 2m ago', '>Failed<', 'tests failed'])
    expect([agentsButtonLabel(rows, undefined), agentsButtonLabel([], { total: 3, active: 0 }), agentsButtonLabel([], undefined)]).toEqual(['2 agents · 1 running', '3 agents', undefined])
  })
  it('shows loading, empty and error-with-retry states', () => {
    expect(panel({ phase: 'loading', rows: [] })).toContain('Loading agents…')
    expect(panel({ phase: 'ready', rows: [] })).toContain('has not started any agents')
    has(panel({ phase: 'error', rows: [], error: 'not_found' }), ['Could not load the agents: not_found', '>Try again<'])
  })
  it("renders one agent's steps with the same tool rows as the transcript", () => {
    has(panel({ phase: 'ready', rows }, { phase: 'ready', agentId: 'a1', agent: rows[0]!, truncated: true, steps: [{ kind: 'thinking', text: 'look at files' }, { kind: 'tool', name: 'exec_command', args: 'git diff --stat', output: '2 files changed', state: 'done' }, { kind: 'text', text: 'Looks **good**' }, { kind: 'notice', text: 'cancelled', state: 'error' }] }),
      ['‹ All agents', '<code class="tool-target">git diff --stat</code>', '2 files changed', '<strong>good</strong>', 'Showing the latest steps only.', 'block-notice is-error'])
    has(panel({ phase: 'ready', rows }, { phase: 'error', agentId: 'a2', steps: [], truncated: false, error: 'offline' }), ['Could not load this agent: offline', '>Try again<'])
  })
  it('maps daemon status strings to a tone', () => {
    expect(agentStatus('queued')).toMatchObject({ label: 'Queued', active: true })
    expect(agentStatus('completed')).toMatchObject({ tone: 'done', active: false }); expect(agentStatus('interrupted')).toMatchObject({ tone: 'problem' })
  })
})

describe('inline questions and permissions', () => {
  const permission: PendingInteraction = { id: 'p1', kind: 'permission', toolName: 'exec_command', title: 'Run this command?', description: 'Deletes the build', command: 'rm -rf build', inputs: [['cwd', '/proj']], detailsHidden: false, questions: [] }
  const question: PendingInteraction = { id: 'q1', kind: 'question', toolName: 'question', title: 'Xerxes has a question', description: '', inputs: [], detailsHidden: false, questions: [{ id: 'a', question: 'Which approach?', options: ['Patch the script, then the tests (Recommended)', 'Rewrite it'], allowFreeForm: true }, { id: 'b', question: 'Ship today?', options: ['Yes', 'No'], allowFreeForm: false }] }
  const card = (item: PendingInteraction, p: Partial<Parameters<typeof RequestCard>[0]> = {}) => renderEl(<RequestCard item={item} canRespond inTask onDecide={noop} onAnswer={noop} onRevise={noop} {...p} />)

  it('puts the command, Allow once and Deny on the card, and keeps the session-wide choice behind More choices', () => {
    const html = card(permission)
    has(html, ['aria-label="Command">rm -rf build</pre>', 'Deletes the build', '>Allow once<', '>Deny<', 'aria-label="More choices"']); lacks(html, ['Allow for session'])
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>Allow once</)
  })
  it('offers only Deny when the details are missing (no blind Allow)', () => {
    const html = card({ ...permission, command: undefined as unknown as string, inputs: [], detailsHidden: true })
    lacks(html, ['Allow once', 'aria-label="More choices"']); has(html, ['>Deny<', 'you can’t approve it here'])
  })
  it('shows every question with tappable options, the recommended one tagged, free text and one Send', () => {
    const html = card(question)
    has(html, ['Which approach?', 'Ship today?', 'Patch the script, then the tests<span class="option-note">Recommended</span>', '2 of 2 still need an answer'])
    expect(html).not.toContain('(Recommended)'); expect(html.match(/<input type="text"/g)).toHaveLength(1)
    expect(html).toMatch(/<button type="submit" class="btn btn-primary" disabled="">Send answers/); expect(optionLabel('Plain')).toEqual({ label: 'Plain', recommended: false })
  })
  it('disables answering with a reason when the person cannot respond, and says when a decision failed', () => {
    const html = card(permission, { canRespond: false, disabledReason: 'Decisions need a live connection to this workspace.', decision: { phase: 'failed', decision: 'once', message: 'busy' } })
    has(html, ['Decisions need a live connection to this workspace.', 'Not applied: busy']); expect(html).toMatch(/<button[^>]*disabled[^>]*>Allow once</)
  })
  it('says a question without its text cannot be answered here instead of showing nothing', () => {
    expect(card({ ...question, questions: [] })).toContain('was not sent to this phone')
  })
})

describe('scroll follow and jump pill', () => {
  it('renders the pill only while scrolled away, naming what is waiting', () => {
    expect(renderEl(<JumpToLatest visible={false} onJump={noop} />)).toBe('')
    expect(renderEl(<JumpToLatest visible waiting={2} onJump={noop} />)).toContain('2 waiting for you · Jump to latest')
  })
  it('reports pinned state and jumps back to the bottom, then follows again', () => {
    let y = 0, height = 2000
    const scroll = createTranscriptScroll({ y: () => y, height: () => height, viewport: () => 500, top: () => -y, blocks: () => [], scrollTo: v => { y = v } })
    scroll.changed(); expect(scroll.pinned()).toBe(true); y = 600; scroll.moved(); expect(scroll.pinned()).toBe(false)
    height = 2600; scroll.changed(); expect(y).toBe(600); scroll.toBottom(); expect([y, scroll.pinned()]).toEqual([2100, true]); height = 3000; scroll.changed(); expect(y).toBe(2500)
  })
})

describe('keyboard inset', () => {
  it('is the part of the layout viewport the keyboard covers', () => {
    expect([keyboardInset(800, { height: 500, offsetTop: 0 }), keyboardInset(800, { height: 800, offsetTop: 0 }), keyboardInset(800, null)]).toEqual([300, 0, 0])
  })
  it('writes --keyboard-inset, --visual-height, and data-keyboard on resize and cleans up on detach', () => {
    const ls = new Map<string, () => void>(), props = new Map<string, string>(), attrs = new Map<string, string>()
    const vp = { height: 800, offsetTop: 0, addEventListener: (t: string, fn: () => void) => { ls.set(t, fn) }, removeEventListener: (t: string) => { ls.delete(t) } }
    const root = { style: { setProperty: (k: string, v: string) => { props.set(k, v) }, removeProperty: (k: string) => { props.delete(k); return '' } }, setAttribute: (k: string, v: string) => { attrs.set(k, v) }, removeAttribute: (k: string) => { attrs.delete(k) } }
    const detach = trackKeyboardInset({ innerHeight: 800, visualViewport: vp as never }, root as never)
    expect([props.get('--keyboard-inset'), props.get('--visual-height'), attrs.has('data-keyboard')]).toEqual(['0px', '800px', false])
    vp.height = 460; ls.get('resize')!()
    expect([props.get('--keyboard-inset'), props.get('--visual-height'), attrs.get('data-keyboard')]).toEqual(['340px', '460px', 'open'])
    detach(); expect([ls.size, props.has('--keyboard-inset'), props.has('--visual-height'), attrs.has('data-keyboard')]).toEqual([0, false, false, false])
  })
  it('notices a keyboard that shrinks the page together with the visible area, but not a rotation', () => {
    const ls = new Map<string, () => void>(), props = new Map<string, string>(), attrs = new Map<string, string>()
    const vp = { height: 800, offsetTop: 0, addEventListener: (t: string, fn: () => void) => { ls.set(t, fn) }, removeEventListener: (t: string) => { ls.delete(t) } }
    const root = { style: { setProperty: (k: string, v: string) => { props.set(k, v) }, removeProperty: (k: string) => { props.delete(k); return '' } }, setAttribute: (k: string, v: string) => { attrs.set(k, v) }, removeAttribute: (k: string) => { attrs.delete(k) } }
    const host = { innerWidth: 390, innerHeight: 800, visualViewport: vp as never }
    const resize = (width: number, height: number) => { host.innerWidth = width; host.innerHeight = vp.height = height; ls.get('resize')!(); return [props.get('--keyboard-inset'), attrs.get('data-keyboard')] }
    const detach = trackKeyboardInset(host, root as never)
    expect([resize(390, 460), resize(390, 800), resize(800, 390), resize(390, 800)]).toEqual([['0px', 'open'], ['0px', undefined], ['0px', undefined], ['0px', undefined]])
    detach()
  })
})

describe('composer send and voice helpers', () => {
  it('keeps text typed while a send was in flight (UI-02)', () => {
    expect([remainingAfterSend('fix it', 'fix it'), remainingAfterSend('fix it and more', 'fix it'), remainingAfterSend('rewritten', 'fix it')]).toEqual(['', 'and more', 'rewritten'])
  })
  it('appends a transcript to the latest text (UI-10)', () => { expect([withTranscript('', 'hello'), withTranscript('typed', 'spoken')]).toEqual(['hello', 'typed spoken']) })
})

describe('markdown fixes', () => {
  const html = (text: string): string => renderEl(<Markdown text={text} />)
  it('leaves globs and paths alone but still renders emphasis (UI-11)', () => {
    const g = html('match src/**/*.ts and a*b*c files'); expect(g).not.toContain('<em>'); expect(g).toContain('src/**/*.ts')
    has(html('this is *important* and **bold**'), ['<em>important</em>', '<strong>bold</strong>'])
  })
  it('opens a fence whose info string has spaces, and closes only with a matching marker (UI-12)', () => {
    has(html('```ts title="a b"\nconst x = 1\n```\n\nafter'), ['<pre class="md-code" data-lang="ts"><code>const x = 1</code></pre>', '<p>after</p>'])
    expect(html('````\n```\ninner\n````\nafter')).toContain('<code>```\ninner</code>')
    has(html('````carousel\nFirst **slide**\n<!-- slide -->\n```ts\nconst x = 1\n```\n````'), ['class="md-carousel"', 'Slide 1 of 2', '<strong>slide</strong>', 'Slide 2 of 2', 'data-lang="ts"'])
  })
})

describe('Xerxes tab rows and cards', () => {
  it('labels Hub notices as Autopilot / Watch / Notice, never "You" (XT-4)', () => {
    expect([supervisorAuthor({ role: 'system', text: 'Autopilot did: steer' }), supervisorAuthor({ role: 'system', text: 'Watch: woke for loop' }), supervisorAuthor({ role: 'system', text: 'Approved a permission request' }), supervisorAuthor({ role: 'user', text: 'hi' }), supervisorAuthor({ role: 'user', text: 'hi', author: 'Ann' })]).toEqual(['Autopilot', 'Watch', 'Notice', 'You', 'Ann'])
  })
  it('says an auto card is still running instead of "Done automatically" (XT-9)', () => {
    const running = renderEl(<ConfirmationCard item={{ id: 'a', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'confirming', auto: true, confirmedBy: 'Ann' }} canAct onRespond={noop} />)
    has(running, ['Xerxes is doing: task.stop', 'Working…']); expect(running).not.toContain('Done automatically')
  })
  it('keeps a Try again button only on a card whose answer failed to send (XT-7 UI half)', () => {
    const failed = { id: 'c', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'failed' as const, message: 'Hub busy' }
    has(renderEl(<ConfirmationCard item={{ ...failed, failedDecision: 'confirm' }} canAct onRespond={noop} />), ['Hub busy', '>Try again<'])
    const settled = renderEl(<ConfirmationCard item={failed} canAct onRespond={noop} />)
    has(settled, ['Hub busy']); expect(settled).not.toContain('>Try again<')
  })
})

describe('inbox filter memory and model chooser errors', () => {
  it('keeps the Inbox filter per app across screen changes (UI-14)', () => {
    const owner = {}; expect(rememberedInboxFilter(owner)).toEqual({ status: 'all' })
    rememberInboxFilter(owner, { status: 'failed', workspaceId: 'w1' })
    expect([rememberedInboxFilter(owner), rememberedInboxFilter({})]).toEqual([{ status: 'failed', workspaceId: 'w1' }, { status: 'all' }])
  })
  it('shows the machine-list error with Try again instead of an empty picker (XT-11)', () => {
    const state = { ...withSupervisorConfig(liveState(), { phase: 'ready', status: 'unconfigured', canEdit: true }), machines: { phase: 'error' as const, list: [], error: 'Hub unavailable' } }
    const html = renderEl(<ServicesProvider services={makeServices(state, '/xerxes')}><ModelChooser /></ServicesProvider>)
    has(html, ['Could not load the machines: Hub unavailable', '>Try again<']); expect(html).not.toContain('<select')
  })
  it('offers Retry in the banner only while the link is down (C1 UI half)', () => {
    const controller = stubController({ resync: async () => {} })
    expect(pr({ ...liveState(), connection: { state: 'reconnecting', attempt: 2 } }, '/', { controller })).toContain('>Retry<')
    expect(pr(liveState(), '/', { controller })).not.toContain('>Retry<')
  })
})

describe('connection retry', () => {
  it('uses reconnectNow when present, else resync, else offers nothing', () => {
    const calls: string[] = []; reconnectOf({ reconnectNow: () => calls.push('now') })?.(); reconnectOf({ resync: async () => { calls.push('resync') } })?.()
    expect(calls).toEqual(['now', 'resync']); expect(reconnectOf({})).toBeUndefined()
  })
})

describe('user chat images and external ACP reconnect bar', () => {
  const pngUrl = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
  it('renders visible image thumbnails for user blocks carrying imageUrls and counts only omitted images', () => {
    has(renderEl(<BlockList prefix="t" blocks={[{ kind: 'user', id: 'u1', text: 'Here are the screenshots', images: 2, imageUrls: [pngUrl], steer: false }]} />),
      ['class="block-images"', `<img src="${pngUrl}" alt="Attached image 1" loading="lazy"/>`, 'Here are the screenshots', '1 image attached'])
  })
  it('shows a Reconnect Antigravity bar in TaskTab only when the external ACP binding is disconnected', () => {
    const base = reduceHub(liveState([summary({ id: 's1' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' }), sel = base.selected!
    const controller = stubController({ reconnectAcp: async () => ({ ok: true }) })
    const acp = (connected: boolean) => pr({ ...base, selected: { ...sel, tail: { ...sel.tail, acp: { agentId: 'antigravity', name: 'Antigravity', connected } } } }, `/w/${sel.workspaceId}/s/${sel.sessionId}`, { controller })
    has(acp(false), ['Antigravity is disconnected', '>Reconnect Antigravity<']); lacks(acp(true), ['Antigravity is disconnected', '>Reconnect Antigravity<'])
  })
})
