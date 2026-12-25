// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { parseSupervisorMessage, type SupervisorConfirmation, type SupervisorMessage } from '../src/client/hubParsers.js'
import { isOpenCard, withRecords } from '../src/client/supervisorRecords.js'
import { needsDecision } from '../src/desktop/renderer/supervisorAction.js'
import { ThreadMessages, VISIBLE_EVENTS, noticeTone, threadItems } from '../src/desktop/renderer/SupervisorThread.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const at = (m: number) => `2026-11-05T10:${String(m).padStart(2, '0')}:00.000Z`
const system = (id: string, text: string, m = 0): SupervisorMessage => ({ id, role: 'system', text, at: at(m), source: 'text' })
const user = (id: string, text: string, m = 0): SupervisorMessage => ({ id, role: 'user', text, at: at(m), source: 'text', author: 'Erfan' })
const xerxes = (id: string, text: string, m = 0): SupervisorMessage => ({ id, role: 'xerxes', text, at: at(m), source: 'text' })
const card = (id: string, patch: Partial<SupervisorConfirmation> = {}): SupervisorConfirmation => ({ id, tool: 'task.steer', summary: 'Steer it', targets: [], state: 'confirmed', auto: true, createdAt: at(2), ...patch })
const render = (messages: readonly SupervisorMessage[], records?: readonly SupervisorConfirmation[]) =>
  renderToStaticMarkup(createElement(ThreadMessages, { messages, now: Date.parse(at(59)), label: 'Conversation', ...(records ? { records } : {}) })).replaceAll('<!-- -->', '')

test('notice tones: a stop or failure is an error, attention is amber, Autopilot is its own tone', () => {
  expect(noticeTone('XERXES stopped: it could not reach its model')).toBe('error')
  expect(noticeTone('Needs attention (goal blocked): EasyDeL')).toBe('attention')
  expect(noticeTone('Autopilot: woke for a check-in in “EasyDeL”.')).toBe('autopilot')
  expect(noticeTone('Approved a permission request')).toBe('info')
})

test('a run of notices is one events item; identical neighbours merge with a count and the latest time', () => {
  const items = threadItems([system('a', 'Autopilot: woke for a blocked goal.', 1), system('b', 'Autopilot: woke for a blocked goal.', 2), system('c', 'Needs attention (goal blocked): X', 3), user('u', 'status?', 4), system('d', 'XERXES stopped: it could not reach its model', 5)])
  expect(items.map(i => i.kind)).toEqual(['events', 'message', 'events'])
  if (items[0]?.kind !== 'events') throw new Error('expected events')
  expect(items[0].lines).toHaveLength(2)
  expect(items[0].lines[0]).toMatchObject({ count: 2, at: at(2), tone: 'autopilot' })
  expect(items[0].lines[1]).toMatchObject({ count: 1, tone: 'attention' })
  const split = threadItems([system('a', 'same'), system('b', 'other'), system('c', 'same')])
  expect(split[0]?.kind === 'events' ? split[0].lines.map(l => l.count) : []).toEqual([1, 1, 1])
})

test('rendered: events are one-line rows, repeats show ×N, an error row is marked, messages keep their roles', () => {
  const html = render([system('a', 'Autopilot: woke for a check-in.', 1), system('b', 'Autopilot: woke for a check-in.', 2), user('u', 'man what is the status', 3), xerxes('x', '**All good**', 4), system('d', 'XERXES stopped: it could not reach its model', 5)])
  expectMarkupContainsAll(html, ['class="xevent" data-tone="autopilot"', 'aria-label="2 times">×2<', 'class="xevent" data-tone="error"', 'class="supervisor__message supervisor__message--user"', 'Erfan · ', '<strong>All good</strong>', 'data-brand-provider="xerxes"', 'src="./logo-128.png"', 'aria-label="Copy reply"'])
  expect(html).not.toContain('supervisor__notice'); expect(html).not.toContain('>Notice')
})

test('a long run of notices folds its older lines behind "N earlier events"', () => {
  const messages = Array.from({ length: VISIBLE_EVENTS + 4 }, (_, i) => system(`n${i}`, `event ${i}`, i))
  const html = render(messages)
  expect(html).toContain('<details class="xevents__more"><summary>4 earlier events</summary>')
  expect(html.match(/class="xevent"/g)).toHaveLength(VISIBLE_EVENTS)
  expect(render(messages.slice(0, VISIBLE_EVENTS + 1))).not.toContain('xevents__more')
})

test('notice text from the Hub is rendered as text, never HTML', () => {
  const html = render([system('a', '<img src=x onerror=alert(1)>')])
  expect(html).not.toContain('<img'); expect(html).toContain('&lt;img src=x onerror=alert(1)&gt;')
})

test('nothing renders for an empty thread', () => { expect(render([])).toBe('') })

test('only pending or confirming cards stay cards; every settled one is a record', () => {
  expect(isOpenCard(card('a', { state: 'pending' }))).toBe(true)
  expect(isOpenCard(card('a', { state: 'confirming' }))).toBe(true)
  for (const state of ['confirmed', 'cancelled', 'expired', 'failed'] as const) expect(isOpenCard(card('a', { state }))).toBe(false)
})

test('Autopilot actions never count as waiting for the owner, even while they run', () => {
  for (const state of ['pending', 'confirming'] as const) {
    expect(needsDecision(card('a', { state }))).toBe(false)
    expect(needsDecision(card('a', { state, auto: false }))).toBe(true)
  }
  expect(needsDecision(card('a', { state: 'confirmed', auto: false }))).toBe(false)
})

test('a settled card is placed in the timeline at its own time, never piled under newer replies', () => {
  const messages = [user('u1', 'first', 1), xerxes('x1', 'answer one', 3), user('u2', 'second', 5), xerxes('x2', 'answer two', 7)]
  const merged = withRecords(messages, [card('c1', { createdAt: at(2) }), card('c2', { createdAt: at(6), state: 'failed', message: 'not found' })])
  expect(merged.map(m => m.id)).toEqual(['u1', 'card:c1', 'x1', 'u2', 'card:c2', 'x2'])
  expect(merged[1]!.text).toBe('XERXES did: task.steer: Steer it')
  expect(merged[4]!.text).toBe('XERXES failed: task.steer: Steer it (not found)')
  const { createdAt: _missing, ...undated } = card('c3')
  for (const list of [messages, [...messages, user('u3', 'new question', 8)]]) {
    expect(withRecords(list, [undated]).map(m => m.id)).toEqual(['card:c3', ...list.map(m => m.id)])
  }
  const linked = { ...system('notice', 'Autopilot did: Steer it', 2), causalMessageId: 'c3' }
  expect(withRecords([messages[0]!, linked, ...messages.slice(1)], [undated]).map(m => m.id)).toEqual(['u1', 'card:c3', 'x1', 'u2', 'x2'])
})

test('action rows keep distinct targets and details even for identical clipped summaries', () => {
  const records = ['repo one', 'repo two'].map((target, i) => card(String(i), { auto: false, state: 'confirmed', tool: 'workspace.run', summary: 'Run workspace script: git status', targets: [target], createdAt: at(i + 1) }))
  const html = render([], records)
  expect(html).toContain('<details class="xevents__history"><summary>')
  expect(html.slice(0, html.indexOf('</summary>'))).toContain('2 scripts approved')
  expect(html.slice(0, html.indexOf('</summary>'))).not.toContain('git status')
  expectMarkupContainsAll(html, ['Script approved', 'repo one', 'repo two', '<code>git status</code>', 'dateTime='])
  expect(html.match(/class="xevent__record"/g)).toHaveLength(2)
  expect(html).not.toContain('workspace.run:')
})

test('rendered: records are quiet event lines, and a failed one is marked as an error', () => {
  const html = render([user('u1', 'kill it', 1), xerxes('x1', 'Done.', 4)], [card('c1', { createdAt: at(2) }), card('c2', { createdAt: at(3), state: 'failed' })])
  expectMarkupContainsAll(html, ['class="xevent" data-tone="autopilot"', 'class="xevent" data-tone="error"'])
  expect(html).not.toContain('action-card')
  expect(html.indexOf('data-tone="error"')).toBeGreaterThan(html.indexOf('</details>'))
  expect(html).toContain('Task update sent automatically')
  expect(html.indexOf('Task update sent automatically')).toBeLessThan(html.indexOf('Done.'))
})

test('one compact blocked script replaces both the shared receipt and its action, including on older hosts', () => {
  const summary = 'Run workspace script: echo "release"…', message = 'Workspace script blocked: package publishing is blocked; use Tier-D propose_risky_action'
  const record = card('c1', { tool: 'workspace.run', state: 'failed', summary, message, targets: ['Xerxes-Agents'] })
  const receipt = system('notice', `Autopilot needs you: this was not done: ${summary} ${message}`, 2)
  for (const notice of [receipt, { ...receipt, causalMessageId: 'c1' }]) {
    const html = render([notice, user('u', 'status', 3)], [record])
    expect(html.match(/class="xevent__issue"/g)).toHaveLength(1)
    expect(html).not.toContain('Autopilot needs you')
    const [closed, details] = html.split('</summary>')
    expect(closed).toContain('Script blocked')
    expect(closed).not.toMatch(/echo|Tier-D/)
    expect(details).toMatch(/Xerxes-Agents.*echo.*Shortened preview.*propose_risky_action.*status/s)
  }
  const unrelated = { ...receipt, causalMessageId: 'different' }
  expect(withRecords([unrelated, receipt, { ...receipt, id: 'later', at: at(8) }], [record]).map(m => m.id)).toEqual(['notice', 'card:c1', 'later'])
  const expiredSnapshot = render([receipt])
  expect(expiredSnapshot.split('</summary>')[0]).toContain('Script blocked')
  expect(expiredSnapshot.split('</summary>')[0]).not.toContain('echo')
  expect(expiredSnapshot).toContain('propose_risky_action')
})

test('matched receipts keep their order and never obscure unrelated warnings, user text or unknown outcomes', () => {
  const ok = card('a', { confirmedBy: 'You' }), fail = card('b', { state: 'failed', message: 'Connection lost' })
  const text = 'Autopilot did: Steer it (on behalf of You)'
  const rows = [
    system('sent', text, 2), { ...system('other', 'Autopilot needs you: check permissions', 3), causalMessageId: 'b' },
    user('prompt', text, 4), { ...system('outcome', 'Autopilot needs you: the outcome is unknown: Steer it Connection lost', 4), causalMessageId: 'b' },
  ]
  expect(withRecords(rows, [ok, fail]).map(m => m.id)).toEqual(['card:a', 'other', 'prompt', 'card:b'])
  const html = render(rows, [ok, fail])
  expect(html.match(/Autopilot did:/g)).toHaveLength(1)
  expect(html).toMatch(/check permissions.*data-turn-anchor="prompt".*outcome unknown.*Connection lost/s)
  expect(html).not.toContain('Task update failed')
})

test('successful work after a stop stays after it and old timeout notices do not suggest an infinite wait', () => {
  const text = 'XERXES stopped: it could not reach its model (the model opus on profile p did not answer within Infinity seconds; raise XERXES_HUB_MODEL_TIMEOUT_MS or choose a faster model)'
  const stopped = parseSupervisorMessage(system('stop', text, 2))!
  expect(parseSupervisorMessage(user('u', text, 1))?.text).toBe(text)
  const html = render([stopped], [card('before', { createdAt: at(1), summary: 'First action' }), card('after', { createdAt: at(3), summary: 'Later action' })])
  expect(html).toMatch(/First action.*Model timed out.*Later action/s)
  expect(html).not.toMatch(/Infinity|XERXES_HUB_MODEL_TIMEOUT_MS/)
})
