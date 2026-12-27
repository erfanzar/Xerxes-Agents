// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { readSentToCloud, sentSummary, sentToCloud } from '../src/client/sentToCloud.js'
import { sessionHistoryActions } from '../src/daemon/historyPage.js'
import { foldAgentEvent } from '../src/desktop/renderer/agentEvents.js'
import { syncAgentMembers } from '../src/desktop/renderer/agentMembers.js'
import { SentToCloud } from '../src/desktop/renderer/SentToCloud.js'
import type { AgentMember, SessionRow } from '../src/desktop/renderer/types.js'

const note = (id: string, bytes: number, all?: number): string => `[Reply of local agent ${id}, which read private data: ${all === undefined ? `${bytes} bytes go to the cloud model.` : `the first ${bytes} of ${all} bytes go to the cloud model; the rest stays on this machine.`}]`
const tool = (content: unknown) => ({ role: 'tool', content: typeof content === 'string' ? content : JSON.stringify(content) })

test('what a local agent told the cloud model is found word for word, once, whichever way it was read', () => {
  const answer = 'People: 9\nTotal pay in March: $77,822.22', sent = sentToCloud([
    { role: 'user', content: 'Total the salaries.' },
    tool({ status: 'started', agents: [{ id: 'subagent_1', title: 'Total the salaries', last_input: note('subagent_9', 3) + '\nNot sent.' }] }),
    tool({ agents: [{ id: 'subagent_1', title: 'Total the salaries', last_output: `${note('subagent_1', 41)}\n${answer}`, summary: `${note('subagent_1', 9)}\nPeople: 9` }] }),
    tool(`${note('subagent_1', 41)}\n${answer}`),
    tool('Nothing private here.'),
  ])
  expect(sent).toEqual([{ title: 'Total the salaries', text: answer, bytes: 41, kept: 0, file: false }])
  expect(sentSummary(sent)).toBe('The cloud model got one short answer, 40 characters, from your private files')
})

test('an answer cut short says that the rest stayed here, and two answers in one result stay apart', () => {
  const sent = sentToCloud([tool(`${note('a', 6, 90)}\nTotals\n\n${note('b', 4)}\nDone`)])
  expect(sent.map(s => [s.text, s.kept])).toEqual([['Totals', 84], ['Done', 0]])
  const html = renderToStaticMarkup(createElement(SentToCloud, { sent }))
  for (const part of ['The cloud model got 2 short answers, 10 characters, from your private files', '<pre>Totals</pre>', '<pre>Done</pre>', 'The rest of this answer stayed on']) expect(html).toContain(part)
  expect(html).not.toContain('Reply of local agent')
})

test('a file the person let the cloud model read is named once it was read', () => {
  const allowed = tool({ agents: [{ id: 'x', title: 'Read the lease', status: 'cancelled', error: 'The person did not want to wait and lets you read "Private/Lease 2026.pdf", "Private/Notes.md" yourself this once.' }] })
  const call = (id: string, path: string) => ({ role: 'assistant', content: '', tool_calls: [{ id, type: 'function', function: { name: 'ReadFile', arguments: { file_path: path } } }] })
  // Allowed is not read: only a file it then really opened counts.
  expect(sentToCloud([allowed])).toEqual([])
  const sent = sentToCloud([allowed, call('r1', 'Private/Lease 2026.pdf'), { role: 'tool', tool_call_id: 'r1', content: 'Rent: 900' },
    call('r2', 'Private/Notes.md'), { role: 'tool', tool_call_id: 'r2', content: 'Tool execution failed: Function ReadFile: no such file' }])
  expect(sent).toEqual([{ title: 'Lease 2026.pdf', text: '', bytes: 0, kept: 0, file: true }])
  expect(renderToStaticMarkup(createElement(SentToCloud, { sent }))).toContain('You let the cloud model read Lease 2026.pdf')
})

test('nothing is said where no private file was used, and an unreadable entry is left out', () => {
  expect(sentToCloud([tool('ok'), { role: 'assistant', content: note('a', 3) + '\nabc' }])).toEqual([])
  expect(readSentToCloud([{ title: 1 }, { title: 'A', text: 'b', bytes: -2, kept: 'x' }, null])).toEqual([{ title: 'A', text: 'b', bytes: 0, kept: 0, file: false }])
  expect(readSentToCloud('no')).toEqual([])
})

test('a reopened chat shows it under the reply it belongs to', () => {
  const done = (id: string) => ({ role: 'assistant', content: 'Done.', turn_outcome: { version: 1, reason: 'completed', turn_id: id } })
  const actions = sessionHistoryActions({ messages: [
    { role: 'user', content: 'Total them' }, { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'AwaitAgents', arguments: {} } }] },
    { ...tool(`${note('a', 4)}\nNine`), tool_call_id: 'c1' }, done('a1b2c3d4'), { role: 'user', content: 'Thanks' }, done('a1b2c3d5'),
  ], toolExecutions: [], thinkingContent: [], metadata: {} } as never)
  const shown = actions.filter(a => a.messages[0]!.sent_to_cloud !== undefined)
  expect(shown.map(a => a.id)).toEqual(['3:sent'])
  expect(shown[0]!.messages[0]!.sent_to_cloud).toEqual([{ title: '', text: 'Nine', bytes: 4, kept: 0, file: false }])
})

test('the agents card keeps the first line of the answer, not only the note above it', () => {
  let fleet: readonly SessionRow[] = []
  fleet = foldAgentEvent(fleet, { agent_id: 's1', title: 'Total', summary: `${note('s1', 20)}\nPeople: 9\nmore`, event: { type: 'turn_end', payload: { status: 'completed' } } })
  const members = new Map<string, AgentMember>([['s1', { key: 's1', runtimeId: 's1', title: 'Total', status: 'working' }]])
  syncAgentMembers(members, fleet)
  expect(members.get('s1')?.summary).toBe(`${note('s1', 20)}\nPeople: 9`)
})
