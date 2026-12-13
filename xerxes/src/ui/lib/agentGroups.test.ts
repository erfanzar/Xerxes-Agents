// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { agentGroup, agentHeading, orderAgentRecords } from './agentGroups.js'
import type { SubagentStatus } from '../types.js'

const rec = (status: SubagentStatus, startedAt = 0, index = 0) => ({ item: { index, startedAt, status } })

it('treats queued work as working — it is still ahead of you', () => expect([agentGroup('running'), agentGroup('queued')]).toEqual(['working', 'working']))
it('separates completion from every other way a run can end', () => {
  expect(agentGroup('completed')).toBe('review')
  for (const s of ['failed', 'error', 'timeout'] as SubagentStatus[]) expect(agentGroup(s)).toBe('failed')
  expect(agentGroup('interrupted')).toBe('input')
})
it('orders by action: unblock, monitor, review, then the dead', () => {
  expect(orderAgentRecords([rec('completed', 50), rec('failed', 40), rec('running', 10), rec('queued', 20), rec('interrupted', 30)]).map(r => r.item.status)).toEqual(['interrupted', 'queued', 'running', 'completed', 'failed'])
})
it('falls back to spawn index when a batch shares a timestamp', () => {
  expect(orderAgentRecords([rec('failed', 7, 2), rec('failed', 7, 1)]).map(r => r.item.index)).toEqual([1, 2])
})
it('does not mutate its input', () => {
  const input = [rec('completed', 1), rec('running', 2)]; orderAgentRecords(input)
  expect(input.map(r => r.item.status)).toEqual(['completed', 'running'])
})
it('labels each group once, with its size, in action order', () => {
  const rows = orderAgentRecords([rec('completed'), rec('failed'), rec('completed'), rec('running'), rec('interrupted')])
  expect(rows.map((_, i) => agentHeading(rows, i))).toEqual(['NEEDS INPUT · 1', 'WORKING · 1', 'READY TO REVIEW · 2', '', 'FAILED · 1'])
})
