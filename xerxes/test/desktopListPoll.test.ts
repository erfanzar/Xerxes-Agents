// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createListPoll } from '../src/desktop/renderer/listPoll.js'

const mkPoll = () => {
  const pending: ((rows: string[]) => void)[] = [], applied: string[][] = []
  return { pending, applied, poll: createListPoll<string[]>(() => new Promise(r => pending.push(r)), rows => applied.push(rows), () => {}) }
}

test('a poll tick while a slow list call runs is skipped, and the slow answer still lands', async () => {
  const { pending, applied, poll } = mkPoll()
  expect(poll.request('s1')).toBe(true); expect(poll.request('s1')).toBe(false); expect(poll.request('s1')).toBe(false)
  expect(pending.length).toBe(1)
  pending[0]!(['plan', 'report']); await Bun.sleep(0)
  expect(applied).toEqual([['plan', 'report']]); expect(poll.request('s1')).toBe(true)
})

test('a reply for a session the panel has left is dropped', async () => {
  const { pending, applied, poll } = mkPoll()
  poll.request('old'); poll.request('new')
  pending[0]!(['old-row']); pending[1]!(['new-row']); await Bun.sleep(0)
  expect(applied).toEqual([['new-row']])
})
