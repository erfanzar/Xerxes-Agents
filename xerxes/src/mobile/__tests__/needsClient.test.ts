// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { createNeedsClient, parseNeeds, type NeedChange } from '../../client/needs.js'

const need = (id: string, extra: Record<string, unknown> = {}) => ({ id, kind: 'failed', title: `Need ${id}`, since: '2027-01-02T10:00:00.000Z', can_dismiss: true, ...extra })
/** Requests wait until the test answers them. */
function rig() {
  const asked: { readonly change: NeedChange | undefined; readonly answer: (v: unknown) => void; readonly refuse: (e: Error) => void }[] = []
  const live = { on: true }
  const client = createNeedsClient({
    allowed: () => live.on, isUnsupported: e => e instanceof Error && e.message === 'old',
    request: change => new Promise((answer, refuse) => { asked.push({ change, answer, refuse }) }),
  })
  return { asked, live, client, ids: () => client.getSnapshot().items.map(i => i.id) }
}

describe('the list of what needs the owner', () => {
  it('keeps only whole items and shows a kind it does not know as a report', () => {
    expect(parseNeeds({ needs: [
      need('a', { kind: 'question', can_dismiss: false, recommended: 'Weekly', task_id: 't', workspace_id: 'w' }), need('b', { kind: 'brand_new' }),
      need('c', { since: 'soon' }), { id: 'd' }, null,
    ] }).items).toEqual([
      { id: 'a', kind: 'question', title: 'Need a', since: '2027-01-02T10:00:00.000Z', canDismiss: false, recommended: 'Weekly', taskId: 't', workspaceId: 'w' },
      { id: 'b', kind: 'report', title: 'Need b', since: '2027-01-02T10:00:00.000Z', canDismiss: true },
    ])
  })

  it('never reads a broken answer as nothing waiting', async () => {
    for (const bad of [{}, null, { ok: false, error: 'Closed' }, { needs: 'none' }]) expect(() => parseNeeds(bad)).toThrow()
    const t = rig(), first = t.client.load()
    t.asked[0]!.answer({ needs: [need('a')] }); await first
    const second = t.client.load()
    t.asked[1]!.answer({}); await second
    expect(t.client.getSnapshot().phase).toBe('error'); expect(t.ids()).toEqual(['a'])
  })

  it('does not bring back an item that was snoozed while an older read was on its way', async () => {
    const t = rig(), first = t.client.load()
    t.asked[0]!.answer({ needs: [need('a'), need('b')] }); await first
    const slow = t.client.load(), snooze = t.client.update({ id: 'a', action: 'snooze', minutes: 60 })
    expect(t.client.getSnapshot().busyId).toBe('a')
    t.asked[2]!.answer({ needs: [need('b')] }); expect(await snooze).toBe(true)
    t.asked[1]!.answer({ needs: [need('a'), need('b')] })
    await expect.poll(() => t.asked.length).toBe(4)
    expect(t.ids()).toEqual(['b'])
    t.asked[3]!.answer({ needs: [need('b')] }); await slow
    expect(t.ids()).toEqual(['b'])
  })

  it('reads once more when something changes during a read', async () => {
    const t = rig(), done = t.client.load()
    void t.client.load(); void t.client.load()
    expect(t.asked).toHaveLength(1)
    t.asked[0]!.answer({ needs: [] })
    await expect.poll(() => t.asked.length).toBe(2)
    t.asked[1]!.answer({ needs: [need('a')] }); await done
    expect(t.ids()).toEqual(['a']); expect(t.asked).toHaveLength(2)
  })

  it('says why a change failed and reads the list again', async () => {
    const t = rig(), first = t.client.load()
    t.asked[0]!.answer({ needs: [need('a')] }); await first
    const change = t.client.update({ id: 'a', action: 'dismiss' })
    t.asked[1]!.refuse(new Error('Snooze it instead.')); expect(await change).toBe(false)
    t.asked[2]!.answer({ needs: [need('a')] })
    await expect.poll(() => t.client.getSnapshot()).toEqual({ phase: 'ready', ...parseNeeds({ needs: [need('a')] }), changeError: 'Snooze it instead.' })
    // A later read is up to date, so the old failure goes away.
    const later = t.client.load()
    await expect.poll(() => t.asked.length).toBe(4)
    t.asked[3]!.answer({ needs: [need('a')] }); await later
    expect(t.client.getSnapshot()).toEqual({ phase: 'ready', ...parseNeeds({ needs: [need('a')] }) })
  })

  it('does not report success for an item that was already handled elsewhere', async () => {
    const t = rig(), first = t.client.load()
    t.asked[0]!.answer({ needs: [need('a')] }); await first
    const change = t.client.update({ id: 'a', action: 'snooze', minutes: 60 })
    t.asked[1]!.answer({ needs: [], hidden: [], applied: false })
    expect(await change).toBe(false)
    expect(t.client.getSnapshot()).toMatchObject({ phase: 'ready', items: [], changeError: expect.stringContaining('already handled') })
  })

  it('tells an older Xerxes apart from a failure, and asks nothing while offline', async () => {
    const t = rig(), first = t.client.load()
    t.asked[0]!.refuse(new Error('old')); await first
    expect(t.client.getSnapshot().phase).toBe('unsupported')
    t.live.on = false
    await t.client.load(); expect(await t.client.update({ id: 'a', action: 'dismiss' })).toBe(false)
    expect(t.asked).toHaveLength(1)
  })
})
