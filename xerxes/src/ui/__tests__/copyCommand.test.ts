// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { coreCommands } from '../app/slash/commands/core.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { COPY_USAGE, copyTextToClipboard } from '../lib/copyText.js'
import type { Msg } from '../types.js'

vi.mock('../lib/copyText.js', async importOriginal => ({
  ...(await importOriginal<typeof import('../lib/copyText.js')>()),
  copyTextToClipboard: vi.fn()
}))

const mockedCopy = vi.mocked(copyTextToClipboard)
const copyCommand = coreCommands.find(c => c.name === 'copy')!
const history: Msg[] = [
  { kind: 'intro', role: 'system', text: '' }, { role: 'user', text: 'how do I copy' },
  { role: 'assistant', text: 'use /copy' }, { role: 'user', text: 'thanks' }, { role: 'assistant', text: 'anytime' }
]

async function runCopy(arg: string, items: Msg[] = history) {
  const sys: string[] = []
  const ctx = { composer: { hasSelection: false }, local: { getHistoryItems: () => items }, stale: () => false, transcript: { sys: (t: string) => sys.push(t) } } as unknown as SlashRunCtx
  await copyCommand.run(arg, ctx, arg ? `/copy ${arg}` : '/copy')
  await Promise.resolve(); await Promise.resolve()
  return sys
}

describe('/copy slash command', () => {
  beforeEach(() => { mockedCopy.mockReset(); mockedCopy.mockImplementation(async text => ({ backend: 'native' as const, characters: text.length })) })
  afterEach(resetOverlayState)

  it.each([
    ['1', 'use /copy', ['copied 9 characters']],
    ['user', 'thanks', ['copied 6 characters']],
    ['user 1', 'how do I copy', undefined],
    ['last', 'anytime', undefined]
  ])('copies target for /copy %s', async (arg, expected, expectedSys) => {
    const sys = await runCopy(arg)
    expect(mockedCopy).toHaveBeenCalledWith(expected)
    if (expectedSys) expect(sys).toEqual(expectedSys)
  })
  it('copies the full role-labeled transcript via /copy all', async () => {
    await runCopy('all')
    const text = mockedCopy.mock.calls[0]![0]!
    for (const part of ['[You #1]\nhow do I copy', '[Xerxes #1]\nuse /copy', '[You #2]\nthanks', '[Xerxes #2]\nanytime']) expect(text).toContain(part)
  })
  it.each(['bogus', 'user x', '0', 'all 2'])('prints usage for /copy %s', async arg => {
    expect(await runCopy(arg)).toEqual([COPY_USAGE]); expect(mockedCopy).not.toHaveBeenCalled()
  })
  it('bare /copy opens the message picker with all roles, newest snapshot', async () => {
    const sys = await runCopy(''), picker = getOverlayState().copyPicker
    expect(picker).not.toBeNull()
    expect(picker!.items.map(i => `${i.role}:${i.ordinal}`)).toEqual(['user:1', 'assistant:1', 'user:2', 'assistant:2'])
    expect(sys).toEqual([]); expect(mockedCopy).not.toHaveBeenCalled()
  })
  it('bare /copy with an empty transcript says there is nothing to copy', async () => {
    expect(await runCopy('', [])).toEqual(['nothing to copy — start a conversation first'])
    expect(getOverlayState().copyPicker).toBeNull()
  })
  it('reports the OSC52 fallback honestly when native tools fail', async () => {
    mockedCopy.mockImplementation(async text => ({ backend: 'osc52' as const, characters: text.length }))
    const sys = await runCopy('1')
    expect(sys[0]).toContain('OSC52'); expect(sys[0]).toContain('9 characters')
  })
  it('reports an honest error when every backend fails', async () => {
    mockedCopy.mockImplementation(async text => ({ backend: null, characters: text.length }))
    expect((await runCopy('1'))[0]).toContain('copy failed')
  })
})
