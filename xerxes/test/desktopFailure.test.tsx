// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { FailedCard, rewindPromptToRestore, withoutDuplicateFailure } from '../src/desktop/renderer/App.js'
import type { Block } from '../src/desktop/renderer/types.js'
import { failureView, resetTimeOf } from '../src/desktop/renderer/turnFailure.js'

const err = 'Automatic context compaction failed: provider returned 400. Original conversation retained.'
const card = (error: string, turn = 1, lastUser = 'Hello') => renderToStaticMarkup(createElement(FailedCard, { failed: { error, turn, lastUser } }))

test('a superseded rewind cannot restore stale text into the composer', () => {
  expect(rewindPromptToRestore({ ok: false, superseded: true }, true, 'Restore the old draft')).toBeNull()
  expect(rewindPromptToRestore({ ok: true, superseded: true, restoredPrompt: 'Restore the old draft' }, true)).toBeNull()
  expect(rewindPromptToRestore({ ok: true }, true, 'Restore the old draft')).toBe('Restore the old draft')
  expect(rewindPromptToRestore({ ok: true, restoredPrompt: 'Continue after the runtime restart' }, true)).toBeNull()
  expect(rewindPromptToRestore({ ok: true, restoredPrompt: 'Keep this draft' }, false)).toBeNull()
})

test('compaction failure keeps technical evidence and offers compaction instead of resubmitting work', () => {
  const html = card(err, 109, 'Continue the goal')
  for (const s of ['Original history preserved', 'What the provider said', err, 'Retry compaction']) expect(html).toContain(s)
  expect(html).not.toContain('resubmit')
  const auth = card('Authentication failed')
  expect(auth).toContain('Fix connection')
  expect(auth).not.toContain('Retry compaction')
  // The account that was turned down is named, with the ways out.
  const claude = card("Claude Code: Failed to authenticate. API Error: 401 Invalid authentication credentials Run 'claude' in a terminal and sign in with your Claude plan, then retry.")
  for (const s of ['not signed in to your Claude account', 'use an API key, or choose another model', 'Fix connection']) expect(claude).toContain(s)
  expect(card('openai-codex: 401 Unauthorized')).toContain('not signed in to your ChatGPT account')
  expect(card('401 Unauthorized')).toContain('did not accept your key or sign-in')
})

test('failure presentation removes only exact duplicates in the latest turn without mutating history', () => {
  const blocks: Block[] = [
    { kind: 'notice', id: 1, error: true, text: err }, { kind: 'user', id: 2, text: 'Continue' },
    { kind: 'notice', id: 3, error: true, text: err }, { kind: 'agent', id: 4, streaming: false, text: `[Error: ${err}]` },
    { kind: 'notice', id: 5, error: true, text: 'Different failure' }, { kind: 'agent', id: 6, streaming: false, text: 'Useful partial answer' },
  ]
  expect(withoutDuplicateFailure(blocks, err).map(b => b.id)).toEqual([1, 2, 5, 6])
  expect(withoutDuplicateFailure(blocks, 'Automatic context compaction failed: new rejection').map(b => b.id)).toEqual([1, 2, 5, 6])
  expect(blocks).toHaveLength(6)
})

test('a provider usage limit is explained and routed to a model switch', () => {
  const error = 'Client openai-codex: Responses API stream request failed (429): {"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","plan_type":"pro","resets_at":1790054678}}'
  const view = failureView(error, 1790050000000)
  expect(view.kind).toBe('rate-limit'); expect(view.retryIsFutile).toBe(true); expect(view.offerProviderSettings).toBe(true)
  expect(view.summary).toContain('out of capacity'); expect(view.summary).toMatch(/resets around \d/)
  const html = card(error, 3, 'keep going')
  for (const s of ['Switch model or provider', 'What the provider said', 'usage_limit_reached']) expect(html).toContain(s)
  expect(html).not.toContain('usage_limit_reached</div>')
})

test('failure classes that retry cannot fix are separated from ones that can', () => {
  const at = 1790050000000
  for (const [msg, kind] of [['context_length_exceeded: maximum context is 200000 tokens', 'context-length'], ['Authentication failed: invalid credential', 'credentials'], ['Automatic context compaction failed: model refused', 'compaction']] as const) expect(failureView(msg, at).kind).toBe(kind)
  const unknown = failureView('socket hang up', at)
  expect(unknown.kind).toBe('unknown'); expect(unknown.summary).toBe(''); expect(unknown.retryIsFutile).toBe(false)
  expect(card('socket hang up', 1, 'go')).toContain('socket hang up')
})

test('a reset timestamp outside a plausible window is not invented', () => {
  expect(resetTimeOf('{"resets_at":1}', 1790050000000)).toBe('')
  expect(resetTimeOf('no stamp here', 1790050000000)).toBe('')
  expect(resetTimeOf('{"resets_at":1790054678}', 1790050000000)).toMatch(/\d/)
})

test("a Codex 401 about OpenAI's internal sk- key is their outage, not the user's credentials", () => {
  expect(failureView('Client openai-codex: Responses API stream request failed (401): { "error": { "message": "Incorrect API key provided: sk-svcac****fvMA.", "code": "invalid_api_key" } }', Date.now())).toMatchObject({ kind: 'provider-outage', retryIsFutile: false, offerProviderSettings: false })
  expect(failureView('Client openai: Responses API stream request failed (401): Incorrect API key provided: sk-proj****', Date.now()).kind).toBe('credentials')
})
