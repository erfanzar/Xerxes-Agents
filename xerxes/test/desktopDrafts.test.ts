// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { acceptedDraft, draftKey, flushDraft, queueDraft, readDraft, transitionDraft, writeDraft } from '../src/desktop/renderer/drafts.js'

const ctx = (workspace: string, sessionId: string, keyId = sessionId || 'pending') => ({ key: draftKey(workspace, keyId), workspace, sessionId })

test('accepted text clears only its originating draft and preserves edits made while sending', () => {
  const a = ctx('/acceptance', 'a'), b = ctx('/acceptance', 'b'), sent = 'Draft\n  with indentation'
  writeDraft(a.key, sent)
  expect(acceptedDraft(a, a, sent, sent)).toBe(''); expect(readDraft(a.key)).toBe('')
  writeDraft(a.key, sent + '\nNew thought')
  expect(acceptedDraft(a, a, sent, sent + '\nNew thought')).toBe(sent + '\nNew thought'); expect(readDraft(a.key)).toBe(sent + '\nNew thought')
  writeDraft(a.key, sent); writeDraft(b.key, 'Another task')
  expect(acceptedDraft(a, b, sent, 'Another task')).toBe('Another task'); expect(readDraft(b.key)).toBe('Another task'); expect(readDraft(a.key)).toBe('')
})

test('draft storage preserves whitespace, isolates workspaces and clears submitted drafts', () => {
  const saved = new Map<string, string>()
  const storage = { getItem: (k: string) => saved.get(k) ?? null, setItem: (k: string, v: string) => { saved.set(k, v) }, removeItem: (k: string) => { saved.delete(k) } }
  const a = draftKey('/project-a', 'session'), b = draftKey('/project-b', 'session')
  writeDraft(a, 'Draft\n  indentation\n', storage)
  expect(saved.get(a)).toBe('Draft\n  indentation\n'); expect(readDraft(a, storage)).toBe('Draft\n  indentation\n'); expect(readDraft(b, storage)).toBe('')
  writeDraft(a, '', storage)
  expect(saved.has(a)).toBe(false); expect(readDraft(a, storage)).toBe('')
})

test('unavailable storage retains in-renderer drafts and allows clearing them', () => {
  const key = draftKey('/unavailable', 'quota')
  const storage = { getItem: () => { throw Error('blocked') }, setItem: () => { throw Error('full') }, removeItem: () => { throw Error('blocked') } }
  writeDraft(key, 'still here', storage); expect(readDraft(key, storage)).toBe('still here')
  writeDraft(key, '', storage); expect(readDraft(key, storage)).toBe('')
})

test('typing before session creation moves the draft into that conversation only', async () => {
  const prev = ctx('/opening', '', 'pending'), next = ctx('/opening', 'created'), other = ctx('/other', 'created')
  expect(transitionDraft(prev, next, 'Keep this\n  draft')).toBe('Keep this\n  draft')
  expect(readDraft(next.key)).toBe('Keep this\n  draft'); expect(readDraft(prev.key)).toBe('')
  expect(transitionDraft(next, other, 'Keep this\n  draft')).toBe(''); expect(readDraft(next.key)).toBe('Keep this\n  draft')
})

test('provisional drafts never overwrite an existing resumed draft or cross endpoints', async () => {
  const prev = ctx('/resume', '', 'pending'), next = ctx('/resume', 'saved'), remote = ctx('ssh:worker:/resume', 'saved')
  writeDraft(next.key, 'Existing draft')
  expect(transitionDraft(prev, next, 'New draft')).toBe('Existing draft'); expect(readDraft(prev.key)).toBe('New draft')
  expect(transitionDraft(prev, remote, 'New draft')).toBe('')
})

test('rapid typing is immediately readable but flushes only one storage write per burst', () => {
  const calls: string[] = [], key = draftKey('/burst', 'a')
  const storage = { getItem: () => null, setItem: (_: string, v: string) => { calls.push(v) }, removeItem: () => { calls.push('') } }
  for (let i = 1; i <= 500; i++) queueDraft(key, 'a'.repeat(i))
  expect(readDraft(key)).toBe('a'.repeat(500))
  flushDraft(key, storage); flushDraft(key, storage); expect(calls).toEqual(['a'.repeat(500)])
  queueDraft(key, 'pending'); writeDraft(key, '', storage); flushDraft(key, storage)
  expect(calls).toEqual(['a'.repeat(500), ''])
})

test('queued drafts survive late acknowledgements and switching sessions without leaking into another task', () => {
  const a = ctx('/queued', 'a'), b = ctx('/queued', 'b')
  writeDraft(a.key, 'send me'); queueDraft(a.key, 'send me later')
  expect(acceptedDraft(a, a, 'send me', readDraft(a.key))).toBe('send me later')
  expect(transitionDraft(a, b, readDraft(a.key))).toBe('')
  queueDraft(b.key, 'other thread')
  expect(transitionDraft(b, a, readDraft(b.key))).toBe('send me later'); expect(readDraft(b.key)).toBe('other thread')
})
