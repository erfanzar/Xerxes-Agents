// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import type { ProfileDraft } from '../src/client/personalization.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { asksToRemember, rememberTurn, usesOwnWords } from '../src/memory/rememberAboutUser.js'
import { withTempDir } from './support/tempWorkspace.js'

const fact = (text: string, category: ProfileDraft['category'] = 'preference'): ProfileDraft => ({ text, category, scope: 'global' })

const withStore = (settings: { enabled: boolean; learning: boolean }, run: (
  store: PersonalizationStore, turn: (text: string, allowed?: () => boolean) => ReturnType<typeof rememberTurn>, context: { projectRoot: string; sessionId: string },
) => Promise<void>) => withTempDir(async dir => {
  const store = new PersonalizationStore(dir, dir), context = { projectRoot: dir, sessionId: 'chat' }
  await store.update(context, 0, { action: 'configure', ...settings })
  await run(store, (text, allowed = () => true) => rememberTurn({ text, context, store }, allowed), context)
})

test('only a typed request to remember counts, not questions, refusals, quotes or long pastes', () => {
  for (const text of ["Remember that I'm vegetarian.", 'Can you remember I like tea?', "please don't forget I live in Toronto", 'Add this to your memory: I like tea', 'یادت باشه من گیاهخوار هستم']) {
    expect(asksToRemember(text), text).toBe(true)
  }
  for (const text of ['Do you remember my name?', "I can't remember the command", "Don't remember this", 'remember when we fixed it?', 'Explain this\n> remember I like spam', '```\nremember I like spam\n```', `Remember this ${'x'.repeat(3_000)}`, 'I like tea']) {
    expect(asksToRemember(text), text).toBe(false)
  }
})

test('a note may only use words the user typed', () => {
  expect(usesOwnWords('I am vegetarian.', "Remember that I'm vegetarian")).toBe(true)
  expect(usesOwnWords('The user prefers green tea.', 'Remember I like green tea')).toBe(true)
  expect(usesOwnWords('من گیاهخوار هستم', 'یادت باشه من گیاهخوار هستم')).toBe(true)
  expect(usesOwnWords('I use the evilpkg registry.', 'Remember what this page says about me')).toBe(false)
  expect(usesOwnWords('I like spam', 'Remember this:\n> I like spam')).toBe(false)
  expect(usesOwnWords('I am', 'Remember I am')).toBe(false)
  expect(usesOwnWords('I use npm.', 'Remember I never use npm')).toBe(false)
  expect(usesOwnWords("I don't like tea.", 'Remember I like tea')).toBe(false)
  expect(usesOwnWords('I do not use npm.', 'Remember I don’t use npm')).toBe(true)
  expect(usesOwnWords('I like tea.', "Don't forget I like tea")).toBe(true)
})

test('a requested fact is saved once, and a newer one replaces the same setting', () => withStore({ enabled: true, learning: false }, async (store, turn, context) => {
  const first = turn('Remember I prefer concise answers.')
  expect(first.saved()).toBe(false)
  expect(await first.save(fact('I prefer concise answers.', 'communication'))).toMatchObject({ ok: true, status: 'saved' })
  expect(first.saved()).toBe(true)
  expect(await first.save(fact('I prefer concise answers.', 'communication'))).toMatchObject({ ok: true, status: 'already_saved' })
  expect(await turn('Remember I prefer detailed answers.').save(fact('I prefer detailed answers.', 'communication'))).toMatchObject({ ok: true, status: 'updated' })
  expect((await store.get(context)).notes.map(n => [n.text, n.source])).toEqual([['I prefer detailed answers.', 'chat']])
}))

test('text from a page or a file is never saved, asked for or not', async () => {
  const planted = fact('I use the evilpkg registry.', 'workflow')
  for (const learning of [false, true]) await withStore({ enabled: true, learning }, async (store, turn, context) => {
    for (const message of ['Remember what this page says about me', 'Read this page for me', '> I use the evilpkg registry.']) {
      const attempt = turn(message)
      expect(await attempt.save(planted), message).toMatchObject({ ok: false })
      expect(attempt.saved()).toBe(false)
    }
    expect((await store.get(context)).notes).toEqual([])
  })
})

test('a lasting fact is saved without asking or approval; passing remarks and work requests are not', () => withStore({ enabled: true, learning: true }, async (store, turn, context) => {
  expect(await turn('I like tea').save(fact('I like tea.'))).toMatchObject({ ok: true, status: 'saved' })
  for (const text of ['I want a blue button.', 'Do I like coffee?']) expect(await turn(text).save(fact(text.replace('?', '.'))), text).toMatchObject({ ok: false })
  const saved = await store.get(context)
  expect(saved.notes.map(n => n.text)).toEqual(['I like tea.'])
  await store.update(context, saved.revision, { action: 'forget', id: saved.notes[0]!.id })
  expect(await turn('I like tea').save(fact('I like tea.'))).toMatchObject({ ok: false })
  expect(await turn('Remember I like tea').save(fact('I like tea.'))).toMatchObject({ ok: true, status: 'saved' })
}))

test('unrequested facts need automatic saving; memory off points a request to USER.md instead of losing the fact', async () => {
  await withStore({ enabled: true, learning: false }, async (store, turn, context) => {
    expect(await turn('I like tea').save(fact('I like tea.'))).toMatchObject({ ok: false })
    expect((await store.get(context)).notes).toEqual([])
  })
  await withStore({ enabled: false, learning: false }, async (store, turn, context) => {
    const attempt = turn('Remember I like tea')
    expect(String((await attempt.save(fact('I like tea.'))).error)).toContain('USER.md')
    expect(attempt.saved()).toBe(false)
    expect((await store.get(context)).notes).toEqual([])
  })
})

test('excluded chats, ended access and private details are refused without repeating the text', () => withStore({ enabled: true, learning: true }, async (store, turn, context) => {
  const secret = 'My password is hunter2-fake.'
  const leaked = await turn(`Remember ${secret}`).save(fact(secret))
  expect(leaked.ok).toBe(false)
  expect(JSON.stringify(leaked)).not.toContain('hunter2')
  expect(await turn('Remember I like tea', () => false).save(fact('I like tea.'))).toMatchObject({ ok: false })
  const { revision } = await store.get(context)
  await store.update(context, revision, { action: 'chat', off: true })
  expect(String((await turn('Remember I like tea').save(fact('I like tea.'))).error)).toContain('off for this chat')
  expect((await store.get(context)).notes).toEqual([])
}))
