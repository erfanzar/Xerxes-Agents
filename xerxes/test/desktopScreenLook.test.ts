// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'

import { overlayBounds } from '../src/desktop/main/voiceOverlay.js'
import { voiceCaptionOf } from '../src/desktop/voiceView.js'
import { screenRequest } from '../src/desktop/wake.js'
import { JPEG_PREFIX } from '../src/hub/supervisor/abilities/mediaImage.js'
import { SupervisorRunner } from '../src/hub/supervisor/runner.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld } from './hubSupervisorHarness.js'

afterEach(disposeAll)

test('only an explicit request to look triggers a screen capture', () => {
  for (const words of ['Can you see my screen?', 'what is this', "What's on my screen", 'explain this', 'Look at this.', 'describe the window', 'what am I looking at']) {
    expect(screenRequest(words)).toBe(true)
  }
  for (const words of ['run the tests', 'what is the weather', 'screen the candidates', 'open my notes', 'explain recursion', '']) {
    expect(screenRequest(words)).toBe(false)
  }
  for (const words of ['do not describe my screen', '“describe the window”', 'What is this function doing?', 'Explain this code', 'can you see the issue in my test?', 'Describe the window and then share my screen']) {
    expect(screenRequest(words)).toBe(false)
  }
})

test('captions are plain, capped text and widen the floating panel', () => {
  expect(voiceCaptionOf(null)).toBeNull()
  expect(voiceCaptionOf('x')).toBeNull()
  const c = voiceCaptionOf({ heard: 'what\u0000 is\n\nthis', reply: 'r'.repeat(900), activity: 42 })!
  expect(c.heard).toBe('what is this')
  expect(c.reply).toHaveLength(320)
  expect(c.activity).toBe('')
  const area = { x: 0, y: 0, width: 1440, height: 900 }
  expect(overlayBounds(area)).toEqual({ x: 664, y: 764, width: 112, height: 112 })
  expect(overlayBounds(area, true)).toEqual({ x: 500, y: 764, width: 440, height: 112 })
})

const pixels = JPEG_PREFIX + Buffer.alloc(512, 3).toString('base64')
function media() {
  let once = true, closed = false
  return {
    turn: {
      view: async () => ({}), authorizeImages: () => true, close() { closed = true },
      drain() { if (!once) return []; once = false; return [{ role: 'user' as const, content: [{ type: 'image_url' as const, image_url: { url: pixels } }] }] },
    },
    closed: () => closed,
  }
}

async function spoken(screenVoice: boolean) {
  const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner)
  const seen: string[][] = []
  const { message } = world.threads.append({ threadId: thread.id, role: 'user', text: 'Artemis, what is this?', source: 'voice', author: { id: owner.id, name: owner.displayName } })
  const runner = new SupervisorRunner({ threads: world.threads, registry: world.registry, persona: 'Test',
    scopeReader: id => world.reader('owner', id),
    localVoice: () => ({ work: true, isOwner: () => true, onQueued() {}, onAction() {}, onText() {}, onBoundary() {}, onEnd() {} }),
    model: { id: 'm', reportsCost: false, async complete({ messages }) {
      seen.push(messages.flatMap(m => Array.isArray(m.content) ? m.content.flatMap(p => p.type === 'image_url' ? [p.image_url.url] : []) : []))
      return { text: 'A settings page.', toolCalls: [] }
    } } })
  const m = media()
  try {
    const result = await runner.enqueue({ threadId: thread.id, requester: owner, causalMessageId: message.id, voiceText: 'Artemis, what is this?',
      media: m.turn, ...(screenVoice ? { screenVoice: true as const } : {}) })
    return { result, seen, closed: m.closed() }
  } finally { runner.shutdown() }
}

test('a spoken owner request carries one host screenshot only when the local daemon marks it', async () => {
  const marked = await spoken(true)
  expect(marked.result).toMatchObject({ stop: 'completed' })
  expect(marked.seen).toEqual([[pixels]])
  expect(marked.closed).toBe(true)
  // Without the in-process mark (as from any Hub request), voice media stays refused.
  const plain = await spoken(false)
  expect(plain.result).toMatchObject({ stop: 'denied' })
  expect(plain.seen).toEqual([])
})
