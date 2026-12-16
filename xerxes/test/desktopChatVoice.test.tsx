// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { ClaudeStreamJsonRunner, CodexExecJsonRunner } from '../src/acp/externalAgents.js'
import { DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { Shell } from '../src/desktop/renderer/App.js'
import type { AcpSessionBinding, XerxesLike } from '../src/desktop/renderer/store.js'
import { APPROVAL_NOTICE, connectChatVoice, voiceChatTarget } from '../src/desktop/renderer/voiceSession.js'
import { withInMemoryDaemon, type DaemonRpcFrame } from './support/daemonHarness.js'
import { DEFAULT_DESKTOP_INIT_RESULT as init, defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'
import { waitUntil } from './support/tempWorkspace.js'

const key = 'voice-owner', id = init.session_id
const refused = 'Message not sent. Review the card on screen first.'
const binding = (provider: AcpSessionBinding['provider']): AcpSessionBinding => ({
  provider, name: provider, agent_id: provider, transport: 'acp', connected: true, cwd: '/repo', session_id: id,
})

async function fixture(provider: 'xerxes' | 'claude-code' | 'codex' = 'xerxes') {
  const f = await startDesktopStore(method => method === 'initialize' ? {
    ...init, session: { ...init.session, key }, voice_chat_supported: true, permission_mode: 'manual',
    ...(provider === 'xerxes' ? {} : { acp_binding: binding(provider) }),
  } : method === 'acp.agents' && provider !== 'xerxes' ? { ok: true, active: binding(provider) } : defaultDesktopResponder(method))
  const target = voiceChatTarget(f.store.getSnapshot())
  if (typeof target === 'string') throw new Error(target)
  const spoken: string[] = [], errors: string[] = [], stopped: string[] = [], pending: (() => boolean)[] = []
  let interrupts = 0
  const unpin = f.store.pinVoiceChat()
  const link = connectChatVoice(target, f.store, {
    call: f.bridge.call.bind(f.bridge), onEvent: f.bridge.subscribe.bind(f.bridge),
  }, {
    speak(text, valid) { spoken.push(text); if (valid) pending.push(valid) },
    interrupt() { interrupts++ },
    error(text) { errors.push(text) }, stop(text) { stopped.push(text) }, working() {},
  })
  f.bridge.resetCalls()
  const push = (type: string, payload: Record<string, unknown> = {}) => f.bridge.push(type, { session_id: id, ...payload })
  return { ...f, link, push, spoken, errors, stopped, pending, target,
    interrupts: () => interrupts,
    cancels: () => f.bridge.calls.filter(c => c.method === 'turn.cancel').map(c => c.params),
    sends: () => f.bridge.calls.filter(c => c.method === 'turn.submit').map(c => c.params),
    close() { link.close(); unpin(); f.dispose() } }
}

for (const provider of ['xerxes', 'claude-code', 'codex'] as const) {
  test(`${provider} composer exposes voice beside dictation and routes speech as a plain pinned turn`, async () => {
    const f = await fixture(provider)
    try {
      const html = renderToStaticMarkup(<Shell snap={f.store.getSnapshot()} />)
      expect(html).toMatch(/aria-label="Dictate"[^]*?<\/button><\/span><button[^>]*aria-label="Start live voice in this chat"/)
      expect(f.target).toEqual({ key, id, runtime: provider })
      f.link.transcript('Check the build.')
      await f.flush()
      expect(f.sends()).toEqual([{ session_key: key, submission_id: expect.any(String), text: 'Check the build.',
        voice_chat: { session_id: id, runtime: provider } }])
      f.push('turn_begin', { user_input: 'Check the build.' })
      f.push('think_part', { think: 'private' })
      f.push('text_part', { text: 'One. ' }); f.push('text_part', { text: 'Two.' })
      f.push('tool_call', { name: 'read', arguments: 'private' })
      f.push('text_part', { text: 'Now I will check another file.' })
      f.push('tool_call', { name: 'read', arguments: 'private again' })
      expect(f.spoken).toEqual(['Working on it.'])
      f.push('tool_result', { return_value: 'private' })
      f.push('text_part', { content_blocks: [{ type: 'text', text: 'Done.' }] })
      f.push('turn_end')
      expect(f.spoken).toEqual(['Working on it.', 'Done.'])
      expect(f.store.getSnapshot().permissionMode).toBe('manual')
    } finally { f.close() }
  })
}

test('switches and new chats keep the original view attached and only its new replies are spoken', async () => {
  const f = await fixture()
  try {
    const opened: unknown[] = []
    const host: XerxesLike = f.bridge
    host.openWorkspaceWindow = async (...args) => { opened.push(args); return '/repo' }
    expect(() => f.store.pinVoiceChat()).toThrow()
    await f.store.openSession('other')
    f.store.newChat(); await f.flush()
    expect(opened).toEqual([['/repo', 'other'], ['/repo', undefined, { fresh: true }]])
    expect(f.bridge.calls.some(c => c.method === 'initialize')).toBe(false)
    f.link.transcript('Still here.')
    expect(f.sends()[0]?.session_key).toBe(key)
    f.push('turn_begin', { text: 'Still here.' })
    f.push('text_part', { text: 'First.' })
    f.push('text_part', { text: 'Other chat.', session_id: 'other' })
    f.push('turn_end', { session_id: 'other' })
    f.push('turn_end')
    await f.flush()
    expect(await f.store.submit('Typed request')).toBe(true)
    f.push('turn_begin', { text: 'Typed request' })
    f.push('text_part', { text: 'First.' }); f.push('turn_end')
    expect(f.spoken).toEqual(['First.', 'First.'])
    f.link.close()
    f.push('text_part', { text: 'After closing.' }); f.push('turn_end')
    expect(f.spoken).toHaveLength(2)
  } finally { f.close() }
})

test('a mirrored workspace returns to the pinned view without initializing another copy', async () => {
  const f = await startDesktopStore()
  try {
    const opened: unknown[] = []
    const host: XerxesLike = f.bridge
    host.openWorkspaceWindow = async (...args) => { opened.push(args); return '/repo' }
    f.bridge.resetCalls()
    f.store.setVoiceMirror(true)
    await f.store.openSession('original')
    expect(opened).toEqual([['/repo', 'original', { existingOnly: true }]])
    expect(f.bridge.calls.some(c => c.method === 'initialize')).toBe(false)
  } finally { f.dispose() }
})

test('busy voice waits in order across typed steering and drops unsent speech on close', async () => {
  const f = await fixture()
  try {
    f.push('turn_begin', { text: 'Typed' })
    f.link.transcript('First'); f.link.transcript('Second')
    expect(await f.store.submit('Typed steer')).toBe(true)
    expect(f.sends()).toHaveLength(0)
    expect(f.bridge.calls.filter(c => c.method === 'turn.steer').map(c => c.params.content)).toEqual(['Typed steer'])
    f.push('turn_end'); await f.flush()
    expect(f.sends().map(s => s.text)).toEqual(['First'])
    f.push('turn_begin', { text: 'First' }); f.push('turn_end'); await f.flush()
    expect(f.sends().map(s => s.text)).toEqual(['First', 'Second'])
    f.link.transcript('Discard this')
    f.link.close()
    f.push('turn_begin', { text: 'Second' }); f.push('turn_end')
    expect(f.sends()).toHaveLength(2)
  } finally { f.close() }
})

test('approvals and questions require the screen, even for hidden and queued cards', async () => {
  const f = await fixture('codex')
  try {
    f.push('turn_begin', { text: 'Review' })
    f.push('question_request', { id: 'q', question: 'Choose a plan' })
    f.push('approval_request', { id: 'a', name: 'ExitPlanMode' })
    expect(f.spoken.at(-1)).toBe(APPROVAL_NOTICE)
    f.link.transcript('Yes.')
    f.push('question_response', { id: 'q' })
    f.store.dismissInteraction()
    f.link.transcript('Approve that.'); f.link.transcript('Change to accept all.')
    // The engine tests exercise coalescing while waiting and during playback.
    expect(f.spoken.at(-1)).toBe(refused)
    expect(f.pending[0]?.()).toBe(false)
    expect(f.pending[1]?.()).toBe(false)
    expect(f.pending[2]).toBeDefined()
    expect(new Set(f.pending.slice(2)).size).toBe(1)
    f.push('approval_response', { id: 'a' }); f.push('turn_end')
    expect(f.pending[1]?.()).toBe(false)
    expect(f.store.getSnapshot().permissionMode).toBe('manual')
    expect(f.bridge.calls.some(c => /respond|response|mode|turn\.|confirm|slash/.test(c.method))).toBe(false)
    f.link.transcript('/permissions accept-all')
    expect(f.sends()).toHaveLength(0)
  } finally { f.close() }
})

test('a question refuses decisions and ordinary speech aloud without replay after resolution', async () => {
  const f = await fixture()
  try {
    f.push('turn_begin')
    f.push('question_request', { id: 'q', question: 'Deploy?' })
    for (const text of ['Yes.', 'No.', 'Show me the build.']) {
      f.link.transcript(text)
      expect(f.spoken.at(-1)).toBe(refused)
    }
    f.push('question_response', { id: 'q' })
    f.push('turn_end')
    await f.flush()
    expect(f.bridge.calls.filter(c => /question|approval|turn\.|confirm|permission/.test(c.method))).toEqual([])
  } finally { f.close() }
})

for (const provider of ['xerxes', 'claude-code', 'codex'] as const) {
  test(`stop cancels the pinned ${provider} turn immediately behind another chat and discards queued speech`, async () => {
    const f = await fixture(provider)
    try {
      const host: XerxesLike = f.bridge
      host.openWorkspaceWindow = async () => '/repo'
      f.push('turn_begin', { text: 'Working' })
      f.push('text_part', { text: 'Unfinished reply.' })
      await f.store.openSession('other')
      f.push('turn_end', { session_id: 'other' })
      f.link.transcript('Next one')
      f.link.transcript('Next two')
      f.link.transcript('Hey Xerxes, please cancel the turn now!')
      expect(f.interrupts()).toBe(1)
      expect(f.cancels()).toEqual([{ session_key: key, voice_chat: { session_id: id, runtime: provider } }])
      expect(f.spoken.join(' ')).toMatch(/queued.*not sent/i)
      f.push('turn_end', { cancelled: true })
      await f.flush()
      expect(f.sends()).toEqual([])
      expect(f.spoken).toHaveLength(1)
      expect(f.errors).toEqual([])
      f.link.transcript('Stop using tabs in this file.')
      expect(f.sends().map(c => c.text)).toEqual(['Stop using tabs in this file.'])
    } finally { f.close() }
  })
}

for (const card of ['approval', 'question']) {
  test(`stop during a pending ${card} cancels without responding to it`, async () => {
    const f = await fixture()
    try {
      f.push('turn_begin')
      f.push(card + '_request', { id: 'card', question: 'Choose', name: 'ExitPlanMode' })
      f.bridge.resetCalls()
      f.link.transcript('Stop.')
      expect(f.interrupts()).toBe(1)
      expect(f.bridge.calls.map(c => c.method)).toEqual(['turn.cancel'])
      expect(f.cancels()[0]?.session_key).toBe(key)
      f.push('turn_end', { cancelled: true }); await f.flush()
      expect(f.sends()).toEqual([])
      expect(f.spoken).toHaveLength(1)
      expect(f.store.getSnapshot().permissionMode).toBe('manual')
    } finally { f.close() }
  })
}

test('text that arrives after stop stays silent and the next turn is spoken again', async () => {
  const f = await fixture()
  try {
    f.push('turn_begin', { text: 'Working' })
    f.link.transcript('Stop.')
    f.push('text_part', { text: 'Late words.' })
    f.push('tool_call', { name: 'read', arguments: '' })
    f.push('text_part', { text: 'More late words.' })
    f.push('turn_end', { cancelled: true }); await f.flush()
    expect(f.cancels()).toHaveLength(1)
    expect(f.spoken).toEqual([])
    f.push('turn_begin', { text: 'Carry on.' })
    f.push('text_part', { text: 'Back again.' }); f.push('turn_end')
    expect(f.spoken).toEqual(['Back again.'])
  } finally { f.close() }
})

test('a refused stop does not leave the still running turn silent', async () => {
  const f = await fixture()
  try {
    f.push('turn_begin', { text: 'Working' })
    f.bridge.respondWith(method => method === 'turn.cancel' ? { ok: false } : defaultDesktopResponder(method))
    f.link.transcript('Stop.')
    await f.flush()
    f.push('text_part', { text: 'Still working.' }); f.push('turn_end')
    expect(f.spoken).toHaveLength(2)
    expect(f.spoken[0]).toMatch(/could not confirm.*stop/i)
    expect(f.spoken[1]).toBe('Still working.')
  } finally { f.close() }
})

test('idle stop only interrupts audio and never turns into a message or error', async () => {
  const f = await fixture()
  try {
    f.link.transcript('Stop, please.')
    await f.flush()
    expect(f.interrupts()).toBe(1)
    expect(f.cancels()).toEqual([])
    expect(f.sends()).toEqual([])
    expect([...f.spoken, ...f.errors, ...f.stopped]).toEqual([])
  } finally { f.close() }
})

for (const result of ['refused', 'thrown', 'unknown']) {
  test(`cancellation failure is reported aloud without claiming success (${result})`, async () => {
    const f = await fixture()
    try {
      f.push('turn_begin')
      f.bridge.respondWith(method => {
        if (method !== 'turn.cancel') return defaultDesktopResponder(method)
        if (result === 'thrown') throw new Error('RPC failed')
        return result === 'refused' ? { ok: false } : {}
      })
      f.link.transcript('Cancel it.')
      await f.flush()
      expect(f.cancels()).toHaveLength(1)
      expect(f.spoken).toHaveLength(1)
      expect(f.spoken[0]).toMatch(/could not confirm.*stop/i)
      expect(f.spoken[0]).not.toMatch(/I stopped|I cancelled|success/i)
      f.push('turn_end')
      expect(f.sends()).toEqual([])
    } finally { f.close() }
  })
}

test('stop prevents a late busy refusal from scheduling a retry or losing a later message', async () => {
  const f = await fixture()
  const busy = Promise.withResolvers<Record<string, unknown>>()
  try {
    f.bridge.respondWith(method => method === 'turn.submit' ? busy.promise : defaultDesktopResponder(method))
    f.link.transcript('First')
    f.push('turn_begin', { text: 'Typed' })
    f.link.transcript('Stop')
    f.link.transcript('After')
    busy.resolve({ ok: false, code: 'turn-active' })
    await f.flush()
    expect(f.spoken.join(' ')).toMatch(/not sent/i)
    f.bridge.respondWith(defaultDesktopResponder)
    f.push('turn_end', { cancelled: true })
    await waitUntil(() => f.sends().length === 2)
    expect(f.sends().map(s => s.text)).toEqual(['First', 'After'])
  } finally { f.close() }
})

test('preflight explains unsupported, disconnected, old and Antigravity runtimes and stops on a binding change', async () => {
  const f = await fixture()
  try {
    const s = f.store.getSnapshot()
    expect(voiceChatTarget({ ...s, voiceChatSupported: false })).toMatch(/matching desktop runtime/i)
    expect(voiceChatTarget({ ...s, savedAcpBinding: { ...binding('claude-code'), connected: false } })).toMatch(/Reconnect/)
    expect(voiceChatTarget({ ...s, acpBinding: binding('acp') })).toMatch(/supports Xerxes/)
    expect(voiceChatTarget({ ...s, savedAcpBinding: binding('antigravity') })).toMatch(/unavailable.*owner.*plain/i)
    f.push('acp_status', { binding: binding('antigravity') })
    f.link.transcript('Do not send.')
    expect(f.stopped[0]).toMatch(/Antigravity/)
    expect(f.sends()).toHaveLength(0)
  } finally { f.close() }
})

test('only an explicit busy refusal retries, preserving identity and reporting uncertain delivery', async () => {
  const f = await fixture()
  try {
    let attempts = 0
    f.bridge.respondWith(method => {
      if (method !== 'turn.submit') return defaultDesktopResponder(method)
      if (++attempts === 1) return { ok: false, code: 'turn-active' }
      if (attempts === 2) return { ok: false, code: 'interaction-pending' }
      throw new Error('Connection lost.')
    })
    f.link.transcript('Busy.')
    await waitUntil(() => f.sends().length === 2)
    expect(f.sends()[1]).toEqual(f.sends()[0])
    expect(f.spoken).toEqual([refused])
    f.link.transcript('Next.'); await f.flush()
    expect(f.stopped[0]).toMatch(/confirm delivery/)
    f.link.transcript('Never sent.')
    expect(f.sends()).toHaveLength(3)
  } finally { f.close() }
})

test('desktop and daemon deliver typed and queued spoken turns in order on one native connection', async () => {
  const finish = Promise.withResolvers<void>()
  await withInMemoryDaemon(async ({ client }) => {
    const f = await startDesktopStore((method, params) => method === 'initialize' || method === 'turn.submit'
      ? client.call(method, params) : defaultDesktopResponder(method))
    const receive = client.connection.send
    client.connection.send = (frame: DaemonRpcFrame) => {
      receive(frame)
      if (frame.method === 'event' && frame.params?.type) f.bridge.push(frame.params.type, frame.params.payload)
    }
    const spoken: string[] = [], problems: string[] = []
    let link: ReturnType<typeof connectChatVoice> | undefined
    try {
      await waitUntil(() => f.store.getSnapshot().connection === 'online')
      const target = voiceChatTarget(f.store.getSnapshot())
      if (typeof target === 'string') throw new Error(target)
      link = connectChatVoice(target, f.store, {
        call: f.bridge.call.bind(f.bridge), onEvent: f.bridge.subscribe.bind(f.bridge),
      }, {
        speak(text) { spoken.push(text) }, interrupt() {}, stop(text) { problems.push(text) }, error(text) { problems.push(text) }, working() {},
      })
      expect(await f.store.submit('Typed')).toBe(true)
      await waitUntil(() => f.store.getSnapshot().turnActive)
      link.transcript('Spoken')
      expect(f.bridge.calls.filter(c => c.method === 'turn.submit')).toHaveLength(1)
      finish.resolve()
      await waitUntil(() => spoken.length === 2 || problems.length > 0)
      expect(problems).toEqual([])
      expect(spoken).toEqual(['Reply to Typed.', 'Reply to Spoken.'])
      expect(client.eventsOf('turn_begin').map(e => [e.session_id, e.text])).toEqual([[target.id, 'Typed'], [target.id, 'Spoken']])
      expect(f.bridge.calls.some(c => c.method === 'turn.steer')).toBe(false)
    } finally { finish.resolve(); link?.close(); client.connection.send = receive; f.dispose() }
  }, { runner: { async *run(_session, text) {
    await finish.promise
    yield { type: 'text_part', payload: { text: 'Reply to ' + text + '.' } }
  } } })
})

test('voice cancel checks the attached chat identity before aborting the native turn', async () => {
  const release = Promise.withResolvers<void>()
  let aborted = false
  await withInMemoryDaemon(async ({ client, connectClient }) => {
    const setup = await client.init(key), other = connectClient('other')
    await other.init('other')
    const voice_chat = { session_id: setup.session_id, runtime: 'xerxes' }
    const cancel = { session_key: key, voice_chat }
    try {
      await client.call('turn.submit', { session_key: key, text: 'Run' })
      await client.nextEvent('turn_begin')
      expect(await other.call('turn.cancel', cancel)).toMatchObject({ ok: false })
      expect(await client.call('turn.cancel', { ...cancel, voice_chat: { ...voice_chat, session_id: 'wrong' } })).toMatchObject({ ok: false })
      expect(await client.call('turn.cancel', { ...cancel, voice_chat: { ...voice_chat, runtime: 'codex' } })).toMatchObject({ ok: false })
      expect(aborted).toBe(false)
      expect(await client.call('turn.cancel', cancel)).toMatchObject({ ok: true })
      await client.nextEvent('turn_end')
      expect(aborted).toBe(true)
    } finally { release.resolve() }
  }, { runner: { async *run(_session, _text, signal) {
    signal.addEventListener('abort', () => { aborted = true; release.resolve() }, { once: true })
    await release.promise
  } } })
})

test('daemon refuses stale chat identity, busy turns, slash commands and saved Antigravity before dispatch', async () => {
  const present = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
  await withInMemoryDaemon(async ({ client, runtime }) => {
    const setup = await client.init(key), session = runtime.sessionStatus(key)!
    expect(setup.voice_chat_supported).toBe(true)
    const voice_chat = { session_id: setup.session_id, runtime: 'xerxes' }
    const send = (args = {}) => client.call('turn.submit', { session_key: key, submission_id: crypto.randomUUID(), voice_chat, text: 'Hello', ...args })
    for (const args of [{ session_key: 'another' }, { voice_chat: { ...voice_chat, session_id: 'another' } },
      { text: '/permissions accept-all' }, { if_busy: 'steer' }, { voice_chat: { ...voice_chat, runtime: 'codex' } }]) {
      expect(await send(args)).toMatchObject({ ok: false, code: 'voice-unavailable' })
    }
    session.metadata.acp_binding = binding('antigravity')
    expect(await send()).toMatchObject({ ok: false, code: 'voice-unavailable' })
    delete session.metadata.acp_binding
    expect(client.connection.activeSessionKey).toBe(key)
    expect(await send()).toEqual({ ok: true })
    try {
      await client.nextEvent('turn_begin')
      expect(await send()).toMatchObject({ ok: false, code: 'turn-active' })
      present.resolve()
      await client.nextEvent('approval_request')
      expect(await send({ text: 'Yes' })).toMatchObject({ ok: false, code: 'interaction-pending' })
    } finally { present.resolve(); finish.resolve() }
    await client.nextEvent('turn_end')
    expect(client.eventsOf('turn_begin')).toHaveLength(1)
  }, { runner: { async *run() {
    await present.promise
    yield { type: 'approval_request', payload: { id: 'approval', action: 'Approve' } }
    await finish.promise
    yield { type: 'text_part', payload: { text: 'Hello.' } }
  } } })
})

for (const provider of ['claude-code', 'codex'] as const) {
  test(`daemon delivers the voice prompt and reply through the ${provider} runner without changing modes`, async () => {
    const calls: string[] = []
    const spawn = (_bin: string, _args: readonly string[], options: { input: string }) => {
      calls.push(options.input)
      const events = provider === 'claude-code' ? [
        { type: 'assistant', message: { content: [{ type: 'text', text: 'Reply.' }] } },
        { type: 'result', subtype: 'success' },
      ] : [
        { type: 'thread.started', thread_id: 'thread' },
        { type: 'item.completed', item: { id: 'm', type: 'agent_message', text: 'Reply.' } },
        { type: 'turn.completed' },
      ]
      return { stdout: new Response(events.map(e => JSON.stringify(e)).join('\n') + '\n').body!, stderr: null, exited: Promise.resolve(0), kill() {} }
    }
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [{ id: provider, provider, name: provider, available: true, command: provider,
        binaryPath: '/fixture/' + provider, transport: provider === 'claude-code' ? 'claude-stream-json' : 'codex-exec-json', description: 'Fixture' }],
      createClaudeRunner: opts => new ClaudeStreamJsonRunner({ ...opts, spawn }),
      createCodexRunner: opts => new CodexExecJsonRunner({ ...opts, spawn }),
    })
    await withInMemoryDaemon(async ({ client, dir, runtime }) => {
      const sessionId = String((await client.init(key)).session_id)
      expect((await host.connect({ sessionId, agentId: provider, cwd: dir, initialModeId: 'manual' })).ok).toBe(true)
      const mode = host.getBinding(sessionId)?.current_mode
      expect(await client.call('turn.submit', { session_key: key, text: 'Check the build.', submission_id: 'voice-1',
        voice_chat: { session_id: sessionId, runtime: provider } })).toEqual({ ok: true })
      await client.nextEvent('turn_end')
      expect(calls).toHaveLength(1)
      expect(calls[0]?.trim()).toBe('Check the build.')
      expect(client.eventsOf('text_part')).toContainEqual(expect.objectContaining({ session_id: sessionId, text: 'Reply.' }))
      expect(host.getBinding(sessionId)?.current_mode).toBe(mode)
      expect(runtime.sessionStatus(key)?.permissionMode ?? runtime.status().permission_mode).toBe('manual')
    }, { serverOptions: { acpBridgeHost: host }, runtimeOptions: { permissionMode: 'manual' } })
  })
}
