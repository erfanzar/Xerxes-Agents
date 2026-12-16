// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { Buffer } from 'node:buffer'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerGoogleTools, type GoogleRequest } from '../src/mcp/googleTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'

function fixture(response: unknown = {}) {
  const calls: { service: string; path: string; init?: RequestInit }[] = []
  const request: GoogleRequest = async (service, path, init) => {
    calls.push({ service, path, ...(init === undefined ? {} : { init }) })
    return response
  }
  const registry = new ToolRegistry()
  registerGoogleTools(registry, request)
  const invoke = async (name: string, args: JsonObject, signal?: AbortSignal): Promise<unknown> => {
    const handler = registry.get(name)
    if (!handler) throw new Error(`Missing tool ${name}`)
    return handler(args, { metadata: {} }, signal)
  }
  return { registry, calls, invoke }
}

const start = '2026-12-15T10:00:00Z', end = '2026-12-15T11:00:00Z'
const event = { id: 'abc123', summary: 'Meeting', start: { dateTime: start }, end: { dateTime: end } }

describe('Google workspace narrow tools (offline)', () => {
  test('forwards only the execution context session ID as the fourth transport argument', async () => {
    const calls: (string | undefined)[] = []
    const registry = new ToolRegistry()
    registerGoogleTools(registry, async (_service, _path, _init, sessionId) => {
      calls.push(sessionId)
      return { messages: [] }
    })
    const handler = registry.get('gmail_search')
    if (!handler) throw new Error('Missing gmail_search')
    await handler({ query: 'x' }, { metadata: {}, sessionId: 'local-session' })
    await handler({ query: 'x' }, { metadata: {} })
    expect(calls).toEqual(['local-session', undefined])
    await expect(Promise.resolve().then(() => handler({ query: 'x', sessionId: 'forged' }, { metadata: {} }))).rejects.toThrow()
    expect(calls).toHaveLength(2)
  })

  test('registers precisely eight strict tools with conservative mutation capabilities', () => {
    const { registry } = fixture()
    expect(registry.definitions().map(d => d.function.name).sort()).toEqual([
      'calendar_create', 'calendar_delete', 'calendar_list', 'calendar_update',
      'gmail_draft', 'gmail_read', 'gmail_search', 'gmail_send',
    ])
    for (const definition of registry.definitions()) {
      expect(definition.function.parameters.additionalProperties).toBe(false)
      if (definition.function.name.startsWith('calendar_')) expect(definition.function.description).toContain('Requires calendar.events.owned.')
      const readOnly = ['gmail_search', 'gmail_read', 'calendar_list'].includes(definition.function.name)
      expect(registry.capabilities(definition.function.name).readOnly).toBe(readOnly)
      expect(registry.capabilities(definition.function.name).concurrencySafe).toBe(readOnly)
    }
  })

  test('search encodes queries/tokens and bounds list output, without leaking arbitrary fields', async () => {
    const f = fixture({ messages: Array.from({ length: 60 }, () => ({ id: 'abc123', threadId: 'def456', secret: 'omit' })), nextPageToken: 'next' })
    const result = await f.invoke('gmail_search', { query: 'from:a@example.com & x=#', limit: 2, page_token: 'a+/=' })
    const url = new URL(f.calls[0]!.path, 'https://example.com')
    expect(url.pathname).toBe('/messages')
    expect(url.searchParams.get('q')).toBe('from:a@example.com & x=#')
    expect(url.searchParams.get('maxResults')).toBe('2')
    expect(url.searchParams.get('pageToken')).toBe('a+/=')
    expect(result).toEqual({ messages: [{ id: 'abc123', threadId: 'def456' }, { id: 'abc123', threadId: 'def456' }], nextPageToken: 'next', truncated: true })
  })

  test('read returns bounded plain text and selected headers, not HTML or attachments', async () => {
    const f = fixture({ id: 'abc123', threadId: 'def456', snippet: 'preview', raw: 'secret', payload: {
      mimeType: 'multipart/mixed', headers: [{ name: 'Subject', value: 'Hello' }, { name: 'X-Secret', value: 'hidden' }],
      parts: [{ mimeType: 'text/plain', body: { data: Buffer.from('Hello 🌍').toString('base64url') } },
        { mimeType: 'text/html', body: { data: Buffer.from('<script>secret</script>').toString('base64url') } },
        { mimeType: 'text/plain', filename: 'secret.txt', body: { data: Buffer.from('attachment').toString('base64url') } }],
    } })
    const result = await f.invoke('gmail_read', { id: 'abc123' })
    expect(result).toMatchObject({ id: 'abc123', body: 'Hello 🌍', headers: { subject: 'Hello' } })
    expect(JSON.stringify(result)).not.toContain('secret')
    expect(f.calls[0]!.path).toBe('/messages/abc123?format=full')
  })

  test('draft constructs safe UTF-8 MIME; send accepts only an existing draft ID', async () => {
    const f = fixture({ id: 'r-123', message: { id: 'abc123', threadId: 'def456' } })
    await f.invoke('gmail_draft', { to: ['alice@example.com'], subject: 'Héllo', body: 'One\nTwo' })
    expect(f.calls[0]!.path).toBe('/drafts')
    expect(f.calls[0]!.init?.method).toBe('POST')
    const payload = JSON.parse(String(f.calls[0]!.init?.body)) as { message: { raw: string } }
    const mime = Buffer.from(payload.message.raw, 'base64url').toString('utf8')
    expect(mime).toContain('To: alice@example.com\r\n')
    expect(mime).toContain('Subject: =?UTF-8?B?')
    expect(mime).toContain('Content-Transfer-Encoding: base64\r\n')
    const s = fixture({ id: 'abc123', threadId: 'def456' })
    await s.invoke('gmail_send', { draft_id: 'r-123' })
    expect(s.calls[0]).toMatchObject({ service: 'gmail', path: '/drafts/send', init: { method: 'POST', body: '{"id":"r-123"}' } })
  })

  test.each(['../x', '%2e%2e', 'x/y', 'x?alt=media', 'x#y', '//host', 'x\\y', '', 'x\r\nX: injected'])('rejects unsafe IDs %j without requests', async id => {
    const f = fixture()
    for (const name of ['gmail_read', 'calendar_update', 'calendar_delete']) {
      await expect(f.invoke(name, { id, ...(name === 'calendar_update' ? { title: 'x' } : {}) })).rejects.toThrow()
    }
    await expect(f.invoke('gmail_send', { draft_id: id })).rejects.toThrow()
    expect(f.calls).toHaveLength(0)
  })

  test('rejects header injection, oversized input, unknown fields, wrong types and invalid limits', async () => {
    const f = fixture()
    for (const args of [
      { to: ['a@example.com\r\nBcc: other@example.com'], subject: 'x', body: 'x' },
      { to: ['Name <a@example.com>'], subject: 'x', body: 'x' },
      { to: ['a@example.com'], subject: 'x\nBcc: other@example.com', body: 'x' },
      { to: [], subject: 'x', body: 'x' },
      { to: ['a@example.com'], subject: 'x', body: 'x'.repeat(20_001) },
    ]) await expect(f.invoke('gmail_draft', args)).rejects.toThrow()
    const invalidSearches: JsonObject[] = [{ query: 'x', limit: 51 }, { query: 'x', limit: 0 }, { query: 'x', limit: 1.5 }, { query: 'x', limit: '2' }, { query: 'x', url: '/anything' }]
    for (const args of invalidSearches) {
      await expect(f.invoke('gmail_search', args)).rejects.toThrow()
    }
    await expect(f.invoke('gmail_send', { draft_id: 'r-123', raw: 'anything' })).rejects.toThrow()
    expect(f.calls).toHaveLength(0)
  })

  test('rejects outputs exceeding the byte budget even when Unicode fits character limits', async () => {
    const f = fixture({ items: Array.from({ length: 50 }, () => ({ ...event, summary: '界'.repeat(300), description: '界'.repeat(400), location: '界'.repeat(200) })) })
    await expect(f.invoke('calendar_list', { start, end, limit: 50 })).rejects.toThrow('output limit')
  })

  test('calendar lists within explicit time bounds and creates/patches only supported fields', async () => {
    const f = fixture({ items: [event], nextPageToken: 'next' })
    expect(await f.invoke('calendar_list', { start, end, limit: 5 })).toMatchObject({ events: [event] })
    const url = new URL(f.calls[0]!.path, 'https://example.com')
    expect(url.pathname).toBe('/events')
    expect(url.searchParams.get('timeMin')).toBe(start)
    expect(url.searchParams.get('singleEvents')).toBe('true')
    const c = fixture(event)
    await c.invoke('calendar_create', { title: 'Meeting', start, end, location: 'Here' })
    expect(c.calls[0]).toMatchObject({ service: 'calendar', path: '/events?sendUpdates=none', init: { method: 'POST' } })
    expect(JSON.parse(String(c.calls[0]!.init?.body))).toEqual({ summary: 'Meeting', start: { dateTime: start }, end: { dateTime: end }, location: 'Here' })
    await c.invoke('calendar_update', { id: 'abc123', title: 'Renamed' })
    expect(c.calls[1]).toMatchObject({ path: '/events/abc123?sendUpdates=none', init: { method: 'PATCH', body: '{"summary":"Renamed"}' } })
    const d = fixture(undefined)
    expect(await d.invoke('calendar_delete', { id: 'abc123' })).toEqual({ deleted: true, id: 'abc123' })
    expect(d.calls[0]!.init?.method).toBe('DELETE')
  })

  test('calendar rejects ambiguous/impossible dates, reversed intervals and empty patches', async () => {
    const f = fixture()
    for (const invalid of ['2026-12-15', '2026-02-30T10:00:00Z', '2026-12-15T10:00:00', '2026-12-15T25:00:00Z']) {
      await expect(f.invoke('calendar_create', { title: 'x', start: invalid, end })).rejects.toThrow()
    }
    await expect(f.invoke('calendar_list', { start: end, end: start })).rejects.toThrow()
    await expect(f.invoke('calendar_update', { id: 'abc123' })).rejects.toThrow()
    await expect(f.invoke('calendar_update', { id: 'abc123', start })).rejects.toThrow()
    expect(f.calls).toHaveLength(0)
  })

  test('rejects malformed provider responses rather than reporting false success', async () => {
    for (const response of [null, [], { error: { message: 'denied' } }, { id: 12 }]) {
      const f = fixture(response)
      await expect(f.invoke('gmail_read', { id: 'abc123' })).rejects.toThrow()
      await expect(f.invoke('gmail_draft', { to: ['a@example.com'], subject: 'x', body: 'x' })).rejects.toThrow()
      await expect(f.invoke('calendar_create', { title: 'x', start, end })).rejects.toThrow()
    }
    await expect(fixture({ messages: 'bad' }).invoke('gmail_search', { query: 'x' })).rejects.toThrow()
    await expect(fixture({ items: [null] }).invoke('calendar_list', { start, end })).rejects.toThrow()
    await expect(fixture({ error: 'failed' }).invoke('calendar_delete', { id: 'abc123' })).rejects.toThrow()
  })

  test('bounds message text and propagates abort without issuing a cancelled request', async () => {
    const f = fixture({ id: 'abc123', payload: { mimeType: 'text/plain', body: { data: Buffer.from('x'.repeat(20_000)).toString('base64url') } } })
    const result = await f.invoke('gmail_read', { id: 'abc123' })
    expect(result).toMatchObject({ body: 'x'.repeat(16_000), truncated: true })
    const controller = new AbortController()
    await f.invoke('gmail_search', { query: 'x' }, controller.signal).catch(() => undefined)
    expect(f.calls[1]!.init?.signal).toBe(controller.signal)
    controller.abort()
    const before = f.calls.length
    await expect(f.invoke('gmail_send', { draft_id: 'r-123' }, controller.signal)).rejects.toThrow()
    expect(f.calls).toHaveLength(before)
  })
})
