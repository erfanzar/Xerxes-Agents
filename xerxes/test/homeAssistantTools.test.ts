// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ConfigurationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { HOME_ASSISTANT_TOOL_DEFINITIONS, HomeAssistantClient, registerHomeAssistantTools } from '../src/tools/homeAssistantTools.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { withEnv } from './support/tempWorkspace.js'

const call = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })
const parse = (v: string): JsonObject => JSON.parse(v) as JsonObject
const jsonRes = (v: unknown, status = 200) => new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' }, status })

test('Home Assistant tools use an explicit authenticated client and preserve entity/service filtering', async () => {
  const calls: Array<{ readonly body: string | undefined; readonly headers: Headers; readonly method: string; readonly url: string }> = []
  const states = [
    { entity_id: 'light.kitchen_main', state: 'off', attributes: { area_id: 'kitchen' } },
    { entity_id: 'light.living_room', state: 'on', attributes: { area_id: 'living_room' } },
    { entity_id: 'switch.coffee', state: 'off', attributes: { area_id: 'kitchen' } },
  ]
  const services = [
    { domain: 'light', services: { turn_on: { description: 'Turn on' }, turn_off: { description: 'Turn off' } } },
    { domain: 'switch', services: { turn_on: { description: 'Turn on' }, turn_off: { description: 'Turn off' } } },
  ]
  const client = new HomeAssistantClient({
    baseUrl: 'https://hass.test/nested', token: 'explicit-token',
    fetchImplementation: async (input, init) => {
      const url = input.toString()
      calls.push({ body: typeof init?.body === 'string' ? init.body : undefined, headers: new Headers(init?.headers), method: init?.method ?? 'GET', url })
      if (url.endsWith('/api/states')) return jsonRes(states)
      if (url.endsWith('/api/services')) return jsonRes(services)
      if (url.endsWith('/api/states/light.kitchen_main')) return jsonRes({ ...states[0], last_changed: '2026-07-13T12:00:00Z', last_updated: '2026-07-13T12:01:00Z' })
      if (url.endsWith('/api/services/light/turn_on')) return jsonRes([{ entity_id: 'light.kitchen_main', state: 'on' }])
      return jsonRes({ error: 'not found' }, 404)
    },
  })
  const reg = new ToolRegistry(), ctx = { metadata: {} }
  registerHomeAssistantTools(reg, { client })
  expect(parse(await reg.execute(call('ha_list_entities', { area: 'kitchen', domain: 'light' }), ctx))).toEqual({
    count: 1, entities: [{ attributes: { area_id: 'kitchen' }, entity_id: 'light.kitchen_main', state: 'off' }],
  })
  expect(parse(await reg.execute(call('ha_list_services', { domain: 'light' }), ctx)).domains).toEqual([services[0]!])
  expect(parse(await reg.execute(call('ha_get_state', { entity_id: 'light.kitchen_main' }), ctx))).toEqual({
    attributes: { area_id: 'kitchen' }, entity_id: 'light.kitchen_main', last_changed: '2026-07-13T12:00:00Z', last_updated: '2026-07-13T12:01:00Z', state: 'off',
  })
  expect(parse(await reg.execute(call('ha_call_service', { data: { entity_id: 'light.kitchen_main' }, domain: 'light', service: 'turn_on' }), ctx))).toEqual({
    changed: [{ entity_id: 'light.kitchen_main', state: 'on' }], domain: 'light', ok: true, service: 'turn_on',
  })
  expect(calls).toHaveLength(4)
  expect(calls.every(e => e.url.startsWith('https://hass.test/nested/api/'))).toBeTrue()
  expect(calls.every(e => e.headers.get('Authorization') === 'Bearer explicit-token')).toBeTrue()
  const svc = calls.find(e => e.url.endsWith('/api/services/light/turn_on'))
  expect(svc?.method).toBe('POST')
  expect(svc?.body).toBe(JSON.stringify({ entity_id: 'light.kitchen_main' }))
})

test('Home Assistant tools return body-safe errors for not-found and service failures', async () => {
  const client = new HomeAssistantClient({
    baseUrl: 'https://hass.test', token: 'safe-token',
    fetchImplementation: async input => {
      const p = new URL(input.toString()).pathname
      if (p.includes('/api/states/')) return jsonRes({ message: 'entity does not exist' }, 404)
      if (p.includes('/api/services/')) return new Response('the secret token is safe-token', { status: 503 })
      return jsonRes([])
    },
  })
  const reg = new ToolRegistry(), ctx = { metadata: {} }
  registerHomeAssistantTools(reg, { client })
  expect(parse(await reg.execute(call('ha_get_state', { entity_id: 'light.does_not_exist' }), ctx))).toEqual({ entity_id: 'light.does_not_exist', error: 'not_found' })
  const failed = parse(await reg.execute(call('ha_call_service', { domain: 'light', service: 'turn_on' }), ctx))
  expect(failed).toEqual({ domain: 'light', error: 'request_failed', ok: false, service: 'turn_on' })
  expect(JSON.stringify(failed)).not.toContain('safe-token')
})

test('Home Assistant credentials are always explicit and registry definitions remain host-bound', () =>
  withEnv({ HASS_TOKEN: 'environment-token', HASS_BASE_URL: 'https://environment-hass.test' }, async () => {
    expect(() => new HomeAssistantClient({ baseUrl: 'https://hass.test', fetchImplementation: async () => jsonRes([]) })).toThrow(ConfigurationError)
    let auth: string | null = null
    const localClient = new HomeAssistantClient({
      allowUnauthenticated: true, baseUrl: 'http://localhost:8123',
      fetchImplementation: async (_i, init) => { auth = new Headers(init?.headers).get('Authorization'); return jsonRes([]) },
    })
    await localClient.listStates()
    expect(auth).toBeNull()
    const reg = new ToolRegistry()
    registerHomeAssistantTools(reg, { client: localClient })
    expect(reg.definitions().map(d => d.function.name).sort()).toEqual(['ha_call_service', 'ha_get_state', 'ha_list_entities', 'ha_list_services'])
    expect(HOME_ASSISTANT_TOOL_DEFINITIONS.map(d => d.function.name)).toEqual(['ha_list_entities', 'ha_list_services', 'ha_get_state', 'ha_call_service'])
  }))
