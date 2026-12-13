// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { DaemonConfig } from '../src/daemon/config.js'
import { daemonMonitorWebhookHub } from '../src/daemon/monitorWebhooks.js'

const secret = 'webhook-config-test-only-secret-123456789'
const cfg = (value?: unknown): DaemonConfig => ({
  channels: {}, control: {}, maxConcurrentTurns: 1, projectDirectory: '/tmp',
  runtime: value === undefined ? {} : { monitor_webhooks: value }, workspace: {},
})

test('webhook configuration is opt-in and discovery never returns secrets', async () => {
  expect(daemonMonitorWebhookHub(cfg(), {})).toBeUndefined()
  const hub = daemonMonitorWebhookHub(cfg({ port: 0, sources: [{ name: 'build', secret_env: 'BUILD_WEBHOOK_SECRET' }] }), { BUILD_WEBHOOK_SECRET: secret })!
  expect(hub.url).toBeUndefined()
  expect(hub.list()).toEqual([{ name: 'build' }])
  expect(JSON.stringify(hub.list())).not.toContain(secret)
  await hub.stop()
})

test('webhook configuration rejects missing secrets and invalid host settings without exposing secrets', () => {
  for (const v of [null, {}, { port: -1, sources: [] }, { host: 'a\nb', sources: [] }, { sources: [{ name: '../bad', secret_env: 'KEY' }] }, { sources: [{ name: 'build', secret }] }, { sources: [{ name: 'build', secret_env: 'KEY' }] }]) {
    expect(() => daemonMonitorWebhookHub(cfg(v), {})).toThrow()
  }
  expect(() => daemonMonitorWebhookHub(cfg({ sources: [{ name: 'build', secret_env: 'KEY' }] }), { KEY: 'short' })).toThrow(/32 secret bytes/)
  expect(() => daemonMonitorWebhookHub(cfg({ sources: [{ name: 'build', secret_env: 'KEY' }, { name: 'build', secret_env: 'KEY' }] }), { KEY: secret })).toThrow()
})
