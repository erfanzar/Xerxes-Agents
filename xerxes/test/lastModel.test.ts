// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { withInMemoryDaemon, type InMemoryDaemonContext } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

async function twoProviders(body: (ctx: InMemoryDaemonContext & { store: ProfileStore }) => Promise<void>): Promise<void> {
  await withTempDir(async home => {
    const store = new ProfileStore(join(home, 'profiles.json'))
    store.save({ name: 'cloud', baseUrl: 'https://cloud.test/v1', apiKey: 'k', model: 'cloud-small', provider: 'openai', setActive: false, sampling: { reasoning_effort: 'high' } })
    store.save({ name: 'local', baseUrl: 'http://127.0.0.1:9/v1', apiKey: 'k', model: 'local-model', provider: 'openai' })
    await withInMemoryDaemon(ctx => {
      // The real service stamps every new chat with its main provider.
      ctx.runtime.reload({ provider_profile: 'local' })
      return body({ ...ctx, store })
    }, { runtimeOptions: { model: 'local-model' }, serverOptions: { profileStore: store } })
  })
}
const pick = { model: 'cloud-large', provider_profile: 'cloud', session_only: true }

test('a new chat starts on the model and thinking level picked last', async () => {
  await twoProviders(async ({ client, runtime, store }) => {
    expect((await client.init('first', { last_model: true })).model).toBe('local-model')
    await client.call('set_model', { ...pick, remember: true })
    expect(store.active()?.name).toBe('local')

    expect(await client.init('second', { last_model: true })).toMatchObject({ model: 'cloud-large', reasoning_effort: 'high' })
    expect(runtime.sessionStatus('second')?.metadata.provider_profile).toBe('cloud')
    expect((await client.init('other-client')).model).toBe('local-model')

    // The newest choice wins, also when it is the main provider again.
    store.setActive('local')
    expect((await client.init('third', { last_model: true })).model).toBe('local-model')
  })
})

test('a pick made for one chat only is not remembered, and a removed provider is ignored', async () => {
  await twoProviders(async ({ client, store }) => {
    await client.init('first')
    await client.call('set_model', pick)
    expect(store.lastModel()).toBeUndefined()
    await client.call('set_model', { ...pick, remember: true })
    expect(store.lastModel()).toEqual({ profile: 'cloud', model: 'cloud-large' })
    store.delete('cloud')
    expect((await client.init('second', { last_model: true })).model).toBe('local-model')
  })
})

test('opening an older chat keeps its own model', async () => {
  await twoProviders(async ({ client, runtime }) => {
    const first = await client.init('first')
    await client.call('prompt', { user_input: 'Hello' })
    await client.nextEvent('turn_end')
    await runtime.flushSessions()
    await client.init('second')
    await client.call('set_model', { ...pick, remember: true })
    runtime.evictSession('first')
    expect((await client.init('again', { resume_session_id: first.session_id, last_model: true })).model).toBe('local-model')
  })
})
