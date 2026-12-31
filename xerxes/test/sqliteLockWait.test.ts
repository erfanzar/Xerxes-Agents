// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { AgentSettingsStore } from '../src/agents/settingsStore.js'
import { openHubDatabase } from '../src/hub/sqlite.js'
import { withTempDir } from './support/tempWorkspace.js'

// Opening blocks this thread, so the lock has to be held by another process.
const HOLD = `import { Database } from 'bun:sqlite'
const db = new Database(process.argv[1]); db.exec('PRAGMA locking_mode = EXCLUSIVE; PRAGMA journal_mode = WAL; CREATE TABLE held (a)')
console.log('held'); setTimeout(() => db.close(), 400)`

for (const [name, open] of [
  ['agent settings', (path: string) => { const store = new AgentSettingsStore(path); expect(store.read()).toEqual({ revision: 0 }); store.close() }],
  ['Hub', (path: string) => { openHubDatabase(path).close() }],
] as const) {
  test(`the ${name} database waits for another process instead of failing at once`, () => withTempDir(async dir => {
    const path = join(dir, 'shared.sqlite'), holder = Bun.spawn([process.execPath, '-e', HOLD, path], { stdout: 'pipe', stderr: 'inherit' })
    await holder.stdout.getReader().read()
    open(path)
    expect(await holder.exited).toBe(0)
  }))
}
