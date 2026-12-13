// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { lspChanges, readLspView } from '../src/desktop/renderer/LspPanel.js'
import { prepareLspSettingsEdit } from '../src/lsp/settings.js'

const saved = { revision: 'v1', servers: [{ name: 'ts', enabled: true, languageId: 'typescript', extensions: ['.ts'], command: 'typescript-language-server', args: ['--stdio'], env: { TOKEN: 'private' }, timeoutMs: 30000 }] }
const form = (over: Record<string, string> = {}) => {
  const f = new FormData()
  for (const [k, v] of Object.entries({ enabled: 'on', languageId: 'typescript', extensions: '.ts, .tsx', timeoutMs: '5000', command: '', args: '', env: '', ...over })) f.set(k, v)
  return f
}

describe('desktop LSP settings', () => {
  test('editing visible fields preserves masked launch configuration', () => {
    expect(prepareLspSettingsEdit(saved, { revision: 'v1', name: 'ts', action: 'update', changes: lspChanges(form()) })[0]).toMatchObject({ command: 'typescript-language-server', args: ['--stdio'], env: { TOKEN: 'private' }, extensions: ['.ts', '.tsx'], timeoutMs: 5000 })
  })
  test('supports creation and explicit clearing with daemon validation', () => {
    const data = form({ extensions: '.jsx', command: 'new-server', args: '["--stdio"]', env: '{"MODE":"test"}' })
    expect(prepareLspSettingsEdit(saved, { revision: 'v1', name: 'new', action: 'create', changes: lspChanges(data) })[1]?.command).toBe('new-server')
    data.set('args', 'null'); data.set('env', 'null')
    const cleared = prepareLspSettingsEdit(saved, { revision: 'v1', name: 'ts', action: 'update', changes: lspChanges(data) })
    expect(cleared[0]?.env).toBeUndefined(); expect(cleared[0]?.args).toBeUndefined()
  })
  test('rejects malformed JSON and incompatible field types', () => {
    for (const [k, v] of [['args', '{'], ['args', '{}'], ['args', '[1]'], ['env', '[]'], ['env', '{"a":1}']] as const) expect(() => lspChanges(form({ [k]: v }))).toThrow()
  })
  test('rejects stale revisions instead of overwriting another editor', () => {
    expect(() => prepareLspSettingsEdit(saved, { revision: 'old', name: 'ts', action: 'update', changes: lspChanges(form()) })).toThrow('reload')
  })
  test('validates response shape and discards unexpected private fields', () => {
    const view = readLspView({ ...saved, warnings: [] })
    expect(view.servers[0]).not.toHaveProperty('env'); expect(view.servers[0]).not.toHaveProperty('command')
    expect(() => readLspView({ revision: 'v1', servers: [], warnings: 'wrong' })).toThrow()
    expect(() => readLspView({ revision: 'v1', servers: [{ name: 'ts' }], warnings: [] })).toThrow()
  })
})
