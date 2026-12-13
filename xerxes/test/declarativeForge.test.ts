// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { DeclarativeToolForge, creatorTraceValues } from '../src/extensions/declarativeForge.js'
import { registerCreatorForgeTool } from '../src/tools/creatorForge.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const withForge = <T>(body: (store: DeclarativeToolForge) => T | Promise<T>) =>
  withTempDir(dir => body(new DeclarativeToolForge(join(dir, 'forged-tools.json'))), 'xerxes-forge-')

const execForge = (r: ToolRegistry, id: string, args: JsonObject, metadata: Record<string, unknown>, sessionId: string) =>
  r.execute({ id, type: 'function', function: { name: 'CreatorForgeTool', arguments: args } }, { metadata, sessionId })

test('declarative forge persists immutable versions and renders only declared scalar inputs', () => withForge(store => {
  const defined = store.define({
    name: 'release-note', version: '0.1.0', description: 'Format one verified release note.',
    parameters: [{ name: 'scope', required: true }, { name: 'summary', required: true }, { name: 'prefix', default: 'Changed' }],
    template: '{{prefix}} {{scope}}: {{summary}}',
  })
  expect(defined.name).toBe('release-note')
  expect(store.run('release-note', undefined, { scope: 'daemon', summary: 'added creator mode' }))
    .toMatchObject({ name: 'release-note', version: '0.1.0', output: 'Changed daemon: added creator mode' })

  const reopened = new DeclarativeToolForge(store.filePath)
  expect(reopened.list()).toHaveLength(1)
  expect(() => reopened.define({ name: 'release-note', version: '0.1.0', description: 'replacement', template: 'replacement' })).toThrow('immutable')
  expect(() => reopened.run('release-note', '0.1.0', { typo: 'value' })).toThrow('not a declared parameter')
  expect(reopened.undefine('release-note', '0.1.0')).toBe(true)
  expect(reopened.list()).toEqual([])
}))

test('declarative forge rejects executable-looking schema escapes instead of inventing a host capability', () => withForge(store => {
  expect(() => store.define({ name: 'unsafe-tool', version: '0.1.0', description: 'Bad undeclared placeholder.', parameters: [], template: '{{command}}' })).toThrow('undeclared parameter command')
  expect(() => store.define({ name: '../escape', version: '0.1.0', description: 'Bad name.', template: 'text' })).toThrow('lowercase letters')
}))

test('CreatorForgeTool refuses durable catalog mutation in plan mode', () => withForge(async store => {
  const r = new ToolRegistry(), metadata: Record<string, unknown> = { permission_mode: 'plan' }
  registerCreatorForgeTool(r, store)
  await expect(execForge(r, 'forge-plan-1', { action: 'define', name: 'briefing', version: '0.1.0', description: 'Format a briefing.', template: 'Briefing' }, metadata, 'session-plan'))
    .rejects.toThrow('disabled in plan mode')
  expect(store.list()).toEqual([])
  expect(creatorTraceValues(metadata)[0]).toMatchObject({ action: 'define', status: 'error' })
}))

test('CreatorForgeTool is fail-closed and records an observable session trace', () => withForge(async store => {
  const r = new ToolRegistry(), metadata: Record<string, unknown> = {}
  registerCreatorForgeTool(r, store)
  expect(r.capabilities('CreatorForgeTool')).toMatchObject({ destructive: true, openWorld: false, readOnly: false })
  expect(JSON.parse(await execForge(r, 'forge-1', { action: 'define', name: 'briefing', version: '0.1.0', description: 'Format a briefing.', parameters: [{ name: 'topic', required: true }], template: 'Briefing: {{topic}}' }, metadata, 'session-1')).ok).toBe(true)
  expect(JSON.parse(await execForge(r, 'forge-2', { action: 'run', name: 'briefing', input: { topic: 'telemetry' } }, metadata, 'session-1')).output).toBe('Briefing: telemetry')
  expect(creatorTraceValues(metadata).map(row => row.action)).toEqual(['define', 'run'])
}))
