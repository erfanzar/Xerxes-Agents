// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { ToolRegistry, renderToolGuidance } from '../src/executors/toolRegistry.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: `${name} description`, parameters: { type: 'object', properties: {} } } })
const noop = () => 'ok'

describe('tool guidance', () => {
  test('returns segments only for tools that declared them, in caller order', () => {
    const reg = new ToolRegistry()
    reg.register(def('Alpha'), noop, 'default', undefined, 'alpha policy')
    reg.register(def('Beta'), noop)
    reg.register(def('Gamma'), noop, 'default', undefined, 'gamma policy')
    expect(reg.guidanceForTools(['Beta', 'Gamma', 'Unknown', 'Alpha']))
      .toEqual([{ name: 'Gamma', text: 'gamma policy' }, { name: 'Alpha', text: 'alpha policy' }])
  })

  test('agent-specific variants win through the same lookup as execution', () => {
    const reg = new ToolRegistry()
    reg.register(def('Shared'), noop, 'default', undefined, 'shared default')
    reg.register(def('Shared'), noop, 'researcher', undefined, 'researcher override')
    expect(reg.guidanceForTools(['Shared'], 'researcher')).toEqual([{ name: 'Shared', text: 'researcher override' }])
    expect(reg.guidanceForTools(['Shared'])).toEqual([{ name: 'Shared', text: 'shared default' }])
    expect(reg.guidanceForTools(['Shared'], 'coder')).toEqual([{ name: 'Shared', text: 'shared default' }])
  })

  test('replace swaps the guidance with the definition', () => {
    const reg = new ToolRegistry()
    reg.register(def('Tool'), noop, 'default', undefined, 'before')
    reg.replace(def('Tool'), noop, 'default', undefined, 'after')
    expect(reg.guidanceForTools(['Tool'])).toEqual([{ name: 'Tool', text: 'after' }])
    reg.replace(def('Tool'), noop, 'default')
    expect(reg.guidanceForTools(['Tool'])).toEqual([])
  })

  test('rendering is empty for no segments and stable for an unchanged surface', () => {
    expect(renderToolGuidance([])).toBe('')
    const segs = [{ name: 'WriteFile', text: 'read before write.' }, { name: 'exec_command', text: 'argv only.' }]
    const first = renderToolGuidance(segs)
    expect(first).toBe('[Tool usage: WriteFile]\nread before write.\n\n[Tool usage: exec_command]\nargv only.')
    expect(renderToolGuidance(segs)).toBe(first)
  })

  test('shipped file-write guidance travels with the registered surface', async () => {
    const { registerFileTools } = await import('../src/tools/fileTools.js')
    const reg = new ToolRegistry()
    registerFileTools(reg, { resolveInWorkspace: (v: string) => v } as never)
    const names = ['FileEditTool', 'WriteFile'], segs = reg.guidanceForTools(names)
    expect(segs.map(s => s.name)).toEqual(names)
    for (const s of segs) {
      expect(s.text).toContain('ReadFile a file before your first write to it')
      expect(s.text).toContain('Your own successful writes count as a fresh read')
    }
  })

  test('shipped exec_command guidance states the argv and batching contract', async () => {
    const { registerProcessTools } = await import('../src/tools/processTools.js')
    const reg = new ToolRegistry()
    registerProcessTools(reg, { resolveInWorkspace: (v: string) => v } as never)
    const [seg] = reg.guidanceForTools(['exec_command'])
    expect(seg?.text).toContain('never a single shell string')
    expect(seg?.text).toContain('runs alone')
  })
})
