// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import {
  MAX_ASSEMBLY_PROVENANCE_ENTRIES, assembleContextLayers, assembleTurnContext, layerDigests,
  readAssemblyProvenance, recordAssemblyProvenance, renderTurnContext, stripTurnContext,
} from '../src/context/assembly.js'
import { joinSystemSegments } from '../src/streaming/promptCaching.js'

const fullInput = {
  addendum: 'operator note', agentPrompt: 'You are a coding agent.', bootstrap: 'Workspace prelude',
  memory: 'user prefers bun', modeHint: '[Mode: plan]', selfMemory: 'I previously fixed the gateway',
  subagentJoin: 'Background subagents are joined before the parent turn ends.',
  toolGuidance: '[Tool usage: WriteFile]\nread before write.',
}

describe('context assembly', () => {
  test('assembles every system layer in order, none of them per-turn', () => {
    const layers = assembleContextLayers(fullInput)
    expect(layers.map(l => l.name)).toEqual(['bootstrap', 'agent', 'tool_guidance', 'mode_hint', 'subagent_join', 'memory', 'self_memory', 'addendum'])
    for (const l of layers) expect(l.volatile).toBeUndefined()
  })

  test('per-turn changes form a labelled turn context, and nothing when nothing changed', () => {
    expect(renderTurnContext(assembleTurnContext({ contextDeltas: '', memoryChanges: ' ', recoveredSubagents: '' }))).toBe('')
    const turnIn = { contextDeltas: 'reasoning: high', instructionUpdates: 'AGENTS.md changed', memoryChanges: '## Memory written since this conversation began', recoveredSubagents: '1 delegated task handle(s) were recovered' }
    const segs = assembleTurnContext({ ...turnIn, selfMemoryChanges: '' })
    expect(segs.map(s => s.name)).toEqual(['recovered_subagents', 'instruction_updates', 'context_deltas', 'memory_changes'])
    const text = renderTurnContext(segs)
    expect(text.startsWith('<turn-context>\nXerxes attached this')).toBe(true)
    expect(text.endsWith('</turn-context>')).toBe(true)
    expect(text).toContain('reasoning: high')
    expect(renderTurnContext(assembleTurnContext(turnIn))).toBe(text)
    expect(stripTurnContext(`${text}\n\nfollow as the goal says`)).toBe('follow as the goal says')
    expect(stripTurnContext(`  ${text}\n\n${text}\n\ncontinue`)).toBe('continue')
    expect(stripTurnContext('why does <turn-context> leak?')).toBe('why does <turn-context> leak?')
  })

  test('approved lessons are a named turn layer and empty recall adds nothing', () => {
    expect(assembleTurnContext({ approvedLessons: '' })).toEqual([])
    const text = '## Approved lessons for this workspace\nReviewed fixture guidance'
    expect(assembleTurnContext({ approvedLessons: text })).toEqual([{ name: 'approved_lessons', text }])
    expect(renderTurnContext(assembleTurnContext({ approvedLessons: text }))).toContain(text)
    expect(assembleContextLayers(fullInput).some(l => l.name === 'approved_lessons')).toBe(false)
  })

  test('identical inputs assemble byte-identically (cache-parity contract)', () => {
    const first = joinSystemSegments(assembleContextLayers(fullInput))
    expect(joinSystemSegments(assembleContextLayers({ ...fullInput }))).toBe(first)
    expect(joinSystemSegments(assembleContextLayers({ ...fullInput, agentPrompt: 'You are a coding agent. ' }))).not.toBe(first)
  })

  test('drops empty contributions instead of emitting blank separators', () => {
    expect(assembleContextLayers({ addendum: '', agentPrompt: '', bootstrap: 'prelude', memory: 'recall', modeHint: '', selfMemory: '', subagentJoin: '', toolGuidance: '' }).map(l => l.name))
      .toEqual(['bootstrap', 'memory'])
  })

  test('absent optional layers behave exactly like empty ones', () => {
    const base = { agentPrompt: '', bootstrap: 'b', modeHint: '', subagentJoin: '', toolGuidance: '' }
    expect(assembleContextLayers(base)).toEqual(assembleContextLayers({ ...base, memory: '' }))
  })

  test('layer digests are per-layer, stable, and sensitive to content', () => {
    const layers = assembleContextLayers(fullInput), digests = layerDigests(layers)
    expect(digests.map(d => d.name)).toEqual(layers.map(l => l.name))
    expect(layerDigests(assembleContextLayers({ ...fullInput }))).toEqual(digests)
    const moved = new Map(layerDigests(assembleContextLayers({ ...fullInput, memory: 'different recall' })).map(d => [d.name, d.hash]))
    const before = new Map(digests.map(d => [d.name, d.hash]))
    expect(moved.get('memory')).not.toBe(before.get('memory'))
    expect(moved.get('bootstrap')).toBe(before.get('bootstrap'))
    expect(moved.get('addendum')).toBe(before.get('addendum'))
    for (const d of digests) expect(d.hash).toMatch(/^[0-9a-f]{16}$/)
  })

  test('provenance records persist per turn in a bounded ring', () => {
    const metadata: Record<string, unknown> = {}
    for (let i = 0; i < MAX_ASSEMBLY_PROVENANCE_ENTRIES + 5; i++) {
      recordAssemblyProvenance(metadata, { layers: layerDigests(assembleContextLayers({ ...fullInput, memory: `recall-${i}` })), ...(i % 2 === 0 ? { turnId: `turn-${i}` } : {}), recordedAt: 1_000 + i })
    }
    const records = readAssemblyProvenance(metadata)
    expect(records).toHaveLength(MAX_ASSEMBLY_PROVENANCE_ENTRIES)
    expect(records[0]?.recordedAt).toBe(1_005)
    expect(records.at(-1)?.turnId).toBe(`turn-${MAX_ASSEMBLY_PROVENANCE_ENTRIES + 4}`)
    expect(records.at(-1)?.layers.find(l => l.name === 'memory')?.hash).toBeDefined()
  })

  test('provenance reading ignores corrupt entries', () => {
    expect(readAssemblyProvenance({ context_assembly: ['junk', { recordedAt: 'nope' }, { layers: [], recordedAt: 7 }] })).toEqual([{ layers: [], recordedAt: 7 }])
  })
})
