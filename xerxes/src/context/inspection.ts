// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DaemonSession } from '../daemon/runtime.js'
import { compactionHistory } from './compactionHistory.js'
import { readContextControls } from './controls.js'
import { estimateContextTokens } from './windowUsage.js'

export const CONTEXT_SECTIONS = ['instructions', 'memory', 'conversation', 'tools', 'compaction'] as const
export type ContextSection = typeof CONTEXT_SECTIONS[number]

const INSPECTOR_NOTE = 'Approximate token contributions, not billing. Instructions, memory and schemas are the latest assembled scaffold; conversation is the currently retained transcript. Tools includes retained tool results followed by schemas. Tool results also appear in conversation, so section estimates overlap and must not be summed. In-flight provider messages may differ. Compaction shows up to 100 retained successful events (legacy sessions may have only the last stamp); archive paths are recorded locations, not verified files. History is not sent to the model. Optional source snapshots can be pinned or excluded for the next turn. Source previews overlap the assembled memory reference and are excluded from section token totals. Pinned snapshots persist; exclusions affect automatic recall, not explicit memory-read tools. Retrieval scores are not exposed.'

export function inspectSessionContext(
  session: Pick<DaemonSession, 'id' | 'model' | 'messages' | 'requestScaffold'> & { metadata?: Readonly<Record<string, unknown>> },
  params: Readonly<Record<string, unknown>> = {},
) {
  const section = params.section ?? 'instructions'; const offset = params.offset ?? 0
  if (!CONTEXT_SECTIONS.includes(section as ContextSection) || typeof offset !== 'number' || !Number.isSafeInteger(offset) || offset < 0) {
    throw new Error('Invalid context page')
  }
  const scaffold = session.requestScaffold
  const segments = scaffold?.systemSegments ?? (scaffold?.systemPrompt ? [{ name: 'assembled instructions (layer provenance unavailable)', text: scaffold.systemPrompt }] : [])
  const controls = readContextControls(session.metadata ?? {})
  const sources = new Map<string, { scope: string; path: string; content: string }>()
  for (const s of scaffold?.memorySources ?? []) sources.set(`${s.scope}:${s.path}`, s)
  for (const s of controls.pins) sources.set(`${s.scope}:${s.path}`, s)
  for (const s of controls.excluded) sources.set(`${s.scope}:${s.path}`, { ...s, content: 'Excluded from optional memory retrieval on the next turn.' })
  const memoryEntries = [...sources.values()].map(s => ({
    title: `[${s.scope}] ${s.path}`, render: () => s.content, value: { role: 'system', content: s.content },
    control: { scope: s.scope, path: s.path, pinned: controls.pins.some(i => i.scope === s.scope && i.path === s.path), excluded: controls.excluded.some(i => i.scope === s.scope && i.path === s.path) },
  }))
  const toolResults = session.messages.flatMap((m, i) => m.role === 'tool'
    ? [{ title: `Tool result · message ${i + 1}${typeof m.name === 'string' ? ` · ${m.name}` : ''}`, render: () => JSON.stringify(m, null, 2), value: m }] : [])
  let retainedTurn = 0
  const conversation = session.messages.map((m, i) => {
    if (m.role === 'user') retainedTurn += 1
    return { title: `${i + 1} · ${m.role}${m.role === 'user' ? ` · retained turn ${retainedTurn}` : ''}`, render: () => JSON.stringify(m, null, 2), value: m }
  })
  const isMem = (n: string) => n === 'memory' || n === 'self_memory'
  const groups = {
    compaction: compactionHistory(session.metadata).reverse().map(e => ({ title: `${e.compacted_at} · ${e.reason}`, render: () => JSON.stringify(e, null, 2), value: { role: 'system', content: JSON.stringify(e) } })),
    instructions: segments.filter(s => !isMem(s.name)).map(s => ({ title: s.name, render: () => s.text, value: { role: 'system', content: s.text } })),
    memory: [...memoryEntries, ...segments.filter(s => isMem(s.name)).map(s => ({ title: s.name + (memoryEntries.length ? ' · assembled reference' : ''), render: () => s.text, value: { role: 'system', content: s.text } }))],
    conversation,
    tools: [...toolResults, ...(scaffold?.toolSchemas ?? []).map((t, i) => ({ title: `Tool schema ${i + 1}`, render: () => JSON.stringify(t, null, 2), value: { role: 'system', content: JSON.stringify(t) } }))],
  }
  const fp = new Bun.CryptoHasher('sha256').update(`${session.id}:${session.model}:${scaffold?.capturedAt ?? 0}`).update(JSON.stringify(controls))
  for (const id of CONTEXT_SECTIONS) for (const e of groups[id]) fp.update(JSON.stringify([id, e.title, e.value]))
  const generation = fp.digest('hex')
  if (params.generation !== undefined && params.generation !== generation) throw new Error('Context changed; refresh the inspector')
  const selected = groups[section as ContextSection]
  const count = (v: Readonly<Record<string, unknown>>) => estimateContextTokens([v], { model: session.model })
  return {
    ok: true, session_id: session.id, model: session.model, generation, controls_revision: controls.revision,
    captured_at: scaffold?.capturedAt ?? null, note: INSPECTOR_NOTE,
    sections: CONTEXT_SECTIONS.map(id => ({
      id, count: groups[id].length,
      available: id === 'compaction' || id === 'conversation' || (id === 'tools' && toolResults.length > 0) || (id === 'memory' ? sources.size > 0 || scaffold?.systemSegments !== undefined : scaffold !== undefined),
      estimated_tokens: id === 'compaction' ? 0 : groups[id].reduce((t, e) => t + ('control' in e ? 0 : count(e.value)), 0),
      provenance: id === 'compaction' ? 'Persisted compaction metadata' : id === 'conversation' ? 'Retained session transcript' : id === 'tools' ? 'Retained tool results and latest assembled schemas' : 'Latest daemon context assembly',
    })),
    section, offset, next_offset: offset + 20 < selected.length ? offset + 20 : null,
    entries: selected.slice(offset, offset + 20).map((e, i) => {
      const text = e.render()
      return { index: offset + i, title: e.title, text: text.slice(0, 8000), truncated: text.length > 8000,
        estimated_tokens: section === 'compaction' ? 0 : count(e.value), ...('control' in e ? { control: e.control } : {}) }
    }),
  }
}
