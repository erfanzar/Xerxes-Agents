// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { Database } from 'bun:sqlite'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { ComputerUseConsentStore, SuperagentComputerUseTarget } from '../src/daemon/superagentComputerUse.js'
import { ComputerUseSession, type ComputerUsePort } from '../src/tools/computerUse/backend.js'
import { waitUntil } from './support/tempWorkspace.js'

type Call = { id: string; name: string; arguments: string }
const reply = (text: string, tool_calls: Call[] = []) => ({ ok: true, text, tool_calls, usage: { input_tokens: 1, output_tokens: 1 } })

test('a live private owner message reaches the typed risk path end to end; Confirm runs one observe; revoke cancels', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-risk-')))
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const calls: string[] = [], events: Array<Record<string, unknown>> = [], toolOutputs: string[] = []
  const port = {
    isAvailable: () => true,
    capture: (r: { mode: string; app?: string }) => { calls.push(`capture:${r.mode}:${r.app}`); return { app: 'Notes', mode: r.mode, width: 1, height: 1, elements: [{ index: 1, role: 'AXButton', label: 'New Note' }] } },
    stop: () => { calls.push('stop') },
  } as unknown as ComputerUsePort
  const consent = new ComputerUseConsentStore(join(root, 'cu.json'))
  const computerUse = new SuperagentComputerUseTarget({ consent, session: () => new ComputerUseSession({ port }), now: Date.now })
  let script: Array<ReturnType<typeof reply>> = []
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    completeModel: async params => {
      for (const m of Array.isArray(params.messages) ? params.messages : []) { const row = m as { role?: string; content?: unknown }; if (row.role === 'tool') toolOutputs.push(String(row.content ?? '')) }
      return script.shift() ?? reply('Done.')
    },
    broadcast: (_t, p) => { events.push(p) }, persona: 'Risk test', computerUse, computerUseConsent: consent,
  })
  const propose = (id: string) => reply('', [{ id, name: 'propose_risky_action', arguments: JSON.stringify({ workspace_id: 'local', operation: 'computer.use', target: 'computer:Notes', details: '{"action":"observe"}' }) }])
  const cards = () => events.filter(e => e.kind === 'confirmation').map(e => e.confirmation as { id: string; state: string; tool: string })
  try {
    agent.open({})
    // Switch off: refused in the tool result, no card.
    script = [propose('c0'), reply('Off.')]
    await agent.send({ text: 'Look at Notes for me.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === 'Off.'))
    expect(cards()).toHaveLength(0)
    expect(toolOutputs.some(o => o.includes('Screen control for XERXES is off'))).toBe(true)

    expect((await agent.setComputerUse(true)).ok).toBe(true)
    script = [propose('c1'), reply('Waiting for you.')]
    await agent.send({ text: 'Now look at Notes.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === 'Waiting for you.'))
    const pending = cards().find(c => c.state === 'pending')!
    expect(pending.tool).toBe('risk.execute')
    expect(calls).toEqual([])
    const preview = await agent.list({ kind: 'risk_preview', confirmation_id: pending.id })
    expect(preview).toMatchObject({ ok: true, kind: 'computer_use', computer_use: { app: 'Notes', step: { action: 'observe' } } })
    expect((await agent.respond({ confirmation_id: pending.id, decision: 'confirm' })).state).toBe('confirmed')
    expect(calls).toEqual(['capture:ax:Notes'])

    // A second proposal, then revocation: its Confirm runs nothing.
    script = [propose('c2'), reply('Again.')]
    await agent.send({ text: 'Look at Notes again.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === 'Again.'))
    const second = cards().filter(c => c.state === 'pending').at(-1)!
    expect((await agent.setComputerUse(false)).computer_use).toEqual({ enabled: false, available: true, autonomous: false })
    expect(events.some(e => e.kind === 'computer_use')).toBe(true)
    expect((await agent.respond({ confirmation_id: second.id, decision: 'confirm' })).state).toBe('failed')
    expect(calls.filter(c => c.startsWith('capture'))).toHaveLength(1)
    // Without a Desktop-configured update target, app.update refuses rather than guessing.
    script = [reply('', [{ id: 'u1', name: 'propose_risky_action', arguments: JSON.stringify({ workspace_id: 'local', operation: 'app.update', target: 'xerxes-app', details: 'Update' }) }]), reply('No update.')]
    await agent.send({ text: 'Update Xerxes.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === 'No update.'))
    expect(toolOutputs.some(o => o.includes('app.update is not available on this host'))).toBe(true)
  } finally { agent.close(); await rm(root, { recursive: true, force: true }) }
})

test('Autonomous computer control: owner switch, a spoken owner request runs without a card, other risky actions keep theirs', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-auto-')))
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const calls: string[] = [], events: Array<Record<string, unknown>> = [], toolOutputs: string[] = []
  const port = {
    isAvailable: () => true,
    capture: (r: { mode: string; app?: string }) => { calls.push(`capture:${r.mode}:${r.app}`); return { app: 'Notes', mode: r.mode, width: 1, height: 1, elements: [{ index: 1, role: 'AXButton', label: 'New Note' }] } },
    stop: () => { calls.push('stop') },
  } as unknown as ComputerUsePort
  const consent = new ComputerUseConsentStore(join(root, 'cu.json'))
  const computerUse = new SuperagentComputerUseTarget({ consent, session: () => new ComputerUseSession({ port }), now: Date.now })
  let script: Array<ReturnType<typeof reply>> = []
  const databasePath = join(root, 'local-superagent.sqlite')
  const agent = new LocalSuperagent({
    databasePath, hostname: 'test-mac', profiles,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    completeModel: async params => {
      for (const m of Array.isArray(params.messages) ? params.messages : []) { const row = m as { role?: string; content?: unknown }; if (row.role === 'tool') toolOutputs.push(String(row.content ?? '')) }
      return script.shift() ?? reply('Done.')
    },
    broadcast: (_t, p) => { events.push(p) }, persona: 'Risk test', computerUse, computerUseConsent: consent,
  })
  const observe = (id: string) => reply('', [{ id, name: 'propose_risky_action', arguments: JSON.stringify({ workspace_id: 'local', operation: 'computer.use', target: 'computer:Notes', details: '{"action":"observe"}' }) }])
  const cards = () => events.filter(e => e.kind === 'confirmation').map(e => e.confirmation as { id: string; state: string; tool: string; auto?: boolean })
  const spokenDone = (id: string) => waitUntil(() => events.some(e => e.kind === 'voice' && e.message_id === id && e.stop !== undefined), 3000, 5)
  try {
    agent.open({})
    // Autonomy needs screen control on; both start off.
    expect(await agent.computerUseStatus()).toEqual({ ok: true, computer_use: { enabled: false, available: true, autonomous: false } })
    expect(await agent.setComputerUseAutonomy(true)).toEqual({ ok: false, error: 'Turn on screen control first.' })
    expect((await agent.setComputerUse(true)).computer_use).toEqual({ enabled: true, available: true, autonomous: false })

    // Switch off: the owner's spoken request gets a Confirm card (the voice turn now counts as a live private message).
    script = [observe('v0'), reply('Review the card.')]
    expect(await agent.send({ message_id: 'spoken-0', text: 'Look at Notes for me.', source: 'voice' })).toMatchObject({ accepted: true })
    await spokenDone('spoken-0')
    expect(toolOutputs.some(o => o.includes('can only be proposed'))).toBe(false)
    const pending = cards().find(c => c.tool === 'risk.execute' && c.state === 'pending')!
    expect(pending.auto).toBeUndefined()
    expect(calls).toEqual([])

    // Switch on: the same spoken request runs at once, with no card. The stale pending card can no longer run.
    expect((await agent.setComputerUseAutonomy(true)).computer_use).toEqual({ enabled: true, available: true, autonomous: true })
    expect(events.filter(e => e.kind === 'computer_use').at(-1)).toMatchObject({ computer_use: { autonomous: true } })
    script = [observe('v1'), reply('Notes shows a New Note button.')]
    expect(await agent.send({ message_id: 'spoken-1', text: 'Look at Notes again.', source: 'voice' })).toMatchObject({ accepted: true })
    await spokenDone('spoken-1')
    expect(calls).toEqual(['capture:ax:Notes'])
    expect(cards().filter(c => c.tool === 'risk.execute' && c.auto === true).map(c => c.state)).toContain('confirmed')
    expect(cards().filter(c => c.state === 'pending' && c.id !== pending.id)).toEqual([])
    expect(toolOutputs.some(o => o.includes('Autonomous computer control') && o.includes('New Note'))).toBe(true)
    expect((await agent.respond({ confirmation_id: pending.id, decision: 'confirm' })).state).toBe('failed')
    expect(calls).toEqual(['capture:ax:Notes'])

    // Other risky actions keep their Confirm card while autonomy is on.
    script = [reply('', [{ id: 's1', name: 'propose_risky_action', arguments: JSON.stringify({ workspace_id: 'local', operation: 'service.control', target: 'hub.status', details: 'Read Hub status' }) }]), reply('Card for status.')]
    await agent.send({ text: 'Check the Hub status.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === 'Card for status.'))
    expect(cards().filter(c => c.state === 'pending').at(-1)).toMatchObject({ tool: 'risk.execute', state: 'pending' })
    expect(cards().filter(c => c.state === 'pending').at(-1)?.auto).toBeUndefined()

    // Turning screen control off clears autonomy, and turning it back on never restores it.
    expect((await agent.setComputerUse(false)).computer_use).toEqual({ enabled: false, available: true, autonomous: false })
    expect((await agent.setComputerUse(true)).computer_use).toEqual({ enabled: true, available: true, autonomous: false })

    const db = new Database(databasePath, { readonly: true })
    try {
      const actions = db.query<{ action: string; outcome: string }, []>('SELECT action, outcome FROM local_superagent_audit ORDER BY seq').all()
      expect(actions.filter(a => a.action === 'computer_use.autonomy').map(a => a.outcome)).toEqual(['enabled', 'revoked'])
      // The autonomous step keeps the full audit trail: intent, confirm, dispatch and outcome.
      expect(actions.filter(a => a.action.endsWith(':risk.execute')).map(a => a.action)).toEqual(expect.arrayContaining([
        'supervisor.intent:risk.execute', 'supervisor.confirm:risk.execute', 'supervisor.dispatch:risk.execute', 'supervisor.outcome:risk.execute',
      ]))
    } finally { db.close() }
  } finally { agent.close(); await rm(root, { recursive: true, force: true }) }
})
