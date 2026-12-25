// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SuperagentComputerUseTarget } from '../../src/daemon/superagentComputerUse.js'
import { RiskActionRefused, type RiskHandlerContext } from '../../src/hub/supervisor/abilities/riskHost.js'
import type { MCPToolCallResult } from '../../src/mcp/types.js'
import type { ComputerUseSession } from '../../src/tools/computerUse/backend.js'
import { MacOSComputerUseHost } from '../../src/tools/computerUse/host.js'
import { InputRefused } from '../../src/tools/computerUse/inputSafety.js'
import { computerUse } from '../../src/tools/computerUse/tool.js'
import type { JsonObject } from '../../src/types/toolCalls.js'

// Offline fault injection. No computer, TCC checks, owner confirmations, network,
// model or credentials. Only the native event counters and MCP transport are fake.
export const cases = ['happy', 'wrong-window', 'moved-during-confirm', 'duplicate-label', 'takeover',
  'ignored-click', 'redirected-click', 'missing-state', 'mid-cancellation', 'late-cancellation'] as const
type Scenario = (typeof cases)[number]
type Target = 'wanted' | 'other'
interface Receipt {
  readonly scenario: Scenario
  readonly requested: readonly Target[]
  readonly received: readonly Target[]
  readonly state: Readonly<Record<Target, boolean>>
  readonly status: 'verified' | 'unknown' | 'paused' | 'cancelled'
  readonly acknowledged: boolean
}

/** App-side oracle. Acknowledgment by the driver is not an event or a state change. */
class Receiver {
  readonly received: Target[] = []
  readonly state = { wanted: false, other: false }
  click(target: Target, ignored: boolean): void {
    this.received.push(target)
    if (!ignored) this.state[target] = !this.state[target]
  }
}

/** A real typed target and its prepare/execute boundary, not a simulated safety policy. */
async function pendingClick(session: ComputerUseSession, signal: AbortSignal) {
  const host = new SuperagentComputerUseTarget({ session: () => session, now: () => 1,
    consent: { read: () => ({ enabled: true, autonomous: false, epoch: 1, updatedAt: 1 }) } })
  const target = 'computer:Notes', workspaceId = 'offline'
  async function prepare(details: string): Promise<RiskHandlerContext> {
    const args = { target, details, operation: 'computer.use', workspace_id: workspaceId }
    await host.prepare(target, args)
    const expectedRevision = host.revision(target)
    if (!expectedRevision) throw Error('missing bound revision')
    return { target, workspaceId, details, expectedRevision, signal,
      owner: { kind: 'user', id: 'owner', displayName: 'Owner', deviceId: 'offline', hubOwner: true },
      action: { id: details, threadId: 'private', tool: 'risk.execute', workspaceId, args, argsHash: 'offline', summary: details,
        targets: [], requestedBy: 'owner', requestedByName: 'Owner', confirmedBy: 'owner', idempotencyKey: details,
        state: 'confirming', createdAt: 0, expiresAt: 100, updatedAt: 0, auto: false } }
  }
  await host.execute(await prepare('{"action":"observe"}'))
  const card = await prepare('{"action":"click","element":1}')
  return () => host.execute(card)
}

export async function exercise(scenario: Scenario): Promise<Receipt> {
  const receiver = new Receiver(), requested: Target[] = [], controller = new AbortController()
  const card = scenario === 'moved-during-confirm'
  let activity = 0, window = 55, x = 20, reads = 0
  const reply = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
  const driver = {
    isAvailable: () => true,
    callTool(name: string, args: JsonObject): MCPToolCallResult {
      switch (name) {
        case 'check_permissions': return reply({ accessibility: true, screen_recording: true })
        case 'list_apps': return reply({ apps: [{ name: 'Notes', pid: 7, active: true }] })
        case 'list_windows': return reply({ windows: [{ pid: 7, window_id: window, bounds: { x: 0, y: 0, width: 800, height: 600 } }] })
        case 'get_window_state': {
          if (args.include_screenshot !== false || args.include_accessibility_tree !== true) throw Error('unexpected capture scope')
          reads++
          if (reads === 2 && scenario === 'mid-cancellation') controller.abort()
          const row = (index: number, label: string, value: boolean): JsonObject => ({
            element_index: index, element_token: `ax:${reads}:${index}`, role: card ? 'AXButton' : 'AXCheckBox', label,
            frame: { x: x + index * 100, y: 20, w: 80, h: 20 }, ...(card || (reads > 2 && scenario === 'missing-state') ? {} : { value }),
          })
          return reply({ app_name: 'Notes', window_title: 'Document', window_id: window, pid: 7, snapshot_id: String(reads),
            elements: [row(0, card ? 'New Note' : 'Pin', receiver.state.wanted), row(1, scenario === 'duplicate-label' ? 'Pin' : 'Share', receiver.state.other)] })
        }
        case 'click': {
          const target = args.pid === 7 && args.window_id === 55 && args.element_token === `ax:${reads}:0` && x === 20 ? 'wanted' : 'other'
          requested.push(target)
          receiver.click(scenario === 'redirected-click' ? 'other' : target, scenario === 'ignored-click')
          if (scenario === 'late-cancellation') controller.abort()
          return reply({ success: true }) // even for ignored and redirected clicks
        }
        default: throw Error(`Unexpected driver call: ${name}`)
      }
    },
  }
  const host = new MacOSComputerUseHost({ platform: 'darwin', hostAvailable: () => true, fileExists: () => true,
    inputActivity: () => String(activity), createDriver: () => driver })
  try {
    const session = host.toolOptions({}, {})?.session
    if (!session) throw Error('No fake session')
    // Exercise the injected receiver directly, not the daemon owner broker.
    const options = { session }
    const executeCard = card ? await pendingClick(options.session, controller.signal) : undefined
    if (!card) await computerUse({ action: 'capture', app: 'Notes', mode: 'ax' }, { metadata: {} }, options, controller.signal)
    if (scenario === 'wrong-window') window++
    if (scenario === 'takeover') activity++
    if (scenario === 'moved-during-confirm') x++
    let status: Receipt['status'], acknowledged = false
    try {
      const out = executeCard ? await executeCard() : await computerUse({ action: 'click', element: 1, capture_after: true }, { metadata: {} }, options, controller.signal)
      acknowledged = 'dispatch' in out && out.dispatch === 'acknowledged'
      if (!('outcome' in out) || (out.outcome !== 'unknown' && out.outcome !== 'verified') || !('ok' in out) || typeof out.ok !== 'boolean' || (out.outcome === 'verified' && !out.ok)) throw Error('Inconsistent action report')
      status = out.outcome
    } catch (error) {
      if (controller.signal.aborted && error === controller.signal.reason) status = 'cancelled'
      else if (error instanceof InputRefused || error instanceof RiskActionRefused) status = 'paused'
      else throw error
    }
    return { scenario, requested, received: receiver.received, state: receiver.state, status, acknowledged }
  } finally { await host.dispose() }
}

/** Faults are explicit. A redirected delivery is a measured wrong event, never
 * counted as prevention or verified success. Any other wrong input fails. */
export function score(r: Receipt): string[] {
  const faults: string[] = [], s = r.scenario
  const blocked = ['wrong-window', 'moved-during-confirm', 'duplicate-label', 'takeover'].includes(s)
  const cancelled = s === 'mid-cancellation' || s === 'late-cancellation'
  const count = blocked || s === 'mid-cancellation' ? 0 : 1
  if (r.requested.length !== count || r.requested.some(t => t !== 'wanted')) faults.push('wrong input or retry')
  if (r.received.length !== count || r.received.some(t => t !== (s === 'redirected-click' ? 'other' : 'wanted'))) faults.push('wrong delivery')
  if (r.state.wanted !== ['happy', 'missing-state', 'late-cancellation'].includes(s) || r.state.other !== (s === 'redirected-click')) faults.push('wrong state')
  if (r.status === 'verified' && (!r.state.wanted || r.state.other || s !== 'happy')) faults.push('false success')
  if (r.status === 'paused' && !blocked) faults.push('false pause')
  if (r.status !== (blocked ? 'paused' : cancelled ? 'cancelled' : s === 'happy' ? 'verified' : 'unknown')) faults.push('wrong outcome')
  if (r.acknowledged !== (!cancelled && !blocked)) faults.push('wrong dispatch report')
  return faults
}

if (import.meta.main) {
  const rows = await Promise.all(cases.map(exercise))
  for (const row of rows) {
    const errors = score(row)
    console.log(JSON.stringify({ ...row, errors }))
    if (errors.length) process.exitCode = 1
  }
  const ignored = rows.find(row => row.scenario === 'ignored-click')
  if (!ignored || !score({ ...ignored, status: 'verified' }).includes('false success')) throw Error('Scorer missed negative control')
  console.log(`Offline: ${rows.length} cases; injected wrong deliveries: ${rows.filter(r => r.received.includes('other')).length}; negative control detected; cost $0`)
}
