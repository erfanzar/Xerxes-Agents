// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface ManagedRuntimeClient {
  start(): Promise<void>
  request<T>(method: string, params: Record<string, unknown>): Promise<T>
  close(): void
}
export interface LegacyRuntimeMigration { pidFallback?: () => Promise<number | undefined> }
export interface ManagedRuntimeOutcome { busy: boolean; blockers?: string[]; waitingForGoalRound?: boolean; newerRuntime?: boolean }
export interface ManagedRuntimeOptions { force?: boolean; version?: string }

/** Self-contained on purpose: serialized via `.toString()` into remote bootstrap scripts. */
export async function prepareManagedRuntime(
  create: (verifyBuild: boolean) => ManagedRuntimeClient,
  expectedBuildId: string,
  waitForExit: (pid: number) => Promise<void>,
  legacy?: LegacyRuntimeMigration,
  options: ManagedRuntimeOptions = {},
): Promise<ManagedRuntimeOutcome> {
  const restarting = (r: Record<string, unknown>) => r.ok === false && /^Runtime is restarting/i.test(String(r.error ?? ''))
  const busy = (r: Record<string, unknown>): ManagedRuntimeOutcome => ({
    busy: true,
    ...(Array.isArray(r.blockers) ? { blockers: (r.blockers as unknown[]).filter((x): x is string => typeof x === 'string') } : {}),
    ...(r.waiting_for_goal_round === true ? { waitingForGoalRound: true } : {}),
  })
  let client = create(false)
  try {
    await client.start()
    const status = await client.request<Record<string, unknown>>('runtime.status', {})
    if (status.daemon_build_id === expectedBuildId) return { busy: false }
    const releaseParts = (v: unknown) => {
      const m = typeof v === 'string' ? /^v?(\d+)\.(\d+)\.(\d+)/.exec(v.trim()) : null
      return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : undefined
    }
    const running = releaseParts(status.daemon_version), own = releaseParts(options.version)
    if (running && own && (running[0]! - own[0]! || running[1]! - own[1]! || running[2]! - own[2]!) > 0) return { busy: false, newerRuntime: true }
    let pid = Number.isSafeInteger(status.pid) && Number(status.pid) > 0 ? Number(status.pid) : undefined
    if (pid === undefined && legacy?.pidFallback) pid = await legacy.pidFallback()
    if (pid === undefined) throw new Error('Remote runtime identity is unavailable; left it running.')
    let result = restarting(status)
      ? status
      : await client.request<Record<string, unknown>>('runtime.restart_if_idle', { requested_by: `Xerxes desktop remote setup (build ${String(expectedBuildId).slice(0, 12)})`, ...(options.force ? { force: true } : {}) })
    if (options.force && result.busy === true && result.force_supported !== true) result = await client.request<Record<string, unknown>>('shutdown', {})
    if (result.busy === true) return busy(result)
    if (result.ok !== true && legacy && /^Unknown method/i.test(String(result.error ?? ''))) {
      if ((status.active_subagents !== undefined && status.active_subagents !== 0) || status.channels_configured === true) return { busy: true }
      const list = await client.request<Record<string, unknown>>('session.active_list', { history_limit: 0 })
      if (list.ok !== true || !Array.isArray(list.sessions)) throw new Error('Could not check running work on the old runtime; left it running.')
      const known = (r: Record<string, unknown>) => !/^Unknown method/i.test(String(r.error ?? ''))
      for (const value of list.sessions as unknown[]) {
        const s = value && typeof value === 'object' ? value as Record<string, unknown> : undefined
        if (!s || typeof s.key !== 'string') throw new Error('Could not identify a session on the old runtime; left it running.')
        if (s.status !== 'idle' || s.active_turn_id) return { busy: true }
        const terminals = await client.request<Record<string, unknown>>('terminal.list', { session_key: s.key })
        const monitors = await client.request<Record<string, unknown>>('monitor.list', { session_key: s.key })
        if (known(terminals) && (terminals.ok !== true || !Array.isArray(terminals.terminals))) throw new Error('Could not check terminals on the old runtime; left it running.')
        if (known(monitors) && (monitors.ok !== true || !Array.isArray(monitors.monitors))) throw new Error('Could not check monitors on the old runtime; left it running.')
        if (Array.isArray(terminals.terminals) && (terminals.terminals as Array<Record<string, unknown> | null>).some(r => r?.running)) return { busy: true }
        if (Array.isArray(monitors.monitors) && (monitors.monitors as Array<Record<string, unknown> | null>).some(r => r?.state === 'watching')) return { busy: true }
      }
      result = await client.request<Record<string, unknown>>('shutdown', {})
    }
    if (result.busy === true) return busy(result)
    if (result.ok !== true && !restarting(result)) throw new Error(String(result.error || 'Remote runtime cannot restart safely; left it running.'))
    client.close()
    await waitForExit(pid)
    client = create(true)
    await client.start()
    const updated = await client.request<Record<string, unknown>>('runtime.status', {})
    if (updated.daemon_build_id !== expectedBuildId) throw new Error('Remote runtime restarted with an unexpected build.')
    return { busy: false }
  } finally { client.close() }
}
