// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../hub/protocol.js'

/** The one list of what needs the owner. The runtime builds it; Desktop and the phone only show it. Browser-safe. */

export const NEED_KINDS = ['question', 'approval', 'card', 'expired', 'failed', 'blocked', 'job', 'schedule', 'report'] as const
export type NeedKind = (typeof NEED_KINDS)[number]
export interface NeedItem {
  readonly id: string; readonly kind: NeedKind; readonly title: string; readonly since: string; readonly canDismiss: boolean
  readonly canAskAgain?: true; readonly detail?: string; readonly recommended?: string
  readonly workspaceId?: string; readonly taskId?: string; readonly cardId?: string
  readonly jobId?: string; readonly scheduleId?: string; readonly inboxId?: string
  /** The Satrap whose own chat shows this card. */
  readonly dotId?: string
  /** The task's own request, when it waits for an answer. */
  readonly requestId?: string
}
export interface NeedsList {
  readonly items: readonly NeedItem[]
  /** Snoozed or dismissed by the owner. A screen that finds these in another way hides them; anything else it finds stays visible. */
  readonly hidden: readonly NeedItem[]
}
export type NeedChange =
  | { readonly id: string; readonly action: 'snooze'; readonly minutes: number }
  | { readonly id: string; readonly action: 'dismiss' | 'ask_again' }
export interface NeedsView extends NeedsList {
  /** `unsupported` means an older Xerxes that keeps no such list. */
  readonly phase: 'idle' | 'loading' | 'ready' | 'unsupported' | 'error'
  /** Why the list could not be read. The items are then the last ones that were. */
  readonly error?: string
  /** The item being changed, and why the last change failed. */
  readonly busyId?: string; readonly changeError?: string
}
export interface NeedsClient {
  getSnapshot(): NeedsView
  subscribe(listener: () => void): () => void
  load(): Promise<void>
  update(change: NeedChange): Promise<boolean>
  dispose(): void
}

/** The same choices on every device. */
export const SNOOZE_CHOICES = [{ minutes: 60, label: 'Snooze 1 hour' }, { minutes: 24 * 60, label: 'Snooze 1 day' }] as const

const KINDS: ReadonlySet<unknown> = new Set(NEED_KINDS)
const text = (value: unknown): string | undefined => (typeof value === 'string' && value.trim() !== '' ? value : undefined)

function parseNeed(raw: unknown): NeedItem | undefined {
  if (!isRecord(raw)) return undefined
  const id = text(raw.id), title = text(raw.title), since = text(raw.since)
  if (id === undefined || title === undefined || since === undefined || !Number.isFinite(Date.parse(since))) return undefined
  const optional: Record<string, string> = {}
  for (const [key, value] of [
    ['detail', raw.detail], ['recommended', raw.recommended], ['workspaceId', raw.workspace_id], ['taskId', raw.task_id],
    ['cardId', raw.card_id], ['jobId', raw.job_id], ['scheduleId', raw.schedule_id], ['inboxId', raw.inbox_id], ['dotId', raw.dot_id], ['requestId', raw.request_id],
  ] as const) { const found = text(value); if (found !== undefined) optional[key] = found }
  return {
    // A kind added by a newer Xerxes is still shown, as a plain report.
    id, title, since, kind: KINDS.has(raw.kind) ? raw.kind as NeedKind : 'report', canDismiss: raw.can_dismiss === true,
    ...(raw.can_ask_again === true ? { canAskAgain: true as const } : {}), ...optional,
  }
}

/** Throws on an answer that is not a list, so a broken reply never reads as "nothing needs you". */
export function parseNeeds(value: unknown): NeedsList {
  if (!isRecord(value) || value.ok === false || !Array.isArray(value.needs)) {
    throw new Error((isRecord(value) && text(value.error)) || 'Could not read what needs you.')
  }
  const read = (list: readonly unknown[]): NeedItem[] => list.flatMap(raw => { const need = parseNeed(raw); return need ? [need] : [] })
  return { items: read(value.needs), hidden: read(Array.isArray(value.hidden) ? value.hidden : []) }
}

const message = (error: unknown, fallback: string): string => (error instanceof Error && error.message !== '' ? error.message : fallback)

export function createNeedsClient(options: {
  readonly allowed: () => boolean
  /** Reads the list, or makes one change and returns the new list. */
  readonly request: (change?: NeedChange) => Promise<unknown>
  readonly isUnsupported?: (error: unknown) => boolean
}): NeedsClient {
  let view: NeedsView = { phase: 'idle', items: [], hidden: [] }, disposed = false, changes = 0
  let reading: Promise<void> | undefined, again = false
  /** The first read after a failed change still shows why it failed. Later ones are up to date and do not. */
  let freshError = false
  const listeners = new Set<() => void>()
  const publish = (next: NeedsView): void => { if (disposed) return; view = next; for (const listener of listeners) listener() }
  const allowed = (): boolean => !disposed && options.allowed()
  /** What a finished read must leave alone. */
  const change = (): Pick<NeedsView, 'busyId' | 'changeError'> => ({
    ...(view.busyId === undefined ? {} : { busyId: view.busyId }), ...(view.changeError === undefined ? {} : { changeError: view.changeError }),
  })

  async function read(): Promise<void> {
    const before = changes
    try {
      const list = parseNeeds(await options.request())
      if (!allowed()) return
      // A change was answered meanwhile, so this list may be older than the one on screen.
      if (before !== changes) { again = true; return }
      const { changeError, ...kept } = change()
      publish({ phase: 'ready', ...list, ...kept, ...(freshError && changeError !== undefined ? { changeError } : {}) })
      freshError = false
    } catch (error) {
      if (!allowed()) return
      if (options.isUnsupported?.(error)) publish({ phase: 'unsupported', items: [], hidden: [] })
      else publish({ phase: 'error', items: view.items, hidden: view.hidden, error: message(error, 'Could not read what needs you.'), ...change() })
    }
  }

  const load = (): Promise<void> => {
    if (!allowed()) return Promise.resolve()
    if (reading) { again = true; return reading }
    if (view.phase === 'idle') publish({ phase: 'loading', items: [], hidden: [] })
    reading = (async () => { do { again = false; await read() } while (again && allowed()) })().finally(() => { reading = undefined })
    return reading
  }

  return {
    getSnapshot: () => view,
    subscribe(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
    load,
    async update(next) {
      if (!allowed() || view.busyId !== undefined) return false
      const { changeError: _old, ...rest } = view
      publish({ ...rest, busyId: next.id })
      try {
        const answer = await options.request(next), list = parseNeeds(answer)
        changes += 1
        if (isRecord(answer) && answer.applied === false) {
          freshError = true
          publish({ phase: 'ready', ...list, changeError: 'This was already handled, so nothing changed.' })
          return false
        }
        publish({ phase: 'ready', ...list })
        return !disposed
      } catch (error) {
        changes += 1
        freshError = true
        const { busyId: _busy, ...now } = view
        publish({ ...now, changeError: message(error, 'That change did not go through.') })
        // The change may have gone through even though its answer was lost.
        void load()
        return false
      }
    },
    dispose() { disposed = true; listeners.clear() },
  }
}
