// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { artemisIntent, type LocalIntent, type PanelReply, type PanelRequest, type WorkspaceAction } from '../artemis.js'
import type { LookScope } from '../screenLookShared.js'
import { screenScope } from '../wake.js'
import { activityMessage, createTaskList, type ActivityTask } from './artemis.js'

export interface ArtemisPorts {
  activity: Parameters<typeof createTaskList>[0]
  open(task: ActivityTask): void
  workspace(command: Exclude<WorkspaceAction, { kind: 'voice' }>): void
  startVoice(signal: AbortSignal): Promise<void>
  currentTask?(): string | null
  capture(scope: LookScope, signal: AbortSignal): Promise<string>
  discard(id: string): Promise<void>
  send(text: string, shot: string | undefined, messageId: string): Promise<void>
  stop(messageId?: string): Promise<boolean>
}

/** A workspace must have mounted its voice listener and accept this particular
 * invocation. Reloads, late replies and an interrupted launcher cannot start it. */
export function createVoiceHandoff() {
  let ready = false, pending: { id: string; finish(error?: Error): void } | undefined
  return {
    ready() { ready = true },
    reset() { ready = false; pending?.finish(new Error('Workspace closed or reloading')) },
    async request(signal: AbortSignal, send: (id: string) => void) {
      signal.throwIfAborted()
      if (!ready) throw new Error('Workspace is still loading. Try live voice again in a moment.')
      if (pending) throw new Error('Live voice is already starting')
      const id = crypto.randomUUID()
      await new Promise<void>((resolve, reject) => {
        const cancel = () => finish(new Error('Voice request cancelled'))
        const timer = setTimeout(() => finish(new Error('Workspace did not respond. Open Xerxes and try again.')), 3000)
        timer.unref?.()
        function finish(error?: Error) {
          if (pending?.id !== id) return
          pending = undefined; clearTimeout(timer); signal.removeEventListener('abort', cancel)
          if (error) reject(error); else resolve()
        }
        pending = { id, finish }
        signal.addEventListener('abort', cancel, { once: true })
        try { send(id) } catch { finish(new Error('Open a Xerxes workspace to start voice')) }
      })
    },
    answer(id: unknown, accept: boolean) {
      if (!pending || pending.id !== id) return false
      pending.finish(accept ? undefined : new Error('Voice is unavailable. Finish any call or dictation and try again.'))
      return accept
    },
  }
}

/** Host-only state for one invocation. A voice caller has access to local(), not the text submission path. */
export function createArtemisSession(ports: ArtemisPorts) {
  const tasks = createTaskList(ports.activity)
  const taskId = ports.currentTask?.()
  let closed = false, inFlight: AbortController | undefined, revision = 0, messageId: string | undefined
  function interrupt() {
    ++revision; tasks.clear(); inFlight?.abort(); inFlight = undefined; messageId = undefined
  }
  function close() { closed = true; interrupt() }
  async function local(intent: LocalIntent): Promise<PanelReply> {
    if (closed) throw new Error('Artemis is closed')
    if (intent.kind === 'stop') {
      const target = messageId
      interrupt()
      const stopped = await ports.stop(target)
      return { message: stopped ? 'Stop requested for Superagent' : 'No active Superagent turn to stop' }
    }
    if (intent.kind === 'list') {
      const activity = await tasks.list(intent.filter)
      return { message: activityMessage(activity), activity }
    }
    if (intent.kind === 'open') {
      const before = revision, task = await tasks.select(intent.index)
      if (!task || before !== revision) throw new Error('Task unavailable or changed. Ask for the list again.')
      ports.open(task)
      return { message: 'Opening the task in Xerxes' }
    }
    if (intent.kind === 'stop-task') {
      if (!taskId || taskId !== ports.currentTask?.()) throw new Error('The active task changed. Open the task to stop it.')
      ports.workspace({ kind: 'stop-task', sessionId: taskId })
      return { message: 'Check the stop request in Xerxes' }
    }
    if (intent.kind === 'guide' || intent.kind === 'navigate') ports.workspace(intent)
    return { message: intent.kind === 'guide' ? 'Check Xerxes for guidance' : 'Opening Xerxes' }
  }
  async function run(request: PanelRequest): Promise<PanelReply> {
    if (closed) throw new Error('Artemis is closed')
    if (request.kind === 'close') { close(); return { message: '' } }
    if (request.kind === 'refresh') return local({ kind: 'list', filter: 'all' })
    if (request.kind === 'stop') return local({ kind: 'stop' })
    if (request.kind === 'open') return local(request)
    if (inFlight) throw new Error('Finish the current request first')
    if (request.kind === 'voice') {
      const operation = inFlight = new AbortController()
      try { await ports.startVoice(operation.signal); return { message: 'Opening live voice' } }
      finally { if (inFlight === operation) inFlight = undefined }
    }
    if (request.kind !== 'submit') throw new Error('Invalid request')
    const intent = artemisIntent(request.text)
    if (intent) return local(intent)
    const spoken = screenScope(request.text)
    // Neither an ambiguous phrase nor a prior choice may broaden a narrower request.
    if (spoken && request.scope && spoken !== request.scope && ![spoken, request.scope].includes('display')) throw new Error('Choose a matching window or region')
    const scope = request.scope && request.scope !== 'display' ? request.scope : spoken ?? request.scope
    const operation = inFlight = new AbortController()
    const id = messageId = crypto.randomUUID()
    let shot: string | undefined
    try {
      if (scope) shot = await ports.capture(scope, operation.signal)
      operation.signal.throwIfAborted()
      await ports.send(request.text, shot, id)
      shot = undefined
      operation.signal.throwIfAborted()
      ports.workspace({ kind: 'navigate', page: 'superagent' })
      return { message: 'Sent to Superagent' }
    } finally {
      if (inFlight === operation) { inFlight = undefined; messageId = undefined }
      if (shot) await ports.discard(shot)
    }
  }
  return { run, local, close, interrupt }
}
