// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HUB_LIMITS, HubProtocolError, readId, utf8ByteLength, type HubMethod } from '../protocol.js'
import type { HubMethodHandler } from '../server.js'
import { actionToWire, type ActionService } from './actions.js'
import { exactKeys, requireSignedInUser } from './audit.js'
import { MAX_MESSAGE_CHARS, autopilotThreadId, messageToWire, stepToWire, type MessageSource, type SupervisorThreads, type ThreadMessage, type ThreadRecord, type UserPrincipal } from './threads.js'

export type SupervisorHandlers = Readonly<Partial<Record<HubMethod, HubMethodHandler>>>

export interface SupervisorHandlerCore {
  readonly threads: Pick<SupervisorThreads, 'ensureShared' | 'privateFor' | 'access' | 'messagesFor' | 'stepsFor' | 'participants' | 'isWorking' | 'workingSince'>
    & Partial<Pick<SupervisorThreads, 'autopilotFor'>>
  readonly actions: Pick<ActionService, 'cardsFor' | 'respond' | 'status'>
  readonly modelId: string | (() => string)
  readonly configStatus?: () => { readonly status: string; readonly message?: string }
  usage(): { readonly tokens: number; readonly costUsd: number; readonly calls: number; readonly windowStart: string }
  submit(
    principal: UserPrincipal,
    input: { readonly threadId: string; readonly text: string; readonly source: MessageSource; readonly clientMessageId: string },
  ): { readonly message: ThreadMessage; readonly duplicate: boolean }
  cancel?(threadId: string): boolean
}

const requireUser = (ctx: Parameters<HubMethodHandler>[0]): UserPrincipal =>
  requireSignedInUser(ctx.context, 'only a signed-in person can use the supervisor')

function snapshot(core: SupervisorHandlerCore, thread: ThreadRecord, principal: UserPrincipal): Record<string, unknown> {
  let messages = core.threads.messagesFor(thread.id, principal.id).map(messageToWire)
  let steps = core.threads.stepsFor(thread.id, principal.id).map(stepToWire)
  const base = {
    thread_id: thread.id, kind: thread.kind, title: thread.title,
    confirmations: core.actions.cardsFor(thread.id).map(actionToWire),
    participants: thread.kind === 'shared' ? core.threads.participants(thread.id).map(p => ({ id: p.id, name: p.displayName })) : [],
    model: typeof core.modelId === 'function' ? core.modelId() : core.modelId,
    config_status: core.configStatus?.().status ?? 'configured',
    busy: core.threads.isWorking(thread.id),
    working_since: core.threads.workingSince(thread.id),
    usage: core.usage(),
  }
  const build = (): Record<string, unknown> => ({ ...base, messages, steps })
  while (steps.length > 0 && utf8ByteLength(JSON.stringify(build())) > HUB_LIMITS.normalFrameBytes) {
    steps = steps.slice(Math.max(1, Math.ceil(steps.length / 2)))
  }
  while (messages.length > 1 && utf8ByteLength(JSON.stringify(build())) > HUB_LIMITS.normalFrameBytes) {
    messages = messages.slice(Math.max(1, Math.ceil(messages.length / 2)))
  }
  return build()
}

export function createSupervisorHandlers(core: SupervisorHandlerCore): SupervisorHandlers {
  const resolveThreadId = (raw: unknown): string => raw === undefined ? core.threads.ensureShared().id : readId(raw, 'thread_id')
  return {
    'supervisor.thread.open': (ctx, params) => {
      const principal = requireUser(ctx)
      exactKeys(params, ['thread_id', 'private', 'fresh'])
      let id: string
      if (params.thread_id !== undefined) {
        id = readId(params.thread_id, 'thread_id')
        if (id === autopilotThreadId(principal.id) && principal.hubOwner) core.threads.autopilotFor?.(principal.id)
      } else id = params.private === true ? core.threads.privateFor(principal, params.fresh === true).id : core.threads.ensureShared().id
      return snapshot(core, core.threads.access(id, principal), principal)
    },
    'supervisor.message.submit': (ctx, params) => {
      const principal = requireUser(ctx)
      exactKeys(params, ['message_id', 'text', 'source', 'thread_id'])
      const config = core.configStatus?.()
      if (config?.status === 'unconfigured') throw new HubProtocolError('unconfigured', config.message ?? "Choose Xerxes's model in Xerxes settings")
      const clientMessageId = readId(params.message_id, 'message_id')
      const text = typeof params.text === 'string' ? params.text.trim() : ''
      if (text === '' || [...text].length > MAX_MESSAGE_CHARS) throw new HubProtocolError('invalid_request', `text must be 1 to ${MAX_MESSAGE_CHARS} characters`)
      if (params.source !== undefined && params.source !== 'text' && params.source !== 'voice') throw new HubProtocolError('invalid_request', "source must be 'text' or 'voice'")
      const threadId = resolveThreadId(params.thread_id)
      const { message, duplicate } = core.submit(principal, { threadId, text, source: params.source === 'voice' ? 'voice' : 'text', clientMessageId })
      return { thread_id: threadId, duplicate, messages: [messageToWire(message)], confirmations: core.actions.cardsFor(threadId).map(actionToWire) }
    },
    'supervisor.turn.cancel': (ctx, params) => {
      const principal = requireUser(ctx)
      exactKeys(params, ['thread_id'])
      const threadId = resolveThreadId(params.thread_id)
      core.threads.access(threadId, principal)
      return { thread_id: threadId, cancelled: core.cancel?.(threadId) ?? false }
    },
    'supervisor.confirmation.respond': async (ctx, params) => {
      const action = await core.actions.respond(ctx.context, params)
      return { thread_id: action.threadId, confirmation: actionToWire(action) }
    },
    'supervisor.action.status': async (ctx, params) => {
      const action = await core.actions.status(ctx.context, params)
      return { thread_id: action.threadId, confirmation: actionToWire(action) }
    },
  }
}

const UNSUPPORTED_METHODS: readonly HubMethod[] = [
  'supervisor.thread.open', 'supervisor.message.submit', 'supervisor.turn.cancel',
  'supervisor.confirmation.respond', 'supervisor.action.status',
  'supervisor.autopilot.get', 'supervisor.autopilot.set',
  'supervisor.watch.list', 'supervisor.watch.set',
  'supervisor.control.get', 'supervisor.control.set',
  'supervisor.needs.list', 'supervisor.needs.update',
  'supervisor.jobs.list', 'supervisor.memory.list', 'supervisor.schedules.list',
  'supervisor.dots.list', 'supervisor.watches.list',
  'supervisor.inbox.list', 'supervisor.inbox.mark_read',
  'supervisor.envelopes.list', 'supervisor.envelopes.grant', 'supervisor.envelopes.revoke',
]

export function createUnsupportedSupervisorHandlers(reason: string): SupervisorHandlers {
  const refuse: HubMethodHandler = async () => { throw new HubProtocolError('unsupported', reason) }
  return Object.fromEntries(UNSUPPORTED_METHODS.map(method => [method, refuse])) as SupervisorHandlers
}
