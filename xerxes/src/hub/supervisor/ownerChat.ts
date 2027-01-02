// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { paramsHash, type HubAuthClaims } from '../../security/hubAuthEnvelope.js'
import { hasScope, type HubGrant, type HubPrincipal, type HubScope } from '../../security/principal.js'
import { HUB_AUTH_LIFETIME_MS } from '../commandRouter.js'
import type { AuthenticatedContext, HubAuditInput } from '../identityPort.js'
import { HUB_LIMITS, HubProtocolError, isRecord, readId, utf8ByteLength, type HubActor, type HubErrorCode, type HubEventType } from '../protocol.js'
import type { HubOwnerChatDaemonMethod, HubRuntimePool } from '../runtimePool.js'
import type { HubMethodHandler } from '../server.js'
import type { HubSigner } from '../signer.js'
import type { SupervisorReply, SupervisorVoiceBridge } from '../voice/supervisorBridge.js'
import { exactKeys, sha256Hex } from './audit.js'
import type { SupervisorHandlers } from './handlers.js'
import { MAX_MESSAGE_CHARS } from './threads.js'

/** The owner's one chat with Xerxes. The runtime on the Hub's computer keeps it; Desktop and the phone both show it. */
export const OWNER_CHAT_THREAD_ID = 'owner-chat'

type Owner = Extract<HubPrincipal, { readonly kind: 'user' }>
type Wire = Readonly<Record<string, unknown>>
interface ChatConfig { readonly profile: string; readonly model: string; readonly effort: string | null }

export interface OwnerChatOptions {
  readonly pool: Pick<HubRuntimePool, 'ownerChatMachine' | 'ownerChatRemotes' | 'callOwnerChat'>
  readonly signer: Pick<HubSigner, 'hubId' | 'sign'>
  readonly grantsFor: (principalId: string) => readonly HubGrant[]
  readonly audit: (record: HubAuditInput) => Promise<void>
  readonly broadcast: (type: HubEventType, build: (context: AuthenticatedContext) => Wire | undefined) => void
  readonly clock?: () => number
  readonly onError?: (error: unknown, context: string) => void
}

const SCOPES: Readonly<Record<HubOwnerChatDaemonMethod, HubScope>> = {
  'superagent.open': 'session.read', 'superagent.send': 'session.submit', 'superagent.cancel': 'session.cancel',
  'superagent.respond': 'permission.respond', 'superagent.config': 'session.configure', 'superagent.safety': 'session.configure',
  'superagent.needs': 'session.submit',
}
const ERROR_CODES: Readonly<Record<string, HubErrorCode>> = { unsupported: 'unsupported', unavailable: 'unavailable', outcome_unknown: 'unavailable', forbidden: 'forbidden' }

const ownerOf = (context: AuthenticatedContext): Owner | undefined => context.principal.kind === 'user' && context.principal.hubOwner ? context.principal : undefined
const records = (value: unknown): Record<string, unknown>[] => (Array.isArray(value) ? value.filter(isRecord) : [])
const iso = (value: unknown): string => {
  const at = typeof value === 'number' ? value : typeof value === 'string' ? Date.parse(value) : Number.NaN
  return new Date(Number.isFinite(at) ? at : 0).toISOString()
}
const messageWire = (m: Wire): Record<string, unknown> => ({
  id: m.id, thread_id: OWNER_CHAT_THREAD_ID, role: m.role, text: m.text, at: iso(m.created_at), source: m.source === 'voice' ? 'voice' : 'text',
  ...(typeof m.author_name === 'string' ? { author: m.author_name } : {}), ...(typeof m.causal_message_id === 'string' ? { causal_message_id: m.causal_message_id } : {}),
})
const stepWire = (s: Wire): Record<string, unknown> => ({ ...s, at: iso(s.at) })
const cardWire = (c: Wire): Record<string, unknown> => ({ ...c, confirmation_id: c.id, action_id: c.id, thread_id: OWNER_CHAT_THREAD_ID, expires_at: iso(c.expires_at) })
const needsView = (result: Wire): Record<string, unknown> => ({ needs: records(result.needs), hidden: records(result.hidden), ...(typeof result.applied === 'boolean' ? { applied: result.applied } : {}) })
const isNotFound = (error: unknown): boolean => error instanceof HubProtocolError && error.code === 'not_found'

function parseConfig(value: unknown): ChatConfig | null {
  return isRecord(value) && typeof value.profile === 'string' && typeof value.model === 'string'
    ? { profile: value.profile, model: value.model, effort: typeof value.effort === 'string' ? value.effort : null } : null
}

/** The chat's own controls. `partial` says the Hub's separate Superagent is paused while the chat is not, or the reverse. */
function controlView(chat: unknown, hub: Wire): Record<string, unknown> {
  if (!isRecord(chat)) throw new HubProtocolError('unavailable', 'Xerxes did not report its controls. Try again in a moment.')
  const { usage, ...control } = chat, halted = (c: unknown): boolean => isRecord(c) && (c.paused === true || c.killed === true)
  return { control, usage, ...(halted(control) === halted(hub.control) ? {} : { partial: true }) }
}

/**
 * Shows the Hub owner the chat kept by the runtime on the Hub's own computer. Everyone else, and a Hub without
 * such a runtime, keeps the Hub's shared thread.
 */
export class OwnerChat {
  private readonly clock: () => number
  /** Owner devices that opened the chat. Voice only names a device, so it is matched against these. */
  private readonly devices = new Map<string, Owner>()
  private readonly replies = new Set<(reply: SupervisorReply) => void>()
  /** undefined: not read yet, or the runtime is too old to share its chat. null: no model chosen. */
  private config: ChatConfig | null | undefined
  private working = false

  constructor(private readonly options: OwnerChatOptions) { this.clock = options.clock ?? Date.now }

  private allowed(owner: Owner, scope: HubScope): boolean {
    const machine = this.options.pool.ownerChatMachine()
    return machine !== undefined && hasScope(owner, this.options.grantsFor(owner.id), { workspaceId: machine.id }, scope, this.clock())
  }

  private async ask(owner: Owner, method: HubOwnerChatDaemonMethod, params: Wire): Promise<Wire> {
    const machine = this.options.pool.ownerChatMachine(), scope = SCOPES[method]
    if (!machine) throw new HubProtocolError('unavailable', 'This Hub has no Xerxes runtime on its own computer.')
    const hash = paramsHash(params)
    const record = (decision: 'allowed' | 'denied', outcome: HubAuditInput['outcome']): HubAuditInput => ({
      actor: { principal_kind: 'user', principal_id: owner.id, display_name: owner.displayName, user_id: owner.id, device_id: owner.deviceId },
      action: method, workspaceId: machine.id, requestHash: hash, decision, outcome,
    })
    if (!this.allowed(owner, scope)) {
      await this.options.audit(record('denied', 'rejected')).catch(e => this.options.onError?.(e, 'owner chat audit'))
      throw new HubProtocolError('forbidden', 'This device is not allowed to do that.')
    }
    const changes = method !== 'superagent.open' && Object.keys(params).length > 0
    if (changes) {
      try { await this.options.audit(record('allowed', 'n/a')) }
      catch (e) { this.options.onError?.(e, 'owner chat audit'); throw new HubProtocolError('unavailable', 'The audit log is unavailable, so nothing was sent.') }
    }
    const now = this.clock()
    const claims: HubAuthClaims = {
      hub_id: this.options.signer.hubId, principal_id: owner.id, principal_kind: 'user', user_id: owner.id, device_id: owner.deviceId, hub_owner: true,
      display_name: owner.displayName || owner.id, workspace_id: machine.id, method, params_hash: hash,
      request_id: crypto.randomUUID(), nonce: crypto.randomUUID(), issued_at: now, expires_at: now + HUB_AUTH_LIFETIME_MS, scopes: [scope],
    }
    const outcome = await this.options.pool.callOwnerChat(method, { ...params, hub_auth: this.options.signer.sign(claims) })
    if (changes) await this.options.audit(record('allowed', outcome.state)).catch(e => this.options.onError?.(e, 'owner chat audit'))
    if (outcome.state === 'accepted') return outcome.result
    // The command may still be running, so the card must not offer Confirm again. The runtime reports how it ended.
    if (outcome.state === 'unknown' && method === 'superagent.respond') return { state: 'confirming' }
    if (outcome.error.code === 'unsupported') this.config = undefined
    // A runtime from before the list existed. Only the list may fall back: a Pause that did not arrive has to stay an error.
    if (method === 'superagent.needs' && outcome.error.message.includes('hub_auth is not accepted for')) throw new HubProtocolError('unsupported', 'Update Xerxes on the Hub’s computer to see everything that needs you.')
    if (outcome.error.message.includes('hub_auth')) throw new HubProtocolError('unavailable', "Xerxes on the Hub's computer did not accept this Hub. Open Xerxes there once, then try again.")
    const code = /^(?:This confirmation expired|Stale control revision)/.test(outcome.error.message) ? 'conflict' : ERROR_CODES[outcome.error.code] ?? 'invalid_request'
    throw new HubProtocolError(code, outcome.error.message.slice(0, 400))
  }

  private async open(owner: Owner): Promise<Record<string, unknown>> {
    const result = await this.ask(owner, 'superagent.open', { remotes: this.options.pool.ownerChatRemotes() })
    this.devices.set(owner.deviceId, owner)
    this.config = parseConfig(result.config); this.working = result.working === true
    let messages = records(result.messages).map(messageWire), steps = records(result.steps).map(stepWire)
    const base = {
      thread_id: OWNER_CHAT_THREAD_ID, kind: 'private', title: 'Xerxes', participants: [], confirmations: records(result.confirmations).map(cardWire),
      model: this.config?.model ?? 'unconfigured', config_status: this.config ? 'configured' : 'unconfigured',
      busy: this.working, working_since: typeof result.working_since === 'number' ? result.working_since : null,
    }
    const tooBig = (): boolean => utf8ByteLength(JSON.stringify({ ...base, messages, steps })) > HUB_LIMITS.normalFrameBytes
    while (steps.length > 0 && tooBig()) steps = steps.slice(Math.ceil(steps.length / 2))
    while (messages.length > 1 && tooBig()) messages = messages.slice(Math.ceil(messages.length / 2))
    return { ...base, messages, steps }
  }

  private async send(owner: Owner, text: string, source: 'text' | 'voice', messageId: string): Promise<Record<string, unknown>> {
    const result = await this.ask(owner, 'superagent.send', { text, source, message_id: messageId, remotes: this.options.pool.ownerChatRemotes() })
    if (result.accepted !== true) {
      const message = typeof result.error === 'string' ? result.error : 'Xerxes did not accept the message.'
      throw new HubProtocolError(message.startsWith('No local model') ? 'unconfigured' : result.approval_pending === true ? 'conflict' : 'invalid_request', message)
    }
    const id = typeof result.message_id === 'string' ? result.message_id : messageId
    return {
      thread_id: OWNER_CHAT_THREAD_ID, duplicate: result.duplicate === true, confirmations: [],
      messages: [{ id, thread_id: OWNER_CHAT_THREAD_ID, role: 'user', text, at: new Date(this.clock()).toISOString(), source, author: 'You' }],
    }
  }

  private async cardStatus(owner: Owner, id: string): Promise<Record<string, unknown>> {
    const card = records((await this.open(owner)).confirmations).find(c => c.id === id)
    if (!card) throw new HubProtocolError('not_found', 'no such confirmation')
    return { thread_id: OWNER_CHAT_THREAD_ID, confirmation: card }
  }

  /** The model the owner's chat uses, in place of the Hub's own. */
  configView(context: AuthenticatedContext, hubView: Wire): Wire {
    const machine = this.options.pool.ownerChatMachine()
    if (!ownerOf(context) || !machine || this.config === undefined) return hubView
    if (this.config === null) return { status: 'unconfigured', can_edit: hubView.can_edit === true, message: "Choose Xerxes's model in Xerxes settings" }
    return {
      status: machine.health === 'online' ? 'configured' : 'machine_offline', can_edit: hubView.can_edit === true,
      config: { machine_id: machine.id, machine_label: machine.label, ...this.config },
    }
  }

  /** Runs the Hub's own handler unless the owner is talking to their chat. */
  handlers(hub: SupervisorHandlers): SupervisorHandlers {
    const inner = (method: keyof SupervisorHandlers & string): HubMethodHandler => hub[method] ?? (() => { throw new HubProtocolError('unsupported', `${method} is not available on this Hub`) })
    const mine = (context: AuthenticatedContext, params: Wire): Owner | undefined => params.thread_id === OWNER_CHAT_THREAD_ID ? ownerOf(context) : undefined
    const here = (context: AuthenticatedContext): Owner | undefined => this.options.pool.ownerChatMachine() ? ownerOf(context) : undefined
    const cardId = (params: Wire): string => readId(params.confirmation_id ?? params.action_id, 'confirmation_id')
    // A card can be answered without naming its thread. The Hub's own cards are tried first.
    const card = (method: 'supervisor.confirmation.respond' | 'supervisor.action.status', answer: (owner: Owner, params: Wire) => Promise<Record<string, unknown>>): HubMethodHandler => async (ctx, params) => {
      const direct = mine(ctx.context, params)
      if (direct) return answer(direct, params)
      try { return await inner(method)(ctx, params) } catch (error) {
        const owner = params.thread_id === undefined && isNotFound(error) ? here(ctx.context) : undefined
        if (!owner) throw error
        return answer(owner, params)
      }
    }
    return {
      ...hub,
      'supervisor.thread.open': async (ctx, params) => {
        const owner = params.thread_id === undefined && params.private !== true ? here(ctx.context) : mine(ctx.context, params)
        if (!owner) return inner('supervisor.thread.open')(ctx, params)
        // Opening the Team thread is what makes someone a recipient of the Hub's alerts, so the owner still joins it.
        try { await inner('supervisor.thread.open')(ctx, {}) } catch (error) { this.options.onError?.(error, 'owner chat membership') }
        try { return await this.open(owner) } catch (error) {
          if (params.thread_id === undefined && error instanceof HubProtocolError && error.code === 'unsupported') return inner('supervisor.thread.open')(ctx, params)
          throw error
        }
      },
      'supervisor.message.submit': async (ctx, params) => {
        const owner = mine(ctx.context, params)
        if (!owner) return inner('supervisor.message.submit')(ctx, params)
        const messageId = readId(params.message_id, 'message_id'), text = typeof params.text === 'string' ? params.text.trim() : ''
        if (text === '' || [...text].length > MAX_MESSAGE_CHARS) throw new HubProtocolError('invalid_request', `text must be 1 to ${MAX_MESSAGE_CHARS} characters`)
        if (params.source !== undefined && params.source !== 'text' && params.source !== 'voice') throw new HubProtocolError('invalid_request', "source must be 'text' or 'voice'")
        return this.send(owner, text, params.source === 'voice' ? 'voice' : 'text', messageId)
      },
      'supervisor.turn.cancel': async (ctx, params) => {
        const owner = mine(ctx.context, params)
        if (!owner) return inner('supervisor.turn.cancel')(ctx, params)
        return { thread_id: OWNER_CHAT_THREAD_ID, cancelled: (await this.ask(owner, 'superagent.cancel', {})).cancelled === true }
      },
      'supervisor.confirmation.respond': card('supervisor.confirmation.respond', async (owner, params) => {
        const id = cardId(params), { decision } = params
        if (decision !== 'confirm' && decision !== 'cancel') throw new HubProtocolError('invalid_request', "decision must be 'confirm' or 'cancel'")
        const { state } = await this.ask(owner, 'superagent.respond', { confirmation_id: id, decision })
        return { thread_id: OWNER_CHAT_THREAD_ID, confirmation: { id, confirmation_id: id, state } }
      }),
      'supervisor.action.status': card('supervisor.action.status', (owner, params) => this.cardStatus(owner, cardId(params))),
      // The phone shows one Xerxes, so Pause, Stop and limits cover the chat and the Hub's own Superagent.
      'supervisor.control.get': async (ctx, params) => {
        const view = await inner('supervisor.control.get')(ctx, params), owner = here(ctx.context)
        if (!owner) return view
        try { return controlView((await this.ask(owner, 'superagent.safety', {})).control, view) } catch (error) {
          if (error instanceof HubProtocolError && error.code === 'unsupported') return view
          throw error
        }
      },
      'supervisor.control.set': async (ctx, params) => {
        const owner = here(ctx.context), set = inner('supervisor.control.set')
        if (!owner) return set(ctx, params)
        exactKeys(params, ['revision', 'paused', 'killed', 'limits'])
        const { revision: _chatRevision, ...change } = params
        const setHub = async (): Promise<Wire> => {
          const now = await inner('supervisor.control.get')(ctx, {})
          return set(ctx, { ...change, revision: isRecord(now.control) ? now.control.revision : undefined })
        }
        let chat: Wire
        try { chat = await this.ask(owner, 'superagent.safety', { ...params }) } catch (error) {
          const code = error instanceof HubProtocolError ? error.code : undefined
          if (code === 'unsupported') return set(ctx, params)
          // Stopping what can be reached is safer than stopping nothing. The error still says the chat was not reached.
          if (code === 'unavailable' && (change.paused === true || change.killed === true)) {
            try { await setHub() } catch (e) { this.options.onError?.(e, 'owner chat pause') }
          }
          throw error
        }
        return controlView(chat.control, await setHub())
      },
      // What needs the owner. The runtime keeps the one list, so a snooze here also applies on Desktop.
      'supervisor.needs.list': async (ctx, params) => {
        const owner = here(ctx.context)
        if (!owner) return inner('supervisor.needs.list')(ctx, params)
        exactKeys(params, [])
        return needsView(await this.ask(owner, 'superagent.needs', {}))
      },
      'supervisor.needs.update': async (ctx, params) => {
        const owner = here(ctx.context)
        if (!owner) return inner('supervisor.needs.update')(ctx, params)
        exactKeys(params, ['id', 'action', 'minutes'])
        const { action, minutes } = params, id = typeof params.id === 'string' ? params.id : ''
        if (id === '' || id.length > 1000) throw new HubProtocolError('invalid_request', 'id is required')
        if (action !== 'snooze' && action !== 'dismiss' && action !== 'ask_again') throw new HubProtocolError('invalid_request', "action must be 'snooze', 'dismiss' or 'ask_again'")
        return needsView(await this.ask(owner, 'superagent.needs', { id, action, ...(minutes === undefined ? {} : { minutes }) }))
      },
      'supervisor.config.get': async (ctx, params) => {
        const view = await inner('supervisor.config.get')(ctx, params), owner = here(ctx.context)
        if (owner) try { this.config = parseConfig((await this.ask(owner, 'superagent.config', {})).config) } catch { /* keep the last known model */ }
        return { ...this.configView(ctx.context, view) }
      },
      'supervisor.config.set': async (ctx, params) => {
        const owner = this.config === undefined ? undefined : here(ctx.context), machine = this.options.pool.ownerChatMachine()
        if (!owner || !machine) return inner('supervisor.config.set')(ctx, params)
        if (params.machine_id !== machine.id) throw new HubProtocolError('invalid_request', `This chat runs on ${machine.label}. Choose a model from ${machine.label}.`)
        // The Hub checks the choice against what the machine offers, and uses it for its own Autopilot and Watch.
        const view = await inner('supervisor.config.set')(ctx, params)
        this.config = parseConfig((await this.ask(owner, 'superagent.config', { profile: params.profile, model: params.model, effort: params.effort ?? null })).config)
        return { ...this.configView(ctx.context, view) }
      },
    }
  }

  voice(hub: SupervisorVoiceBridge): SupervisorVoiceBridge {
    const speaker = (actor: HubActor): Owner | undefined => {
      const owner = actor.principal_kind === 'user' && actor.device_id !== undefined ? this.devices.get(actor.device_id) : undefined
      return owner?.id === actor.principal_id && this.allowed(owner, 'session.submit') ? owner : undefined
    }
    return {
      authorize: async (id, actor) => id === OWNER_CHAT_THREAD_ID ? speaker(actor) !== undefined : hub.authorize(id, actor),
      submit: async (id, text, actor, key) => {
        if (id !== OWNER_CHAT_THREAD_ID) return hub.submit(id, text, actor, key)
        const owner = speaker(actor), spoken = text.trim()
        if (!owner || spoken === '' || [...spoken].length > 4000) return { accepted: false, duplicate: false }
        // Voice keys contain characters the runtime refuses in a message id.
        const messageId = `voice-${sha256Hex(key).slice(0, 40)}`
        try { const sent = await this.send(owner, spoken, 'voice', messageId); return { accepted: true, duplicate: sent.duplicate === true, messageId } }
        catch (error) { this.options.onError?.(error, 'owner chat voice'); return { accepted: false, duplicate: false } }
      },
      status: async id => id === OWNER_CHAT_THREAD_ID ? { busy: this.working } : hub.status(id),
      cancel: async (id, actor) => {
        if (id !== OWNER_CHAT_THREAD_ID) return hub.cancel(id, actor)
        const owner = speaker(actor)
        return { cancelled: owner !== undefined && (await this.ask(owner, 'superagent.cancel', {})).cancelled === true }
      },
      onReply: (id, listener) => {
        if (id !== OWNER_CHAT_THREAD_ID) return hub.onReply(id, listener)
        this.replies.add(listener); return () => { this.replies.delete(listener) }
      },
    }
  }

  private tell(body: Wire): void {
    this.options.broadcast('supervisor.thread_event', context => {
      const owner = ownerOf(context)
      return owner && this.allowed(owner, 'session.read') ? { thread_id: OWNER_CHAT_THREAD_ID, ...body } : undefined
    })
  }

  /** The runtime came back: whatever was shown may be out of date. */
  reconnected(workspaceId: string): void {
    if (workspaceId !== this.options.pool.ownerChatMachine()?.id) return
    this.tell({ refresh: true })
    this.tell({ needs_changed: true })
  }

  /** A live `superagent_event` from the runtime on the Hub's computer. */
  event(payload: Wire): void {
    if (payload.dot_id !== undefined) return // a Satrap's own thread
    if (payload.kind === 'message' && isRecord(payload.message)) {
      const message = messageWire(payload.message)
      this.tell({ message })
      if (message.role !== 'xerxes' || typeof message.id !== 'string' || typeof message.text !== 'string') return
      const reply = { id: message.id, text: message.text, ...(typeof message.causal_message_id === 'string' ? { inReplyTo: message.causal_message_id } : {}) }
      for (const listener of [...this.replies]) try { listener(reply) } catch (error) { this.options.onError?.(error, 'owner chat reply') }
    } else if (payload.kind === 'step' && isRecord(payload.step)) this.tell({ step: stepWire(payload.step) })
    else if (payload.kind === 'status') {
      this.working = payload.working === true
      this.tell({ activity: this.working ? 'working' : 'idle', working_since: payload.working_since ?? null })
    } else if (payload.kind === 'confirmation' && isRecord(payload.confirmation)) {
      // Broadcasts never carry the full request. The app reads it with the thread before it offers Confirm.
      const waiting = payload.confirmation.state === 'pending'
      this.tell({ confirmation: { ...cardWire(payload.confirmation), ...(waiting ? { needs_detail: true } : {}) }, ...(waiting ? { refresh: true } : {}) })
    } else if (payload.kind === 'needs') this.tell({ needs_changed: true })
    else if (payload.kind === 'config' && this.config !== undefined) {
      this.config = parseConfig(payload.config)
      this.options.broadcast('supervisor.config_changed', context => ownerOf(context) ? this.configView(context, { can_edit: true }) : undefined)
    }
  }
}
