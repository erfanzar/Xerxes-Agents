// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import type { Database } from 'bun:sqlite'
import type { HubPrincipal } from '../../security/principal.js'
import { HubProtocolError } from '../protocol.js'
import { SUPERVISOR_PRINCIPAL_ID } from '../supervisor/audit.js'
import { SlackTransportError, type SlackDirectMessage, type SlackPeer, type SlackPeerApproval, type SlackTransport } from './types.js'
import { matches } from './wire.js'

export type SlackContactMode = 'draft' | 'auto'
export interface SlackContact extends SlackPeer { readonly displayName: string; readonly mode: SlackContactMode }
export interface SlackInboxMessage { readonly id: string; readonly direction: 'inbound' | 'outbound'; readonly text: string; readonly createdAt: string }
export interface SlackInbox { readonly contact: SlackContact; readonly messages: readonly SlackInboxMessage[]; readonly drafts: readonly { readonly id: string; readonly text: string }[] }
export interface SlackDelivery { readonly id: string; readonly state: 'pending' | 'dispatching' | 'sent' | 'uncertain'; readonly ts?: string }
const slackTurn = Symbol('Slack supervisor turn')
export interface SlackSupervisorContext { readonly [slackTurn]: true }
export interface SlackPolicyOptions {
  readonly db: Database; readonly isHubOwner: (ownerId: string) => boolean
  readonly transportForOwner: (ownerId: string, approvePeer: SlackPeerApproval) => SlackTransport
}

type PeerKey = [ownerId: string, teamId: string, userId: string, peerId: string]
interface ContactRow { team_id: string; user_id: string; peer_id: string; display_name: string; mode: SlackContactMode | 'removed'; approval_id: string }
interface DraftRow { id: string; text: string; approval_id: string; state: SlackDelivery['state']; ts: string | null }
interface MessageRow { ts: string; direction: SlackInboxMessage['direction']; text: string }

const PAGE_SIZE = 50, POLL_LIMIT = 15, MAX_TEXT = 4000
const TEAM_ID = /^T[A-Z0-9]{1,63}$/, USER_ID = /^[UW][A-Z0-9]{1,63}$/, CHANNEL_ID = /^[CDG][A-Z0-9]{1,63}$/
const TIMESTAMP = /^(?:0|[1-9]\d{0,10})\.\d{6}$/, REQUEST_ID = /^[A-Za-z0-9._:-]{1,160}$/, DRAFT_ID = /^[a-f0-9-]{36}$/
const K = 'owner_id = ? AND team_id = ? AND user_id = ? AND peer_id = ?', COLS = 'owner_id TEXT NOT NULL, team_id TEXT NOT NULL, user_id TEXT NOT NULL, peer_id TEXT NOT NULL'

const keyFor = (ownerId: string, p: SlackPeer): PeerKey => {
  if (!matches(p?.teamId, TEAM_ID) || !matches(p?.userId, USER_ID) || !matches(p?.peerId, USER_ID) || p.userId === p.peerId) {
    throw new HubProtocolError('invalid_request', 'Expected an exact Slack workspace, account and distinct peer.')
  }
  return [ownerId, p.teamId, p.userId, p.peerId]
}
const samePeer = (p: SlackPeer, [, t, u, peer]: PeerKey): boolean => p?.teamId === t && p?.userId === u && p?.peerId === peer
const toContact = (r: ContactRow & { mode: SlackContactMode }): SlackContact => ({ teamId: r.team_id, userId: r.user_id, peerId: r.peer_id, displayName: r.display_name, mode: r.mode })
const toMessage = (r: MessageRow): SlackInboxMessage => ({ id: r.ts, direction: r.direction, text: r.text, createdAt: new Date(Number(r.ts) * 1000).toISOString() })
const toDelivery = (r: DraftRow): SlackDelivery => ({ id: r.id, state: r.state, ...(r.ts === null ? {} : { ts: r.ts }) })
const checkSignal = (s?: AbortSignal): void => { if (s?.aborted) throw new SlackTransportError('aborted') }
const checkText = (t: string): void => {
  if (typeof t !== 'string' || t.length > MAX_TEXT || t.includes('\0') || !t.trim()) throw new HubProtocolError('invalid_request', 'Expected non-empty Slack text of at most 4000 characters.')
}

const prepareStatements = (db: Database) => ({
  upsertContact: db.prepare<void, [...PeerKey, string, string]>(`INSERT INTO hub_slack_contacts VALUES (?, ?, ?, ?, ?, ?, 'draft') ON CONFLICT (owner_id, team_id, user_id, peer_id) DO UPDATE SET approval_id = excluded.approval_id, display_name = excluded.display_name, mode = 'draft' WHERE hub_slack_contacts.mode = 'removed'`),
  setMode: db.prepare<ContactRow, [SlackContactMode, ...PeerKey]>(`UPDATE hub_slack_contacts SET mode = ? WHERE ${K} AND mode != 'removed' RETURNING *`),
  tombstone: db.prepare<void, [...PeerKey, string]>(`INSERT INTO hub_slack_contacts VALUES (?, ?, ?, ?, ?, '', 'removed') ON CONFLICT (owner_id, team_id, user_id, peer_id) DO UPDATE SET approval_id = excluded.approval_id, display_name = '', mode = 'removed'`),
  clearInbox: db.prepare<void, PeerKey>(`DELETE FROM hub_slack_inbox WHERE ${K}`),
  scrubOutbox: db.prepare<void, PeerKey>(`UPDATE hub_slack_outbox SET text = '' WHERE ${K}`),
  pendingDrafts: db.prepare<{ id: string; text: string }, [...PeerKey, string, number]>(`SELECT id, text FROM hub_slack_outbox WHERE ${K} AND approval_id = ? AND state = 'pending' ORDER BY rowid DESC LIMIT ?`),
  byRequestId: db.prepare<DraftRow, [...PeerKey, string]>(`SELECT id, text, approval_id, state, ts FROM hub_slack_outbox WHERE ${K} AND request_id = ?`),
  insertDraft: db.prepare<void, [...PeerKey, string, string, string, string]>(`INSERT INTO hub_slack_outbox VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL)`),
  claimDraft: db.prepare<void, [...PeerKey, string, string]>(`UPDATE hub_slack_outbox SET state = 'dispatching' WHERE ${K} AND id = ? AND approval_id = ? AND state = 'pending'`),
  finishDraft: db.prepare<void, [SlackDelivery['state'], string | null, ...PeerKey, string, string]>(`UPDATE hub_slack_outbox SET state = ?, ts = ? WHERE ${K} AND id = ? AND approval_id = ? AND state = 'dispatching'`),
  readMessages: db.prepare<MessageRow, [...PeerKey, string, number]>(`SELECT ts, text, direction FROM hub_slack_inbox WHERE ${K} AND approval_id = ? ORDER BY length(ts) DESC, ts DESC LIMIT ?`),
  insertMessage: db.prepare<void, [...PeerKey, string, string, SlackInboxMessage['direction'], string]>(`INSERT INTO hub_slack_inbox VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING`),
  findDraft: db.prepare<DraftRow, [...PeerKey, string, string]>(`SELECT id, text, approval_id, state, ts FROM hub_slack_outbox WHERE ${K} AND approval_id = ? AND id = ?`),
  activeContacts: db.prepare<ContactRow & { mode: SlackContactMode }, [string]>(`SELECT * FROM hub_slack_contacts WHERE owner_id = ? AND mode != 'removed' ORDER BY team_id, user_id, peer_id`),
  getContact: db.prepare<ContactRow, PeerKey>(`SELECT * FROM hub_slack_contacts WHERE ${K}`),
})

export class SlackPolicy {
  private readonly db: Database
  private readonly q: ReturnType<typeof prepareStatements>
  private readonly turns = new WeakMap<SlackSupervisorContext, { key: PeerKey; approvalId: string }>()

  constructor(private readonly options: SlackPolicyOptions) {
    this.db = options.db
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS hub_slack_contacts (${COLS}, approval_id TEXT NOT NULL, display_name TEXT NOT NULL, mode TEXT NOT NULL CHECK (mode IN ('draft', 'auto', 'removed')), PRIMARY KEY (owner_id, team_id, user_id, peer_id));
      CREATE TABLE IF NOT EXISTS hub_slack_outbox (${COLS}, approval_id TEXT NOT NULL, id TEXT NOT NULL, request_id TEXT NOT NULL, text TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('pending', 'dispatching', 'sent', 'uncertain')), ts TEXT, PRIMARY KEY (owner_id, team_id, user_id, peer_id, id), UNIQUE (owner_id, team_id, user_id, peer_id, request_id));
      CREATE INDEX IF NOT EXISTS hub_slack_pending ON hub_slack_outbox (owner_id, team_id, user_id, peer_id, approval_id, state);
      CREATE TABLE IF NOT EXISTS hub_slack_inbox (${COLS}, approval_id TEXT NOT NULL, ts TEXT NOT NULL, direction TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')), text TEXT NOT NULL, PRIMARY KEY (owner_id, team_id, user_id, peer_id, approval_id, ts));`)
    this.q = prepareStatements(this.db)
  }

  listContacts(principal: HubPrincipal): SlackContact[] { return this.q.activeContacts.all(this.humanOwner(principal)).map(toContact) }
  contactsForPoll(ownerId: string): SlackContact[] { this.requireOwner(ownerId); return this.q.activeContacts.all(ownerId).map(toContact) }
  lookupContact(principal: HubPrincipal, peer: SlackPeer, signal?: AbortSignal): Promise<{ userId: string; displayName: string }> { return this.lookup(keyFor(this.humanOwner(principal), peer), signal) }

  async confirmContact(principal: HubPrincipal, peer: SlackPeer, signal?: AbortSignal): Promise<SlackContact> {
    const key = keyFor(this.humanOwner(principal), peer), before = this.q.getContact.get(...key)?.approval_id
    const profile = await this.lookup(key, signal)
    return this.db.transaction(() => {
      if (this.q.getContact.get(...key)?.approval_id !== before) throw new HubProtocolError('conflict', 'Slack contact changed during confirmation.')
      this.requireOwner(key[0]); checkSignal(signal)
      this.q.upsertContact.run(...key, randomUUID(), profile.displayName)
      return toContact(this.requireContact(key))
    }).immediate()
  }

  setContactMode(principal: HubPrincipal, peer: SlackPeer, mode: SlackContactMode): SlackContact {
    const key = keyFor(this.humanOwner(principal), peer)
    if (mode !== 'draft' && mode !== 'auto') throw new HubProtocolError('invalid_request', 'Invalid Slack contact mode.')
    const row = this.q.setMode.get(mode, ...key)
    if (row === null) throw new SlackTransportError('not_approved')
    return toContact({ ...row, mode })
  }

  removeContact(principal: HubPrincipal, peer: SlackPeer): void {
    const key = keyFor(this.humanOwner(principal), peer)
    this.db.transaction(() => { this.q.tombstone.run(...key, randomUUID()); this.q.clearInbox.run(...key); this.q.scrubOutbox.run(...key) }).immediate()
  }

  async poll(ownerId: string, peer: SlackPeer, signal?: AbortSignal): Promise<SlackInboxMessage[]> {
    const key = keyFor(ownerId, peer), approved = this.requireContact(key), port = this.scopedTransport(key, approved.approval_id)
    const remote = await port.readDm(await this.open(key, approved.approval_id, port, signal), POLL_LIMIT, signal)
    if (!Array.isArray(remote) || remote.length > POLL_LIMIT) throw new SlackTransportError('invalid_response')
    const batch: MessageRow[] = []
    for (const r of remote) {
      if (!matches(r?.ts, TIMESTAMP) || typeof r.text !== 'string') throw new SlackTransportError('invalid_response')
      if (r.userId === key[2] || r.userId === key[3]) batch.push({ ts: r.ts, text: r.text.slice(0, MAX_TEXT), direction: r.userId === key[3] ? 'inbound' : 'outbound' })
    }
    return this.db.transaction(() => {
      this.checkContact(key, approved.approval_id, signal)
      return batch.sort((a, b) => Number(a.ts) - Number(b.ts))
        .filter(r => this.q.insertMessage.run(...key, approved.approval_id, r.ts, r.direction, r.text).changes === 1).map(toMessage)
    }).immediate()
  }

  readInbox(principal: HubPrincipal, peer: SlackPeer): SlackInbox {
    const key = keyFor(this.humanOwner(principal), peer)
    return this.db.transaction(() => {
      const a = this.requireContact(key)
      return { contact: toContact(a), messages: this.messages(key, a.approval_id), drafts: this.q.pendingDrafts.all(...key, a.approval_id, PAGE_SIZE) }
    })()
  }

  supervisorContext(principal: HubPrincipal, ownerId: string, peer: SlackPeer): SlackSupervisorContext {
    if (principal?.kind !== 'agent' || principal.id !== SUPERVISOR_PRINCIPAL_ID || principal.onBehalfOf !== ownerId) {
      throw new HubProtocolError('forbidden', 'Slack replies and reads require a private main-supervisor DM turn.')
    }
    const key = keyFor(ownerId, peer), ctx: SlackSupervisorContext = { [slackTurn]: true }
    this.turns.set(ctx, { key, approvalId: this.requireContact(key).approval_id }); return ctx
  }

  read(context: SlackSupervisorContext): SlackInboxMessage[] {
    const { key, approvalId } = this.requireTurn(context)
    return this.db.transaction(() => this.messages(key, this.requireContact(key, approvalId).approval_id))()
  }

  async reply(context: SlackSupervisorContext, request: { readonly requestId: string; readonly text: string }, signal?: AbortSignal): Promise<SlackDelivery> {
    const { key, approvalId } = this.requireTurn(context), { requestId, text } = request
    if (!matches(requestId, REQUEST_ID)) throw new HubProtocolError('invalid_request', 'Invalid Slack reply request ID.')
    checkText(text); checkSignal(signal)
    const { row, auto } = this.db.transaction(() => {
      const approved = this.requireContact(key, approvalId), existing = this.q.byRequestId.get(...key, requestId)
      if (existing !== null) {
        if (existing.approval_id !== approved.approval_id || existing.text !== text) throw new HubProtocolError('conflict', 'Slack reply request ID was already used.')
        return { row: existing, auto: false }
      }
      const row: DraftRow = { id: randomUUID(), text, approval_id: approved.approval_id, state: 'pending', ts: null }
      this.q.insertDraft.run(...key, row.approval_id, row.id, requestId, text)
      return { row, auto: approved.mode === 'auto' }
    }).immediate()
    return auto ? this.dispatch(key, row, true, signal) : toDelivery(row)
  }

  async sendDraft(principal: HubPrincipal, peer: SlackPeer, request: { readonly draftId: string; readonly text: string }, signal?: AbortSignal): Promise<SlackDelivery> {
    const key = keyFor(this.humanOwner(principal), peer); checkText(request.text)
    const row = this.draft(key, request.draftId, this.requireContact(key).approval_id)
    if (row.text !== request.text) throw new HubProtocolError('conflict', 'Slack draft text does not match the reviewed text.')
    return this.dispatch(key, row, false, signal)
  }

  private async dispatch(key: PeerKey, row: DraftRow, auto: boolean, signal?: AbortSignal): Promise<SlackDelivery> {
    if (row.state !== 'pending') return toDelivery(row)
    const port = this.scopedTransport(key, row.approval_id, row.id, auto), dm = await this.open(key, row.approval_id, port, signal)
    checkSignal(signal)
    const claimed = this.db.transaction(() => {
      const approved = this.requireContact(key, row.approval_id)
      return (!auto || approved.mode === 'auto') && this.q.claimDraft.run(...key, row.id, row.approval_id).changes === 1
    }).immediate()
    if (!claimed) return toDelivery(this.draft(key, row.id, row.approval_id))
    let ts: string | null = null
    try { const r = await port.sendDm(dm, row.text, signal); if (r?.channelId === dm.channelId && matches(r.ts, TIMESTAMP)) ts = r.ts } catch { /* uncertain */ }
    const state = ts === null ? 'uncertain' : 'sent'
    this.db.transaction(() => {
      this.q.finishDraft.run(state, ts, ...key, row.id, row.approval_id)
      if (ts !== null && this.isCurrent(key, row.approval_id)) this.q.insertMessage.run(...key, row.approval_id, ts, 'outbound', row.text)
    }).immediate()
    this.requireContact(key, row.approval_id)
    return toDelivery({ ...row, ts, state })
  }

  private async lookup([ownerId, teamId, userId, peerId]: PeerKey, signal?: AbortSignal): Promise<{ userId: string; displayName: string }> {
    const port = this.options.transportForOwner(ownerId, () => false), id = { teamId, userId }
    checkSignal(signal)
    const who = await port.authTest(id, signal); this.requireOwner(ownerId); checkSignal(signal)
    if (who?.teamId !== teamId || who?.userId !== userId) throw new SlackTransportError('identity_mismatch')
    const profile = await port.lookupProfile(id, { userId: peerId }, signal); this.requireOwner(ownerId); checkSignal(signal)
    if (profile?.userId !== peerId) throw new SlackTransportError('identity_mismatch')
    if (typeof profile.displayName !== 'string') throw new SlackTransportError('invalid_response')
    return { userId: peerId, displayName: profile.displayName.slice(0, 256) }
  }

  private scopedTransport(key: PeerKey, approvalId: string, draftId?: string, auto = false): SlackTransport {
    return this.options.transportForOwner(key[0], (peer, op) => {
      if (!samePeer(peer, key) || !this.isCurrent(key, approvalId)) return false
      if (op !== 'send') return op === 'open' || op === 'verify' || (op === 'read' && draftId === undefined)
      return draftId !== undefined && (!auto || this.q.getContact.get(...key)?.mode === 'auto') && this.draft(key, draftId, approvalId).state === 'dispatching'
    })
  }

  private async open(key: PeerKey, approvalId: string, port: SlackTransport, signal?: AbortSignal): Promise<SlackDirectMessage> {
    const [, teamId, userId, peerId] = key; this.checkContact(key, approvalId, signal)
    const dm = await port.openPeer({ teamId, userId, peerId }, signal); this.checkContact(key, approvalId, signal)
    if (!samePeer(dm, key) || !matches(dm.channelId, CHANNEL_ID)) throw new SlackTransportError('not_dm')
    const v = await port.verifyDm({ teamId, userId, peerId, channelId: dm.channelId }, signal); this.checkContact(key, approvalId, signal)
    if (!samePeer(v, key) || v.channelId !== dm.channelId) throw new SlackTransportError('not_dm')
    return { teamId, userId, peerId, channelId: dm.channelId }
  }

  private checkContact(k: PeerKey, aid: string, s?: AbortSignal): void { this.requireContact(k, aid); checkSignal(s) }
  private messages(k: PeerKey, aid: string): SlackInboxMessage[] { return this.q.readMessages.all(...k, aid, PAGE_SIZE).reverse().map(toMessage) }
  private draft(k: PeerKey, id: string, aid: string): DraftRow {
    const r = matches(id, DRAFT_ID) ? this.q.findDraft.get(...k, aid, id) : null
    if (r === null) throw new HubProtocolError('not_found', 'No such Slack draft.'); return r
  }
  private requireContact(k: PeerKey, aid?: string): ContactRow & { mode: SlackContactMode } {
    this.requireOwner(k[0]); const r = this.q.getContact.get(...k)
    if (r === null || r.mode === 'removed' || (aid !== undefined && r.approval_id !== aid)) throw new SlackTransportError('not_approved')
    return { ...r, mode: r.mode }
  }
  private isCurrent(k: PeerKey, aid: string): boolean { const r = this.q.getContact.get(...k); return this.ownerNow(k[0]) && r !== null && r.mode !== 'removed' && r.approval_id === aid }
  private requireTurn(ctx: SlackSupervisorContext): { key: PeerKey; approvalId: string } {
    const t = this.turns.get(ctx); if (!t) throw new HubProtocolError('forbidden', 'Slack replies and reads require a private main-supervisor DM turn.'); return t
  }
  private humanOwner(p: HubPrincipal): string { if (p?.kind !== 'user' || p.hubOwner !== true) throw new HubProtocolError('forbidden', 'Hub owner required.'); this.requireOwner(p.id); return p.id }
  private ownerNow(id: string): boolean { try { return typeof id === 'string' && id.length > 0 && this.options.isHubOwner(id) === true } catch { return false } }
  private requireOwner(id: string): void { if (!this.ownerNow(id)) throw new HubProtocolError('forbidden', 'Hub owner required.') }
}
