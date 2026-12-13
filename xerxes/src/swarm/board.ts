// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { appendFile, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import type { ChatMessage } from '../types/messages.js'
import { createMainChannel } from './channels.js'
import {
  COORDINATOR_NAME, MAIN_CHANNEL,
  type SwarmBoardMessage, type SwarmChannelRecord, type SwarmMemberRecord, type SwarmOverviewSnapshot,
} from './types.js'

const FORBIDDEN_MAIN_CHANNEL_MENTION = /(?:^|[\s([{"',;:])@#main(?=$|[^a-z0-9_-])/i
const CHANNEL_MENTION_REGEX = /(?:^|(?<=[\s([{"',;:]))@#([a-z0-9][a-z0-9_-]{0,31})(?=$|[^a-z0-9_-])/gi
const MEMBER_MENTION_REGEX = /(?:^|(?<=[\s([{"',;:]))@([a-z0-9][a-z0-9_-]{0,23})(?=$|[^a-z0-9_-])/gi

export interface ParsedBoardPost { readonly mentions: string[]; readonly channel_mentions: string[]; readonly broadcast: boolean }

export function parseBoardPostText(text: string): ParsedBoardPost {
  if (FORBIDDEN_MAIN_CHANNEL_MENTION.test(text)) {
    throw new ValidationError('text', '@#main is not allowed because #main reaches the entire swarm; use @all for broadcasts or @<name> for specific members')
  }
  const channelMentions: string[] = [], seenChannels = new Set<string>()
  for (const m of text.matchAll(CHANNEL_MENTION_REGEX)) {
    const ch = m[1]?.toLowerCase()
    if (ch && !seenChannels.has(ch)) { seenChannels.add(ch); channelMentions.push(ch) }
  }
  let broadcast = false
  const mentions: string[] = [], seenMentions = new Set<string>()
  for (const m of text.matchAll(MEMBER_MENTION_REGEX)) {
    const tok = m[1]?.toLowerCase()
    if (!tok) continue
    if (tok === 'all') { broadcast = true; continue }
    if (!seenMentions.has(tok)) { seenMentions.add(tok); mentions.push(tok) }
  }
  return { mentions, channel_mentions: channelMentions, broadcast }
}

export function formatNarratorFeedbackText(rawText: string, knownNames: Iterable<string>): string {
  const trimmed = rawText.trim()
  if (!trimmed) throw new ValidationError('text', 'feedback text must not be empty')
  const protectedTokens = new Set<string>(['all', COORDINATOR_NAME, 'narrator', 'monitor'])
  for (const name of knownNames) protectedTokens.add(name.toLowerCase())
  const sanitized = trimmed
    .replace(/@#([a-z0-9][a-z0-9_-]{0,31})\b/gi, '#$1')
    .replace(/@([a-z0-9][a-z0-9_-]{0,23})\b/gi, (full, token: string) => (protectedTokens.has(token.toLowerCase()) ? token : full))
  return `@narrator user feedback: ${sanitized}`
}

export interface PersistedSwarmState {
  readonly version: 1; readonly session_id: string; readonly workspace_dir: string; readonly title: string
  readonly coordinator_activated: boolean; readonly coordinator_model: string; readonly coordinator_model_display_name: string
  readonly coordinator_last_read_seq: number; readonly coordinator_last_post_seq?: number; readonly coordinator_last_post_time?: string
  readonly head: number; readonly overview: SwarmOverviewSnapshot | null
  readonly channels: readonly SwarmChannelRecord[]; readonly members: readonly SwarmMemberRecord[]
}

export interface LoadedSwarmSnapshot {
  readonly state: PersistedSwarmState; readonly messages: SwarmBoardMessage[]; readonly histories: Map<string, ChatMessage[]>
}

function sanitizeSegment(value: string): string {
  const cleaned = value.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 64)
  const hash = createHash('sha256').update(value, 'utf8').digest('hex').slice(0, 12)
  return cleaned ? `${cleaned}-${hash}` : hash
}

export function defaultSwarmStorageDirectory(workspaceDir: string, sessionId: string, homeDir = xerxesHome()): string {
  const workspaceKey = createHash('sha256').update(resolve(workspaceDir), 'utf8').digest('hex').slice(0, 16)
  return join(homeDir, 'swarms', workspaceKey, sanitizeSegment(sessionId))
}

export function resolvePersistedSwarmDirectory(workspaceDir: string, sessionId: string, homeDir = xerxesHome()): string {
  const primary = defaultSwarmStorageDirectory(workspaceDir, sessionId, homeDir)
  if (existsSync(join(primary, 'state.json'))) return primary
  const swarmsRoot = join(homeDir, 'swarms'), segment = sanitizeSegment(sessionId)
  try {
    for (const bucket of readdirSync(swarmsRoot, { withFileTypes: true })) {
      if (!bucket.isDirectory()) continue
      const candidateDir = join(swarmsRoot, bucket.name, segment), stateFile = join(candidateDir, 'state.json')
      if (!existsSync(stateFile)) continue
      try {
        const parsed: unknown = JSON.parse(readFileSync(stateFile, 'utf8'))
        if (isRecord(parsed) && parsed.version === 1 && parsed.session_id === sessionId) return candidateDir
      } catch { /* ignore unreadable candidates */ }
    }
  } catch { /* missing swarms root falls back to primary */ }
  return primary
}

export class SwarmBoardStore {
  readonly directory: string
  private readonly statePath: string
  private readonly messagesPath: string
  private readonly historiesDir: string
  private writeChain: Promise<void> = Promise.resolve()
  private pendingStateSlot: { state: PersistedSwarmState | undefined; promise: Promise<void> } | undefined

  constructor(directory: string) {
    this.directory = resolve(directory)
    this.statePath = join(this.directory, 'state.json')
    this.messagesPath = join(this.directory, 'messages.jsonl')
    this.historiesDir = join(this.directory, 'histories')
  }

  private enqueue<T>(operation: () => Promise<T>): Promise<T> {
    const next = this.writeChain.then(operation, operation)
    this.writeChain = next.then(() => undefined, () => undefined)
    return next
  }

  async flush(): Promise<void> { await this.writeChain }

  async load(defaults: {
    readonly sessionId: string; readonly workspaceDir: string; readonly coordinatorModel: string
    readonly coordinatorModelDisplayName: string; readonly nowIso: string; readonly includeInactiveHistories?: boolean
  }): Promise<LoadedSwarmSnapshot | undefined> {
    let rawStateText: string
    try { rawStateText = await readFile(this.statePath, 'utf8') }
    catch (error) { if (isMissingError(error)) return undefined; throw error }

    const parsedState: unknown = JSON.parse(rawStateText)
    if (!isRecord(parsedState) || parsedState.version !== 1) {
      throw new ValidationError('swarm.state', 'invalid or unsupported persisted swarm state version')
    }

    const messages: SwarmBoardMessage[] = []
    try {
      for (const line of (await readFile(this.messagesPath, 'utf8')).split('\n')) {
        const trimmed = line.trim()
        if (!trimmed) continue
        const msg = JSON.parse(trimmed) as SwarmBoardMessage
        if (typeof msg.seq === 'number' && typeof msg.agent === 'string' && typeof msg.text === 'string') {
          messages.push({
            seq: msg.seq, agent: msg.agent, channel: nonEmptyStr(msg.channel, MAIN_CHANNEL), text: msg.text,
            mentions: stringArray(msg.mentions), channel_mentions: stringArray(msg.channel_mentions),
            broadcast: Boolean(msg.broadcast), time: typeof msg.time === 'string' ? msg.time : defaults.nowIso,
            ...(msg.kind === undefined ? {} : { kind: msg.kind }),
          })
        }
      }
    } catch (error) { if (!isMissingError(error)) throw error }

    messages.sort((a, b) => a.seq - b.seq)
    const head = Math.max(typeof parsedState.head === 'number' ? parsedState.head : 0, messages.at(-1)?.seq ?? 0)

    const channels: SwarmChannelRecord[] = []
    let hasMain = false
    for (const item of Array.isArray(parsedState.channels) ? parsedState.channels : []) {
      if (!isRecord(item) || typeof item.name !== 'string') continue
      if (item.name === MAIN_CHANNEL) hasMain = true
      channels.push({
        name: item.name, topic: typeof item.topic === 'string' ? item.topic : '',
        created_by: typeof item.created_by === 'string' ? item.created_by : COORDINATOR_NAME,
        created_at: typeof item.created_at === 'string' ? item.created_at : defaults.nowIso,
        archived: Boolean(item.archived),
      })
    }
    if (!hasMain) channels.unshift(createMainChannel(defaults.nowIso))

    const members: SwarmMemberRecord[] = []
    const histories = new Map<string, ChatMessage[]>()
    for (const item of Array.isArray(parsedState.members) ? parsedState.members : []) {
      if (!isRecord(item) || typeof item.name !== 'string') continue
      const killed = Boolean(item.killed) || item.state === 'killed'
      const record: SwarmMemberRecord = {
        name: item.name,
        ...(typeof item.group === 'string' ? { group: item.group } : {}),
        role: item.role === 'narrator' || item.role === 'monitor' || item.role === 'coordinator' ? item.role : 'worker',
        ...(typeof item.added_by === 'string' ? { added_by: item.added_by } : {}),
        model: nonEmptyStr(item.model, defaults.coordinatorModel),
        model_display_name: nonEmptyStr(item.model_display_name, defaults.coordinatorModelDisplayName),
        workspace: item.workspace === 'share' || item.workspace === 'branch' ? item.workspace : 'inherit',
        workspace_path: nonEmptyStr(item.workspace_path, defaults.workspaceDir),
        ...(typeof item.workspace_handle_id === 'string' ? { workspace_handle_id: item.workspace_handle_id } : {}),
        ...(typeof item.workspace_base_head === 'string' ? { workspace_base_head: item.workspace_base_head } : {}),
        channels: Array.isArray(item.channels) ? stringArray(item.channels) : [MAIN_CHANNEL],
        state: killed ? 'killed' : 'stopped', killed,
        ...(typeof item.parked_since === 'number' ? { parked_since: item.parked_since } : {}),
        ...(typeof item.mentions_only === 'boolean' ? { mentions_only: item.mentions_only } : {}),
        last_read_seq: typeof item.last_read_seq === 'number' ? item.last_read_seq : 0,
        ...(typeof item.last_post_seq === 'number' ? { last_post_seq: item.last_post_seq } : {}),
        ...(typeof item.last_post_time === 'string' ? { last_post_time: item.last_post_time } : {}),
        ...(typeof item.error === 'string' ? { error: item.error } : {}),
      }
      members.push(record)
      if (defaults.includeInactiveHistories === true) {
        const decoded = await this.loadMemberHistory(record.name)
        if (decoded !== undefined) histories.set(record.name, decoded)
      }
    }

    const rawOv = parsedState.overview
    const overview: SwarmOverviewSnapshot | null = isRecord(rawOv) && typeof rawOv.markdown === 'string'
      ? {
          markdown: rawOv.markdown,
          ...(typeof rawOv.summary === 'string' ? { summary: rawOv.summary } : {}),
          ...(typeof rawOv.updated_at === 'string' ? { updated_at: rawOv.updated_at } : {}),
          ...(typeof rawOv.author === 'string' ? { author: rawOv.author } : {}),
        }
      : null

    let lastCoordSeq = typeof parsedState.coordinator_last_post_seq === 'number' ? parsedState.coordinator_last_post_seq : undefined
    let lastCoordTime = typeof parsedState.coordinator_last_post_time === 'string' ? parsedState.coordinator_last_post_time : undefined
    if (lastCoordSeq === undefined) {
      for (let i = messages.length - 1; i >= 0; i -= 1) {
        const c = messages[i]
        if (c?.agent === COORDINATOR_NAME) { lastCoordSeq = c.seq; lastCoordTime = c.time; break }
      }
    }

    return {
      state: {
        version: 1,
        session_id: typeof parsedState.session_id === 'string' ? parsedState.session_id : defaults.sessionId,
        workspace_dir: typeof parsedState.workspace_dir === 'string' ? parsedState.workspace_dir : defaults.workspaceDir,
        title: typeof parsedState.title === 'string' ? parsedState.title : '',
        coordinator_activated: Boolean(parsedState.coordinator_activated),
        coordinator_model: nonEmptyStr(parsedState.coordinator_model, defaults.coordinatorModel),
        coordinator_model_display_name: nonEmptyStr(parsedState.coordinator_model_display_name, defaults.coordinatorModelDisplayName),
        coordinator_last_read_seq: typeof parsedState.coordinator_last_read_seq === 'number' ? parsedState.coordinator_last_read_seq : 0,
        ...(lastCoordSeq === undefined ? {} : { coordinator_last_post_seq: lastCoordSeq }),
        ...(lastCoordTime === undefined ? {} : { coordinator_last_post_time: lastCoordTime }),
        head, overview, channels, members,
      },
      messages, histories,
    }
  }

  async loadMemberHistory(memberName: string): Promise<ChatMessage[] | undefined> {
    try { return parseHistory(await readFile(join(this.historiesDir, `${memberName}.json`), 'utf8')) }
    catch (error) { if (isMissingError(error)) return undefined; throw error }
  }

  loadMemberHistorySync(memberName: string): ChatMessage[] | undefined {
    try { return parseHistory(readFileSync(join(this.historiesDir, `${memberName}.json`), 'utf8')) }
    catch (error) { if (isMissingError(error)) return undefined; throw error }
  }

  async appendMessageAndSaveState(message: SwarmBoardMessage, state: PersistedSwarmState): Promise<void> {
    await this.appendMessagesAndSaveState([message], state)
  }

  async appendMessagesAndSaveState(messages: readonly SwarmBoardMessage[], state: PersistedSwarmState): Promise<void> {
    if (this.pendingStateSlot) { this.pendingStateSlot.state = undefined; this.pendingStateSlot = undefined }
    await this.enqueue(async () => {
      await mkdir(this.directory, { recursive: true, mode: 0o700 })
      if (messages.length > 0) {
        await appendFile(this.messagesPath, messages.map(m => `${JSON.stringify(m)}\n`).join(''), { encoding: 'utf8', mode: 0o600 })
      }
      await atomicWriteJson(this.statePath, state)
    })
  }

  async saveState(state: PersistedSwarmState): Promise<void> {
    if (this.pendingStateSlot) { this.pendingStateSlot.state = state; return this.pendingStateSlot.promise }
    const slot: { state: PersistedSwarmState | undefined; promise: Promise<void> } = { state, promise: Promise.resolve() }
    slot.promise = this.enqueue(async () => {
      const latest = slot.state
      slot.state = undefined
      if (this.pendingStateSlot === slot) this.pendingStateSlot = undefined
      if (!latest) return
      await mkdir(this.directory, { recursive: true, mode: 0o700 })
      await atomicWriteJson(this.statePath, latest)
    })
    this.pendingStateSlot = slot
    return slot.promise
  }

  async saveMemberHistory(memberName: string, messages: readonly ChatMessage[]): Promise<void> {
    await this.enqueue(async () => {
      await mkdir(this.historiesDir, { recursive: true, mode: 0o700 })
      await atomicWriteJson(join(this.historiesDir, `${memberName}.json`), messages)
    })
  }
}

async function atomicWriteJson(target: string, data: unknown): Promise<void> {
  const temp = `${target}.${crypto.randomUUID()}.tmp`
  await writeFile(temp, JSON.stringify(data), { encoding: 'utf8', mode: 0o600 })
  await rename(temp, target)
}
const parseHistory = (raw: string): ChatMessage[] | undefined => { const d: unknown = JSON.parse(raw); return Array.isArray(d) ? (d as ChatMessage[]) : undefined }
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isMissingError = (e: unknown): boolean => isRecord(e) && e.code === 'ENOENT'
const nonEmptyStr = (v: unknown, fallback: string): string => (typeof v === 'string' && v ? v : fallback)
const stringArray = (v: unknown): string[] => Array.isArray(v) ? v.filter((i): i is string => typeof i === 'string') : []
