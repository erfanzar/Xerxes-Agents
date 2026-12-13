// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Fragment, memo, useState, useSyncExternalStore, type ReactElement } from 'react'
import { isPlainObject, num as numOpt, trimStr } from '../../client/wireSchema.js'
import { parseArgs } from './blocks.js'
import { CopyButton } from './CopyButton.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { Icon } from './Icon.js'
import { store } from './store.js'
import type { SwarmMemberSnapshot } from './swarmState.js'
import type { ToolItem } from './types.js'
import { resolveSimurghRole, SimurghSprite, type SimurghSpriteRole, type SimurghSpriteState } from './XerxesSprites.js'

const EMPTY_ROSTER: readonly SwarmMemberSnapshot[] = []
const selectSwarmMembers = (): readonly SwarmMemberSnapshot[] => store.getSnapshot().swarm?.members ?? EMPTY_ROSTER
const SWARM_TOOL_NAMES = new Set(['swarm', 'post_message', 'read_board', 'swarm_wait', 'swarm_overview', 'postmessage', 'readboard', 'swarmwait', 'swarmoverview'])
const ALIASES: Readonly<Record<string, string>> = { postmessage: 'post_message', readboard: 'read_board', swarmwait: 'swarm_wait', swarmoverview: 'swarm_overview' }

function canonicalSwarmToolName(raw: string | undefined): string {
  const safe = typeof raw === 'string' ? raw : ''
  const tail = (safe.split(/[.:/]/).pop() ?? safe).trim().replace(/Tool$/i, '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[\s-]+/g, '_').toLowerCase()
  return ALIASES[tail] ?? tail
}

export const isSwarmToolName = (name: string | undefined): boolean => Boolean(name && SWARM_TOOL_NAMES.has(canonicalSwarmToolName(name)))

function parseJsonRecord(text: string | undefined): Record<string, unknown> | null {
  if (typeof text !== 'string' || !text.trim()) return null
  try { const p: unknown = JSON.parse(text); return isPlainObject(p) ? p : null } catch { return null }
}
const str = (v: unknown): string => trimStr(v) ?? ''
const num = (v: unknown): number | null => numOpt(v) ?? null
const clipLine = (text: string, max = 140): string => { const f = text.replace(/\s+/g, ' ').trim(); return !f ? '' : f.length > max ? `${f.slice(0, max - 1)}…` : f }
const workspaceBadgeOf = (m: string) => m === 'share' ? { label: 'share · worktree', tone: 'share' as const } : m === 'branch' ? { label: 'branch · clone', tone: 'branch' as const } : m === 'inherit' ? { label: 'inherit', tone: 'inherit' as const } : null
const compactModel = (raw: string): string => { const t = raw.trim(); if (!t) return ''; const tail = t.split('/').pop() ?? t; return tail.length > 32 ? `${tail.slice(0, 31)}…` : tail }
const plural = (n: number, w: string): string => `${n} ${w}${n === 1 ? '' : 's'}`

function renderSwarmSnippet(text: string, max = 180): ReactElement {
  const clipped = clipLine(text, max), parts: ReactElement[] = []
  let last = 0, key = 0
  for (const m of clipped.matchAll(/(@[a-zA-Z0-9][a-zA-Z0-9_-]*|\[done\]|#[a-zA-Z0-9_-]+)/g)) {
    const i = m.index ?? 0, tok = m[0]!
    if (i > last) parts.push(<Fragment key={key++}>{clipped.slice(last, i)}</Fragment>)
    if (tok.startsWith('@')) parts.push(<span key={key++} className="swarm-tool__mention" data-all={tok.toLowerCase() === '@all' || undefined}>{tok}</span>)
    else if (tok.toLowerCase() === '[done]') parts.push(<span key={key++} className="swarm-tool__done-tag">[done]</span>)
    else if (/^#\d+$/.test(tok)) parts.push(<span key={key++} className="swarm-tool__seq-ref">{tok}</span>)
    else parts.push(<span key={key++} className="swarm-tool__channel-ref">{tok}</span>)
    last = i + tok.length
  }
  if (last < clipped.length) parts.push(<Fragment key={key++}>{clipped.slice(last)}</Fragment>)
  return <>{parts}</>
}

export interface ParsedAddedMember {
  readonly name: string; readonly role?: string; readonly model?: string; readonly workspace?: string; readonly conversationId?: string
}

export function extractAddedMembers(
  args: Record<string, unknown>, res: Record<string, unknown> | null, rosterMembers: readonly SwarmMemberSnapshot[] = EMPTY_ROSTER,
): {
  readonly members: readonly ParsedAddedMember[]; readonly count: number; readonly displayTarget: string; readonly primaryName: string
  readonly primaryRole?: string; readonly model: string; readonly workspace: string; readonly brief: string; readonly fork: string; readonly briefSeq: number | null
} {
  const rosterByName = new Map(rosterMembers.map(m => [m.name, m] as const)), members: ParsedAddedMember[] = []
  const pushRec = (rec: Record<string, unknown>): void => {
    const name = str(rec.name)
    if (!name) return
    const r = rosterByName.get(name)
    const role = str(rec.role) || r?.role || undefined
    const model = str(rec.model_display_name) || str(rec.model) || r?.model_display_name || r?.model || undefined
    const workspace = str(rec.workspace) || str(rec.workspace_mode) || r?.workspace || undefined
    const conversationId = str(rec.conversation_id) || r?.conversation_id || undefined
    members.push({ name, ...(role ? { role } : {}), ...(model ? { model } : {}), ...(workspace ? { workspace } : {}), ...(conversationId ? { conversationId } : {}) })
  }
  if (Array.isArray(res?.added)) for (const e of res.added) if (isPlainObject(e)) pushRec(e)
  if (!members.length && res && str(res.status).toLowerCase() !== 'error') pushRec(isPlainObject(res.member) ? res.member : res)

  const baseName = str(args.name)
  const tasks = Array.isArray(args.tasks) ? args.tasks.filter((t): t is string => typeof t === 'string' && t.trim().length > 0) : []
  const nArg = num(args.n), expected = tasks.length || (nArg && Number.isSafeInteger(nArg) && nArg > 1 ? nArg : 1)
  if (!members.length && baseName && rosterMembers.length) {
    const matched = expected > 1
      ? rosterMembers.filter(m => m.name === baseName || m.name.startsWith(`${baseName}-`) || m.group === baseName)
      : rosterByName.has(baseName) ? [rosterByName.get(baseName)!] : []
    for (const r of matched) {
      const model = r.model_display_name || r.model || undefined
      members.push({ name: r.name, role: r.role, ...(model ? { model } : {}), ...(r.workspace ? { workspace: r.workspace } : {}), ...(r.conversation_id ? { conversationId: r.conversation_id } : {}) })
    }
  }
  const displayTarget = members.length > 1 ? (baseName ? `${baseName}-1..${members.length}` : `${members.length} workers`)
    : members.length === 1 ? members[0]!.name : expected > 1 && baseName ? `${baseName}-1..${expected}` : baseName || 'worker'
  const primaryName = members[0]?.name ?? baseName ?? 'worker', pRoster = rosterByName.get(primaryName)
  const primaryRole = members[0]?.role ?? pRoster?.role
  const briefSeqs = Array.isArray(res?.brief_seqs) ? res.brief_seqs.filter((s): s is number => typeof s === 'number') : []
  return {
    members, count: members.length || expected, displayTarget, primaryName, ...(primaryRole ? { primaryRole } : {}),
    model: members[0]?.model || str(args.model) || pRoster?.model_display_name || pRoster?.model || '',
    workspace: members[0]?.workspace || str(args.workspace) || pRoster?.workspace || '',
    brief: str(args.brief) || tasks[0] || '', fork: str(args.fork), briefSeq: briefSeqs[0] ?? num(res?.brief_seq),
  }
}

export interface SwarmSpawnSummary {
  readonly id: string; readonly displayTarget: string; readonly role: SimurghSpriteRole; readonly model: string
  readonly workspace: string; readonly briefPreview: string; readonly count: number; readonly state: ToolItem['state']; readonly failed: boolean
}

export function swarmSpawnSummaryOf(item: ToolItem, failed = item.state === 'failed', rosterMembers: readonly SwarmMemberSnapshot[] = selectSwarmMembers()): SwarmSpawnSummary | null {
  if (canonicalSwarmToolName(item.name) !== 'swarm') return null
  const args = parseArgs(item.input)
  if (str(args.action).toLowerCase() !== 'add') return null
  const info = extractAddedMembers(args, parseJsonRecord(item.output), rosterMembers)
  return { id: item.id, displayTarget: info.displayTarget, role: resolveSimurghRole(info.primaryName, info.primaryRole), model: compactModel(info.model), workspace: info.workspace, briefPreview: clipLine(info.brief, 110), count: info.count, state: item.state, failed }
}

export function swarmPreviewOf(item: ToolItem, rosterMembers: readonly SwarmMemberSnapshot[] = selectSwarmMembers()): { readonly verb: string; readonly target: string } {
  const tool = canonicalSwarmToolName(item.name), args = parseArgs(item.input), res = parseJsonRecord(item.output)
  if (tool === 'swarm') {
    const a = str(args.action).toLowerCase()
    if (a === 'add') return { verb: item.state === 'working' ? 'Spawning' : 'Spawned', target: extractAddedMembers(args, res, rosterMembers).displayTarget }
    if (a === 'model') { const n = str(res?.name) || str(args.name) || 'coordinator', m = compactModel(str(res?.model_display_name) || str(res?.model) || str(args.model)); return { verb: 'Switched', target: m ? `@${n} → ${m}` : `@${n}` } }
    if (a === 'kill') return { verb: 'Retired', target: `@${str(args.name) || (Array.isArray(res?.killed) && typeof res.killed[0] === 'string' ? res.killed[0] : 'worker')}` }
    if (a === 'title') { const t = str(res?.title) || str(args.title); return { verb: 'Named Immortals', target: t ? `"${t}"` : 'Immortals' } }
    if (a === 'status') return { verb: 'Immortals', target: 'Checked roster' }
    if (a === 'models') return { verb: 'Immortals', target: 'Listed models' }
    if (a === 'channel') return { verb: 'Immortals', target: str(args.channel) ? `#${str(args.channel)}` : 'Channels' }
    return { verb: 'Immortals', target: a || 'action' }
  }
  if (tool === 'post_message') return { verb: 'Posted', target: clipLine(str(args.text) || str(isPlainObject(res?.message) ? res.message.text : ''), 64) || 'board message' }
  if (tool === 'read_board') return args.status === true ? { verb: 'Immortals', target: 'Roster status' } : { verb: 'Read board', target: num(args.since) !== null ? `after #${num(args.since)}` : 'latest messages' }
  if (tool === 'swarm_wait') return num(res?.wake_seq) !== null ? { verb: 'Woken', target: `by #${num(res?.wake_seq)}` } : { verb: 'Waiting', target: num(args.since) !== null ? `board after #${num(args.since)}` : 'on board' }
  if (tool === 'swarm_overview') return { verb: 'Overview', target: clipLine(str(args.summary) || 'Updated live overview', 64) }
  return { verb: 'Immortals', target: item.arg || item.name }
}

export function ImmortalsBoardLink(): ReactElement {
  const navigate = useDesktopNavigation()
  return (
    <button type="button" className="immortals-board-link" aria-label="Open Immortals Board" title="Open Immortals Board"
      onClick={() => { store.openSwarmBoard(); navigate('swarm') }}>
      <Icon name="tree" size={15} /><span>View board</span>
    </button>
  )
}

export function immortalsUpdate(text: string) {
  const m = /^Immortals · (?:#(\d+)|worker error) from (@[^\s]+)$/.exec(text)
  return m ? { author: m[2]!, sequence: m[1] } : null
}

export function ImmortalsUpdates({ updates }: { updates: readonly NonNullable<ReturnType<typeof immortalsUpdate>>[] }): ReactElement {
  const errors = updates.filter(u => !u.sequence).length
  const rows = updates.map(({ author, sequence }, i) => (
    <div key={i} className="immortals-update" data-failed={!sequence || undefined}>
      <Icon name={sequence ? 'chat' : 'warning'} size={14} />
      <strong title={author}>{author}</strong>
      <span>{sequence ? `posted #${sequence}` : 'reported an error'}</span>
    </div>
  ))
  return (
    <div className="immortals-updates">
      {updates.length === 1 ? rows : (
        <details>
          <summary><Icon name="chevron" size={12} />{updates.length} board updates{errors > 0 && <span className="immortals-updates__errors">{errors} failed</span>}</summary>
          {rows}
        </details>
      )}
      <ImmortalsBoardLink />
    </div>
  )
}

const Pill = ({ cls = '', dataWs, children }: { cls?: string; dataWs?: string; children: React.ReactNode }): ReactElement => (
  <span className={`swarm-tool__pill${cls ? ` swarm-tool__pill--${cls}` : ''}`} data-ws={dataWs}>{children}</span>
)

export const SwarmToolCard = memo(function SwarmToolCard({
  item, failed: failedProp, defaultExpanded = false, inTimeline = false, swarmMembers,
}: {
  readonly item: ToolItem; readonly failed?: boolean; readonly defaultExpanded?: boolean; readonly inTimeline?: boolean; readonly swarmMembers?: readonly SwarmMemberSnapshot[]
}): ReactElement {
  const liveRoster = useSyncExternalStore(store.subscribe, selectSwarmMembers, selectSwarmMembers)
  const roster = swarmMembers ?? liveRoster
  const [detailsOpen, setDetailsOpen] = useState(defaultExpanded)
  const failed = failedProp ?? item.state === 'failed', tool = canonicalSwarmToolName(item.name)
  const args = parseArgs(item.input), res = parseJsonRecord(item.output), working = item.state === 'working'
  const spriteState: SimurghSpriteState = failed ? 'error' : working ? 'working' : 'waiting'
  const dur = item.dur && item.dur !== '0.0s' ? item.dur : ''
  const errorText = failed ? clipLine((item.error || item.output).replace(/^Tool execution failed:\s*/i, ''), 220) : ''

  let iconNode: ReactElement = <Icon name="tree" size={14} />, titleNode: ReactElement = <span className="swarm-tool__title">Immortals action</span>
  const pills: ReactElement[] = []
  let snippetNode: ReactElement | null = null, showOpenSwarm = false, detailBody: ReactElement | null = null, cardVariant = tool

  if (tool === 'swarm') {
    const action = str(args.action).toLowerCase()
    cardVariant = `swarm-${action || 'action'}`
    if (action === 'add') {
      const info = extractAddedMembers(args, res, roster)
      iconNode = <SimurghSprite role={resolveSimurghRole(info.primaryName, info.primaryRole)} state={spriteState} size={20} animate={working} title={info.primaryName} />
      titleNode = <span className="swarm-tool__title"><strong className="swarm-tool__entity" title={info.displayTarget}>{info.displayTarget}</strong>{!failed && <span className="swarm-tool__result">{working ? 'Starting' : 'Started'}</span>}</span>
      if (info.model) pills.push(<Pill key="m" cls="model">{compactModel(info.model)}</Pill>)
      const ws = workspaceBadgeOf(info.workspace)
      if (ws && ws.tone !== 'inherit') pills.push(<Pill key="ws" cls="ws" dataWs={ws.tone}>{ws.label}</Pill>)
      if (info.fork) pills.push(<Pill key="fk">fork @{info.fork}</Pill>)
      if (info.briefSeq !== null) pills.push(<Pill key="sq" cls="seq">#{info.briefSeq}</Pill>)
      showOpenSwarm = true
      detailBody = <>
        {info.members.length > 1 && (
          <div className="swarm-tool__roster">
            {info.members.map(m => (
              <div key={m.name} className="swarm-tool__roster-row">
                <SimurghSprite role={resolveSimurghRole(m.name, m.role)} state={spriteState} size={14} animate={false} />
                <span className="swarm-tool__mention">@{m.name}</span>
                {m.model && <Pill cls="model">{compactModel(m.model)}</Pill>}
                {m.workspace && m.workspace !== 'inherit' && <Pill>{m.workspace}</Pill>}
              </div>
            ))}
          </div>
        )}
        {info.brief && <div className="swarm-tool__assignment">{info.brief}</div>}
      </>
    } else if (action === 'model') {
      const target = str(res?.name) || str(args.name) || 'coordinator', rm = roster.find(m => m.name === target)
      const next = compactModel(str(res?.model_display_name) || str(res?.model) || str(args.model) || rm?.model_display_name || rm?.model || 'default')
      const prev = compactModel(str(res?.previous_model)), reason = str(res?.reason) || str(args.reason)
      iconNode = <SimurghSprite role={resolveSimurghRole(target)} state={spriteState} size={18} animate={working} title={target} />
      titleNode = <span className="swarm-tool__title">Switched <span className="swarm-tool__mention">@{target}</span> → <strong className="swarm-tool__entity">{next}</strong></span>
      if (prev && prev !== next) pills.push(<Pill key="p">from {prev}</Pill>)
      if (res?.resumed === true) pills.push(<Pill key="r" cls="ok">resumed</Pill>)
      if (reason) snippetNode = <p className="swarm-tool__snippet">{clipLine(reason, 160)}</p>
      showOpenSwarm = true
    } else if (action === 'kill') {
      const kl = Array.isArray(res?.killed) ? res.killed.filter((k): k is string => typeof k === 'string') : []
      const names = kl.length ? kl : [str(args.name) || 'worker']
      iconNode = <SimurghSprite role={resolveSimurghRole(names[0]!)} state="killed" size={18} animate={false} title={names[0]!} />
      titleNode = <span className="swarm-tool__title">Retired {names.map((n, i) => <Fragment key={n}>{i > 0 ? ', ' : ''}<span className="swarm-tool__mention swarm-tool__mention--muted">@{n}</span></Fragment>)}</span>
      pills.push(<Pill key="ret" cls="muted">retired</Pill>)
    } else if (action === 'title') {
      const title = str(res?.title) || str(args.title) || 'Untitled Immortals'
      iconNode = <SimurghSprite role="coordinator" state={spriteState} size={18} animate={working} />
      titleNode = <span className="swarm-tool__title">Named Immortals &ldquo;<strong className="swarm-tool__entity">{title}</strong>&rdquo;</span>
      showOpenSwarm = true
    } else if (action === 'status') {
      const members = Array.isArray(res?.members) ? res.members : []
      const wk = members.filter(m => isPlainObject(m) && m.state === 'working').length, head = num(res?.head)
      iconNode = <Icon name="agents" size={14} />
      titleNode = <span className="swarm-tool__title">Checked roster{members.length ? ` · ${plural(members.length, 'member')}` : ''}</span>
      if (wk > 0) pills.push(<Pill key="wk" cls="working">{wk} working</Pill>)
      if (head !== null) pills.push(<Pill key="hd" cls="seq">#{head}</Pill>)
      showOpenSwarm = true
      if (members.length) {
        detailBody = <div className="swarm-tool__roster">
          {members.slice(0, 20).map((e, i) => {
            if (!isPlainObject(e)) return null
            const mn = str(e.name) || `member-${i + 1}`, ms = str(e.state) || 'waiting', mm = compactModel(str(e.model_display_name) || str(e.model))
            return <div key={mn} className="swarm-tool__roster-row">
              <SimurghSprite role={resolveSimurghRole(mn, str(e.role) || undefined)} state={ms === 'working' ? 'working' : ms === 'killed' ? 'killed' : 'waiting'} size={14} animate={false} />
              <span className="swarm-tool__mention">@{mn}</span><Pill>{ms}</Pill>{mm && <Pill cls="model">{mm}</Pill>}
            </div>
          })}
        </div>
      }
    } else if (action === 'models') {
      const models = Array.isArray(res?.models) ? res.models : []
      iconNode = <Icon name="spark" size={14} />
      titleNode = <span className="swarm-tool__title">{working ? 'Listing models' : `Listed ${plural(models.length, 'model')}`}</span>
      if (args.all === true) pills.push(<Pill key="all">all models</Pill>)
    } else if (action === 'channel') {
      const op = str(args.op) || str(res?.status) || 'list', chObj = isPlainObject(res?.channel) ? res.channel : null
      const ch = str(args.channel) || str(chObj?.name) || str(res?.channel), list = Array.isArray(res?.channels) ? res.channels : null
      iconNode = <Icon name="chat" size={14} />
      titleNode = <span className="swarm-tool__title">{ch ? <>Channel <span className="swarm-tool__channel-ref">#{ch}</span></> : list ? `Listed ${plural(list.length, 'channel')}` : 'Immortals channels'}</span>
      if (op && ch) pills.push(<Pill key="op">{op}</Pill>)
      const topic = str(args.topic) || str(chObj?.topic)
      if (topic) snippetNode = <p className="swarm-tool__snippet">{clipLine(topic, 140)}</p>
      showOpenSwarm = true
    } else {
      titleNode = <span className="swarm-tool__title">Immortals {action || 'action'}</span>; showOpenSwarm = true
    }
  } else if (tool === 'post_message') {
    const msg = isPlainObject(res?.message) ? res.message : null, text = str(args.text) || str(msg?.text)
    const seq = num(res?.seq) ?? num(msg?.seq), ch = str(args.channel) || str(res?.channel) || str(msg?.channel)
    const woken = Array.isArray(res?.woken) ? res.woken.filter((w): w is string => typeof w === 'string') : []
    iconNode = <Icon name="send" size={14} />
    titleNode = <span className="swarm-tool__title">{working ? 'Posting message' : 'Posted message'}</span>
    if (seq !== null) pills.push(<Pill key="sq" cls="seq">#{seq}</Pill>)
    if (ch && ch !== 'main') pills.push(<Pill key="ch" cls="channel">#{ch}</Pill>)
    if (woken.length) pills.push(<Pill key="wk" cls="working">woke {woken.map(w => `@${w}`).join(', ')}</Pill>)
    if (text) { snippetNode = <p className="swarm-tool__snippet">{renderSwarmSnippet(text, 200)}</p>; detailBody = <div className="swarm-tool__fulltext"><strong>Message</strong><pre>{text}</pre></div> }
    showOpenSwarm = true
  } else if (tool === 'read_board') {
    const isRoster = args.status === true || (Array.isArray(res?.members) && !Array.isArray(res?.messages))
    const head = num(res?.head), since = num(args.since), seqs = Array.isArray(args.seqs) ? args.seqs.filter((s): s is number => typeof s === 'number') : []
    iconNode = <Icon name={isRoster ? 'agents' : 'book'} size={14} />
    if (isRoster) {
      const members = Array.isArray(res?.members) ? res.members : []
      titleNode = <span className="swarm-tool__title">Roster status{members.length ? ` · ${plural(members.length, 'member')}` : ''}</span>
      if (head !== null) pills.push(<Pill key="hd" cls="seq">#{head}</Pill>)
    } else {
      const msgs = Array.isArray(res?.messages) ? res.messages : null
      titleNode = <span className="swarm-tool__title">Read board</span>
      if (seqs.length) pills.push(<Pill key="sq" cls="seq">{seqs.map(s => `#${s}`).join(', ')}</Pill>)
      else if (since !== null && head !== null) pills.push(<Pill key="rg" cls="seq">#{since} → #{head}</Pill>)
      else if (since !== null) pills.push(<Pill key="sn" cls="seq">after #{since}</Pill>)
      else if (head !== null) pills.push(<Pill key="hd" cls="seq">#{head}</Pill>)
      if (msgs !== null) {
        pills.push(<Pill key="cnt">{plural(msgs.length, 'message')}</Pill>)
        if (msgs.length) detailBody = <div className="swarm-tool__messages">
          {msgs.slice(0, 15).map((e, i) => isPlainObject(e) ? (
            <div key={num(e.seq) ?? i} className="swarm-tool__msg-row">
              {num(e.seq) !== null && <span className="swarm-tool__seq-ref">#{num(e.seq)}</span>}
              <span className="swarm-tool__mention">@{str(e.agent) || 'member'}</span>
              <span className="swarm-tool__msg-text">{renderSwarmSnippet(str(e.text), 160)}</span>
            </div>
          ) : null)}
        </div>
      }
    }
  } else if (tool === 'swarm_wait') {
    const status = str(res?.status), since = num(args.since) ?? num(res?.since), wakeSeq = num(res?.wake_seq), wakeMsg = str(res?.message)
    const sleeping = working || status === 'parked' || (!status && !failed && wakeSeq === null)
    iconNode = <Icon name={sleeping ? 'hourglass' : 'spark'} size={14} />
    if (status === 'woken' || wakeSeq !== null) {
      titleNode = <span className="swarm-tool__title">Woken by <span className="swarm-tool__seq-ref">#{wakeSeq ?? num(res?.head) ?? '?'}</span></span>
      pills.push(<Pill key="w" cls="ok">resumed</Pill>)
      if (wakeMsg) snippetNode = <p className="swarm-tool__snippet">{renderSwarmSnippet(wakeMsg, 160)}</p>
    } else if (status === 'interrupted_by_steer') {
      titleNode = <span className="swarm-tool__title">Redirected by you</span>
      if (wakeMsg) snippetNode = <p className="swarm-tool__snippet">{clipLine(wakeMsg, 160)}</p>
    } else if (status === 'worker_error') {
      const w = str(isPlainObject(res?.worker_error) ? res.worker_error.member_name : '') || 'worker'
      titleNode = <span className="swarm-tool__title">Woken by error from <span className="swarm-tool__mention">@{w}</span></span>
      if (wakeMsg) snippetNode = <p className="swarm-tool__snippet">{clipLine(wakeMsg, 160)}</p>
    } else {
      titleNode = <span className="swarm-tool__title">Waiting for board activity{since !== null ? <> after <span className="swarm-tool__seq-ref">#{since}</span></> : ''}</span>
      pills.push(<Pill key="sl" cls="sleep">{working ? 'listening' : 'parked'}</Pill>)
      if (args.mentions_only === false) pills.push(<Pill key="any">any message</Pill>)
    }
  } else if (tool === 'swarm_overview') {
    const ov = isPlainObject(res?.overview) ? res.overview : null, summary = str(args.summary) || str(ov?.summary), md = str(args.markdown) || str(ov?.markdown)
    const fb = md.split('\n').map(l => l.replace(/^#+\s*/, '').trim()).find(Boolean) ?? ''
    iconNode = <Icon name="plan" size={14} />
    titleNode = <span className="swarm-tool__title">{working ? 'Updating live overview' : 'Updated live overview'}</span>
    if (summary || fb) snippetNode = <p className="swarm-tool__snippet">{clipLine(summary || fb, 160)}</p>
    showOpenSwarm = true
    if (md) detailBody = <div className="swarm-tool__fulltext"><strong>Overview</strong><pre>{md}</pre></div>
  }

  const worker = cardVariant === 'swarm-add'
  return (
    <div className="swarm-tool" data-variant={cardVariant} data-state={failed ? 'failed' : item.state} data-expanded={detailsOpen || undefined}>
      <div className="swarm-tool__head">
        <span className="swarm-tool__icon" aria-hidden="true">{iconNode}</span>
        <div className="swarm-tool__headline">{titleNode}{!worker && pills.length > 0 && <span className="swarm-tool__pills">{pills}</span>}</div>
        <div className="swarm-tool__controls">
          {dur && <span className="swarm-tool__dur">{dur}</span>}
          {failed && <Pill cls="failed">Failed</Pill>}
          {showOpenSwarm && !inTimeline && <ImmortalsBoardLink />}
          <button type="button" className="swarm-tool__toggle" aria-expanded={detailsOpen}
            aria-label={`${detailsOpen ? 'Hide' : 'Show'} Immortals tool details${worker && str(args.name) ? ' for ' + str(args.name) : ''}`}
            onClick={() => setDetailsOpen(v => !v)}>
            <Icon name="chevron" size={11} />
          </button>
        </div>
      </div>
      {snippetNode}
      {errorText && <p className="swarm-tool__error">{errorText}</p>}
      {detailsOpen && (
        <div className="swarm-tool__details">
          {worker && pills.length > 0 && <div className="swarm-tool__pills">{pills}</div>}
          {detailBody}
          <div className="swarm-tool__actions">
            {item.input && <CopyButton text={item.input} label="Copy input" />}
            {item.output && <CopyButton text={item.output} label="Copy result" />}
          </div>
          <details className="swarm-tool__raw">
            <summary>Raw JSON</summary>
            <code>{item.name} · {item.id}</code>
            <strong>Input</strong><pre>{item.input || '(no arguments)'}</pre>
            <strong>Result</strong><pre>{item.output || '(no result)'}</pre>
          </details>
        </div>
      )}
    </div>
  )
})
