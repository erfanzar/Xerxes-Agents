// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type KeyboardEvent, type MouseEvent, type ReactElement, type ReactNode } from 'react'

import { externalUrlOf, fileUrlPath } from '../chatMediaShared.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { store, type Snapshot } from './store.js'
import { isSwarmSidecarHref } from './swarmState.js'
import type { XerxesBridge } from './types.js'

export type LinkTarget =
  | { readonly kind: 'external'; readonly url: string }
  | { readonly kind: 'file'; readonly path: string }
  | { readonly kind: 'swarm' }
  | { readonly kind: 'conversation'; readonly conversationId: string }
  | { readonly kind: 'inert' }

export type ConversationResolution =
  | { readonly kind: 'swarm_member'; readonly memberName: string }
  | { readonly kind: 'subagent'; readonly agentId: string }
  | { readonly kind: 'swarm_board' }

const INERT: LinkTarget = { kind: 'inert' }
const SCHEME = /^[a-z][a-z0-9+.-]*:/i
const WINDOWS_DRIVE = /^[a-z]:[\\/]/i
const CTRL_RE = /[\x00-\x1f\x7f]/
const CONVERSATION_HREF_RE = /^conversation:\/\/([a-zA-Z0-9][a-zA-Z0-9_:-]{1,127})(?:\/?(?:[?#].*)?)?$/i
const AUTOLINK_RE = /(\b(?:https?:\/\/|mailto:|conversation:\/\/)[^\s<>"'`]+)|((?:^|[\s([{"'])\/(?:swarm|immortals)\s+(?:board|ui)\b)/gi

export const SWARM_BOARD_SENTENCE_RE =
  /\bRun\s+`?\/(?:swarm|immortals)\s+(?:board|ui)`?(?:\s*\([^)\n]*(?:alt\+s|⌥s)[^)\n]*\))?\s+to\s+open\s+the\s+(?:live\s+)?board\.?/gi

export function isSwarmBoardCommand(raw: string): boolean {
  return /^\/(?:swarm|immortals)\s+(?:board|ui)$/i.test(raw.trim())
}

export function resolveConversationTarget(conversationId: string, snap: Pick<Snapshot, 'swarm' | 'fleet' | 'blocks'>): ConversationResolution {
  const needle = conversationId.trim().toLowerCase()
  if (needle) {
    const member = snap.swarm?.members.find(m => m.conversation_id?.trim().toLowerCase() === needle || m.name.trim().toLowerCase() === needle)
    if (member) return { kind: 'swarm_member', memberName: member.name }
    const fleet = snap.fleet.find(r => r.id.trim().toLowerCase() === needle || r.key.trim().toLowerCase() === needle || r.agentDetails?.requestKey?.trim().toLowerCase() === needle)
    if (fleet) return { kind: 'subagent', agentId: fleet.id }
    for (const block of snap.blocks) {
      if (block.kind !== 'agents') continue
      const agent = block.members.find(m => m.runtimeId?.trim().toLowerCase() === needle || m.key.trim().toLowerCase() === needle)
      if (agent) return { kind: 'subagent', agentId: agent.runtimeId || agent.key }
    }
  }
  return { kind: 'swarm_board' }
}

function fileTarget(raw: string): LinkTarget {
  let path = raw.replace(/#L\d+(?:-L?\d+)?$/, '').replace(/:\d+(?::\d+)?$/, '')
  try { path = decodeURIComponent(path) } catch { /* literal % stays */ }
  return path && !CTRL_RE.test(path) ? { kind: 'file', path } : INERT
}

export function linkTargetOf(href: string): LinkTarget {
  const v = href.trim()
  if (!v || v.length > 4096 || CTRL_RE.test(v) || v[0] === '#' || v[0] === '?' || v.startsWith('//')) return INERT
  if (/^(?:https?|mailto):/i.test(v)) { const url = externalUrlOf(v); return url ? { kind: 'external', url } : INERT }
  if (/^file:/i.test(v)) { const path = fileUrlPath(v); return path ? fileTarget(path) : INERT }
  if (isSwarmSidecarHref(v)) return { kind: 'swarm' }
  const conv = CONVERSATION_HREF_RE.exec(v)
  if (conv?.[1]) return { kind: 'conversation', conversationId: conv[1] }
  return SCHEME.test(v) && !WINDOWS_DRIVE.test(v) ? INERT : fileTarget(v)
}

export async function openExternalLink(
  url: string,
  bridge: Pick<XerxesBridge, 'openExternal'> | undefined = typeof window === 'undefined' ? undefined : window.xerxes,
): Promise<void> {
  const clean = externalUrlOf(url)
  if (!clean) throw new Error('Only http, https and mailto links open outside the app')
  if (bridge?.openExternal) {
    if (await bridge.openExternal(clean) === false) throw new Error('The system could not open the link')
    return
  }
  if (typeof window !== 'undefined' && typeof window.open === 'function') { window.open(clean, '_blank', 'noopener,noreferrer'); return }
  throw new Error('This app cannot open links')
}

export interface SwarmChatLinkDomProps {
  readonly className: string
  readonly role: string
  readonly tabIndex: number
  readonly title: string
  readonly onClick: (event: MouseEvent) => void
  readonly onKeyDown: (event: KeyboardEvent) => void
}

function actionLinkHandlers(open: () => void, allowSpace = true) {
  return {
    onClick: (e: MouseEvent) => { e.preventDefault(); e.stopPropagation(); open() },
    onKeyDown: (e: KeyboardEvent) => { if (e.key === 'Enter' || (allowSpace && e.key === ' ')) { e.preventDefault(); e.stopPropagation(); open() } },
  }
}

export function SwarmChatLink({
  label, cta = null, className, navigate, onOpenBoard = () => store.openSwarmBoard(),
}: {
  readonly label?: ReactNode; readonly cta?: string | null; readonly className?: string
  readonly navigate: (panel: 'swarm') => void; readonly onOpenBoard?: () => void
}): ReactElement<SwarmChatLinkDomProps> {
  const cls = className ? `md__link ${className}` : 'md__link'
  const displayLabel: ReactNode = label === undefined || label === null || label === ''
    || (typeof label === 'string' && (!label.trim() || isSwarmSidecarHref(label))) ? 'View board' : label
  const showCta = cta !== null && cta !== '' && !(typeof displayLabel === 'string' && displayLabel.trim().endsWith('→'))
  return (
    <a className={`${cls} md__link--swarm`} role="button" tabIndex={0} title="Open the Immortals Board" {...actionLinkHandlers(() => { onOpenBoard(); navigate('swarm') })}>
      <Icon name="tree" size={13} />
      <span className="md__link-swarm-label">{displayLabel}</span>
      {showCta && <span className="md__link-swarm-cta" aria-hidden="true">{cta}</span>}
    </a>
  )
}

export function ConversationChatLink({
  conversationId, label, className, navigate,
  getSnapshot = () => store.getSnapshot(),
  onOpenSwarmMember = (name: string) => store.openSwarmBoard(name),
  onOpenConversation = (id: string) => { void store.openSwarmConversation(id) },
}: {
  readonly conversationId: string; readonly label?: ReactNode; readonly className?: string
  readonly navigate: (panel: 'swarm' | 'activity', filePath?: string) => void
  readonly getSnapshot?: () => Pick<Snapshot, 'swarm' | 'fleet' | 'blocks'>
  readonly onOpenSwarmMember?: (memberName: string) => void
  readonly onOpenConversation?: (conversationId: string) => void
}): ReactElement<SwarmChatLinkDomProps> {
  const cls = className ? `md__link ${className}` : 'md__link'
  const displayLabel: ReactNode = label === undefined || label === null || label === ''
    || (typeof label === 'string' && (!label.trim() || CONVERSATION_HREF_RE.test(label.trim())))
    ? `Conversation ${conversationId.slice(0, 8)}` : label
  const open = (): void => {
    const res = resolveConversationTarget(conversationId, getSnapshot())
    if (res.kind === 'swarm_member') { onOpenSwarmMember(res.memberName); navigate('swarm'); return }
    if (res.kind === 'subagent') { navigate('activity', res.agentId); return }
    onOpenConversation(conversationId); navigate('swarm')
  }
  return (
    <a className={`${cls} md__link--swarm md__link--conversation`} role="button" tabIndex={0} title={`Inspect conversation ${conversationId}`} {...actionLinkHandlers(open)}>
      <Icon name="agents" size={13} />
      <span className="md__link-swarm-label">{displayLabel}</span>
      <span className="md__link-swarm-cta" aria-hidden="true">Inspect →</span>
    </a>
  )
}

export function ChatLink({ label, href, className }: { label: ReactNode; href: string; className?: string }): ReactElement {
  const navigate = useDesktopNavigation()
  const [failure, setFailure] = useState('')
  const target = linkTargetOf(href)
  const cls = className ? `md__link ${className}` : 'md__link'
  if (target.kind === 'external') {
    const open = (): void => { setFailure(''); openExternalLink(target.url).catch(err => setFailure(desktopError(err) || 'could not open the link')) }
    return <>
      <a className={cls} href={href} title={href} rel="noreferrer noopener" data-failed={failure ? '' : undefined}
        onClick={(e: MouseEvent) => { e.preventDefault(); e.stopPropagation(); open() }}
        onAuxClick={(e: MouseEvent) => { e.preventDefault(); e.stopPropagation(); if (e.button === 1) open() }}
      >{label}</a>
      {failure && <span className="md__link-error" role="status"> (could not open: {failure})</span>}
    </>
  }
  if (target.kind === 'file') return <a className={`${cls} md__link--file`} role="link" tabIndex={0} title={href} {...actionLinkHandlers(() => navigate('files', target.path), false)}>{label}</a>
  if (target.kind === 'swarm') return <SwarmChatLink label={label} {...(className ? { className } : {})} navigate={navigate} />
  if (target.kind === 'conversation') return <ConversationChatLink conversationId={target.conversationId} label={label} {...(className ? { className } : {})} navigate={navigate} />
  return <span className="md__link md__link--inert" title={href}>{label}</span>
}

function countChar(text: string, code: number): number {
  let n = 0
  for (let i = 0; i < text.length; i += 1) if (text.charCodeAt(i) === code) n += 1
  return n
}

function trimBareUrl(raw: string): string {
  let end = raw.length
  while (end > 0) {
    const ch = raw[end - 1]!
    if ('.,;:!?\'"*_'.includes(ch)) { end -= 1; continue }
    if (ch === ')' && countChar(raw.slice(0, end), 40) < countChar(raw.slice(0, end), 41)) { end -= 1; continue }
    if (ch === ']' && countChar(raw.slice(0, end), 91) < countChar(raw.slice(0, end), 93)) { end -= 1; continue }
    break
  }
  return end === raw.length ? raw : raw.slice(0, end)
}

export function autolinked(text: string, nextKey: () => number): ReactNode[] {
  if (!text.includes(':') && !text.includes('/')) return [text]
  const out: ReactNode[] = []
  let last = 0, m: RegExpExecArray | null
  AUTOLINK_RE.lastIndex = 0
  while ((m = AUTOLINK_RE.exec(text)) !== null) {
    const start = m.index, [raw, bareUrl, swarmSlash] = m
    if (swarmSlash) {
      const tokenStart = start + swarmSlash.indexOf('/')
      if (tokenStart > last) out.push(text.slice(last, tokenStart))
      out.push(<ChatLink key={`s${nextKey()}`} label="View board" href="sidecar://immortals/board" />)
      last = start + raw.length
      continue
    }
    if (!bareUrl) continue
    const url = trimBareUrl(bareUrl)
    const isConv = /^conversation:/i.test(url)
    if (isConv ? linkTargetOf(url).kind !== 'conversation' : !externalUrlOf(url)) continue
    if (start > last) out.push(text.slice(last, start))
    out.push(<ChatLink key={`${isConv ? 'c' : 'u'}${nextKey()}`} label={url} href={url} />)
    last = start + url.length
  }
  if (!out.length) return [text]
  if (last < text.length) out.push(text.slice(last))
  return out
}
