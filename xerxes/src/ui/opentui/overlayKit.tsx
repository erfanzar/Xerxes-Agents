// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Shared declarative overlay, list-picker, form, and keyboard/scroll primitives for OpenTUI.
import { createTextAttributes, type KeyEvent, type ScrollBoxRenderable, type TextareaRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState, type MutableRefObject, type ReactNode, type RefObject } from 'react'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, DrawerTabBar, FullScreenCanvasShell, InlineSearchRow, SettingRow, type DrawerTab, type KeyboardHint } from './dialogChrome.js'
import { windowItems } from './overlayLayout.js'
import { InfoRow, ModalShell } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'
import { isPlainLetter, SettingsFormLayout, useDiscardGuard, type SettingsFormField } from './settingsFormLayout.js'

export const BOLD = createTextAttributes({ bold: true })
export type StatusTone = 'info' | 'ok' | 'warn' | 'error'

export function consumeKey(event: KeyEvent): void { event.preventDefault(); event.stopPropagation() }

export function isPlainKey(event: KeyEvent, name?: string): boolean {
  if (event.ctrl || event.meta || event.option || event.super || event.hyper) return false
  return name === undefined ? true : event.name.toLowerCase() === name
}

export function isNavUp(event: KeyEvent, allowVim = false): boolean {
  const n = event.name.toLowerCase()
  return n === 'up' || (event.ctrl && n === 'p') || (allowVim && isPlainKey(event, 'k'))
}

export function isNavDown(event: KeyEvent, allowVim = false): boolean {
  const n = event.name.toLowerCase()
  return n === 'down' || (event.ctrl && n === 'n') || (allowVim && isPlainKey(event, 'j'))
}

export const clampIndex = (index: number, length: number): number => (length <= 0 ? 0 : Math.max(0, Math.min(length - 1, index)))
export const stepIndex = (index: number, delta: number, length: number, wrap = false): number =>
  length <= 0 ? 0 : wrap ? (((index + delta) % length) + length) % length : clampIndex(index + delta, length)

export function cycleList<T>(items: readonly T[], current: T, delta = 1): T | undefined {
  if (!items.length) return undefined
  return items[stepIndex(Math.max(0, items.indexOf(current)), delta, items.length, true)]
}

/** Apply a single-line filter/input keystroke; returns updated text or `null` if unhandled. */
export function applyTextEditKey(value: string, event: KeyEvent): string | null {
  const name = event.name.toLowerCase()
  if (name === 'backspace' || name === 'delete') return value.slice(0, -1)
  if (event.ctrl && name === 'u') return ''
  const seq = event.sequence ?? ''
  if (!event.ctrl && !event.meta && !event.super && !event.option && seq.length > 0 && !/[\x00-\x1f\x7f]/.test(seq)) return value + seq
  return null
}

export const decodePasteText = (bytes: Uint8Array, singleLine = true): string => {
  const raw = new TextDecoder().decode(bytes)
  return singleLine ? raw.replace(/[\r\n]+/g, ' ') : raw
}

export const toneColor = (t: Theme, tone: StatusTone): string =>
  tone === 'error' ? t.color.error : tone === 'ok' ? t.color.ok : tone === 'warn' ? t.color.warn : t.ds.secondary

export function useAliveRef(): MutableRefObject<boolean> {
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  return alive
}

export function useScrollIntoView(ref: RefObject<ScrollBoxRenderable | null>, targetId: string | null, deps: readonly unknown[]): void {
  useEffect(() => {
    if (!targetId) return
    const timer = setTimeout(() => ref.current?.scrollChildIntoView(targetId), 0)
    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetId, ...deps])
}

export interface UseListKeysOptions {
  readonly enabled?: boolean; readonly count: number; readonly selected: number
  readonly onSelectIndex: (index: number) => void; readonly onAccept?: (index: number) => void
  readonly onClose?: () => void; readonly onTab?: (shift: boolean) => void
  readonly allowVim?: boolean; readonly allowHomeEnd?: boolean; readonly allowGJump?: boolean
  readonly closeOnCtrlC?: boolean; readonly wrap?: boolean; readonly pageSize?: number
  readonly filter?: string; readonly onFilterChange?: (next: string) => void
  readonly clearFilterOnEsc?: boolean; readonly onKey?: (event: KeyEvent) => boolean
}

export function useListKeys(o: UseListKeysOptions): void {
  const { enabled = true, count, selected, onSelectIndex, onAccept, onClose, onTab, allowVim = false, allowHomeEnd = true, allowGJump = false, closeOnCtrlC = false, wrap = false, pageSize = 8, filter, onFilterChange, clearFilterOnEsc = true, onKey } = o
  useKeyboard(event => {
    if (!enabled || event.eventType === 'release' || onKey?.(event)) return
    const name = event.name.toLowerCase()
    if (name === 'escape' || (closeOnCtrlC && event.ctrl && name === 'c')) {
      consumeKey(event)
      if (name === 'escape' && clearFilterOnEsc && filter && onFilterChange) { onFilterChange(''); onSelectIndex(0); return }
      onClose?.(); return
    }
    if (name === 'tab' && onTab) { consumeKey(event); onTab(Boolean(event.shift)); return }
    if (isNavUp(event, allowVim && !onFilterChange)) { consumeKey(event); if (count > 0) onSelectIndex(stepIndex(selected, -1, count, wrap)); return }
    if (isNavDown(event, allowVim && !onFilterChange)) { consumeKey(event); if (count > 0) onSelectIndex(stepIndex(selected, 1, count, wrap)); return }
    if (isPageUpKey(event) || isPageDownKey(event)) { consumeKey(event); if (count > 0) onSelectIndex(stepIndex(selected, isPageUpKey(event) ? -pageSize : pageSize, count, false)); return }
    if (allowHomeEnd && (name === 'home' || name === 'end')) { consumeKey(event); if (count > 0) onSelectIndex(name === 'home' ? 0 : count - 1); return }
    if (allowGJump && !onFilterChange && name === 'g' && !event.ctrl && !event.meta) { consumeKey(event); if (count > 0) onSelectIndex(event.shift ? count - 1 : 0); return }
    if (isAcceptKey(event) && onAccept) { consumeKey(event); onAccept(selected); return }
    if (onFilterChange && filter !== undefined) {
      const next = applyTextEditKey(filter, event)
      if (next !== null) { consumeKey(event); onFilterChange(next); onSelectIndex(0) }
    }
  })
  usePaste(event => {
    if (!enabled || !onFilterChange || filter === undefined) return
    event.preventDefault(); event.stopPropagation()
    const pasted = decodePasteText(event.bytes, true)
    if (pasted) { onFilterChange(filter + pasted); onSelectIndex(0) }
  })
}

export function StatusMessage({ text, tone = 'info', t, truncate = false }: { text?: string; tone?: StatusTone; t: Theme; truncate?: boolean }) {
  return text ? <Text color={toneColor(t, tone)} wrap={truncate ? 'truncate-end' : 'wrap'}>{text}</Text> : null
}

export function SelectableRow({ t, selected, onClick, id, bgHighlight = false, padX = 1, prefix, label, detail, suffix, labelColor }: {
  t: Theme; selected: boolean; onClick?: () => void; id?: string; bgHighlight?: boolean; padX?: number
  prefix?: ReactNode; label: ReactNode; detail?: ReactNode; suffix?: ReactNode; labelColor?: string
}) {
  return (
    <Box {...(id ? { id } : {})} {...(bgHighlight && selected ? { backgroundColor: t.ds.selected } : {})} flexShrink={0} {...(onClick ? { onMouseDown: onClick } : {})} paddingLeft={padX} paddingRight={padX} width="100%">
      <Text wrap="truncate-end">
        <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
        {prefix}
        <Span bold={selected} color={selected ? t.ds.strong : (labelColor ?? t.color.text)}>{label}</Span>
        {detail ? <Span color={t.ds.meta}>{detail}</Span> : null}
        {suffix}
      </Text>
    </Box>
  )
}

export function SplitPane({ t, wide, left, right, leftWidth = 38, leftHeight = '100%', gap = 0 }: {
  t: Theme; wide: boolean; left: ReactNode; right: ReactNode; leftWidth?: number | string; leftHeight?: number | string; gap?: number
}) {
  return (
    <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} gap={gap} minHeight={0} width="100%">
      <Box flexDirection="column" flexShrink={0} height={wide ? '100%' : leftHeight} paddingRight={wide ? 2 : 0} width={wide ? leftWidth : '100%'}>{left}</Box>
      <Box {...(wide ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 2 } : { borderColor: t.ds.divider, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 })} flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} minWidth={0}>{right}</Box>
    </Box>
  )
}

export function BorderedTextarea({ t, inputRef, id, focused = true, initialValue, placeholder, minHeight = 2, maxHeight = 5, bgColor, onContentChange }: {
  t: Theme; inputRef: RefObject<TextareaRenderable | null>; id?: string; focused?: boolean
  initialValue?: string; placeholder?: string; minHeight?: number; maxHeight?: number; bgColor?: string; onContentChange?: () => void
}) {
  return (
    <Box borderColor={t.color.accent} borderStyle="round" flexShrink={0} paddingX={1}>
      <textarea {...(id ? { id } : {})} focused={focused} focusedBackgroundColor={bgColor ?? t.ds.selected} focusedTextColor={t.color.text} {...(initialValue !== undefined ? { initialValue } : {})} maxHeight={maxHeight} minHeight={minHeight} {...(onContentChange ? { onContentChange } : {})} {...(placeholder !== undefined ? { placeholder, placeholderColor: t.color.muted } : {})} ref={inputRef} />
    </Box>
  )
}

export interface ListOverlayProps<T> {
  readonly t: Theme; readonly shell?: 'modal' | 'fullscreen'; readonly title: ReactNode; readonly subtitle?: ReactNode
  readonly titleMeta?: string; readonly titleDetail?: ReactNode; readonly headerRight?: ReactNode; readonly escapeHint?: string
  readonly tabs?: readonly DrawerTab[]; readonly activeTab?: string; readonly onTabSelect?: (id: string) => void; readonly tabHint?: string
  readonly filter?: { readonly value: string; readonly placeholder: string; readonly prefix?: string; readonly hint?: string }
  readonly items: readonly T[]; readonly selected: number
  readonly getKey: (item: T, index: number) => string | number; readonly renderRow: (item: T, index: number, selected: boolean) => ReactNode
  readonly maxVisible?: number; readonly maxPanelHeight?: number; readonly extraChromeRows?: number; readonly detailRows?: number
  readonly loading?: boolean; readonly loadingText?: string; readonly error?: string; readonly empty?: ReactNode; readonly emptyText?: string
  readonly beforeList?: ReactNode; readonly afterList?: ReactNode; readonly detailPane?: ReactNode
  readonly twoPaneMinWidth?: number; readonly leftWidth?: number | string
  readonly keyboardHints?: readonly KeyboardHint[]; readonly footer?: ReactNode; readonly footerHints?: { pinned: string[]; optional: string[] }
}

/** Declarative virtualized list overlay/picker built on ModalShell or FullScreenCanvasShell. */
export function ListOverlay<T>(p: ListOverlayProps<T>) {
  const { t, shell = 'modal', title, subtitle, titleMeta, titleDetail, headerRight, escapeHint, tabs, activeTab, onTabSelect, tabHint, filter, items, selected, getKey, renderRow, maxVisible = 12, maxPanelHeight = 16, extraChromeRows = 0, detailRows = 0, loading = false, loadingText = 'Loading…', error, empty, emptyText = 'Nothing to show.', beforeList, afterList, detailPane, twoPaneMinWidth = 96, leftWidth = 38, keyboardHints, footer, footerHints } = p
  const { height, width } = useTerminalDimensions()
  const panelWidth = Math.max(1, width - 2)
  const capHeight = Math.max(4, Math.min(height, maxPanelHeight))
  const chromeRows = (height >= 20 ? 5 : 3) + (tabs ? 2 : 0) + (filter ? 1 : 0) + extraChromeRows
  const visibleCount = shell === 'modal'
    ? Math.max(1, Math.min(maxVisible, items.length || 1, Math.max(1, capHeight - chromeRows - detailRows)))
    : Math.max(1, Math.min(maxVisible, height - 10 - extraChromeRows))
  const { items: visible, offset } = windowItems(items, clampIndex(selected, items.length), visibleCount)
  const panelHeight = Math.min(capHeight, Math.max(1, visible.length) + detailRows + chromeRows)
  const tabBar = tabs && activeTab !== undefined
    ? <DrawerTabBar activeId={activeTab} {...(tabHint !== undefined ? { hint: tabHint } : {})} {...(onTabSelect ? { onSelect: onTabSelect } : {})} t={t} tabs={tabs} />
    : undefined
  const listBody = loading && !items.length ? <InfoRow color={t.color.muted}>{loadingText}</InfoRow>
    : !items.length ? (empty ?? <InfoRow color={t.color.muted}>{emptyText}</InfoRow>)
    : <>{visible.map((item, i) => <Box flexDirection="column" flexShrink={0} key={getKey(item, offset + i)} width="100%">{renderRow(item, offset + i, offset + i === selected)}</Box>)}</>
  const content = (
    <>
      {filter ? <InlineSearchRow {...(filter.hint !== undefined ? { hint: filter.hint } : {})} padX={shell === 'modal' ? 1 : 0} placeholder={filter.placeholder} {...(filter.prefix !== undefined ? { prefix: filter.prefix } : {})} t={t} value={filter.value} width={panelWidth} /> : null}
      {beforeList}
      {error && !beforeList ? <InfoRow color={t.color.error}>{error}</InfoRow> : null}
      {detailPane ? <SplitPane left={listBody} leftWidth={leftWidth} right={detailPane} t={t} wide={width >= twoPaneMinWidth} /> : listBody}
      {afterList}
    </>
  )
  if (shell === 'fullscreen') {
    return (
      <FullScreenCanvasShell {...(footer !== undefined ? { footer } : {})} {...(keyboardHints ? { keyboardHints } : {})} {...(subtitle !== undefined ? { subtitle } : {})} t={t} title={title} {...(titleMeta !== undefined ? { titleMeta } : {})}>
        {tabBar}{content}
      </FullScreenCanvasShell>
    )
  }
  return (
    <ModalShell {...(escapeHint !== undefined ? { escapeHint } : {})} {...(footer !== undefined ? { footer } : {})} {...(footerHints ? { footerHints } : {})} {...(headerRight !== undefined ? { headerRight } : {})} height={height} {...(keyboardHints ? { keyboardHints } : {})} panelHeight={panelHeight} panelWidth={panelWidth} t={t} {...(tabBar ? { tabs: tabBar } : {})} title={typeof title === 'string' ? title : String(title)} {...(titleDetail !== undefined ? { titleDetail } : {})} width={width}>
      {content}
    </ModalShell>
  )
}

export interface FormOverlayProps {
  readonly t: Theme; readonly title: string; readonly subtitle: string; readonly fields: SettingsFormField[]
  readonly visibleIds: readonly number[]; readonly selected: number; readonly onSelect: (id: number) => void
  readonly editable: boolean; readonly dirty: boolean; readonly busy: string; readonly error: string; readonly submitHint: string
  readonly help: ReactNode; readonly compactHelp?: ReactNode; readonly compactPreview?: string; readonly summary?: ReactNode; readonly editor?: ReactNode
  readonly onSubmit: () => void; readonly onClose: () => void
  readonly onCycleChoice?: (fieldId: number, direction: -1 | 1) => void; readonly onExtraKey?: (event: KeyEvent) => boolean
}

/** Declarative keyboard-driven settings/creation form built on SettingsFormLayout + useDiscardGuard. */
export function FormOverlay(p: FormOverlayProps) {
  const { t, title, subtitle, fields, visibleIds, selected, onSelect, editable, dirty, busy, error, submitHint, help, compactHelp, compactPreview, summary, editor, onSubmit, onClose, onCycleChoice, onExtraKey } = p
  const discard = useDiscardGuard()
  useKeyboard(key => {
    if (key.eventType === 'release' || discard.handles(key)) return
    if (busy) { consumeKey(key); return }
    if (onExtraKey?.(key)) return
    const n = key.name
    if (n === 'escape' || n === 'tab' || isAcceptKey(key) || (!editable && (n === 'left' || n === 'right' || n === 'space'))) {
      consumeKey(key)
      if (n === 'escape') discard.request(dirty, onClose)
      else if (n === 'tab' && visibleIds.length) {
        const idx = visibleIds.indexOf(selected)
        onSelect(visibleIds[stepIndex(idx < 0 ? 0 : idx, key.shift ? -1 : 1, visibleIds.length, true)]!)
      } else if (isAcceptKey(key)) onSubmit()
      else onCycleChoice?.(selected, n === 'left' ? -1 : 1)
    }
  })
  return (
    <SettingsFormLayout busy={busy} {...(compactHelp !== undefined ? { compactHelp } : {})} {...(compactPreview !== undefined ? { compactPreview } : {})} {...(editor !== undefined ? { editor } : {})} error={error} fields={fields} help={help} onSelect={onSelect} prompt={discard.prompt} selected={selected} submitHint={submitHint} subtitle={subtitle} {...(summary !== undefined ? { summary } : {})} t={t} title={title} />
  )
}

export interface ServerSettingsSpec<TServer extends { name: string }> {
  readonly t: Theme; readonly rpc: (<T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>) | undefined
  readonly onClose: () => void; readonly getMethod: string; readonly saveMethod: string
  readonly unavailableMessage: string; readonly loadError: string; readonly saveError: string; readonly savingLabel: string; readonly savedMessage: string
  readonly title: string; readonly subtitle: string; readonly emptyTitle: string; readonly emptyDesc: string
  readonly newPrompt: string; readonly createdMessage: string; readonly createdField: number; readonly hintLine: string
  readonly fields: readonly string[]; readonly labels: readonly string[]
  readonly multilineFields: readonly string[]; readonly jsonArrayFields: readonly string[]; readonly jsonObjectFields: readonly string[]
  readonly optionalDeleteFields?: readonly string[]; readonly allowRemove?: boolean
  readonly compactCheck: (size: { width: number; height: number }, terminal: { width: number; height: number }) => boolean
  readonly makeNewServer: (name: string) => TServer
  readonly formatValue: (server: TServer, field: string, draft: Record<string, unknown>) => string
  readonly onToggleField: (server: TServer, field: string, draft: Record<string, unknown>) => Record<string, unknown> | null
  readonly buildSaveParams: (args: { server: TServer; revision: string; creating: boolean; remove: boolean; draft: Record<string, unknown> }) => Record<string, unknown>
  readonly applySaved: (args: {
    prev: { ok: boolean; revision: string; servers: TServer[] }
    result: { ok: boolean; revision: string; servers?: TServer[]; warnings?: string[]; error?: string }
    server: TServer; selected: number; creating: boolean; draft: Record<string, unknown>
  }) => { settings: { ok: boolean; revision: string; servers: TServer[] }; selected: number }
}

/** Shared server-configuration overlay backing LSP and MCP server editors. */
export function ServerSettingsOverlay<TServer extends { name: string }>(spec: ServerSettingsSpec<TServer>) {
  const { t, rpc, fields, labels } = spec
  const terminal = useTerminalDimensions()
  const compact = spec.compactCheck({ width: terminal.width, height: terminal.height }, terminal)
  const [settings, setSettings] = useState<{ ok: boolean; revision: string; servers: TServer[] } | null>(null)
  const [selected, setSelected] = useState(0)
  const [field, setField] = useState(0)
  const [draft, setDraft] = useState<Record<string, unknown>>({})
  const [editing, setEditing] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [creating, setCreating] = useState(false)
  const [naming, setNaming] = useState(false)
  const [newName, setNewName] = useState('')
  const [message, setMessage] = useState('Loading…')
  const [tone, setTone] = useState<StatusTone>('info')
  const [busy, setBusy] = useState(false)
  const [stagedByChord, setStagedByChord] = useState(false)
  const fieldScroll = useRef<ScrollBoxRenderable | null>(null)
  const input = useRef<TextareaRenderable | null>(null)
  const alive = useAliveRef(), pending = useRef(false), discard = useDiscardGuard()
  useScrollIntoView(fieldScroll, editing ? 'server-edit' : `server-field-${field}`, [field, editing, selected])

  const server: TServer | undefined = creating ? spec.makeNewServer(newName) : settings?.servers[selected]
  const key = fields[field]!, multiline = !naming && spec.multilineFields.includes(key)
  const setStatus = (msg: string, nextTone: StatusTone = 'info') => { setMessage(msg); setTone(nextTone) }
  const hasDraft = () => creating || Object.keys(draft).length > 0

  const load = async () => {
    if (!rpc || pending.current) return
    pending.current = true; setBusy(true)
    try {
      const res = await rpc<{ ok: boolean; revision: string; servers: TServer[]; error?: string }>(spec.getMethod, {})
      if (!res?.ok) throw new Error(res?.error || spec.loadError)
      if (alive.current) { setSettings(res); setSelected(0); setDraft({}); setCreating(false); setRemoving(false); setNaming(false); setEditing(false); setStatus('') }
    } catch (e) { if (alive.current) setStatus(String(e), 'error') }
    finally { pending.current = false; if (alive.current) setBusy(false) }
  }
  useEffect(() => { if (rpc) void load(); else setStatus(spec.unavailableMessage, 'error') }, [rpc])

  const acceptInput = () => {
    const value = input.current?.plainText ?? ''
    if (naming) {
      const clean = value.trim()
      if (!clean || settings?.servers.some(s => s.name === clean)) { setStatus('Enter a unique server name', 'error'); return }
      setNewName(clean); setCreating(true); setNaming(false); setEditing(false); setDraft({}); setField(spec.createdField); setStatus(spec.createdMessage); return
    }
    try {
      if (value === '') { setDraft(c => { const n = { ...c }; delete n[key]; return n }); setEditing(false); return }
      let parsed: unknown = value
      const isArr = spec.jsonArrayFields.includes(key), isObj = spec.jsonObjectFields.includes(key)
      if (isArr || isObj) parsed = JSON.parse(value)
      if (isArr && (!Array.isArray(parsed) || !parsed.every(x => typeof x === 'string'))) throw new Error()
      if (isObj && (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || !Object.values(parsed).every(x => typeof x === 'string'))) throw new Error()
      if (key === 'timeoutMs') { parsed = Number(value); if (typeof parsed !== 'number' || !Number.isSafeInteger(parsed) || parsed <= 0) throw new Error() }
      setDraft(c => ({ ...c, [key]: parsed })); setEditing(false); setStatus('Draft updated')
    } catch {
      setStatus(key === 'timeoutMs' ? 'Timeout must be a positive whole number of milliseconds.' : `${labels[field]}: enter ${spec.jsonObjectFields.includes(key) ? 'an object with string values' : 'an array of strings'}.`, 'error')
    }
  }

  const save = async (remove = false) => {
    if (!rpc || !settings || !server || pending.current || editing || (!remove && !Object.keys(draft).length)) return
    pending.current = true; setBusy(true); setRemoving(false); setStatus(spec.savingLabel)
    try {
      const res = await rpc<{ ok: boolean; revision: string; servers?: TServer[]; warnings?: string[]; error?: string }>(spec.saveMethod, spec.buildSaveParams({ server, revision: settings.revision, creating, remove, draft }))
      if (!res?.ok) throw new Error(res?.error || spec.saveError)
      if (alive.current) {
        const applied = spec.applySaved({ prev: settings, result: res, server, selected, creating, draft })
        setSettings(applied.settings); setSelected(applied.selected); setCreating(false); setDraft({})
        setStatus(res.warnings?.length ? res.warnings.join(' · ') : spec.savedMessage, res.warnings?.length ? 'info' : 'ok')
      }
    } catch (e) { if (alive.current) setStatus(`${String(e)} · Draft kept. F5 reload discards it.`, 'error') }
    finally { pending.current = false; if (alive.current) setBusy(false) }
  }

  const beginNew = () => {
    if (pending.current) return
    if (!settings || hasDraft()) { setStatus('Save or reload the current draft first.'); return }
    setNaming(true); setEditing(true); setStatus(spec.newPrompt)
  }

  useKeyboard(event => {
    if (event.eventType === 'release' || discard.handles(event)) return
    if (removing) {
      consumeKey(event); if (pending.current) return
      if (isPlainLetter(event, 'y')) void save(true)
      else if (event.name === 'n' || event.name === 'escape') { setRemoving(false); setStatus('') }
      return
    }
    if (editing && event.name !== 'escape' && !(event.ctrl && event.name === 's') && !(isAcceptKey(event) && !multiline)) return
    const allowed = ['escape', 'tab', 'up', 'down', 'f2', 'f5', 'f6', 's', 'delete', ...(spec.allowRemove ? ['f4'] : [])]
    if (!isAcceptKey(event) && !allowed.includes(event.name)) return
    if (event.name === 's' && !event.ctrl) return
    consumeKey(event); if (pending.current) return
    if (event.name !== 's') setStagedByChord(false)
    if (event.name === 'escape' && editing) { setEditing(false); setNaming(false); return }
    if (event.name === 'f5' || event.name === 'escape') { discard.request(hasDraft(), event.name === 'f5' ? load : spec.onClose); return }
    if (event.name === 'f2') { beginNew(); return }
    if (editing) { if (event.name === 's') setStagedByChord(true); acceptInput(); return }
    if (!server) return
    if (spec.allowRemove && event.name === 'f4') {
      if (hasDraft()) setStatus('Save or reload the current draft first.')
      else { setRemoving(true); setStatus('Remove this server from user settings? Y confirms · N cancels', 'warn') }
      return
    }
    if (event.name === 's' || event.name === 'f6') { if (!stagedByChord || event.name === 'f6') void save(); return }
    if (event.name === 'tab') { setField(v => stepIndex(v, event.shift ? -1 : 1, fields.length, true)); return }
    if (event.name === 'up' || event.name === 'down') {
      if (hasDraft()) { setStatus('Save this draft or press F5 to discard it before switching servers.'); return }
      setSelected(v => stepIndex(v, event.name === 'up' ? -1 : 1, settings!.servers.length, true)); return
    }
    if (event.name === 'delete') {
      if (spec.optionalDeleteFields && !spec.optionalDeleteFields.includes(key)) { setStatus('This field is required; edit its value.', 'error'); return }
      setDraft(v => ({ ...v, [key]: null })); setStatus('Field will be removed on save'); return
    }
    const toggled = spec.onToggleField(server, key, draft)
    if (toggled) setDraft(toggled); else setEditing(true)
  })

  const hints: KeyboardHint[] = !server && !editing
    ? [{ key: 'F2', label: 'add server' }, { key: 'F5', label: 'reload' }, { key: 'Esc', label: 'close' }]
    : removing ? [{ key: 'Y', label: 'remove server' }, { key: 'N/Esc', label: 'back' }]
    : editing ? [{ key: multiline ? 'Ctrl+S' : 'Enter', label: 'stage' }, { key: 'Esc', label: 'back' }]
    : [...(!spec.allowRemove || !compact ? [{ key: '↑/↓', label: 'server' }, { key: 'F2', label: 'new' }, ...(spec.allowRemove ? [{ key: 'F4', label: 'remove' }] : [])] : []), { key: 'Tab', label: 'field' }, { key: 'Enter', label: 'edit' }, { key: stagedByChord ? 'F6' : 'Ctrl+S', label: 'save' }, { key: 'F5', label: 'reload' }, { key: 'Esc', label: 'close' }]

  return (
    <FullScreenCanvasShell {...(discard.prompt || busy ? { footer: <Text color={discard.prompt ? t.color.warn : t.ds.secondary} wrap="wrap">{discard.prompt || 'Saving/loading… Please wait.'}</Text> } : { keyboardHints: hints })} subtitle={spec.subtitle} t={t} title={spec.title} {...(settings ? { titleMeta: `${settings.servers.length} configured` } : {})}>
      {server || editing ? <Text wrap="wrap">{naming ? 'New server · enter name' : server ? `${creating ? 'New' : `${selected + 1}/${settings!.servers.length}`} · ${server.name}` : 'User settings'}</Text> : null}
      {!server && !editing ? (
        <DialogEmpty action="F2  Add server" description={spec.emptyDesc} onAction={beginNew} t={t} title={spec.emptyTitle} />
      ) : (
        <scrollbox contentOptions={{ flexDirection: 'column' }} ref={fieldScroll} style={{ flexGrow: 1, minHeight: 0 }}>
          {!compact ? <Text color={t.ds.secondary} wrap="wrap">{spec.hintLine}</Text> : null}
          {server ? fields.map((name, idx) => compact && idx !== field ? null : (
            <Box flexDirection="column" flexShrink={0} id={`server-field-${idx}`} key={name}>
              <SettingRow label={labels[idx]!} selected={field === idx} t={t}>{spec.formatValue(server, name, draft)}</SettingRow>
              {editing && !naming && idx === field ? <BorderedTextarea id="server-edit" inputRef={input} key={`${selected}-${field}`} placeholder={`Enter ${labels[idx]!.toLowerCase()}…`} t={t} /> : null}
            </Box>
          )) : null}
          {editing && naming ? <BorderedTextarea id="server-edit" inputRef={input} key={`${naming}-${selected}-${field}`} placeholder="Enter a unique server name…" t={t} /> : null}
        </scrollbox>
      )}
      <StatusMessage t={t} text={message} tone={tone} />
    </FullScreenCanvasShell>
  )
}
