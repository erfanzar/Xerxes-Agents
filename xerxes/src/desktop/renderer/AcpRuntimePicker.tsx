// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactElement, type RefObject } from 'react'
import { ActionDialog } from './ActionDialog.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { CopyButton } from './CopyButton.js'
import { Icon } from './Icon.js'
import { PickerLayer } from './Overlays.js'
import { useFixedPlacement } from './pickerPrimitives.js'
import {
  isCompanionAgent, store,
  type AcpAuthMethodInfo, type AcpConfigOption, type AcpConfigSelectOption, type AcpExternalAgentInfo,
  type AcpExternalModelOption, type AcpLoginStatus, type AcpSessionBinding, type Snapshot,
} from './store.js'
import type { AgentBrandProvider } from './XerxesSprites.js'

export const DEFAULT_ACP_AGENTS: readonly AcpExternalAgentInfo[] = [
  { id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', available: true, description: 'Native multi-agent runtime & Immortals' },
  { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json', available: false, installHint: 'Install Claude Code (`claude`) or `@zed-industries/claude-agent-acp`', description: 'Anthropic Claude Code via ACP / stream-json' },
  { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: false, installHint: 'Install Antigravity CLI (`agy`) so `agy acp` is on PATH, or set XERXES_ANTIGRAVITY_ACP_CMD', description: 'Google Antigravity via ACP stdio' },
  { id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', available: false, installHint: 'Install `@agentclientprotocol/codex-acp` (`codex-acp`) or `@openai/codex` (`codex`), or set XERXES_CODEX_ACP_CMD', description: 'OpenAI Codex via ACP / exec JSON' },
]

export function resolveRuntimeList(discovered: readonly AcpExternalAgentInfo[] | undefined): readonly AcpExternalAgentInfo[] {
  if (!discovered?.length) return DEFAULT_ACP_AGENTS
  const byId = new Map(discovered.map(a => [a.id, a]))
  return [...DEFAULT_ACP_AGENTS.map(c => { const h = byId.get(c.id); byId.delete(c.id); return h ?? c }), ...byId.values()]
}
export const transportBadgeLabel = (t: AcpExternalAgentInfo['transport']): string =>
  t === 'native' ? 'Native' : t === 'claude-stream-json' ? 'stream-json' : t === 'codex-exec-json' ? 'exec-json' : 'ACP'
export function runtimeSubtitle(a: AcpExternalAgentInfo): string {
  if (a.id === 'xerxes') return 'Built-in runtime'
  if (!a.available) return 'Not installed'
  if (a.id === 'claude-code') return 'Claude Code CLI'
  if (a.id === 'antigravity') return 'Antigravity CLI'
  if (a.id === 'codex') return a.transport === 'acp' ? 'Codex ACP' : 'Codex CLI'
  const cmd = a.command?.trim()
  return cmd ? `${cmd.split(/[\\/]/).pop() || cmd} CLI` : 'ACP runtime'
}
export function runtimeTooltip(a: AcpExternalAgentInfo): string {
  if (a.id === 'xerxes') return 'Xerxes · Built-in runtime'
  if (a.available) return [a.name, a.version ? `v${a.version}` : '', a.binaryPath || a.command || ''].filter(Boolean).join(' · ')
  const hint = a.installHint?.replace(/`/g, '').trim()
  return hint ? `${a.name} · Not installed (${hint})` : `${a.name} · Not installed`
}
export function parseCustomArgs(raw: string): string[] {
  const s = raw.trim()
  if (!s) return []
  const out: string[] = []; let cur = '', q: '"' | "'" | null = null
  for (const ch of s) {
    if (q) { if (ch === q) q = null; else cur += ch }
    else if (ch === '"' || ch === "'") q = ch
    else if (/\s/.test(ch)) { if (cur) { out.push(cur); cur = '' } }
    else cur += ch
  }
  if (cur) out.push(cur)
  return out
}

export const isExternalAcpBinding = (b: AcpSessionBinding | null | undefined): b is AcpSessionBinding => Boolean(b?.connected && b.transport !== 'native')
export const activeAcpModelKnown = (b: AcpSessionBinding): string | null =>
  (b.current_model_name || (b.current_model ? b.models?.find(o => o.id === b.current_model)?.name : undefined) || b.current_model || '').trim() || null
export const activeAcpModelLabel = (b: AcpSessionBinding): string => activeAcpModelKnown(b) ?? `${b.name} default`
export const activeAcpModeLabel = (b: AcpSessionBinding): string =>
  (b.current_mode_name || (b.current_mode ? b.modes?.find(o => o.id === b.current_mode)?.name : undefined) || b.current_mode || b.modes?.[0]?.name || 'Mode').trim()
export function activeAcpThoughtLevelLabel(b: AcpSessionBinding): string | null {
  const lvls = b.thought_levels ?? []
  return lvls.length ? ((b.thought_level ? lvls.find(o => o.id === b.thought_level)?.name : undefined) || b.thought_level || lvls[0]?.name || '').trim() || null : null
}
export const isAcpConfigOptionEnabled = (o: Pick<AcpConfigOption, 'current_value'>): boolean =>
  typeof o.current_value === 'boolean' ? o.current_value : String(o.current_value).trim().toLowerCase() === 'true'

export interface AcpConfigOptionGroup { readonly group: string | null; readonly options: readonly AcpConfigSelectOption[] }
export function groupAcpConfigSelectOptions(options: readonly AcpConfigSelectOption[]): readonly AcpConfigOptionGroup[] {
  const groups: Array<{ group: string | null; options: AcpConfigSelectOption[] }> = [], byKey = new Map<string, { group: string | null; options: AcpConfigSelectOption[] }>()
  for (const o of options) {
    const label = o.group?.trim() || null, key = label === null ? '__ungrouped__' : `g:${label}`
    let g = byKey.get(key)
    if (!g) { g = { group: label, options: [] }; byKey.set(key, g); groups.push(g) }
    g.options.push(o)
  }
  return groups
}
export function extraAcpConfigOptions(b: AcpSessionBinding): readonly AcpConfigOption[] {
  const opts = b.config_options ?? []
  if (!opts.length) return []
  const reserved = new Set(['model', 'thought_level', 'mode', (b.model_config_id ?? 'model').toLowerCase(), (b.thought_level_config_id ?? 'thought_level').toLowerCase(), (b.mode_config_id ?? 'mode').toLowerCase()])
  return opts.flatMap(o => {
    if (reserved.has(o.id.trim().toLowerCase()) || reserved.has(o.category?.trim().toLowerCase() ?? '')) return []
    if (o.type === 'select' && o.options.length) return [o]
    if (o.type === 'boolean') return [o.options.length ? o : { ...o, options: [{ value: 'true', name: 'On' }, { value: 'false', name: 'Off' }] }]
    return []
  })
}
export function activeAcpConfigOptionLabel(o: AcpConfigOption): string {
  if (o.type === 'boolean' || typeof o.current_value === 'boolean') {
    const on = isAcpConfigOptionEnabled(o)
    return (o.options.find(i => i.value.trim().toLowerCase() === String(on))?.name || (on ? 'On' : 'Off')).trim()
  }
  const cur = String(o.current_value ?? '')
  return ((cur ? o.options.find(i => i.value === cur)?.name : undefined) || cur || o.options[0]?.name || o.name).trim()
}
export const activeAcpSummaryParts = (b: AcpSessionBinding): readonly string[] =>
  [activeAcpModelKnown(b), activeAcpThoughtLevelLabel(b), b.modes?.length ? activeAcpModeLabel(b) : null, ...extraAcpConfigOptions(b).map(activeAcpConfigOptionLabel)].filter((p): p is string => Boolean(p))

const showSecId = (name: string, id: string): boolean => {
  const a = name.trim(), b = id.trim()
  return Boolean(b && b !== a && a.toLowerCase().replace(/[^a-z0-9]+/g, '') !== b.toLowerCase().replace(/[^a-z0-9]+/g, ''))
}

export interface EscapeKeyTarget {
  addEventListener(type: 'keydown', listener: (event: globalThis.KeyboardEvent) => void, capture?: boolean): void
  removeEventListener(type: 'keydown', listener: (event: globalThis.KeyboardEvent) => void, capture?: boolean): void
}
export function attachEscapeCloseListener(target: EscapeKeyTarget, onClose: () => void): () => void {
  const onKey = (e: globalThis.KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation?.(); onClose() } }
  target.addEventListener('keydown', onKey, true)
  return () => target.removeEventListener('keydown', onKey, true)
}
function useEscapeClose(open: boolean, onClose: () => void): void {
  const ref = useRef(onClose); ref.current = onClose
  useEffect(() => (open && typeof window !== 'undefined' ? attachEscapeCloseListener(window, () => ref.current()) : undefined), [open])
}
function useAnchoredPopup(open: boolean, triggerRef: RefObject<HTMLButtonElement | null>, popupRef: RefObject<HTMLDivElement | null>, align: 'left' | 'right' = 'left'): void {
  useFixedPlacement(open, triggerRef, popupRef, (t, p) => {
    const r = t.getBoundingClientRect()
    p.style.position = 'fixed'; p.style.bottom = 'auto'; p.style.right = 'auto'
    p.style.maxWidth = 'calc(100vw - 24px)'; p.style.maxHeight = `${Math.max(120, window.innerHeight - 24)}px`
    const { width: w, height: h } = p.getBoundingClientRect()
    const above = r.top - h - 8
    p.style.left = `${Math.max(12, Math.min(align === 'right' ? r.right - w : r.left, window.innerWidth - w - 12))}px`
    p.style.top = `${above >= 12 ? above : Math.max(12, Math.min(r.bottom + 8, window.innerHeight - h - 12))}px`
  }, { observeAnchor: true }, [align])
}

const AcpErrorAlert = ({ error }: { readonly error: string | null | undefined }): ReactElement | null => error ? (
  <div className="acp-pop__error" role="alert">
    <span>{error}</span>
    <button type="button" aria-label="Dismiss runtime error" onClick={() => store.clearAcpError()}><Icon name="close" size={11} /></button>
  </div>
) : null

interface AcpChoiceItem { readonly id: string; readonly name: string; readonly description?: string; readonly group?: string }

function AcpChoicePicker(p: {
  readonly snap: Snapshot; readonly binding: AcpSessionBinding; readonly defaultOpen?: boolean; readonly items: readonly AcpChoiceItem[]
  readonly activeId: string; readonly allowFilter?: boolean; readonly showSecondaryId?: boolean; readonly showOptionTitle?: boolean
  readonly grouped?: boolean; readonly caption?: string; readonly wrapperClass: string; readonly dataConfigId?: string
  readonly chipClass: string; readonly dataMode?: string; readonly chipAriaLabel: string; readonly chipTitle: string
  readonly chipLabelClass: string; readonly label: string; readonly popupClass: string; readonly dialogAriaLabel: string
  readonly filterAriaLabel?: string; readonly filterPlaceholder?: string; readonly listAriaLabel: string; readonly emptyText?: string
  readonly onPick: (id: string) => Promise<boolean> | boolean
}): ReactElement {
  const [open, setOpen] = useState(p.defaultOpen ?? false), [query, setQuery] = useState(''), [pending, setPending] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null), popupRef = useRef<HTMLDivElement>(null), filterRef = useRef<HTMLInputElement>(null)
  const hasItems = p.items.length > 0, showFilter = Boolean(p.allowFilter) && p.items.length > 6
  const online = p.snap.connection === 'online', busy = pending || Boolean(p.snap.acpConnecting)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return !p.allowFilter || !q ? p.items : p.items.filter(i => `${i.name}\0${i.id}\0${i.description ?? ''}\0${i.group ?? ''}`.toLowerCase().includes(q))
  }, [p.items, query, p.allowFilter])
  const buckets = useMemo(() => p.grouped ? groupAcpConfigSelectOptions(filtered.map(i => ({ value: i.id, name: i.name, ...(i.description ? { description: i.description } : {}), ...(i.group ? { group: i.group } : {}) }))) : [], [filtered, p.grouped])
  const hasGroups = Boolean(p.grouped) && buckets.some(b => b.group !== null)

  useAnchoredPopup(open && hasItems, triggerRef, popupRef, 'right')
  useEffect(() => { if (open && hasItems) (showFilter ? filterRef.current : popupRef.current)?.focus() }, [open, hasItems, showFilter])
  useEffect(() => { if (!hasItems && open) setOpen(false) }, [hasItems, open])
  const close = (): void => { setOpen(false); setQuery(''); triggerRef.current?.focus() }
  useEscapeClose(open && hasItems, close)

  const pick = async (id: string): Promise<void> => {
    if (busy || !online) return
    if (id === p.activeId) { close(); return }
    setPending(true)
    try { if (await p.onPick(id)) close() } finally { setPending(false) }
  }
  const renderItem = (item: AcpChoiceItem): ReactElement => {
    const active = item.id === p.activeId, sec = p.showSecondaryId && !item.description && showSecId(item.name, item.id) ? item.id : undefined
    return (
      <button key={item.id} type="button" role="option" aria-selected={active} {...(p.showOptionTitle ? { title: item.id } : {})}
        disabled={busy || !online} className={`acp-opt-row${active ? ' is-active' : ''}`} onClick={() => void pick(item.id)}>
        <span className="acp-opt-row__body">
          <span className="acp-opt-row__name">{item.name}</span>
          {item.description ? <span className="acp-opt-row__desc">{item.description}</span> : sec ? <span className="acp-opt-row__id">{sec}</span> : null}
        </span>
        <span className="acp-opt-row__check" aria-hidden="true">{active ? <Icon name="check" size={13} /> : null}</span>
      </button>
    )
  }

  return (
    <div className={p.wrapperClass} {...(p.dataConfigId ? { 'data-config-id': p.dataConfigId } : {})}>
      <button ref={triggerRef} type="button" className={`${p.chipClass}${open ? ' is-open' : ''}`} data-provider={p.binding.provider}
        {...(p.dataMode !== undefined ? { 'data-mode': p.dataMode || undefined } : {})} aria-haspopup="dialog" aria-expanded={open}
        aria-label={p.chipAriaLabel} title={p.chipTitle} disabled={busy} onClick={() => (open ? close() : setOpen(true))}>
        <span className={p.chipLabelClass}>{pending ? 'Switching…' : p.label}</span>
        <Icon name="caretDown" size={10} />
      </button>
      <PickerLayer>{open && <>
        <div className="backdrop backdrop--clear" onClick={close} />
        <div ref={popupRef} className={p.popupClass} role="dialog" aria-label={p.dialogAriaLabel} tabIndex={-1}
          onKeyDown={(e: KeyboardEvent<HTMLDivElement>) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close() } }}>
          <AcpErrorAlert error={p.snap.acpError} />
          {showFilter ? (
            <label className="acp-optpop__search">
              <Icon name="search" size={13} />
              <input ref={filterRef} type="text" className="acp-optpop__filter" aria-label={p.filterAriaLabel} placeholder={p.filterPlaceholder} spellCheck={false} value={query} onChange={e => setQuery(e.target.value)} />
            </label>
          ) : p.caption ? <div className="acp-optpop__caption">{p.caption}</div> : null}
          <div className="acp-optpop__list" role="listbox" aria-label={p.listAriaLabel}>
            {!filtered.length ? <div className="acp-optpop__empty">{p.emptyText ?? 'No matching options'}</div>
              : p.grouped ? buckets.map(b => (
                <div key={b.group ?? '__default__'} className="acp-optpop__section" role={hasGroups && b.group ? 'group' : undefined} aria-label={hasGroups && b.group ? b.group : undefined}>
                  {hasGroups && b.group && <div className="acp-optpop__group" role="presentation">{b.group}</div>}
                  {b.options.map(c => renderItem({ id: c.value, name: c.name, ...(c.description ? { description: c.description } : {}), ...(c.group ? { group: c.group } : {}) }))}
                </div>
              )) : filtered.map(renderItem)}
          </div>
        </div>
      </>}</PickerLayer>
    </div>
  )
}

export interface AcpRuntimePickerProps {
  readonly snap: Snapshot; readonly compact?: boolean; readonly defaultOpen?: boolean
  readonly onConnect?: (agentId: string, custom?: { readonly command: string; readonly args?: readonly string[] }) => Promise<boolean> | boolean
  readonly onDisconnect?: () => Promise<boolean> | boolean; readonly onRefresh?: () => Promise<void> | void
}

export function AcpRuntimePicker({ snap, compact = false, defaultOpen = false, onConnect, onDisconnect, onRefresh }: AcpRuntimePickerProps): ReactElement {
  const [open, setOpen] = useState(defaultOpen), [customOpen, setCustomOpen] = useState(false)
  const [customAgentId, setCustomAgentId] = useState('custom-acp'), [customCommand, setCustomCommand] = useState(''), [customArgs, setCustomArgs] = useState('')
  const triggerRef = useRef<HTMLButtonElement>(null), popupRef = useRef<HTMLDivElement>(null), commandInputRef = useRef<HTMLInputElement>(null)
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const shown = binding ?? (snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null)
  const activeProvider: AgentBrandProvider = shown ? shown.provider : 'xerxes', activeId = shown ? shown.agent_id : 'xerxes', activeLabel = shown ? shown.name : 'Xerxes'
  const connecting = Boolean(snap.acpConnecting), online = snap.connection === 'online'
  const agents = useMemo(() => resolveRuntimeList(snap.acpAgents), [snap.acpAgents])

  useAnchoredPopup(open, triggerRef, popupRef)
  useEffect(() => { if (open) (customOpen ? commandInputRef.current : popupRef.current)?.focus() }, [open, customOpen])
  const close = (): void => { setOpen(false); setCustomOpen(false); triggerRef.current?.focus() }
  useEscapeClose(open, () => { if (customOpen) setCustomOpen(false); else close() })

  const openCustomFor = (a?: AcpExternalAgentInfo): void => {
    if (a && a.id !== 'xerxes') {
      setCustomAgentId(a.id); setCustomCommand(a.command ?? (a.id === 'antigravity' ? 'agy' : a.id === 'claude-code' ? 'claude-agent-acp' : '')); setCustomArgs(a.args?.join(' ') ?? (a.id === 'antigravity' ? 'acp' : ''))
    } else { setCustomAgentId('custom-acp'); setCustomCommand(''); setCustomArgs('') }
    setCustomOpen(true)
  }
  const selectAgent = async (a: AcpExternalAgentInfo): Promise<void> => {
    if (connecting) return
    if (a.id === 'xerxes') { if (!binding || await (onDisconnect ? onDisconnect() : store.disconnectAcpAgent())) close(); return }
    if (!a.available && !isCompanionAgent(a.id)) { openCustomFor(a); return }
    if (binding?.agent_id === a.id || await (onConnect ? onConnect(a.id) : store.connectAcpAgent(a.id))) close()
  }
  const submitCustom = async (e: FormEvent): Promise<void> => {
    e.preventDefault()
    const raw = customCommand.trim()
    if (!raw || connecting) return
    const tok = parseCustomArgs(raw), command = tok[0] ?? raw, args = [...tok.slice(1), ...parseCustomArgs(customArgs)]
    const id = customAgentId.trim() || 'custom-acp', payload = args.length ? { command, args } : { command }
    if (await (onConnect ? onConnect(id, payload) : store.connectAcpAgent(id, payload))) close()
  }

  return (
    <div className={`chipanchor composer__runtime${compact ? ' composer__runtime--compact' : ''}`}>
      <button ref={triggerRef} type="button" className={`cchip composer__text acp-chip${binding ? ' is-external' : ''}${connecting ? ' is-connecting' : ''}${open ? ' is-open' : ''}`}
        data-provider={activeProvider} data-connected={binding ? 'true' : undefined} aria-haspopup="dialog" aria-expanded={open}
        aria-label={`Agent runtime: ${activeLabel}${binding ? ` (${transportBadgeLabel(binding.transport)})` : ' (Native)'}`}
        title={binding ? `Running via ${binding.name} (${transportBadgeLabel(binding.transport)}). Click to switch runtime.` : 'Agent runtime: Xerxes (Native). Click to switch to Claude Code, Antigravity, or custom ACP.'}
        onClick={() => { if (open) { close(); return } setOpen(true); if (online) void Promise.resolve(onRefresh ? onRefresh() : store.refreshAcpAgents({ silent: true })) }}>
        <RuntimeBrandIcon provider={activeProvider} size={14} className="acp-chip__glyph" />
        <span className="acp-chip__label">{connecting ? 'Connecting…' : activeLabel}</span>
        {binding && <span className="acp-chip__live" aria-hidden="true" />}
        <Icon name="caretDown" size={10} />
      </button>
      <PickerLayer>{open && <>
        <div className="backdrop backdrop--clear" onClick={close} />
        <div ref={popupRef} className={`acp-pop${customOpen ? ' is-custom-open' : ''}`} role="dialog" aria-label="Agent runtime" tabIndex={-1}
          onKeyDown={e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); if (customOpen) setCustomOpen(false); else close() } }}>
          <AcpErrorAlert error={snap.acpError} />
          <div className="acp-pop__list" role="listbox" aria-label="Available agent runtimes">
            {agents.map(a => {
              const active = activeId === a.id
              return (
                <div key={a.id} className={`acp-row${active ? ' is-active' : ''}${!a.available ? ' is-missing' : ''}`}>
                  <button type="button" role="option" aria-selected={active} title={runtimeTooltip(a)} disabled={connecting || (!online && a.id !== 'xerxes')} className="acp-row__btn" onClick={() => void selectAgent(a)}>
                    <span className="acp-row__glyph" data-provider={a.provider}><RuntimeBrandIcon provider={a.provider} size={16} /></span>
                    <span className="acp-row__body"><span className="acp-row__name">{a.name}</span><span className="acp-row__sub">{runtimeSubtitle(a)}</span></span>
                    <span className="acp-row__check" aria-hidden="true">{active ? <Icon name="check" size={13} /> : null}</span>
                  </button>
                </div>
              )
            })}
          </div>
          <div className="acp-pop__custom">
            {!customOpen ? (
              <button type="button" className="acp-custom__toggle" disabled={!online || connecting} onClick={() => openCustomFor()}>
                <span className="acp-row__glyph" data-provider="acp"><RuntimeBrandIcon provider="acp" size={16} /></span><span>Custom ACP…</span>
              </button>
            ) : (
              <form className="acp-custom__form" onSubmit={e => void submitCustom(e)}>
                <div className="acp-custom__head"><RuntimeBrandIcon provider="acp" size={14} /><strong>Connect custom ACP</strong></div>
                <label>Command<input ref={commandInputRef} type="text" className="acp-custom__input" placeholder="e.g. agy" spellCheck={false} value={customCommand} onChange={e => setCustomCommand(e.target.value)} /></label>
                <label>Arguments (optional)<input type="text" className="acp-custom__input" placeholder="e.g. acp --stdio" spellCheck={false} value={customArgs} onChange={e => setCustomArgs(e.target.value)} /></label>
                <div className="acp-custom__actions">
                  <button type="button" className="acp-custom__cancel" onClick={() => setCustomOpen(false)}>Cancel</button>
                  <button type="submit" className="acp-custom__submit" disabled={!online || connecting || !customCommand.trim()}>{connecting ? 'Connecting…' : 'Connect'}</button>
                </div>
              </form>
            )}
          </div>
        </div>
      </>}</PickerLayer>
    </div>
  )
}

export interface AcpModelPickerProps { readonly snap: Snapshot; readonly compact?: boolean; readonly defaultOpen?: boolean; readonly onSelectModel?: (modelId: string) => Promise<boolean> | boolean }
export function AcpModelPicker({ snap, compact = false, defaultOpen = false, onSelectModel }: AcpModelPickerProps): ReactElement | null {
  const b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  if (!b) return null
  const models: readonly AcpExternalModelOption[] = b.models ?? [], label = activeAcpModelLabel(b)
  const wrapperClass = `chipanchor composer__model composer__acp-model${compact ? ' composer__acp-model--compact' : ''}`
  if (!models.length) {
    return (
      <div className={wrapperClass}>
        <span className="cchip composer__text acp-model-chip acp-model-chip--static" data-provider={b.provider} title={`${b.name} manages model selection for this ACP session`} aria-label={`${b.name} model: ${label}`}>
          <span className="acp-model-chip__label">{label}</span>
        </span>
      </div>
    )
  }
  return <AcpChoicePicker snap={snap} binding={b} defaultOpen={defaultOpen} items={models} activeId={b.current_model ?? ''} allowFilter showSecondaryId showOptionTitle wrapperClass={wrapperClass} chipClass="cchip composer__text acp-model-chip" chipAriaLabel={`${b.name} model: ${label}`} chipTitle={`${b.name} model: ${label} (click to switch)`} chipLabelClass="acp-model-chip__label" label={label} popupClass="acp-optpop acp-modelpop" dialogAriaLabel={`${b.name} models`} filterAriaLabel={`Filter ${b.name} models`} filterPlaceholder="Filter models…" listAriaLabel={`${b.name} models`} emptyText="No matching models" onPick={id => (onSelectModel ? onSelectModel(id) : store.setAcpModel(id))} />
}

export interface AcpThinkingPickerProps { readonly snap: Snapshot; readonly compact?: boolean; readonly defaultOpen?: boolean; readonly onSelectLevel?: (levelId: string, configId: string) => Promise<boolean> | boolean }
export function AcpThinkingPicker({ snap, compact = false, defaultOpen = false, onSelectLevel }: AcpThinkingPickerProps): ReactElement | null {
  const b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null, lvls = b?.thought_levels ?? []
  if (!b || !lvls.length) return null
  const cid = b.thought_level_config_id ?? 'thought_level', label = activeAcpThoughtLevelLabel(b) ?? lvls[0]?.name ?? 'Thinking'
  return <AcpChoicePicker snap={snap} binding={b} defaultOpen={defaultOpen} items={lvls} activeId={b.thought_level ?? ''} wrapperClass={`chipanchor composer__acp-thinking${compact ? ' composer__acp-thinking--compact' : ''}`} chipClass="cchip composer__text acp-thinking-chip" chipAriaLabel={`${b.name} thinking level: ${label}`} chipTitle={`${b.name} thinking level: ${label} (click to switch)`} chipLabelClass="acp-thinking-chip__label" label={label} popupClass="acp-optpop acp-thinkingpop" dialogAriaLabel={`${b.name} thinking level`} listAriaLabel={`${b.name} thinking levels`} onPick={id => (onSelectLevel ? onSelectLevel(id, cid) : store.setAcpConfigOption(cid, id))} />
}

export interface AcpModePickerProps { readonly snap: Snapshot; readonly compact?: boolean; readonly defaultOpen?: boolean; readonly onSelectMode?: (modeId: string) => Promise<boolean> | boolean }
export function AcpModePicker({ snap, compact = false, defaultOpen = false, onSelectMode }: AcpModePickerProps): ReactElement | null {
  const b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null, modes = b?.modes ?? []
  if (!b || !modes.length) return null
  const label = activeAcpModeLabel(b), activeId = b.current_mode ?? ''
  return <AcpChoicePicker snap={snap} binding={b} defaultOpen={defaultOpen} items={modes} activeId={activeId} allowFilter wrapperClass={`chipanchor composer__acp-mode${compact ? ' composer__acp-mode--compact' : ''}`} chipClass="cchip composer__text acp-mode-chip" dataMode={activeId} chipAriaLabel={`${b.name} mode: ${label}`} chipTitle={`${b.name} mode: ${label} (click to switch)`} chipLabelClass="acp-mode-chip__label" label={label} popupClass="acp-optpop acp-modepop" dialogAriaLabel={`${b.name} modes`} filterAriaLabel={`Filter ${b.name} modes`} filterPlaceholder="Filter modes…" listAriaLabel={`${b.name} modes`} emptyText="No matching modes" onPick={id => (onSelectMode ? onSelectMode(id) : store.setAcpMode(id))} />
}

export interface AcpConfigOptionPickerProps { readonly snap: Snapshot; readonly option: AcpConfigOption; readonly compact?: boolean; readonly defaultOpen?: boolean; readonly onSelectValue?: (configId: string, value: string | boolean) => Promise<boolean> | boolean }
export function AcpConfigOptionPicker({ snap, option, compact = false, defaultOpen = false, onSelectValue }: AcpConfigOptionPickerProps): ReactElement | null {
  const [pending, setPending] = useState(false), b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  if (!b) return null
  const label = activeAcpConfigOptionLabel(option), online = snap.connection === 'online', busy = pending || Boolean(snap.acpConnecting)
  if (option.type === 'boolean') {
    const on = isAcpConfigOptionEnabled(option)
    return (
      <div className={`chipanchor composer__acp-config composer__acp-config--bool${compact ? ' composer__acp-config--compact' : ''}`} data-config-id={option.id}>
        <button type="button" role="switch" aria-checked={on} aria-label={`${option.name}: ${label}`} className={`cchip composer__text acp-config-chip acp-config-chip--toggle${on ? ' is-on' : ''}`}
          data-provider={b.provider} title={`${option.name}: ${label}${option.description ? ` (${option.description})` : ''} · click to toggle`} disabled={busy || !online}
          onClick={() => { if (!busy && online) { setPending(true); void Promise.resolve(onSelectValue ? onSelectValue(option.id, !on) : store.setAcpConfigOption(option.id, !on)).finally(() => setPending(false)) } }}>
          <span className="acp-config-chip__label">{pending ? 'Updating…' : `${option.name}: ${label}`}</span>
        </button>
      </div>
    )
  }
  if (!option.options.length) return null
  const items: AcpChoiceItem[] = option.options.map(c => ({ id: c.value, name: c.name, ...(c.description ? { description: c.description } : {}), ...(c.group ? { group: c.group } : {}) }))
  return <AcpChoicePicker snap={snap} binding={b} defaultOpen={defaultOpen} items={items} activeId={String(option.current_value ?? '')} allowFilter showSecondaryId showOptionTitle grouped caption={option.name} wrapperClass={`chipanchor composer__acp-config${compact ? ' composer__acp-config--compact' : ''}`} dataConfigId={option.id} chipClass="cchip composer__text acp-config-chip" chipAriaLabel={`${option.name}: ${label}`} chipTitle={`${option.name}: ${label}${option.description ? ` (${option.description})` : ''} · click to switch`} chipLabelClass="acp-config-chip__label" label={label} popupClass="acp-optpop acp-configpop" dialogAriaLabel={`${b.name} ${option.name}`} filterAriaLabel={`Filter ${option.name}`} filterPlaceholder={`Filter ${option.name.toLowerCase()}…`} listAriaLabel={option.name} emptyText="No matching options" onPick={v => (onSelectValue ? onSelectValue(option.id, v) : store.setAcpConfigOption(option.id, v))} />
}

export function AcpExtraConfigPickers({ snap, compact = false }: { readonly snap: Snapshot; readonly compact?: boolean }): ReactElement | null {
  const b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null, extras = b ? extraAcpConfigOptions(b) : []
  return extras.length ? <>{extras.map(o => <AcpConfigOptionPicker key={o.id} snap={snap} option={o} compact={compact} />)}</> : null
}

export interface AcpActiveBannerProps {
  readonly snap: Snapshot; readonly onDisconnect?: () => Promise<boolean> | boolean; readonly onRetry?: () => Promise<boolean> | boolean
  readonly onReconnect?: (binding: AcpSessionBinding) => Promise<boolean> | boolean; readonly onDismissError?: () => void
}
export const isAcpAuthError = (msg: string): boolean => /\b(auth(?:entication|orization)?\s+required|unauthenticated|not signed in|sign\s*in|login\s+required|-32000)\b/i.test(msg)
const isTerminalAuth = (m: AcpAuthMethodInfo): boolean => m.type?.trim().toLowerCase() === 'terminal' || Boolean(m.meta && 'terminal-auth' in m.meta)
function formatTerminalAuthCommand(m: AcpAuthMethodInfo, res?: { readonly command?: string; readonly args?: readonly string[] }): string {
  const q = (t: string): string => (/^[a-zA-Z0-9_./:=,+-]+$/.test(t) ? t : JSON.stringify(t)), raw = m.meta?.['terminal-auth']
  const meta = raw && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Readonly<Record<string, unknown>>) : null
  const cmd = res?.command?.trim() || (typeof meta?.command === 'string' ? meta.command.trim() : '')
  const args = res?.args?.length ? res.args : m.args?.length ? m.args : Array.isArray(meta?.args) ? meta.args.filter((s): s is string => typeof s === 'string') : []
  return cmd ? [q(cmd), ...args.map(q)].join(' ') : args.length ? args.map(q).join(' ') : ''
}

export interface AntigravityLoginDialogProps { readonly open: boolean; readonly onClose: () => void; readonly onSuccess: () => Promise<unknown> | unknown }
export function AntigravityLoginDialog({ open, onClose, onSuccess }: AntigravityLoginDialogProps): ReactElement | null {
  const [status, setStatus] = useState<AcpLoginStatus | null>(null), [code, setCode] = useState(''), [submitting, setSubmitting] = useState(false), [error, setError] = useState(''), [attempt, setAttempt] = useState(0)
  const loginRef = useRef(''), doneRef = useRef(false)
  const cancelActive = (): void => { if (loginRef.current) { void store.cancelAcpLogin(loginRef.current); loginRef.current = '' } }

  useEffect(() => {
    if (!open) { cancelActive(); setStatus(null); setCode(''); setSubmitting(false); setError(''); doneRef.current = false; return }
    let live = true, timer: ReturnType<typeof setInterval> | undefined
    doneRef.current = false; setStatus({ ok: true, login_id: '', phase: 'starting', needs_code: false }); setCode(''); setSubmitting(false); setError('')
    const stop = (): void => { if (timer !== undefined) { clearInterval(timer); timer = undefined } }
    const finish = (): void => { if (!doneRef.current && live) { doneRef.current = true; stop(); loginRef.current = ''; onClose(); void onSuccess() } }
    void store.startAcpLogin('antigravity').then(init => {
      if (!live) { if (init.login_id) void store.cancelAcpLogin(init.login_id); return }
      loginRef.current = init.login_id; setStatus(init)
      if (init.phase === 'done') { finish(); return }
      if (init.phase === 'error' || !init.ok) { setError(init.error || 'Could not start Antigravity sign-in.'); return }
      if (init.login_id) timer = setInterval(() => {
        if (!live || !loginRef.current) return
        void store.pollAcpLogin(loginRef.current).then(next => {
          if (!live) return
          setStatus(next)
          if (next.phase === 'done') finish()
          else if (next.phase === 'error' || !next.ok) { stop(); setError(next.error || 'Antigravity sign-in failed.') }
        })
      }, 800)
    })
    return () => { live = false; stop(); if (!doneRef.current) cancelActive() }
  }, [open, attempt])

  if (!open) return null
  const authUrl = status?.authorization_url ?? '', isError = status?.phase === 'error' || Boolean(error), isStarting = !status || status.phase === 'starting'
  const openUrl = (): void => {
    if (!authUrl || typeof window === 'undefined') return
    if (window.xerxes?.openExternal) void window.xerxes.openExternal(authUrl).catch(() => undefined)
    else if (typeof window.open === 'function') window.open(authUrl, '_blank', 'noopener,noreferrer')
  }
  const confirm = async (): Promise<void> => {
    if (isError) { setAttempt(v => v + 1); return }
    const id = loginRef.current || status?.login_id || '', trimmed = code.trim()
    if (!id) return
    if (!trimmed) { setError('Paste the authorization code or callback URL from Google.'); return }
    setSubmitting(true); setError('')
    try {
      const next = await store.submitAcpLoginCode(id, trimmed); setStatus(next)
      if (next.phase === 'done') { doneRef.current = true; loginRef.current = ''; onClose(); void onSuccess() }
      else if (next.phase === 'error' || !next.ok) setError(next.error || 'Antigravity could not verify the authorization code.')
    } finally { setSubmitting(false) }
  }

  return (
    <ActionDialog title="Login with Antigravity" confirmLabel={isError ? 'Try again' : 'Verify & connect'} busyLabel="Verifying sign-in…"
      busy={submitting || status?.phase === 'verifying'} disabled={!isError && (isStarting || !code.trim())} error={error}
      onConfirm={() => void confirm()} onCancel={() => { cancelActive(); onClose() }}>
      {isStarting && !authUrl && !isError ? <p role="status">Starting Antigravity sign-in (<code>agy acp --login</code>)…</p>
        : authUrl ? (
          <div className="acp-login-flow">
            <p>Open the Google sign-in link below in your browser{status?.needs_code ? ', then paste the authorization code (or landing URL) here.' : '. If Google shows an authorization code instead of redirecting automatically, paste it below.'}</p>
            <div className="acp-login-flow__linkrow"><button type="button" className="btn btn--solid" onClick={openUrl}>Open Google sign-in</button><CopyButton text={authUrl} label="Copy link" /></div>
            <label className="acp-login-flow__field"><span>Google sign-in URL</span><input type="text" className="acp-login-flow__url" readOnly aria-label="Google sign-in URL" value={authUrl} onFocus={e => e.currentTarget.select()} /></label>
            {!isError && <label className="acp-login-flow__field"><span>Authorization code or callback URL</span><input type="text" className="acp-login-flow__code" aria-label="Authorization code" placeholder="Paste the code or full callback URL from Google" spellCheck={false} autoComplete="off" value={code} disabled={submitting} onChange={e => { setCode(e.target.value); if (error) setError('') }} onKeyDown={e => { if (e.key === 'Enter' && code.trim() && !submitting) { e.preventDefault(); void confirm() } }} /></label>}
          </div>
        ) : <p className="studio-muted">Signs in directly through Antigravity on this host using <code>agy acp --login</code>.</p>}
    </ActionDialog>
  )
}

/** The thread points at a folder that is gone. Retrying cannot help, so ask where it went. */
export function MissingFolderBanner({ cwd }: { readonly cwd: string }): ReactElement {
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  const name = cwd.replace(/[\\/]+$/, '').split(/[\\/]/).at(-1) || cwd
  const find = async (): Promise<void> => {
    setBusy(true); setError('')
    setError(await store.locateFolder()); setBusy(false)
  }
  return <div className="acp-banner acp-banner--error" role="alert">
    <div className="acp-banner__head">
      <span className="acp-banner__icon" aria-hidden="true"><Icon name="warning" size={14} /></span>
      <span className="acp-banner__text acp-banner__text--wrap">
        <span>The folder <strong>{name}</strong> is missing. It may have been renamed or moved.</span>
        <span className="acp-banner__path">{cwd}</span>
        {error && <span className="acp-banner__error">{error}</span>}
      </span>
    </div>
    {store.canLocateFolder() && <div className="acp-banner__actions">
      <button type="button" className="acp-banner__switch acp-banner__switch--primary" disabled={busy} onClick={() => void find()}>{busy ? 'Moving…' : 'Find folder…'}</button>
      <span className="acp-banner__note">Every thread from this folder moves with it</span>
    </div>}
  </div>
}

export function AcpActiveBanner({ snap, onDisconnect, onRetry, onReconnect, onDismissError }: AcpActiveBannerProps): ReactElement | null {
  const b = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const saved = !b && snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null
  const err = snap.acpError?.trim() || ''
  const authMethods: readonly AcpAuthMethodInfo[] = snap.acpAuthMethods?.length ? snap.acpAuthMethods : snap.acpAuthRequired && b?.capabilities?.auth_methods?.length ? b.capabilities.auth_methods : []
  const isAgyAuth = Boolean(err) && isAcpAuthError(err) && (/\b(antigravity|agy)\b/i.test(err) || b?.provider === 'antigravity' || (!b && saved?.provider === 'antigravity'))
  const [agyOpen, setAgyOpen] = useState(false), [authBusyId, setAuthBusyId] = useState<string | null>(null)
  const [termCmd, setTermCmd] = useState<{ readonly label: string; readonly command: string } | null>(null)

  useEffect(() => { setTermCmd(null); setAuthBusyId(null) }, [err, authMethods.length])
  if (!err && !saved) return null

  const connecting = Boolean(snap.acpConnecting), online = snap.connection === 'online'
  const showHint = isAgyAuth && !/agy acp --login/i.test(err) && !authMethods.length
  const canRetry = Boolean(onRetry || b || saved || store.hasRetryableAcpTarget() || isAcpAuthError(err) || /\b(antigravity|agy|claude)\b/i.test(err))

  const runAuth = async (m: AcpAuthMethodInfo): Promise<void> => {
    if (authBusyId || connecting || !online) return
    if (isAgyAuth && isTerminalAuth(m)) { setAgyOpen(true); return }
    setAuthBusyId(m.id)
    try {
      const r = await store.authenticateAcp(m.id)
      if (!r.ok) return
      if (r.mode === 'terminal' || isTerminalAuth(m)) { setTermCmd({ label: r.label || m.name, command: formatTerminalAuthCommand(m, r) || m.id }); return }
      await (onRetry ? onRetry() : store.retryAcpConnect())
    } finally { setAuthBusyId(null) }
  }

  if (err) {
    const visible = isAgyAuth ? authMethods.filter(m => !isTerminalAuth(m)) : authMethods
    return (
      <>
        <div className="acp-banner acp-banner--error" role="alert">
          <div className="acp-banner__head">
            <span className="acp-banner__icon" aria-hidden="true"><Icon name="warning" size={14} /></span>
            <span className="acp-banner__text acp-banner__text--wrap">
              <span>{err}</span>
              {showHint && <span className="acp-banner__hint">{' '}Use Login with Antigravity or run <code>agy acp --login</code> in your terminal, then select Retry.</span>}
              {termCmd && <span className="acp-banner__termcmd">{' '}Run <code>{termCmd.command}</code> in your terminal, then select Retry.{' '}<CopyButton text={termCmd.command} label="Copy command" /></span>}
            </span>
            <button type="button" className="acp-banner__dismiss" aria-label="Dismiss runtime error" title="Dismiss error" onClick={() => (onDismissError ? onDismissError() : store.clearAcpError())}><Icon name="close" size={12} /></button>
          </div>
          <div className="acp-banner__actions">
            {isAgyAuth && <button type="button" className="acp-banner__switch acp-banner__switch--primary" disabled={connecting || !online} onClick={() => setAgyOpen(true)}>Login with Antigravity</button>}
            {visible.map((m, idx) => {
              const isTerm = isTerminalAuth(m), preview = isTerm ? formatTerminalAuthCommand(m) : ''
              return (
                <button key={m.id} type="button" className={`acp-banner__switch${idx === 0 && !isAgyAuth ? ' acp-banner__switch--primary' : ''}`}
                  data-auth-method-id={m.id} data-auth-method-type={isTerm ? 'terminal' : (m.type || 'agent')}
                  title={m.description || (preview ? `Run ${preview}` : `Authenticate with ${m.name}`)} disabled={connecting || !online || authBusyId !== null}
                  onClick={() => void runAuth(m)}>{authBusyId === m.id ? 'Authenticating…' : m.name}</button>
              )
            })}
            {canRetry && <button type="button" className={`acp-banner__switch${isAgyAuth || visible.length ? '' : ' acp-banner__switch--primary'}`} disabled={connecting || !online} onClick={() => void (onRetry ? onRetry() : store.retryAcpConnect())}>{connecting ? 'Retrying…' : 'Retry'}</button>}
            {b && <button type="button" className="acp-banner__switch" disabled={connecting} onClick={() => void (onDisconnect ? onDisconnect() : store.disconnectAcpAgent())}>Switch to Xerxes</button>}
          </div>
        </div>
        <AntigravityLoginDialog open={agyOpen} onClose={() => setAgyOpen(false)} onSuccess={() => (onRetry ? onRetry() : store.retryAcpConnect())} />
      </>
    )
  }

  return saved ? (
    <div className="acp-banner acp-banner--reconnect" role="status" data-provider={saved.provider}>
      <RuntimeBrandIcon provider={saved.provider} size={14} className="acp-banner__glyph" />
      <span className="acp-banner__text">Previous runtime: <strong>{saved.name}</strong>{saved.external_session_id ? <span className="acp-banner__sid"> · {saved.external_session_id.slice(0, 8)}</span> : null}</span>
      <div className="acp-banner__actions">
        <button type="button" className="acp-banner__switch acp-banner__switch--primary" disabled={connecting || !online} onClick={() => void (onReconnect ? onReconnect(saved) : store.reconnectSavedAcp())}>{connecting ? 'Reconnecting…' : `Reconnect ${saved.name}`}</button>
        <button type="button" className="acp-banner__dismiss" aria-label="Dismiss reconnect banner" title="Keep using Xerxes" onClick={() => store.dismissSavedAcpBinding()}><Icon name="close" size={12} /></button>
      </div>
    </div>
  ) : null
}
