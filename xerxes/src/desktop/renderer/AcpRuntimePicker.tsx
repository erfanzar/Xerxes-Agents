// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * External Agent Runtime Switcher for Xerxes Desktop & VS Code.
 *
 * Lives right beside the model picker in the composer toolbar so users can
 * switch any thread seamlessly between native Xerxes, Claude Code (ACP /
 * stream-json), Google Antigravity (ACP), or any custom stdio ACP agent.
 */

import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactElement,
  type RefObject,
} from 'react'

import { ActionDialog } from './ActionDialog.js'
import { CopyButton } from './CopyButton.js'
import { Icon } from './Icon.js'
import { PickerLayer } from './Overlays.js'
import {
  isCompanionAgent,
  store,
  type AcpAuthMethodInfo,
  type AcpConfigOption,
  type AcpConfigSelectOption,
  type AcpExternalAgentInfo,
  type AcpExternalModeOption,
  type AcpExternalModelOption,
  type AcpExternalThoughtLevelOption,
  type AcpLoginStatus,
  type AcpSessionBinding,
  type Snapshot,
} from './store.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import type { AgentBrandProvider } from './XerxesSprites.js'

export const DEFAULT_ACP_AGENTS: readonly AcpExternalAgentInfo[] = [
  {
    id: 'xerxes',
    name: 'Xerxes',
    provider: 'xerxes',
    transport: 'native',
    available: true,
    description: 'Native multi-agent runtime & Immortals',
  },
  {
    id: 'claude-code',
    name: 'Claude Code',
    provider: 'claude-code',
    transport: 'claude-stream-json',
    available: false,
    installHint: 'Install Claude Code (`claude`) or `@zed-industries/claude-agent-acp`',
    description: 'Anthropic Claude Code via ACP / stream-json',
  },
  {
    id: 'antigravity',
    name: 'Antigravity',
    provider: 'antigravity',
    transport: 'acp',
    available: false,
    installHint: 'Install Antigravity CLI (`agy`) so `agy acp` is on PATH, or set XERXES_ANTIGRAVITY_ACP_CMD',
    description: 'Google Antigravity via ACP stdio',
  },
  {
    id: 'codex',
    name: 'Codex',
    provider: 'codex',
    transport: 'acp',
    available: false,
    installHint: 'Install `@agentclientprotocol/codex-acp` (`codex-acp`) or `@openai/codex` (`codex`), or set XERXES_CODEX_ACP_CMD',
    description: 'OpenAI Codex via ACP / exec JSON',
  },
]

/** Merge discovered agents from `acp.agents` with the core Xerxes / Claude Code / Antigravity catalog. */
export function resolveRuntimeList(
  discovered: readonly AcpExternalAgentInfo[] | undefined,
): readonly AcpExternalAgentInfo[] {
  if (!discovered || discovered.length === 0) return DEFAULT_ACP_AGENTS
  const byId = new Map<string, AcpExternalAgentInfo>()
  for (const agent of discovered) {
    byId.set(agent.id, agent)
  }
  const ordered: AcpExternalAgentInfo[] = []
  for (const core of DEFAULT_ACP_AGENTS) {
    ordered.push(byId.get(core.id) ?? core)
    byId.delete(core.id)
  }
  for (const extra of byId.values()) {
    ordered.push(extra)
  }
  return ordered
}

export function transportBadgeLabel(transport: AcpExternalAgentInfo['transport']): string {
  if (transport === 'native') return 'Native'
  if (transport === 'claude-stream-json') return 'stream-json'
  if (transport === 'codex-exec-json') return 'exec-json'
  return 'ACP'
}

/** Calm 1-line subtitle for each runtime row (zero raw backticks or transport jargon). */
export function runtimeSubtitle(agent: AcpExternalAgentInfo): string {
  if (agent.id === 'xerxes') return 'Built-in runtime'
  if (!agent.available) return 'Not installed'
  if (agent.id === 'claude-code') return 'Claude Code CLI'
  if (agent.id === 'antigravity') return 'Antigravity CLI'
  if (agent.id === 'codex') return agent.transport === 'acp' ? 'Codex ACP' : 'Codex CLI'
  const cmd = agent.command?.trim()
  if (cmd) {
    const base = cmd.split(/[\\/]/).pop() || cmd
    return `${base} CLI`
  }
  return 'ACP runtime'
}

/** Hover tooltip carrying binary path, version, or install hint without cluttering the menu. */
export function runtimeTooltip(agent: AcpExternalAgentInfo): string {
  if (agent.id === 'xerxes') return 'Xerxes · Built-in runtime'
  if (agent.available) {
    const pathText = agent.binaryPath || agent.command || ''
    return [agent.name, agent.version ? `v${agent.version}` : '', pathText].filter(Boolean).join(' · ')
  }
  const cleanHint = agent.installHint?.replace(/`/g, '').trim()
  return cleanHint ? `${agent.name} · Not installed (${cleanHint})` : `${agent.name} · Not installed`
}

/** Split an optional space-separated argument string, preserving simple single/double quoted tokens. */
export function parseCustomArgs(raw: string): string[] {
  const trimmed = raw.trim()
  if (!trimmed) return []
  const args: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i]!
    if (quote) {
      if (ch === quote) quote = null
      else current += ch
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (/\s/.test(ch)) {
      if (current) {
        args.push(current)
        current = ''
      }
      continue
    }
    current += ch
  }
  if (current) args.push(current)
  return args
}

export function isExternalAcpBinding(
  binding: AcpSessionBinding | null | undefined,
): binding is AcpSessionBinding {
  return Boolean(binding?.connected && binding.transport !== 'native')
}

export function activeAcpModelKnown(binding: AcpSessionBinding): string | null {
  const fromList = binding.current_model
    ? binding.models?.find(option => option.id === binding.current_model)?.name
    : undefined
  const label = (binding.current_model_name || fromList || binding.current_model || '').trim()
  return label || null
}

export function activeAcpModelLabel(binding: AcpSessionBinding): string {
  return activeAcpModelKnown(binding) ?? `${binding.name} default`
}

export function activeAcpModeLabel(binding: AcpSessionBinding): string {
  const fromList = binding.current_mode
    ? binding.modes?.find(option => option.id === binding.current_mode)?.name
    : undefined
  return (binding.current_mode_name || fromList || binding.current_mode || binding.modes?.[0]?.name || 'Mode').trim()
}

export function activeAcpThoughtLevelLabel(binding: AcpSessionBinding): string | null {
  const levels = binding.thought_levels ?? []
  if (levels.length === 0) return null
  const activeId = binding.thought_level
  const fromList = activeId ? levels.find(option => option.id === activeId)?.name : undefined
  const label = (fromList || activeId || levels[0]?.name || '').trim()
  return label || null
}

export function isAcpConfigOptionEnabled(option: Pick<AcpConfigOption, 'current_value'>): boolean {
  if (typeof option.current_value === 'boolean') return option.current_value
  return String(option.current_value).trim().toLowerCase() === 'true'
}

export interface AcpConfigOptionGroup {
  readonly group: string | null
  readonly options: readonly AcpConfigSelectOption[]
}

/** Partition select options into ordered visual groups while preserving agent-supplied order. */
export function groupAcpConfigSelectOptions(
  options: readonly AcpConfigSelectOption[],
): readonly AcpConfigOptionGroup[] {
  const groups: Array<{ group: string | null; options: AcpConfigSelectOption[] }> = []
  const byKey = new Map<string, { group: string | null; options: AcpConfigSelectOption[] }>()
  for (const opt of options) {
    const label = opt.group?.trim() || null
    const key = label === null ? '__ungrouped__' : `g:${label}`
    let bucket = byKey.get(key)
    if (!bucket) {
      bucket = { group: label, options: [] }
      byKey.set(key, bucket)
      groups.push(bucket)
    }
    bucket.options.push(opt)
  }
  return groups
}

/** Extra select/boolean configOptions advertised by an ACP agent beyond Model, Thinking Level, and Mode. */
export function extraAcpConfigOptions(binding: AcpSessionBinding): readonly AcpConfigOption[] {
  const options = binding.config_options ?? []
  if (options.length === 0) return []
  const modelId = binding.model_config_id ?? 'model'
  const thoughtId = binding.thought_level_config_id ?? 'thought_level'
  const modeId = binding.mode_config_id ?? 'mode'
  const extras: AcpConfigOption[] = []
  for (const opt of options) {
    const id = opt.id.trim().toLowerCase()
    const category = opt.category?.trim().toLowerCase() ?? ''
    if (id === modelId.toLowerCase() || id === 'model' || category === 'model') continue
    if (id === thoughtId.toLowerCase() || id === 'thought_level' || category === 'thought_level') continue
    if (id === modeId.toLowerCase() || id === 'mode' || category === 'mode') continue
    if (opt.type === 'select' && opt.options.length > 0) {
      extras.push(opt)
    } else if (opt.type === 'boolean') {
      extras.push(
        opt.options.length > 0
          ? opt
          : {
              ...opt,
              options: [
                { value: 'true', name: 'On' },
                { value: 'false', name: 'Off' },
              ],
            },
      )
    }
  }
  return extras
}

export function activeAcpConfigOptionLabel(option: AcpConfigOption): string {
  if (option.type === 'boolean' || typeof option.current_value === 'boolean') {
    const enabled = isAcpConfigOptionEnabled(option)
    const key = enabled ? 'true' : 'false'
    const matched = option.options.find(item => item.value.trim().toLowerCase() === key)?.name
    return (matched || (enabled ? 'On' : 'Off')).trim()
  }
  const current = String(option.current_value ?? '')
  const matched = current
    ? option.options.find(item => item.value === current)?.name
    : undefined
  return (matched || current || option.options[0]?.name || option.name).trim()
}

/** Ordered active ACP metadata parts (`model`, `thinking`, `mode`, extra config options) for tooltips and VS Code pills. */
export function activeAcpSummaryParts(binding: AcpSessionBinding): readonly string[] {
  const parts: string[] = []
  const model = activeAcpModelKnown(binding)
  const thinking = activeAcpThoughtLevelLabel(binding)
  const mode = binding.modes?.length ? activeAcpModeLabel(binding) : null
  if (model) parts.push(model)
  if (thinking) parts.push(thinking)
  if (mode) parts.push(mode)
  for (const extra of extraAcpConfigOptions(binding)) {
    const label = activeAcpConfigOptionLabel(extra)
    if (label) parts.push(label)
  }
  return parts
}

/** Only show a secondary raw ID when it conveys information beyond a slugified form of the label. */
function shouldShowSecondaryId(name: string, id: string): boolean {
  const cleanName = name.trim()
  const cleanId = id.trim()
  if (!cleanId || cleanId === cleanName) return false
  const norm = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]+/g, '')
  return norm(cleanName) !== norm(cleanId)
}

export interface EscapeKeyTarget {
  addEventListener(type: 'keydown', listener: (event: globalThis.KeyboardEvent) => void, capture?: boolean): void
  removeEventListener(type: 'keydown', listener: (event: globalThis.KeyboardEvent) => void, capture?: boolean): void
}

/**
 * Attach a capture-phase Escape listener so open ACP popovers close reliably
 * even when focus moved outside the popup (and without arming global Escape stop).
 */
export function attachEscapeCloseListener(
  target: EscapeKeyTarget,
  onClose: () => void,
): () => void {
  const onKeyDown = (event: globalThis.KeyboardEvent): void => {
    if (event.key !== 'Escape') return
    event.preventDefault()
    event.stopPropagation()
    event.stopImmediatePropagation?.()
    onClose()
  }
  target.addEventListener('keydown', onKeyDown, true)
  return () => target.removeEventListener('keydown', onKeyDown, true)
}

function useEscapeClose(open: boolean, onClose: () => void): void {
  const latestClose = useRef(onClose)
  latestClose.current = onClose
  useEffect(() => {
    if (!open || typeof window === 'undefined') return
    return attachEscapeCloseListener(window, () => latestClose.current())
  }, [open])
}

function useAnchoredRuntimePopup(
  open: boolean,
  triggerRef: RefObject<HTMLButtonElement | null>,
  popupRef: RefObject<HTMLDivElement | null>,
  align: 'left' | 'right' = 'left',
): void {
  useLayoutEffect(() => {
    if (!open || typeof window === 'undefined') return
    const popup = popupRef.current
    const trigger = triggerRef.current
    if (!popup || !trigger) return
    const place = (): void => {
      const rect = trigger.getBoundingClientRect()
      popup.style.position = 'fixed'
      popup.style.bottom = 'auto'
      popup.style.right = 'auto'
      popup.style.maxWidth = 'calc(100vw - 24px)'
      popup.style.maxHeight = `${Math.max(120, window.innerHeight - 24)}px`
      const width = popup.getBoundingClientRect().width
      const height = popup.getBoundingClientRect().height
      const preferredLeft = align === 'right' ? rect.right - width : rect.left
      const left = Math.max(12, Math.min(preferredLeft, window.innerWidth - width - 12))
      const aboveTop = rect.top - height - 8
      const top =
        aboveTop >= 12
          ? aboveTop
          : Math.max(12, Math.min(rect.bottom + 8, window.innerHeight - height - 12))
      popup.style.left = `${left}px`
      popup.style.top = `${top}px`
    }
    place()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(popup)
    observer?.observe(trigger)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [open, triggerRef, popupRef, align])
}

export interface AcpRuntimePickerProps {
  readonly snap: Snapshot
  readonly compact?: boolean
  readonly defaultOpen?: boolean
  readonly onConnect?: (
    agentId: string,
    custom?: { readonly command: string; readonly args?: readonly string[] },
  ) => Promise<boolean> | boolean
  readonly onDisconnect?: () => Promise<boolean> | boolean
  readonly onRefresh?: () => Promise<void> | void
}

export function AcpRuntimePicker({
  snap,
  compact = false,
  defaultOpen = false,
  onConnect,
  onDisconnect,
  onRefresh,
}: AcpRuntimePickerProps): ReactElement {
  const [open, setOpen] = useState(defaultOpen)
  const [customOpen, setCustomOpen] = useState(false)
  const [customAgentId, setCustomAgentId] = useState('custom-acp')
  const [customCommand, setCustomCommand] = useState('')
  const [customArgs, setCustomArgs] = useState('')
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  const commandInputRef = useRef<HTMLInputElement>(null)

  const binding: AcpSessionBinding | null = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const displayBinding: AcpSessionBinding | null =
    binding ?? (snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null)
  const activeProvider: AgentBrandProvider = displayBinding ? displayBinding.provider : 'xerxes'
  const activeId = displayBinding ? displayBinding.agent_id : 'xerxes'
  const activeLabel = displayBinding ? displayBinding.name : 'Xerxes'
  const connecting = Boolean(snap.acpConnecting)
  const online = snap.connection === 'online'
  const agents = useMemo(() => resolveRuntimeList(snap.acpAgents), [snap.acpAgents])

  useAnchoredRuntimePopup(open, triggerRef, popupRef)

  useEffect(() => {
    if (!open) return
    if (customOpen) commandInputRef.current?.focus()
    else popupRef.current?.focus()
  }, [open, customOpen])

  const close = (): void => {
    setOpen(false)
    setCustomOpen(false)
    triggerRef.current?.focus()
  }

  useEscapeClose(open, () => {
    if (customOpen) setCustomOpen(false)
    else close()
  })

  const toggle = (): void => {
    if (open) {
      close()
      return
    }
    setOpen(true)
    if (online) {
      void Promise.resolve(onRefresh ? onRefresh() : store.refreshAcpAgents({ silent: true }))
    }
  }

  const selectAgent = async (agent: AcpExternalAgentInfo): Promise<void> => {
    if (connecting) return
    if (agent.id === 'xerxes') {
      if (!binding) {
        close()
        return
      }
      const ok = await (onDisconnect ? onDisconnect() : store.disconnectAcpAgent())
      if (ok) close()
      return
    }
    if (!agent.available && !isCompanionAgent(agent.id)) {
      openCustomFor(agent)
      return
    }
    if (binding?.agent_id === agent.id) {
      close()
      return
    }
    const ok = await (onConnect ? onConnect(agent.id) : store.connectAcpAgent(agent.id))
    if (ok) close()
  }

  const openCustomFor = (agent?: AcpExternalAgentInfo): void => {
    if (agent && agent.id !== 'xerxes') {
      setCustomAgentId(agent.id)
      setCustomCommand(agent.command ?? (agent.id === 'antigravity' ? 'agy' : agent.id === 'claude-code' ? 'claude-agent-acp' : ''))
      setCustomArgs(agent.args?.join(' ') ?? (agent.id === 'antigravity' ? 'acp' : ''))
    } else {
      setCustomAgentId('custom-acp')
      setCustomCommand('')
      setCustomArgs('')
    }
    setCustomOpen(true)
  }

  const submitCustom = async (event: FormEvent): Promise<void> => {
    event.preventDefault()
    const rawCommand = customCommand.trim()
    if (!rawCommand || connecting) return
    const tokens = parseCustomArgs(rawCommand)
    const command = tokens[0] ?? rawCommand
    const inlineArgs = tokens.slice(1)
    const extraArgs = parseCustomArgs(customArgs)
    const args = [...inlineArgs, ...extraArgs]
    const targetId = customAgentId.trim() || 'custom-acp'
    const payload = args.length > 0 ? { command, args } : { command }
    const ok = await (onConnect ? onConnect(targetId, payload) : store.connectAcpAgent(targetId, payload))
    if (ok) close()
  }

  const onPopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      if (customOpen) setCustomOpen(false)
      else close()
    }
  }

  return (
    <div className={`chipanchor composer__runtime${compact ? ' composer__runtime--compact' : ''}`}>
      <button
        ref={triggerRef}
        type="button"
        className={`cchip composer__text acp-chip${binding ? ' is-external' : ''}${connecting ? ' is-connecting' : ''}${open ? ' is-open' : ''}`}
        data-provider={activeProvider}
        data-connected={binding ? 'true' : undefined}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`Agent runtime: ${activeLabel}${binding ? ` (${transportBadgeLabel(binding.transport)})` : ' (Native)'}`}
        title={
          binding
            ? `Running via ${binding.name} (${transportBadgeLabel(binding.transport)}). Click to switch runtime.`
            : 'Agent runtime: Xerxes (Native). Click to switch to Claude Code, Antigravity, or custom ACP.'
        }
        onClick={toggle}
      >
        <RuntimeBrandIcon
          provider={activeProvider}
          size={14}
          className="acp-chip__glyph"
        />
        <span className="acp-chip__label">{connecting ? 'Connecting…' : activeLabel}</span>
        {binding && <span className="acp-chip__live" aria-hidden="true" />}
        <Icon name="caretDown" size={10} />
      </button>

      <PickerLayer>
        {open && (
          <>
            <div className="backdrop backdrop--clear" onClick={close} />
            <div
              ref={popupRef}
              className={`acp-pop${customOpen ? ' is-custom-open' : ''}`}
              role="dialog"
              aria-label="Agent runtime"
              tabIndex={-1}
              onKeyDown={onPopupKeyDown}
            >
              {snap.acpError && (
                <div className="acp-pop__error" role="alert">
                  <span>{snap.acpError}</span>
                  <button
                    type="button"
                    aria-label="Dismiss runtime error"
                    onClick={() => store.clearAcpError()}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              )}

              <div className="acp-pop__list" role="listbox" aria-label="Available agent runtimes">
                {agents.map(agent => {
                  const isActive = activeId === agent.id
                  return (
                    <div
                      key={agent.id}
                      className={`acp-row${isActive ? ' is-active' : ''}${!agent.available ? ' is-missing' : ''}`}
                    >
                      <button
                        type="button"
                        role="option"
                        aria-selected={isActive}
                        title={runtimeTooltip(agent)}
                        disabled={connecting || (!online && agent.id !== 'xerxes')}
                        className="acp-row__btn"
                        onClick={() => void selectAgent(agent)}
                      >
                        <span className="acp-row__glyph" data-provider={agent.provider}>
                          <RuntimeBrandIcon provider={agent.provider} size={16} />
                        </span>
                        <span className="acp-row__body">
                          <span className="acp-row__name">{agent.name}</span>
                          <span className="acp-row__sub">{runtimeSubtitle(agent)}</span>
                        </span>
                        <span className="acp-row__check" aria-hidden="true">
                          {isActive ? <Icon name="check" size={13} /> : null}
                        </span>
                      </button>
                    </div>
                  )
                })}
              </div>

              <div className="acp-pop__custom">
                {!customOpen ? (
                  <button
                    type="button"
                    className="acp-custom__toggle"
                    disabled={!online || connecting}
                    onClick={() => openCustomFor()}
                  >
                    <span className="acp-row__glyph" data-provider="acp">
                      <RuntimeBrandIcon provider="acp" size={16} />
                    </span>
                    <span>Custom ACP…</span>
                  </button>
                ) : (
                  <form className="acp-custom__form" onSubmit={event => void submitCustom(event)}>
                    <div className="acp-custom__head">
                      <RuntimeBrandIcon provider="acp" size={14} />
                      <strong>Connect custom ACP</strong>
                    </div>
                    <label>
                      Command
                      <input
                        ref={commandInputRef}
                        type="text"
                        className="acp-custom__input"
                        placeholder="e.g. agy"
                        spellCheck={false}
                        value={customCommand}
                        onChange={event => setCustomCommand(event.target.value)}
                      />
                    </label>
                    <label>
                      Arguments (optional)
                      <input
                        type="text"
                        className="acp-custom__input"
                        placeholder="e.g. acp --stdio"
                        spellCheck={false}
                        value={customArgs}
                        onChange={event => setCustomArgs(event.target.value)}
                      />
                    </label>
                    <div className="acp-custom__actions">
                      <button
                        type="button"
                        className="acp-custom__cancel"
                        onClick={() => setCustomOpen(false)}
                      >
                        Cancel
                      </button>
                      <button
                        type="submit"
                        className="acp-custom__submit"
                        disabled={!online || connecting || !customCommand.trim()}
                      >
                        {connecting ? 'Connecting…' : 'Connect'}
                      </button>
                    </div>
                  </form>
                )}
              </div>
            </div>
          </>
        )}
      </PickerLayer>
    </div>
  )
}

export interface AcpModelPickerProps {
  readonly snap: Snapshot
  readonly compact?: boolean
  readonly defaultOpen?: boolean
  readonly onSelectModel?: (modelId: string) => Promise<boolean> | boolean
}

export function AcpModelPicker({
  snap,
  compact = false,
  defaultOpen = false,
  onSelectModel,
}: AcpModelPickerProps): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const [open, setOpen] = useState(defaultOpen)
  const [query, setQuery] = useState('')
  const [pending, setPending] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  const filterRef = useRef<HTMLInputElement>(null)

  const models: readonly AcpExternalModelOption[] = binding?.models ?? []
  const hasModels = models.length > 0
  const showFilter = models.length > 6
  const online = snap.connection === 'online'
  const busy = pending || Boolean(snap.acpConnecting)

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return models
    return models.filter(
      option =>
        option.name.toLowerCase().includes(needle) ||
        option.id.toLowerCase().includes(needle) ||
        (option.description?.toLowerCase().includes(needle) ?? false),
    )
  }, [models, query])

  useAnchoredRuntimePopup(open && hasModels, triggerRef, popupRef, 'right')

  useEffect(() => {
    if (!open || !hasModels) return
    if (showFilter) filterRef.current?.focus()
    else popupRef.current?.focus()
  }, [open, hasModels, showFilter])

  useEffect(() => {
    if (!hasModels && open) setOpen(false)
  }, [hasModels, open])

  const close = (): void => {
    setOpen(false)
    setQuery('')
    triggerRef.current?.focus()
  }

  useEscapeClose(open && hasModels, close)

  if (!binding) return null

  const label = activeAcpModelLabel(binding)
  const activeId = binding.current_model ?? ''

  if (!hasModels) {
    return (
      <div className={`chipanchor composer__model composer__acp-model${compact ? ' composer__acp-model--compact' : ''}`}>
        <span
          className="cchip composer__text acp-model-chip acp-model-chip--static"
          data-provider={binding.provider}
          title={`${binding.name} manages model selection for this ACP session`}
          aria-label={`${binding.name} model: ${label}`}
        >
          <span className="acp-model-chip__label">{label}</span>
        </span>
      </div>
    )
  }

  const toggle = (): void => {
    if (open) close()
    else setOpen(true)
  }

  const pickModel = async (option: AcpExternalModelOption): Promise<void> => {
    if (busy || !online) return
    if (option.id === activeId) {
      close()
      return
    }
    setPending(true)
    try {
      const ok = await (onSelectModel ? onSelectModel(option.id) : store.setAcpModel(option.id))
      if (ok) close()
    } finally {
      setPending(false)
    }
  }

  const onPopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      close()
    }
  }

  return (
    <div className={`chipanchor composer__model composer__acp-model${compact ? ' composer__acp-model--compact' : ''}`}>
      <button
        ref={triggerRef}
        type="button"
        className={`cchip composer__text acp-model-chip${open ? ' is-open' : ''}`}
        data-provider={binding.provider}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`${binding.name} model: ${label}`}
        title={`${binding.name} model: ${label} (click to switch)`}
        disabled={busy}
        onClick={toggle}
      >
        <span className="acp-model-chip__label">{pending ? 'Switching…' : label}</span>
        <Icon name="caretDown" size={10} />
      </button>

      <PickerLayer>
        {open && (
          <>
            <div className="backdrop backdrop--clear" onClick={close} />
            <div
              ref={popupRef}
              className="acp-optpop acp-modelpop"
              role="dialog"
              aria-label={`${binding.name} models`}
              tabIndex={-1}
              onKeyDown={onPopupKeyDown}
            >
              {snap.acpError && (
                <div className="acp-pop__error" role="alert">
                  <span>{snap.acpError}</span>
                  <button
                    type="button"
                    aria-label="Dismiss runtime error"
                    onClick={() => store.clearAcpError()}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              )}

              {showFilter && (
                <label className="acp-optpop__search">
                  <Icon name="search" size={13} />
                  <input
                    ref={filterRef}
                    type="text"
                    className="acp-optpop__filter"
                    aria-label={`Filter ${binding.name} models`}
                    placeholder="Filter models…"
                    spellCheck={false}
                    value={query}
                    onChange={event => setQuery(event.target.value)}
                  />
                </label>
              )}

              <div className="acp-optpop__list" role="listbox" aria-label={`${binding.name} models`}>
                {filtered.length === 0 ? (
                  <div className="acp-optpop__empty">No matching models</div>
                ) : (
                  filtered.map(option => {
                    const isActive = option.id === activeId
                    const showId = !option.description && shouldShowSecondaryId(option.name, option.id)
                    return (
                      <button
                        key={option.id}
                        type="button"
                        role="option"
                        aria-selected={isActive}
                        title={option.id}
                        disabled={busy || !online}
                        className={`acp-opt-row${isActive ? ' is-active' : ''}`}
                        onClick={() => void pickModel(option)}
                      >
                        <span className="acp-opt-row__body">
                          <span className="acp-opt-row__name">{option.name}</span>
                          {option.description ? (
                            <span className="acp-opt-row__desc">{option.description}</span>
                          ) : showId ? (
                            <span className="acp-opt-row__id">{option.id}</span>
                          ) : null}
                        </span>
                        <span className="acp-opt-row__check" aria-hidden="true">
                          {isActive ? <Icon name="check" size={13} /> : null}
                        </span>
                      </button>
                    )
                  })
                )}
              </div>
            </div>
          </>
        )}
      </PickerLayer>
    </div>
  )
}

export interface AcpThinkingPickerProps {
  readonly snap: Snapshot
  readonly compact?: boolean
  readonly defaultOpen?: boolean
  readonly onSelectLevel?: (levelId: string, configId: string) => Promise<boolean> | boolean
}

export function AcpThinkingPicker({
  snap,
  compact = false,
  defaultOpen = false,
  onSelectLevel,
}: AcpThinkingPickerProps): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const [open, setOpen] = useState(defaultOpen)
  const [pending, setPending] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)

  const levels: readonly AcpExternalThoughtLevelOption[] = binding?.thought_levels ?? []
  const hasLevels = levels.length > 0
  const configId = binding?.thought_level_config_id ?? 'thought_level'
  const online = snap.connection === 'online'
  const busy = pending || Boolean(snap.acpConnecting)

  useAnchoredRuntimePopup(open && hasLevels, triggerRef, popupRef, 'right')

  useEffect(() => {
    if (!open || !hasLevels) return
    popupRef.current?.focus()
  }, [open, hasLevels])

  useEffect(() => {
    if (!hasLevels && open) setOpen(false)
  }, [hasLevels, open])

  const close = (): void => {
    setOpen(false)
    triggerRef.current?.focus()
  }

  useEscapeClose(open && hasLevels, close)

  if (!binding || !hasLevels) return null

  const label = activeAcpThoughtLevelLabel(binding) ?? levels[0]?.name ?? 'Thinking'
  const activeId = binding.thought_level ?? ''

  const toggle = (): void => {
    if (open) close()
    else setOpen(true)
  }

  const pickLevel = async (option: AcpExternalThoughtLevelOption): Promise<void> => {
    if (busy || !online) return
    if (option.id === activeId) {
      close()
      return
    }
    setPending(true)
    try {
      const ok = await (
        onSelectLevel
          ? onSelectLevel(option.id, configId)
          : store.setAcpConfigOption(configId, option.id)
      )
      if (ok) close()
    } finally {
      setPending(false)
    }
  }

  const onPopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      close()
    }
  }

  return (
    <div className={`chipanchor composer__acp-thinking${compact ? ' composer__acp-thinking--compact' : ''}`}>
      <button
        ref={triggerRef}
        type="button"
        className={`cchip composer__text acp-thinking-chip${open ? ' is-open' : ''}`}
        data-provider={binding.provider}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`${binding.name} thinking level: ${label}`}
        title={`${binding.name} thinking level: ${label} (click to switch)`}
        disabled={busy}
        onClick={toggle}
      >
        <span className="acp-thinking-chip__label">{pending ? 'Switching…' : label}</span>
        <Icon name="caretDown" size={10} />
      </button>

      <PickerLayer>
        {open && (
          <>
            <div className="backdrop backdrop--clear" onClick={close} />
            <div
              ref={popupRef}
              className="acp-optpop acp-thinkingpop"
              role="dialog"
              aria-label={`${binding.name} thinking level`}
              tabIndex={-1}
              onKeyDown={onPopupKeyDown}
            >
              {snap.acpError && (
                <div className="acp-pop__error" role="alert">
                  <span>{snap.acpError}</span>
                  <button
                    type="button"
                    aria-label="Dismiss runtime error"
                    onClick={() => store.clearAcpError()}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              )}

              <div className="acp-optpop__list" role="listbox" aria-label={`${binding.name} thinking levels`}>
                {levels.map(option => {
                  const isActive = option.id === activeId
                  return (
                    <button
                      key={option.id}
                      type="button"
                      role="option"
                      aria-selected={isActive}
                      disabled={busy || !online}
                      className={`acp-opt-row${isActive ? ' is-active' : ''}`}
                      onClick={() => void pickLevel(option)}
                    >
                      <span className="acp-opt-row__body">
                        <span className="acp-opt-row__name">{option.name}</span>
                        {option.description ? (
                          <span className="acp-opt-row__desc">{option.description}</span>
                        ) : null}
                      </span>
                      <span className="acp-opt-row__check" aria-hidden="true">
                        {isActive ? <Icon name="check" size={13} /> : null}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          </>
        )}
      </PickerLayer>
    </div>
  )
}

export interface AcpModePickerProps {
  readonly snap: Snapshot
  readonly compact?: boolean
  readonly defaultOpen?: boolean
  readonly onSelectMode?: (modeId: string) => Promise<boolean> | boolean
}

export function AcpModePicker({
  snap,
  compact = false,
  defaultOpen = false,
  onSelectMode,
}: AcpModePickerProps): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const [open, setOpen] = useState(defaultOpen)
  const [query, setQuery] = useState('')
  const [pending, setPending] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  const filterRef = useRef<HTMLInputElement>(null)

  const modes: readonly AcpExternalModeOption[] = binding?.modes ?? []
  const hasModes = modes.length > 0
  const showFilter = modes.length > 6
  const online = snap.connection === 'online'
  const busy = pending || Boolean(snap.acpConnecting)

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return modes
    return modes.filter(
      option =>
        option.name.toLowerCase().includes(needle) ||
        option.id.toLowerCase().includes(needle) ||
        (option.description?.toLowerCase().includes(needle) ?? false),
    )
  }, [modes, query])

  useAnchoredRuntimePopup(open && hasModes, triggerRef, popupRef, 'right')

  useEffect(() => {
    if (!open || !hasModes) return
    if (showFilter) filterRef.current?.focus()
    else popupRef.current?.focus()
  }, [open, hasModes, showFilter])

  useEffect(() => {
    if (!hasModes && open) setOpen(false)
  }, [hasModes, open])

  const close = (): void => {
    setOpen(false)
    setQuery('')
    triggerRef.current?.focus()
  }

  useEscapeClose(open && hasModes, close)

  if (!binding || !hasModes) return null

  const label = activeAcpModeLabel(binding)
  const activeId = binding.current_mode ?? ''

  const toggle = (): void => {
    if (open) close()
    else setOpen(true)
  }

  const pickMode = async (option: AcpExternalModeOption): Promise<void> => {
    if (busy || !online) return
    if (option.id === activeId) {
      close()
      return
    }
    setPending(true)
    try {
      const ok = await (onSelectMode ? onSelectMode(option.id) : store.setAcpMode(option.id))
      if (ok) close()
    } finally {
      setPending(false)
    }
  }

  const onPopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      close()
    }
  }

  return (
    <div className={`chipanchor composer__acp-mode${compact ? ' composer__acp-mode--compact' : ''}`}>
      <button
        ref={triggerRef}
        type="button"
        className={`cchip composer__text acp-mode-chip${open ? ' is-open' : ''}`}
        data-provider={binding.provider}
        data-mode={activeId || undefined}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`${binding.name} mode: ${label}`}
        title={`${binding.name} mode: ${label} (click to switch)`}
        disabled={busy}
        onClick={toggle}
      >
        <span className="acp-mode-chip__label">{pending ? 'Switching…' : label}</span>
        <Icon name="caretDown" size={10} />
      </button>

      <PickerLayer>
        {open && (
          <>
            <div className="backdrop backdrop--clear" onClick={close} />
            <div
              ref={popupRef}
              className="acp-optpop acp-modepop"
              role="dialog"
              aria-label={`${binding.name} modes`}
              tabIndex={-1}
              onKeyDown={onPopupKeyDown}
            >
              {snap.acpError && (
                <div className="acp-pop__error" role="alert">
                  <span>{snap.acpError}</span>
                  <button
                    type="button"
                    aria-label="Dismiss runtime error"
                    onClick={() => store.clearAcpError()}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              )}

              {showFilter && (
                <label className="acp-optpop__search">
                  <Icon name="search" size={13} />
                  <input
                    ref={filterRef}
                    type="text"
                    className="acp-optpop__filter"
                    aria-label={`Filter ${binding.name} modes`}
                    placeholder="Filter modes…"
                    spellCheck={false}
                    value={query}
                    onChange={event => setQuery(event.target.value)}
                  />
                </label>
              )}

              <div className="acp-optpop__list" role="listbox" aria-label={`${binding.name} modes`}>
                {filtered.length === 0 ? (
                  <div className="acp-optpop__empty">No matching modes</div>
                ) : (
                  filtered.map(option => {
                    const isActive = option.id === activeId
                    return (
                      <button
                        key={option.id}
                        type="button"
                        role="option"
                        aria-selected={isActive}
                        disabled={busy || !online}
                        className={`acp-opt-row${isActive ? ' is-active' : ''}`}
                        onClick={() => void pickMode(option)}
                      >
                        <span className="acp-opt-row__body">
                          <span className="acp-opt-row__name">{option.name}</span>
                          {option.description ? (
                            <span className="acp-opt-row__desc">{option.description}</span>
                          ) : null}
                        </span>
                        <span className="acp-opt-row__check" aria-hidden="true">
                          {isActive ? <Icon name="check" size={13} /> : null}
                        </span>
                      </button>
                    )
                  })
                )}
              </div>
            </div>
          </>
        )}
      </PickerLayer>
    </div>
  )
}

export interface AcpConfigOptionPickerProps {
  readonly snap: Snapshot
  readonly option: AcpConfigOption
  readonly compact?: boolean
  readonly defaultOpen?: boolean
  readonly onSelectValue?: (configId: string, value: string | boolean) => Promise<boolean> | boolean
}

/** Generic Claude Code-style footer picker for any additional select/boolean `configOptions` an ACP agent advertises. */
export function AcpConfigOptionPicker({
  snap,
  option,
  compact = false,
  defaultOpen = false,
  onSelectValue,
}: AcpConfigOptionPickerProps): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const [open, setOpen] = useState(defaultOpen)
  const [query, setQuery] = useState('')
  const [pending, setPending] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  const filterRef = useRef<HTMLInputElement>(null)

  const isBoolean = option.type === 'boolean'
  const choices = option.options
  const hasChoices = !isBoolean && choices.length > 0
  const showFilter = hasChoices && choices.length > 6
  const online = snap.connection === 'online'
  const busy = pending || Boolean(snap.acpConnecting)

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return choices
    return choices.filter(
      item =>
        item.name.toLowerCase().includes(needle)
        || item.value.toLowerCase().includes(needle)
        || (item.description?.toLowerCase().includes(needle) ?? false)
        || (item.group?.toLowerCase().includes(needle) ?? false),
    )
  }, [choices, query])
  const grouped = useMemo(() => groupAcpConfigSelectOptions(filtered), [filtered])
  const hasNamedGroups = grouped.some(entry => entry.group !== null)

  useAnchoredRuntimePopup(open && hasChoices, triggerRef, popupRef, 'right')

  useEffect(() => {
    if (!open || !hasChoices) return
    if (showFilter) filterRef.current?.focus()
    else popupRef.current?.focus()
  }, [open, hasChoices, showFilter])

  useEffect(() => {
    if (!hasChoices && open) setOpen(false)
  }, [hasChoices, open])

  const close = (): void => {
    setOpen(false)
    setQuery('')
    triggerRef.current?.focus()
  }

  useEscapeClose(open && hasChoices, close)

  if (!binding) return null

  const label = activeAcpConfigOptionLabel(option)

  if (isBoolean) {
    const enabled = isAcpConfigOptionEnabled(option)
    const toggleBool = async (): Promise<void> => {
      if (busy || !online) return
      setPending(true)
      try {
        await (onSelectValue ? onSelectValue(option.id, !enabled) : store.setAcpConfigOption(option.id, !enabled))
      } finally {
        setPending(false)
      }
    }
    return (
      <div
        className={`chipanchor composer__acp-config composer__acp-config--bool${compact ? ' composer__acp-config--compact' : ''}`}
        data-config-id={option.id}
      >
        <button
          type="button"
          role="switch"
          aria-checked={enabled}
          aria-label={`${option.name}: ${label}`}
          className={`cchip composer__text acp-config-chip acp-config-chip--toggle${enabled ? ' is-on' : ''}`}
          data-provider={binding.provider}
          title={`${option.name}: ${label}${option.description ? ` (${option.description})` : ''} · click to toggle`}
          disabled={busy || !online}
          onClick={() => void toggleBool()}
        >
          <span className="acp-config-chip__label">{pending ? 'Updating…' : `${option.name}: ${label}`}</span>
        </button>
      </div>
    )
  }

  if (!hasChoices) return null

  const activeValue = String(option.current_value ?? '')

  const toggle = (): void => {
    if (open) close()
    else setOpen(true)
  }

  const pickValue = async (value: string): Promise<void> => {
    if (busy || !online) return
    if (value === activeValue) {
      close()
      return
    }
    setPending(true)
    try {
      const ok = await (
        onSelectValue
          ? onSelectValue(option.id, value)
          : store.setAcpConfigOption(option.id, value)
      )
      if (ok) close()
    } finally {
      setPending(false)
    }
  }

  const onPopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      close()
    }
  }

  return (
    <div
      className={`chipanchor composer__acp-config${compact ? ' composer__acp-config--compact' : ''}`}
      data-config-id={option.id}
    >
      <button
        ref={triggerRef}
        type="button"
        className={`cchip composer__text acp-config-chip${open ? ' is-open' : ''}`}
        data-provider={binding.provider}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`${option.name}: ${label}`}
        title={`${option.name}: ${label}${option.description ? ` (${option.description})` : ''} · click to switch`}
        disabled={busy}
        onClick={toggle}
      >
        <span className="acp-config-chip__label">{pending ? 'Switching…' : label}</span>
        <Icon name="caretDown" size={10} />
      </button>

      <PickerLayer>
        {open && (
          <>
            <div className="backdrop backdrop--clear" onClick={close} />
            <div
              ref={popupRef}
              className="acp-optpop acp-configpop"
              role="dialog"
              aria-label={`${binding.name} ${option.name}`}
              tabIndex={-1}
              onKeyDown={onPopupKeyDown}
            >
              {snap.acpError && (
                <div className="acp-pop__error" role="alert">
                  <span>{snap.acpError}</span>
                  <button
                    type="button"
                    aria-label="Dismiss runtime error"
                    onClick={() => store.clearAcpError()}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              )}

              {showFilter ? (
                <label className="acp-optpop__search">
                  <Icon name="search" size={13} />
                  <input
                    ref={filterRef}
                    type="text"
                    className="acp-optpop__filter"
                    aria-label={`Filter ${option.name}`}
                    placeholder={`Filter ${option.name.toLowerCase()}…`}
                    spellCheck={false}
                    value={query}
                    onChange={event => setQuery(event.target.value)}
                  />
                </label>
              ) : (
                <div className="acp-optpop__caption">{option.name}</div>
              )}

              <div className="acp-optpop__list" role="listbox" aria-label={option.name}>
                {filtered.length === 0 ? (
                  <div className="acp-optpop__empty">No matching options</div>
                ) : (
                  grouped.map(groupBucket => (
                    <div
                      key={groupBucket.group ?? '__default__'}
                      className="acp-optpop__section"
                      role={hasNamedGroups && groupBucket.group ? 'group' : undefined}
                      aria-label={hasNamedGroups && groupBucket.group ? groupBucket.group : undefined}
                    >
                      {hasNamedGroups && groupBucket.group && (
                        <div className="acp-optpop__group" role="presentation">{groupBucket.group}</div>
                      )}
                      {groupBucket.options.map(choice => {
                        const isActive = choice.value === activeValue
                        const showId = !choice.description && shouldShowSecondaryId(choice.name, choice.value)
                        return (
                          <button
                            key={choice.value}
                            type="button"
                            role="option"
                            aria-selected={isActive}
                            title={choice.value}
                            disabled={busy || !online}
                            className={`acp-opt-row${isActive ? ' is-active' : ''}`}
                            onClick={() => void pickValue(choice.value)}
                          >
                            <span className="acp-opt-row__body">
                              <span className="acp-opt-row__name">{choice.name}</span>
                              {choice.description ? (
                                <span className="acp-opt-row__desc">{choice.description}</span>
                              ) : showId ? (
                                <span className="acp-opt-row__id">{choice.value}</span>
                              ) : null}
                            </span>
                            <span className="acp-opt-row__check" aria-hidden="true">
                              {isActive ? <Icon name="check" size={13} /> : null}
                            </span>
                          </button>
                        )
                      })}
                    </div>
                  ))
                )}
              </div>
            </div>
          </>
        )}
      </PickerLayer>
    </div>
  )
}

export function AcpExtraConfigPickers({
  snap,
  compact = false,
}: {
  readonly snap: Snapshot
  readonly compact?: boolean
}): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  if (!binding) return null
  const extras = extraAcpConfigOptions(binding)
  if (extras.length === 0) return null
  return (
    <>
      {extras.map(option => (
        <AcpConfigOptionPicker key={option.id} snap={snap} option={option} compact={compact} />
      ))}
    </>
  )
}

export interface AcpActiveBannerProps {
  readonly snap: Snapshot
  readonly onDisconnect?: () => Promise<boolean> | boolean
  readonly onRetry?: () => Promise<boolean> | boolean
  readonly onReconnect?: (binding: AcpSessionBinding) => Promise<boolean> | boolean
  readonly onDismissError?: () => void
}

/** Detect auth errors on Antigravity ACP so the inline banner can surface the exact login command. */
export function isAcpAuthError(message: string): boolean {
  return /\b(auth(?:entication|orization)?\s+required|unauthenticated|not signed in|sign\s*in|login\s+required|-32000)\b/i.test(message)
}

function formatTerminalAuthCommand(
  method: AcpAuthMethodInfo,
  result?: { readonly command?: string; readonly args?: readonly string[] },
): string {
  const quote = (token: string): string => (/^[a-zA-Z0-9_./:=,+-]+$/.test(token) ? token : JSON.stringify(token))
  const metaTerm =
    method.meta?.['terminal-auth'] && typeof method.meta['terminal-auth'] === 'object' && !Array.isArray(method.meta['terminal-auth'])
      ? (method.meta['terminal-auth'] as Readonly<Record<string, unknown>>)
      : null
  const command =
    result?.command?.trim()
    || (typeof metaTerm?.command === 'string' && metaTerm.command.trim() ? metaTerm.command.trim() : '')
  const args =
    result?.args && result.args.length > 0
      ? result.args
      : method.args && method.args.length > 0
        ? method.args
        : Array.isArray(metaTerm?.args)
          ? metaTerm.args.filter((entry): entry is string => typeof entry === 'string')
          : []
  if (command) return [quote(command), ...args.map(quote)].join(' ')
  if (args.length > 0) return args.map(quote).join(' ')
  return ''
}

function isTerminalAuthMethod(method: AcpAuthMethodInfo): boolean {
  if (method.type?.trim().toLowerCase() === 'terminal') return true
  return Boolean(method.meta && 'terminal-auth' in method.meta)
}

export interface AntigravityLoginDialogProps {
  readonly open: boolean
  readonly onClose: () => void
  readonly onSuccess: () => Promise<unknown> | unknown
}

/**
 * Interactive native `agy acp --login` dialog for both local and remote SSH hosts.
 * Runs `agy acp --login` on the active daemon host (never copying or scraping tokens),
 * displays the official Google OAuth URL, accepts the pasted authorization code when
 * running headless/SSH, and connects Antigravity as soon as `agy` exits cleanly.
 */
export function AntigravityLoginDialog({
  open,
  onClose,
  onSuccess,
}: AntigravityLoginDialogProps): ReactElement | null {
  const [status, setStatus] = useState<AcpLoginStatus | null>(null)
  const [code, setCode] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const activeLoginIdRef = useRef('')
  const completedRef = useRef(false)

  useEffect(() => {
    if (!open) {
      if (activeLoginIdRef.current) {
        void store.cancelAcpLogin(activeLoginIdRef.current)
        activeLoginIdRef.current = ''
      }
      setStatus(null)
      setCode('')
      setSubmitting(false)
      setError('')
      completedRef.current = false
      return
    }

    let live = true
    completedRef.current = false
    setStatus({ ok: true, login_id: '', phase: 'starting', needs_code: false })
    setCode('')
    setSubmitting(false)
    setError('')

    let pollTimer: ReturnType<typeof setInterval> | undefined
    const stopPoll = () => {
      if (pollTimer !== undefined) {
        clearInterval(pollTimer)
        pollTimer = undefined
      }
    }

    const handleComplete = () => {
      if (completedRef.current || !live) return
      completedRef.current = true
      stopPoll()
      activeLoginIdRef.current = ''
      onClose()
      void onSuccess()
    }

    void store.startAcpLogin('antigravity').then(initial => {
      if (!live) {
        if (initial.login_id) void store.cancelAcpLogin(initial.login_id)
        return
      }
      activeLoginIdRef.current = initial.login_id
      setStatus(initial)
      if (initial.phase === 'done') {
        handleComplete()
        return
      }
      if (initial.phase === 'error' || !initial.ok) {
        setError(initial.error || 'Could not start Antigravity sign-in.')
        return
      }
      if (initial.login_id) {
        pollTimer = setInterval(() => {
          const currentId = activeLoginIdRef.current
          if (!live || !currentId) return
          void store.pollAcpLogin(currentId).then(next => {
            if (!live) return
            setStatus(next)
            if (next.phase === 'done') {
              handleComplete()
            } else if (next.phase === 'error' || !next.ok) {
              stopPoll()
              setError(next.error || 'Antigravity sign-in failed.')
            }
          })
        }, 800)
      }
    })

    return () => {
      live = false
      stopPoll()
      if (activeLoginIdRef.current && !completedRef.current) {
        void store.cancelAcpLogin(activeLoginIdRef.current)
        activeLoginIdRef.current = ''
      }
    }
  }, [open, attempt])

  if (!open) return null

  const authUrl = status?.authorization_url ?? ''
  const isError = status?.phase === 'error' || Boolean(error)
  const isStarting = !status || status.phase === 'starting'
  const showCodeField = Boolean(authUrl) && !isError

  const openSignInUrl = (): void => {
    if (!authUrl) return
    if (typeof window !== 'undefined' && window.xerxes?.openExternal) {
      void window.xerxes.openExternal(authUrl).catch(() => undefined)
      return
    }
    if (typeof window !== 'undefined' && typeof window.open === 'function') {
      window.open(authUrl, '_blank', 'noopener,noreferrer')
    }
  }

  const handleConfirm = async (): Promise<void> => {
    if (isError) {
      setAttempt(value => value + 1)
      return
    }
    const loginId = activeLoginIdRef.current || status?.login_id || ''
    if (!loginId) return
    const trimmed = code.trim()
    if (!trimmed) {
      setError('Paste the authorization code or callback URL from Google.')
      return
    }
    setSubmitting(true)
    setError('')
    try {
      const next = await store.submitAcpLoginCode(loginId, trimmed)
      setStatus(next)
      if (next.phase === 'done') {
        completedRef.current = true
        activeLoginIdRef.current = ''
        onClose()
        void onSuccess()
      } else if (next.phase === 'error' || !next.ok) {
        setError(next.error || 'Antigravity could not verify the authorization code.')
      }
    } finally {
      setSubmitting(false)
    }
  }

  const handleCancel = (): void => {
    if (activeLoginIdRef.current) {
      void store.cancelAcpLogin(activeLoginIdRef.current)
      activeLoginIdRef.current = ''
    }
    onClose()
  }

  return (
    <ActionDialog
      title="Login with Antigravity"
      confirmLabel={isError ? 'Try again' : 'Verify & connect'}
      busyLabel="Verifying sign-in…"
      busy={submitting || status?.phase === 'verifying'}
      disabled={!isError && (isStarting || !code.trim())}
      error={error}
      onConfirm={() => void handleConfirm()}
      onCancel={handleCancel}
    >
      {isStarting && !authUrl && !isError ? (
        <p role="status">Starting Antigravity sign-in (<code>agy acp --login</code>)…</p>
      ) : authUrl ? (
        <div className="acp-login-flow">
          <p>
            Open the Google sign-in link below in your browser
            {status?.needs_code
              ? ', then paste the authorization code (or landing URL) here.'
              : '. If Google shows an authorization code instead of redirecting automatically, paste it below.'}
          </p>
          <div className="acp-login-flow__linkrow">
            <button type="button" className="btn btn--solid" onClick={openSignInUrl}>
              Open Google sign-in
            </button>
            <CopyButton text={authUrl} label="Copy link" />
          </div>
          <label className="acp-login-flow__field">
            <span>Google sign-in URL</span>
            <input
              type="text"
              className="acp-login-flow__url"
              readOnly
              aria-label="Google sign-in URL"
              value={authUrl}
              onFocus={event => event.currentTarget.select()}
            />
          </label>
          {showCodeField && (
            <label className="acp-login-flow__field">
              <span>Authorization code or callback URL</span>
              <input
                type="text"
                className="acp-login-flow__code"
                aria-label="Authorization code"
                placeholder="Paste the code or full callback URL from Google"
                spellCheck={false}
                autoComplete="off"
                value={code}
                disabled={submitting}
                onChange={event => {
                  setCode(event.target.value)
                  if (error) setError('')
                }}
                onKeyDown={event => {
                  if (event.key === 'Enter' && code.trim() && !submitting) {
                    event.preventDefault()
                    void handleConfirm()
                  }
                }}
              />
            </label>
          )}
        </div>
      ) : (
        <p className="studio-muted">
          Signs in directly through Antigravity on this host using <code>agy acp --login</code>.
        </p>
      )}
    </ActionDialog>
  )
}

/**
 * Quiet Claude Code-style composer notice bar for ACP errors/auth recovery
 * and saved-session reconnects. Returns null during normal connected operation
 * so the borderless runtime selector and Environment rail stay calm and uncluttered.
 */
export function AcpActiveBanner({
  snap,
  onDisconnect,
  onRetry,
  onReconnect,
  onDismissError,
}: AcpActiveBannerProps): ReactElement | null {
  const binding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const savedBinding = !binding && snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native'
    ? snap.savedAcpBinding
    : null
  const acpError = snap.acpError?.trim() || ''
  const authMethods: readonly AcpAuthMethodInfo[] = snap.acpAuthMethods?.length
    ? snap.acpAuthMethods
    : snap.acpAuthRequired && binding?.capabilities?.auth_methods?.length
      ? binding.capabilities.auth_methods
      : []
  const isAntigravityAuthError =
    Boolean(acpError)
    && isAcpAuthError(acpError)
    && (/\b(antigravity|agy)\b/i.test(acpError)
      || binding?.provider === 'antigravity'
      || (!binding && savedBinding?.provider === 'antigravity'))
  const [agyLoginOpen, setAgyLoginOpen] = useState(false)
  const [authBusyId, setAuthBusyId] = useState<string | null>(null)
  const [terminalCommand, setTerminalCommand] = useState<{ readonly label: string; readonly command: string } | null>(null)

  useEffect(() => {
    setTerminalCommand(null)
    setAuthBusyId(null)
  }, [acpError, authMethods.length])

  if (!acpError && !savedBinding) return null

  const connecting = Boolean(snap.acpConnecting)
  const online = snap.connection === 'online'
  const showAuthHint =
    isAntigravityAuthError
    && !/agy acp --login/i.test(acpError)
    && authMethods.length === 0
  const canRetry = Boolean(
    onRetry
    || binding
    || savedBinding
    || store.hasRetryableAcpTarget()
    || isAcpAuthError(acpError)
    || /\b(antigravity|agy|claude)\b/i.test(acpError),
  )

  const runAuthMethod = async (method: AcpAuthMethodInfo): Promise<void> => {
    if (authBusyId || connecting || !online) return
    if (isAntigravityAuthError && isTerminalAuthMethod(method)) {
      setAgyLoginOpen(true)
      return
    }
    setAuthBusyId(method.id)
    try {
      const result = await store.authenticateAcp(method.id)
      if (!result.ok) return
      if (result.mode === 'terminal' || isTerminalAuthMethod(method)) {
        const cmd = formatTerminalAuthCommand(method, result)
        setTerminalCommand({
          label: result.label || method.name,
          command: cmd || `${method.id}`,
        })
        return
      }
      await (onRetry ? onRetry() : store.retryAcpConnect())
    } finally {
      setAuthBusyId(null)
    }
  }

  if (acpError) {
    // Antigravity's native terminal auth method opens the exact same interactive
    // `AntigravityLoginDialog` as "Login with Antigravity"; deduplicate it so the
    // banner never stacks duplicate login buttons.
    const visibleAuthMethods = isAntigravityAuthError
      ? authMethods.filter(method => !isTerminalAuthMethod(method))
      : authMethods
    return (
      <>
        <div className="acp-banner acp-banner--error" role="alert">
          <div className="acp-banner__head">
            <span className="acp-banner__icon" aria-hidden="true">
              <Icon name="warning" size={14} />
            </span>
            <span className="acp-banner__text acp-banner__text--wrap">
              <span>{acpError}</span>
              {showAuthHint && (
                <span className="acp-banner__hint">
                  {' '}Use Login with Antigravity or run <code>agy acp --login</code> in your terminal, then select Retry.
                </span>
              )}
              {terminalCommand && (
                <span className="acp-banner__termcmd">
                  {' '}Run <code>{terminalCommand.command}</code> in your terminal, then select Retry.{' '}
                  <CopyButton text={terminalCommand.command} label="Copy command" />
                </span>
              )}
            </span>
            <button
              type="button"
              className="acp-banner__dismiss"
              aria-label="Dismiss runtime error"
              title="Dismiss error"
              onClick={() => (onDismissError ? onDismissError() : store.clearAcpError())}
            >
              <Icon name="close" size={12} />
            </button>
          </div>
          <div className="acp-banner__actions">
            {isAntigravityAuthError && (
              <button
                type="button"
                className="acp-banner__switch acp-banner__switch--primary"
                disabled={connecting || !online}
                onClick={() => setAgyLoginOpen(true)}
              >
                Login with Antigravity
              </button>
            )}
            {visibleAuthMethods.map((method, index) => {
              const isTerm = isTerminalAuthMethod(method)
              const termPreview = isTerm ? formatTerminalAuthCommand(method) : ''
              return (
                <button
                  key={method.id}
                  type="button"
                  className={`acp-banner__switch${index === 0 && !isAntigravityAuthError ? ' acp-banner__switch--primary' : ''}`}
                  data-auth-method-id={method.id}
                  data-auth-method-type={isTerm ? 'terminal' : (method.type || 'agent')}
                  title={method.description || (termPreview ? `Run ${termPreview}` : `Authenticate with ${method.name}`)}
                  disabled={connecting || !online || authBusyId !== null}
                  onClick={() => void runAuthMethod(method)}
                >
                  {authBusyId === method.id ? 'Authenticating…' : method.name}
                </button>
              )
            })}
            {canRetry && (
              <button
                type="button"
                className={`acp-banner__switch${isAntigravityAuthError || visibleAuthMethods.length > 0 ? '' : ' acp-banner__switch--primary'}`}
                disabled={connecting || !online}
                onClick={() => void (onRetry ? onRetry() : store.retryAcpConnect())}
              >
                {connecting ? 'Retrying…' : 'Retry'}
              </button>
            )}
            {binding && (
              <button
                type="button"
                className="acp-banner__switch"
                disabled={connecting}
                onClick={() => void (onDisconnect ? onDisconnect() : store.disconnectAcpAgent())}
              >
                Switch to Xerxes
              </button>
            )}
          </div>
        </div>
        <AntigravityLoginDialog
          open={agyLoginOpen}
          onClose={() => setAgyLoginOpen(false)}
          onSuccess={() => (onRetry ? onRetry() : store.retryAcpConnect())}
        />
      </>
    )
  }

  if (savedBinding) {
    return (
      <div className="acp-banner acp-banner--reconnect" role="status" data-provider={savedBinding.provider}>
        <RuntimeBrandIcon provider={savedBinding.provider} size={14} className="acp-banner__glyph" />
        <span className="acp-banner__text">
          Previous runtime: <strong>{savedBinding.name}</strong>
          {savedBinding.external_session_id ? (
            <span className="acp-banner__sid"> · {savedBinding.external_session_id.slice(0, 8)}</span>
          ) : null}
        </span>
        <div className="acp-banner__actions">
          <button
            type="button"
            className="acp-banner__switch acp-banner__switch--primary"
            disabled={connecting || !online}
            onClick={() => void (onReconnect ? onReconnect(savedBinding) : store.reconnectSavedAcp())}
          >
            {connecting ? 'Reconnecting…' : `Reconnect ${savedBinding.name}`}
          </button>
          <button
            type="button"
            className="acp-banner__dismiss"
            aria-label="Dismiss reconnect banner"
            title="Keep using Xerxes"
            onClick={() => store.dismissSavedAcpBinding()}
          >
            <Icon name="close" size={12} />
          </button>
        </div>
      </div>
    )
  }

  return null
}
