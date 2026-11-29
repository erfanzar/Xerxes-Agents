// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { menuDestination } from '../../client/menuNavigation.js'
import { DEFAULT_CLAUDE_CODE_MODELS, DEFAULT_CODEX_MODELS } from '../../acp/companionModels.js'
import { memo, useEffect, useId, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactElement } from 'react'
import {
  AntigravityLoginDialog, activeAcpConfigOptionLabel, activeAcpModeLabel, activeAcpModelLabel, activeAcpThoughtLevelLabel,
  extraAcpConfigOptions, groupAcpConfigSelectOptions, isAcpConfigOptionEnabled, isExternalAcpBinding, parseCustomArgs,
  resolveRuntimeList, runtimeSubtitle,
} from './AcpRuntimePicker.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { openImportChatModal } from './ImportChatModal.js'
import { PickerLayer, bareModelName, DELEGATION_CHOICES } from './Overlays.js'
import { loadStoredStrings, saveStoredStrings, useFixedPlacement } from './pickerPrimitives.js'
import { T3Icon } from './T3Icons.js'
import type { AgentBrandProvider } from './XerxesSprites.js'
import { isCompanionAgent, store, type AcpExternalAgentInfo, type AcpExternalModelOption, type PickerProfile, type Snapshot } from './store.js'
import type { ModelChoice, PermissionMode } from './types.js'
import { XerxesModePane, xerxesListsModels } from './XerxesModePane.js'

export { RuntimeBrandIcon }
const FAVORITES_KEY = 'xerxes.desktop.favoriteModels.v1'
export const FAVORITE_EFFORTS_KEY = 'xerxes.desktop.favoriteThinkingEfforts.v1'
const PERMISSION_OPTIONS: ReadonlyArray<{ readonly id: PermissionMode; readonly label: string; readonly short: string; readonly description: string }> = [
  { id: 'manual', label: 'Ask', short: 'Ask', description: 'Confirm edits and commands' },
  { id: 'auto', label: 'Auto', short: 'Auto', description: 'Auto-approve workspace edits' },
  { id: 'accept-all', label: 'Full access', short: 'Full access', description: 'Run without prompting' },
  { id: 'plan', label: 'Plan only', short: 'Plan only', description: 'Propose plan before changes' },
]
const REASONING_LABELS: Readonly<Record<string, string>> = { xhigh: 'Extra high', off: 'Off', on: 'On', minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High', max: 'Max', ultra: 'Ultra' }
const PERM_LABELS: Readonly<Record<string, string>> = { 'accept-all': 'Full access', auto: 'Auto', manual: 'Ask', plan: 'Plan only' }
const cap = (w: string): string => (w ? w[0]!.toUpperCase() + w.slice(1) : w)
const providerNames: Readonly<Record<string, string>> = {
  openai: 'OpenAI', 'openai-codex': 'OpenAI Codex', openrouter: 'OpenRouter', 'claude-code': 'Claude Code',
}
function profileHeading(profile: PickerProfile): string {
  const provider = providerNames[profile.provider] ?? profile.provider.split('-').map(cap).join(' ')
  const label = profile.label === profile.provider ? provider : profile.label
  if (!provider || label.toLowerCase().includes(provider.toLowerCase())) return `Xerxes · ${label}`
  return `${label} · ${provider}`
}

export const favoriteEffortKey = (r: string, m: string, e: string): string => `${r.trim()}:${m.trim()}:${e.trim()}`
export const loadFavoriteThinkingEfforts = (): string[] => loadStoredStrings(FAVORITE_EFFORTS_KEY)
export const saveFavoriteThinkingEfforts = (keys: readonly string[]): void => saveStoredStrings(FAVORITE_EFFORTS_KEY, keys, 64)
export function toggleFavoriteThinkingEffort(cur: readonly string[], r: string, m: string, e: string): string[] {
  const k = favoriteEffortKey(r, m, e)
  return cur.includes(k) ? cur.filter(i => i !== k) : [k, ...cur]
}
export function preferredFavoriteEffort(favs: readonly string[], r: string, m: string, avail: readonly string[] = []): string | undefined {
  const pre = `${r.trim()}:${m.trim()}:`, ok = avail.length ? new Set(avail) : null
  for (const k of favs) { if (k.startsWith(pre)) { const id = k.slice(pre.length); if (id && (!ok || ok.has(id))) return id } }
}
/** Shortens "Claude Sonnet 4.6" -> "Sonnet 4.6"; "Claude Code" is a product, not a model family, and stays whole. */
export const compactModelTriggerName = (raw: string): string => { const c = bareModelName(raw).trim(); return !c ? 'Choose model' : c.replace(/^(?:Gemini|Claude(?!\s+Code\b)|OpenAI)\s+/i, '').trim() || c }

/**
 * The name the composer shows for the session's model: the model an alias
 * resolves to when the provider says (Claude Code's `default` is "Opus 5.5"),
 * else the provider's own name for it, else the id without its provider
 * prefix. A bare alias like `default` says nothing on its own, so until the
 * catalog arrives it shows the provider instead ("Claude Code").
 */
export function modelChipName(model: string, models: readonly Pick<ModelChoice, 'id' | 'label' | 'resolvedName'>[]): string {
  if (!model) return 'Choose model'
  const matched = models.find(choice => choice.id === model)
  const named = matched?.resolvedName?.trim() || matched?.label?.trim()
  if (named) return named
  const bare = bareModelName(model), slash = model.lastIndexOf('/')
  return bare.toLowerCase() === 'default' && slash > 0 ? model.slice(0, slash).split(/[-_]/).filter(Boolean).map(cap).join(' ') : bare
}
export const reasoningLevelLabel = (e: string): string => REASONING_LABELS[e.trim().toLowerCase()] ?? cap(e.trim())
const permLabel = (m: string): string => PERM_LABELS[m] ?? (m ? cap(m.replace(/[-_]/g, ' ')) : 'Full access')

interface UnifiedModelEntry {
  readonly key: string; readonly id: string; readonly name: string; readonly runtimeId: string
  readonly provider: AgentBrandProvider; readonly group: string; readonly profile?: PickerProfile; readonly connectOnly?: boolean
  readonly active: boolean; readonly unavailable?: boolean
}
function groupModels(rows: readonly UnifiedModelEntry[]) {
  const groups: { key: string; label: string; start: number; entries: UnifiedModelEntry[] }[] = []
  for (const [index, row] of rows.entries()) {
    const key = row.connectOnly ? 'connect' : JSON.stringify([row.runtimeId, row.profile?.name, row.group])
    const last = groups.at(-1)
    if (last?.key === key) last.entries.push(row)
    else groups.push({ key, label: row.connectOnly ? 'Connect to load models' : row.group, start: index, entries: [row] })
  }
  return groups
}

const pickerFields = [
  'sessionKey', 'cwd', 'storageScope', 'acpAgents', 'acpBinding', 'acpConnecting', 'acpError', 'connection', 'currentId', 'daemonWarning', 'delegationMode',
  'model', 'models', 'modelsError', 'modelsLoading', 'permissionMode', 'pickerOpen', 'planMode', 'reasoningDefault',
  'reasoningEffort', 'reasoningLevels', 'reasoningLoading', 'reasoningNote', 'runtimeUpdate', 'savedAcpBinding', 'turnActive',
  'harnessMode', 'harnessModePending', 'harnessModeError', 'providers', 'providerModels', 'runMode', 'runModeSaving',
] as const satisfies readonly (keyof Snapshot)[]

export const T3ModelPicker = memo(function T3ModelPicker({ snap, defaultOpen = false, defaultOpenExtraConfigId = null }: {
  readonly snap: Pick<Snapshot, typeof pickerFields[number]>; readonly defaultOpen?: boolean; readonly defaultOpenExtraConfigId?: string | null
}): ReactElement {
  const [open, setOpen] = useState(defaultOpen || Boolean(snap.pickerOpen)), [search, setSearch] = useState(''), [cursorKey, setCursorKey] = useState('')
  // The agent in use first: Xerxes opens on its modes, an external agent on its own models.
  const [effectiveRail, setSelectedRail] = useState(() => (isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : snap.savedAcpBinding?.transport !== 'native' ? snap.savedAcpBinding : null)?.agent_id ?? 'xerxes'), [favorites, setFavorites] = useState<readonly string[]>(() => loadStoredStrings(FAVORITES_KEY))
  const [favoriteEfforts, setFavoriteEfforts] = useState<readonly string[]>(loadFavoriteThinkingEfforts)
  const [footerPanel, setFooterPanel] = useState<'permissions' | 'harness' | null>(null)
  const harnessTrigger = useRef<HTMLButtonElement>(null), harnessChoices = useRef<HTMLDivElement>(null), harnessId = useId()
  const [openExtraId, setOpenExtraId] = useState<string | null>(defaultOpenExtraConfigId), [customOpen, setCustomOpen] = useState(false)
  const [customCmd, setCustomCmd] = useState(''), [customArgs, setCustomArgs] = useState(''), [agyOpen, setAgyOpen] = useState(false)
  const prevOpenRef = useRef(Boolean(snap.pickerOpen)), listId = useId()
  const triggerRef = useRef<HTMLButtonElement>(null), popupRef = useRef<HTMLDivElement>(null), searchRef = useRef<HTMLInputElement>(null)

  const ext = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const displayExt = ext ?? (snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null)
  const needsReconnect = Boolean(displayExt && !ext), activeRuntimeId = displayExt ? displayExt.agent_id : 'xerxes'
  const activeProvider: AgentBrandProvider = displayExt ? displayExt.provider : 'xerxes'
  const agents = useMemo(() => resolveRuntimeList(snap.acpAgents), [snap.acpAgents]), online = snap.connection === 'online', connecting = Boolean(snap.acpConnecting)
  const harnessMode = displayExt ? null : snap.harnessMode
  const harnessEnabled = Boolean(harnessMode && online && snap.currentId && !connecting && !snap.harnessModePending)
  const permsOpen = footerPanel === 'permissions', harnessOpen = footerPanel === 'harness' && harnessEnabled
  useEffect(() => { setFooterPanel(null) }, [snap.sessionKey, activeRuntimeId])
  const all = effectiveRail === 'all'
  const codexMismatch = (effectiveRail === 'codex' || (all && activeRuntimeId === 'codex')) && snap.daemonWarning && !snap.daemonWarning.startsWith('The app is older')
  const [catalog, setCatalog] = useState<readonly PickerProfile[]>([])
  const [selectedProfile, setSelectedProfile] = useState('')
  // A slow discovery response must not undo a choice made while it was loading.
  const profiles = useMemo(() => selectedProfile
    ? catalog.map(p => ({ ...p, active: p.name === selectedProfile })) : catalog, [catalog, selectedProfile])
  const [catalogError, setCatalogError] = useState(''), [loading, setLoading] = useState(false)
  const [selectionError, setSelectionError] = useState(''), [selecting, setSelecting] = useState(false)
  const [revision, setRevision] = useState(0)
  const recent = useRef(new Map<string, readonly AcpExternalModelOption[]>())
  const workspace = JSON.stringify([snap.storageScope, snap.cwd])
  const refreshing = useRef(false)
  useEffect(() => {
    if (!open || !online) return
    const request = new AbortController(), refresh = refreshing.current
    refreshing.current = false
    setLoading(true); setCatalogError(''); setSelectionError('')
    void store.loadPickerProfiles(request.signal, setCatalog, refresh).catch(error => {
      if (!request.signal.aborted) setCatalogError(error instanceof Error ? error.message : String(error))
    }).finally(() => { if (!request.signal.aborted) setLoading(false) })
    return () => request.abort()
  }, [open, online, snap.sessionKey, snap.currentId, workspace, revision])
  useEffect(() => { setCatalog([]); setSelectedProfile(''); setCursorKey('') }, [open, snap.sessionKey, snap.currentId, workspace])
  const retry = (): void => { refreshing.current = true; setRevision(r => r + 1) }

  // ACP agents advertise models after a connection. Remember only names and IDs
  // from a live built-in on this host. Browsing must never start an agent.
  useEffect(() => { recent.current.clear() }, [workspace])
  useEffect(() => {
    if (ext?.transport === 'acp' && ext.models?.length && isCompanionAgent(ext.agent_id)) {
      recent.current.set(workspace + ext.agent_id, ext.models.map(({ id, name }) => ({ id, name })))
    }
  }, [ext, workspace])

  useEffect(() => { if (online && !displayExt) store.loadReasoningLevels({ silent: true }) }, [online, Boolean(displayExt), snap.currentId, snap.model])
  const openPicker = (): void => {
    // The agent in use first: Xerxes opens on its modes, an external agent on its own models.
    setSelectedRail(activeRuntimeId); setSearch(''); setFooterPanel(null); setCustomOpen(false); setOpen(true)
    if (online) {
      void store.refreshAcpAgents({ silent: true, includeModels: true })
      if (!displayExt) {
        store.loadReasoningLevels({ silent: snap.reasoningLevels.length > 0 })
        // The mode pane names the local model and Hybrid's advisor, which may not be the main profile.
        if (snap.providers.length === 0) void store.loadProviders()
        if (snap.runMode?.advisor) store.loadProviderModels(snap.runMode.advisor.profile)
      }
    }
  }
  useEffect(() => {
    const was = prevOpenRef.current, now = Boolean(snap.pickerOpen); prevOpenRef.current = now
    if (now && !was) {
      openPicker()
    } else if (!now && was) { setOpen(false); setFooterPanel(null); setCustomOpen(false) }
  }, [snap.pickerOpen])

  const close = (): void => { setOpen(false); setFooterPanel(null); setCustomOpen(false); if (snap.pickerOpen || store.getSnapshot().pickerOpen) store.closePicker(); triggerRef.current?.focus() }
  const toggle = (): void => { if (open) close(); else openPicker() }

  useFixedPlacement(open, triggerRef, popupRef, (t, p) => {
    const r = t.getBoundingClientRect(); p.style.position = 'fixed'; p.style.bottom = 'auto'; p.style.right = 'auto'
    const { width: w, height: h } = p.getBoundingClientRect()
    p.style.left = `${Math.max(12, Math.min(r.right - w, window.innerWidth - w - 12))}px`
    p.style.top = `${Math.max(12, Math.min(r.top - h - 10, window.innerHeight - h - 12))}px`
  }, undefined, [permsOpen, harnessOpen, snap.harnessModeError, customOpen, effectiveRail])

  useEffect(() => {
    if (!open) return
    if (harnessOpen) harnessChoices.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]')?.focus()
    else if (!customOpen && document.activeElement !== harnessTrigger.current) searchRef.current?.focus()
    const onKey = (e: globalThis.KeyboardEvent): void => {
      if (e.key !== 'Escape' || e.isComposing) return
      e.preventDefault(); e.stopPropagation()
      if (harnessOpen) { setFooterPanel(null); harnessTrigger.current?.focus() }
      else if (openExtraId !== null) setOpenExtraId(null); else if (customOpen) setCustomOpen(false); else if (permsOpen) setFooterPanel(null); else close()
    }
    window.addEventListener('keydown', onKey, true); return () => window.removeEventListener('keydown', onKey, true)
  }, [open, openExtraId, customOpen, permsOpen, harnessOpen])

  const nativeEntries = useMemo<UnifiedModelEntry[]>(() => {
    if (!open) return []
    if (profiles.length) return profiles.flatMap(profile => {
      const current = !displayExt && profile.active ? snap.model : ''
      const models = profile.models.slice()
      const index = models.findIndex(m => m.id === current)
      if (index > 0) models.unshift(...models.splice(index, 1))
      const group = profileHeading(profile)
      return models.map(m => ({
        key: JSON.stringify(['xerxes', profile.name, m.id]), id: m.id, name: m.label || bareModelName(m.id),
        runtimeId: 'xerxes', provider: 'xerxes' as const, group, profile, active: m.id === current,
      }))
    })
    // Older runtimes can still supply an unscoped native list.
    if (loading) return []
    const models = new Map(snap.models.map(m => [m.id, m]))
    if (!displayExt && snap.model && !models.has(snap.model)) models.set(snap.model, { id: snap.model, provider: 'Xerxes' })
    return [...models.values()].map(m => ({
      key: `xerxes:${m.id}`, id: m.id, name: m.label || bareModelName(m.id), runtimeId: 'xerxes',
      provider: 'xerxes', group: m.provider || 'Xerxes', active: !displayExt && m.id === snap.model,
    }))
  }, [open, profiles, snap.model, snap.models, displayExt, loading])

  const acpEntries = useMemo<UnifiedModelEntry[]>(() => {
    if (!open) return []
    const entries: UnifiedModelEntry[] = []
    if (displayExt) {
      const { agent_id: runtimeId, provider, name: group } = displayExt
      const cur = displayExt.current_model || activeAcpModelLabel(displayExt)
      const models = displayExt.models?.length ? displayExt.models : [{ id: cur, name: activeAcpModelLabel(displayExt) }]
      for (const o of models) entries.push({
        key: `${runtimeId}:${o.id}`, id: o.id, name: o.name || o.id, runtimeId, provider, group,
        active: o.id === cur, unavailable: o.id === cur && Boolean(displayExt.current_model_unavailable),
      })
    }
    for (const a of agents) {
      if (!a.available || a.transport === 'native' || a.id === displayExt?.agent_id) continue
      const models = a.transport === 'claude-stream-json' ? DEFAULT_CLAUDE_CODE_MODELS
        : a.transport === 'codex-exec-json' ? DEFAULT_CODEX_MODELS : a.models ?? recent.current.get(workspace + a.id)
      if (!models?.length) {
        entries.push({ key: `connect:${a.id}`, id: '', name: `Connect to ${a.name}`, runtimeId: a.id, provider: a.provider, group: a.name, active: false, connectOnly: true })
      } else {
        for (const o of models) entries.push({ key: `${a.id}:${o.id}`, id: o.id, name: o.name, runtimeId: a.id, provider: a.provider, group: a.name, active: false })
      }
    }
    return entries
  }, [open, agents, displayExt, workspace])

  const railAgent: AcpExternalAgentInfo | undefined = agents.find(a => a.id === effectiveRail)
  const showNative = all || effectiveRail === 'xerxes'
  const discoveryErr = showNative && !loading && (catalogError || (!profiles.length && !ext && !snap.modelsLoading && !snap.models.length && snap.modelsError))
  const warnings = profiles.filter(p => p.warning)
  const browsingDisconnected = !all && effectiveRail !== 'favorites' && effectiveRail !== 'xerxes' && effectiveRail !== activeRuntimeId
    && !acpEntries.some(e => e.runtimeId === effectiveRail && !e.connectOnly)
  const isFavorite = (e: UnifiedModelEntry): boolean => favorites.includes(e.key) || Boolean(e.profile?.active && favorites.includes(`xerxes:${e.id}`))
  const visibleModels = useMemo(() => {
    if (browsingDisconnected || (needsReconnect && effectiveRail === activeRuntimeId) || connecting) return []
    const terms = search.trim().toLowerCase().split(/\s+/)
    const pool = displayExt ? [...acpEntries, ...nativeEntries] : [
      ...nativeEntries.filter(e => !e.profile || e.profile.active), ...acpEntries, ...nativeEntries.filter(e => e.profile && !e.profile.active),
    ]
    return pool.filter(e => {
      if (effectiveRail === 'favorites' ? !isFavorite(e) : !all && effectiveRail !== e.runtimeId) return false
      if (!terms[0]) return true
      const fields = [e.name, e.id, e.runtimeId, e.group, e.profile?.provider, e.profile?.name].join(' ').toLowerCase()
      return terms.every(term => fields.includes(term))
    })
  }, [effectiveRail, acpEntries, nativeEntries, favorites, search, displayExt, browsingDisconnected, needsReconnect, activeRuntimeId, connecting])
  const groups = useMemo(() => groupModels(visibleModels), [visibleModels])

  const pickModelEntry = async (e: UnifiedModelEntry): Promise<void> => {
    if (!online || e.unavailable || snap.turnActive || connecting || selecting) return
    const current = (): boolean => store.getSnapshot().sessionKey === snap.sessionKey && store.getSnapshot().currentId === snap.currentId
    setSelecting(true); setSelectionError('')
    try {
      if (e.runtimeId === 'xerxes') {
        if (e.profile) {
          if (!await store.pickProfileModel(e.profile, e.id) || !current()) return
          setSelectedProfile(e.profile.name)
        } else {
          if ((displayExt && !await store.disconnectAcpAgent()) || !current()) return
          store.pickModel(e.id)
        }
        const fav = preferredFavoriteEffort(favoriteEfforts, 'xerxes', e.id)
        if (fav) store.pickReasoning(fav)
        return
      }
      if (ext?.agent_id !== e.runtimeId) {
        const ok = needsReconnect && activeRuntimeId === e.runtimeId ? await store.reconnectSavedAcp() : await store.connectAcpAgent(e.runtimeId)
        if (!ok || !current()) return
        const binding = store.getSnapshot().acpBinding
        if (binding?.agent_id !== e.runtimeId) return
        if (e.connectOnly) { selectRailProvider(e.runtimeId); return }
        if (!binding.models?.some(m => m.id === e.id) && binding.current_model !== e.id) {
          selectRailProvider(e.runtimeId)
          setSelectionError(`${e.name} is no longer available. Choose a model from the updated list.`)
          return
        }
      }
      if (!await store.setAcpModel(e.id) || !current()) return
      const live = store.getSnapshot().acpBinding, fav = preferredFavoriteEffort(favoriteEfforts, e.runtimeId, e.id, (live?.thought_levels ?? []).map(o => o.id))
      if (fav && live?.thought_level !== fav) await store.setAcpThoughtLevel(fav)
    } catch (error) {
      if (current()) setSelectionError(error instanceof Error ? error.message : String(error))
    } finally { setSelecting(false) }
  }

  const selectRailProvider = (railId: string): void => {
    setCustomOpen(false); setSelectedRail(railId); setSearch(''); setCursorKey(''); setSelectionError('')
    searchRef.current?.focus()
  }

  const cursorIndex = cursorKey ? visibleModels.findIndex(e => e.key === cursorKey) : -1
  const activeCursor = cursorIndex >= 0 ? cursorIndex : visibleModels.findIndex(e => !e.unavailable)
  const moveCursor = (i: number): void => setCursorKey(visibleModels[i]?.key ?? '')
  useEffect(() => {
    if (open && cursorKey && activeCursor >= 0) popupRef.current?.querySelector<HTMLElement>(`[data-option-index="${activeCursor}"]`)?.scrollIntoView?.({ block: 'nearest' })
  }, [open, activeCursor, cursorKey])
  useEffect(() => { popupRef.current?.querySelector('.t3-mpop__list')?.scrollTo?.(0, 0) }, [search, effectiveRail])

  const toggleFav = (e: UnifiedModelEntry): void => setFavorites(c => { const n = isFavorite(e) ? c.filter(i => i !== e.key && i !== `xerxes:${e.id}`) : [e.key, ...c]; saveStoredStrings(FAVORITES_KEY, n, 32); return n })
  const activeEffortModelId = displayExt ? (displayExt.current_model?.trim() || activeAcpModelLabel(displayExt)) : snap.model
  const toggleFavEffort = (id: string): void => { if (activeEffortModelId) setFavoriteEfforts(c => { const n = toggleFavoriteThinkingEffort(c, activeRuntimeId, activeEffortModelId, id); saveFavoriteThinkingEfforts(n); return n }) }

  const submitCustomAcp = async (e: FormEvent): Promise<void> => {
    e.preventDefault()
    const raw = customCmd.trim()
    if (!raw || connecting) return
    const tok = parseCustomArgs(raw), command = tok[0] ?? raw, args = [...tok.slice(1), ...parseCustomArgs(customArgs)]
    if (await store.connectAcpAgent('custom-acp', args.length ? { command, args } : { command })) { setCustomOpen(false); setSelectedRail('custom-acp') }
  }

  const fullModelLabel = displayExt ? activeAcpModelLabel(displayExt) : modelChipName(snap.model, profiles.find(p => p.active)?.models ?? snap.models)
  // Xerxes's mode, shown on the trigger so the chip says how the next task runs.
  const runMode = snap.runMode
  const modeLabel = !displayExt && runMode?.mode ? { private: 'Private', hybrid: 'Hybrid', cloud: 'Cloud' }[runMode.mode] : ''
  // The names the mode pane shows: the local model, and Hybrid's cloud model (its advisor or its lead).
  const localProfile = snap.providers.find(p => p.local === true)
  const localModelName = runMode?.worker?.local ? modelChipName(snap.model, snap.models) : localProfile?.model ? bareModelName(localProfile.model) : 'The local model'
  const hybridCloudName = runMode?.lead === 'local' && runMode.advisor
    ? modelChipName(runMode.advisor.model, snap.providerModels[runMode.advisor.profile] ?? [])
    : runMode?.worker && !runMode.worker.local ? modelChipName(snap.model, snap.models) : ''
  // Under Xerxes the model list appears only where a cloud model is picked; every other rail lists its models.
  const showModelList = effectiveRail !== 'xerxes' || xerxesListsModels(snap)
  // An external agent runs outside Xerxes and sends your files to its own provider, so Private and Hybrid keep it off.
  const externalBlocked = !connecting && browsingDisconnected && railAgent !== undefined && (runMode?.mode === 'private' || runMode?.mode === 'hybrid')
  const shortModelLabel = compactModelTriggerName(fullModelLabel), activeEffort = snap.reasoningEffort || snap.reasoningDefault
  const activeThoughtLabel = displayExt ? (displayExt.current_model_unavailable ? 'Unavailable' : activeAcpThoughtLevelLabel(displayExt)) : snap.reasoningLevels.length > 0 && activeEffort ? reasoningLevelLabel(activeEffort) : null
  const thinkingLevels: ReadonlyArray<{ readonly id: string; readonly label: string; readonly active: boolean; readonly description?: string }> = ext
    ? (ext.thought_levels ?? []).map(o => ({ id: o.id, label: o.name && o.name.toLowerCase() !== o.id.toLowerCase() ? o.name : reasoningLevelLabel(o.id), active: o.id === ext.thought_level, ...(o.description ? { description: o.description } : {}) }))
    : needsReconnect ? [] : snap.reasoningLevels.map(r => ({ id: r.effort, label: reasoningLevelLabel(r.effort), active: r.effort === activeEffort, ...(r.description ? { description: r.description } : {}) }))
  const extraOpts = ext ? extraAcpConfigOptions(ext) : [], acpModes = ext?.modes ?? []
  const footerLabel = ext ? (acpModes.length ? activeAcpModeLabel(ext) : ext.name) : permLabel(snap.permissionMode)

  const handlePopupKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.nativeEvent.isComposing || event.defaultPrevented || customOpen || openExtraId !== null) return
    const t = event.target as HTMLElement
    if (t.matches('[role="radio"]')) {
      const opts = Array.from(t.closest('[role="radiogroup"]')?.querySelectorAll<HTMLButtonElement>('[role="radio"]:not(:disabled)') ?? [])
      const next = menuDestination(event.key === 'ArrowLeft' ? 'ArrowUp' : event.key === 'ArrowRight' ? 'ArrowDown' : event.key, opts.indexOf(t as HTMLButtonElement), opts.length)
      if (next !== undefined && !event.metaKey && !event.ctrlKey && !event.altKey) { event.preventDefault(); opts[next]?.focus(); return }
    }
    if ((event.metaKey || event.ctrlKey) && /^[1-8]$/.test(event.key)) { const e = visibleModels[Number.parseInt(event.key, 10) - 1]; if (e) { event.preventDefault(); void pickModelEntry(e) } return }
    if (t !== searchRef.current || !visibleModels.length) return
    if (event.key === 'ArrowDown') { event.preventDefault(); moveCursor((activeCursor + 1) % visibleModels.length); return }
    if (event.key === 'ArrowUp') { event.preventDefault(); moveCursor((activeCursor - 1 + visibleModels.length) % visibleModels.length); return }
    if (event.key === 'Enter') { const e = visibleModels[activeCursor]; if (e) { event.preventDefault(); void pickModelEntry(e) } }
  }

  return (
    <div className="chipanchor t3-model-anchor composer__runtime">
      <button ref={triggerRef} type="button" className={`t3-model-trigger${open ? ' is-open' : ''}${connecting ? ' is-connecting' : ''}`} data-t3-model-trigger="true" data-provider={activeProvider}
        aria-haspopup="dialog" aria-expanded={open} aria-label={`Model: ${fullModelLabel}${modeLabel ? `, ${modeLabel}` : ''}${activeThoughtLabel ? `, ${activeThoughtLabel}` : ''}`}
        title={`${modeLabel ? `${modeLabel} · ` : ''}${fullModelLabel}${activeThoughtLabel ? ` · ${activeThoughtLabel}` : ''} · ${footerLabel}`} onClick={toggle}>
        <RuntimeBrandIcon provider={activeProvider} size={15} className="t3-model-trigger__glyph" />
        {modeLabel && !connecting && <span className="t3-model-trigger__effort t3-model-trigger__mode">{modeLabel}</span>}
        <span className="t3-model-trigger__name">{connecting ? 'Connecting…' : shortModelLabel}</span>
        {activeThoughtLabel && !connecting && <span className="t3-model-trigger__effort">{activeThoughtLabel}</span>}
      </button>

      <PickerLayer>{open && <>
        <div className="backdrop backdrop--clear" onClick={close} />
        <div ref={popupRef} className="t3-mpop" data-t3-model-picker="true" data-codex-picker={ext?.provider === 'codex' || undefined} role="dialog" aria-label="Model and reasoning picker" onKeyDown={handlePopupKeyDown}>
          <div className="t3-mpop__rail" role="toolbar" aria-orientation="vertical" aria-label="Agent">
            <button type="button" className={`t3-mpop__rail-btn${all && !customOpen ? ' is-selected' : ''}`} aria-pressed={all && !customOpen} title="All models" aria-label="All models" onClick={() => selectRailProvider('all')}><T3Icon name="layers" size={16} /></button>
            <button type="button" className={`t3-mpop__rail-btn${effectiveRail === 'favorites' ? ' is-selected' : ''}`} aria-pressed={effectiveRail === 'favorites'} title="Favorites" aria-label="Favorites" onClick={() => selectRailProvider('favorites')}><T3Icon name="star" size={16} /></button>
            <div className="t3-mpop__rail-sep" aria-hidden="true" />
            {agents.map(a => {
              const sel = effectiveRail === a.id && !customOpen
              return <button key={a.id} type="button" className={`t3-mpop__rail-btn${sel ? ' is-selected' : ''}${a.id === activeRuntimeId ? ' is-connected' : ''}${!a.available && a.id !== 'xerxes' ? ' is-unavailable' : ''}`} aria-pressed={sel} data-provider={a.provider} title={`${a.name} · ${runtimeSubtitle(a)}`} aria-label={a.name} onClick={() => selectRailProvider(a.id)}><RuntimeBrandIcon provider={a.provider} size={18} /></button>
            })}
            <div className="t3-mpop__rail-spacer" />
            <button type="button" className={`t3-mpop__rail-btn t3-mpop__rail-btn--add${customOpen ? ' is-selected' : ''}`} aria-pressed={customOpen} title="Connect custom ACP agent…" aria-label="Custom ACP agent" onClick={() => setCustomOpen(v => !v)}><T3Icon name="plus" size={15} /></button>
          </div>

          <div className="t3-mpop__main">
            {customOpen ? (
              <form className="t3-mpop__custom" onSubmit={e => void submitCustomAcp(e)}>
                <div className="t3-mpop__col-head"><span>Custom ACP runtime</span><button type="button" className="t3-mpop__link" onClick={() => setCustomOpen(false)}>Back</button></div>
                <label className="t3-mpop__field"><span>Command</span><input type="text" autoFocus spellCheck={false} placeholder="e.g. agy acp or claude-agent-acp" value={customCmd} onChange={e => setCustomCmd(e.target.value)} /></label>
                <label className="t3-mpop__field"><span>Arguments (optional)</span><input type="text" spellCheck={false} placeholder="Extra CLI flags" value={customArgs} onChange={e => setCustomArgs(e.target.value)} /></label>
                {snap.acpError && <p className="studio-error" role="alert">{snap.acpError}</p>}
                <div className="t3-mpop__custom-foot"><button type="submit" className="t3-mpop__primary" disabled={!customCmd.trim() || connecting}>{connecting ? 'Connecting…' : 'Connect'}</button></div>
              </form>
            ) : (
              <div className="t3-mpop__cols">
                <div className="t3-mpop__models">
                  <div className="t3-mpop__scope">
                    <span>{all ? 'All models' : effectiveRail === 'favorites' ? 'Favorites' : railAgent?.name ?? 'Xerxes'}</span>
                    {showNative && !codexMismatch && (loading
                      ? <small role="status">Loading…</small>
                      : warnings.length > 0
                        ? <button type="button" className="t3-mpop__link" title={warnings.map(p => `${p.label}: ${p.warning}`).join('\n')} onClick={retry}>Retry {warnings.length} {warnings.length === 1 ? 'provider' : 'providers'}</button>
                        : all && <small>{visibleModels.filter(e => !e.connectOnly).length} models</small>)}
                    {ext && effectiveRail === 'xerxes' && !loading && !warnings.length && <small>Native runtime</small>}
                    {codexMismatch && (snap.runtimeUpdate === 'waiting' ? <small role="status">Update queued</small> : snap.runtimeUpdate === 'checking' || snap.runtimeUpdate === 'restarting' ? <small role="status">Updating runtime…</small> : <button type="button" className="t3-mpop__link" title="Codex models may be missing. Restart the workspace runtime when idle to load the app’s version." disabled={!online || connecting || snap.turnActive} onClick={() => void store.restartDaemon(false)}>Update runtime</button>)}
                  </div>
                  {effectiveRail === 'xerxes' && !connecting && <XerxesModePane snap={snap} localName={localModelName} cloudName={hybridCloudName} />}
                  {showModelList && !externalBlocked && (<label className="t3-mpop__search">
                    <T3Icon name="search" size={13} className="t3-mpop__search-ico" />
                    <input ref={searchRef} className="t3-mpop__search-in" type="search" role="combobox" aria-expanded={open} aria-controls={`${listId}-list`} aria-autocomplete="list" aria-activedescendant={activeCursor >= 0 ? `${listId}-opt-${activeCursor}` : undefined} spellCheck={false} placeholder="Search models…" aria-label="Search models" value={search} onChange={e => { setCursorKey(''); setSearch(e.target.value) }} />
                    {search && <button type="button" className="t3-mpop__search-clear" aria-label="Clear model search" onClick={() => { setSearch(''); setCursorKey(''); searchRef.current?.focus() }}><T3Icon name="close" size={11} /></button>}
                  </label>)}
                  {discoveryErr && <div className="t3-mpop__discovery"><span className="t3-mpop__empty-title">Could not load models</span><button type="button" className="t3-mpop__link" onClick={retry}>Try again</button><p className="t3-mpop__error" role="alert">{discoveryErr}</p></div>}
                  {(selectionError || snap.acpError) && <div className="t3-mpop__issue" role="alert">{selectionError || snap.acpError}</div>}
                  {all && needsReconnect && displayExt && <button type="button" className="t3-mpop__link" disabled={!online || snap.turnActive || connecting} onClick={() => void store.reconnectSavedAcp()}>Reconnect {displayExt.name}</button>}
                  {showModelList && (<div className="t3-mpop__list" id={`${listId}-list`} role="listbox" aria-label="Models">
                    {connecting ? <div className="t3-mpop__empty">{railAgent && !railAgent.available ? `Installing & connecting to ${railAgent.name}…` : `Connecting to ${railAgent?.name ?? 'runtime'}…`}</div>
                      : needsReconnect && effectiveRail === activeRuntimeId && displayExt ? (
                        <div className="t3-mpop__connect-box"><p>{snap.acpError || 'Reconnect this conversation to load the latest models.'}</p><button type="button" className="t3-mpop__primary" disabled={!online || snap.turnActive} onClick={() => void store.reconnectSavedAcp()}>Reconnect {displayExt.name}</button></div>
                      ) : externalBlocked && railAgent ? (
                        // Private and Hybrid promise your files stay here; an external agent sends them to its own provider.
                        <div className="t3-mpop__connect-box" data-external-blocked="true">
                          <RuntimeBrandIcon provider={railAgent.provider} size={24} />
                          <strong>{railAgent.name}</strong>
                          <p>{`${railAgent.name} runs its own agent outside Xerxes, so your files go to its model provider. It isn't available while Xerxes is in ${modeLabel}; switch Xerxes to Cloud to use it.`}</p>
                          <button type="button" className="t3-mpop__secondary" onClick={() => store.openSettings('models')}>Open mode settings</button>
                        </div>
                      ) : browsingDisconnected && railAgent ? (
                        <div className="t3-mpop__connect-box">
                          <p>{railAgent.available ? (railAgent.id === 'codex' ? `${runtimeSubtitle(railAgent)} is available on this host` : 'Available on this host') : isCompanionAgent(railAgent.id) ? `${railAgent.name} CLI is not installed yet on this host. Xerxes will install it automatically when you switch.` : railAgent.installHint || 'Not installed on PATH'}</p>
                          {railAgent.available ? <>
                            <button type="button" className="t3-mpop__primary" disabled={snap.turnActive} onClick={() => void store.connectAcpAgent(railAgent.id)}>Switch to {railAgent.name}</button>
                            {railAgent.id === 'antigravity' && <button type="button" className="t3-mpop__secondary" disabled={snap.turnActive} onClick={() => { setOpen(false); setAgyOpen(true) }}>Login with Antigravity</button>}
                          </> : <>
                            {isCompanionAgent(railAgent.id) && <button type="button" className="t3-mpop__primary" disabled={snap.turnActive} onClick={() => void store.connectAcpAgent(railAgent.id)}>Install &amp; switch to {railAgent.name}</button>}
                            <button type="button" className="t3-mpop__secondary" onClick={() => { setCustomCmd(railAgent.command ?? ''); setCustomArgs(railAgent.args?.join(' ') ?? ''); setCustomOpen(true) }}>Configure command…</button>
                          </>}
                        </div>
                      ) : !visibleModels.length && !discoveryErr ? (
                        <div className="t3-mpop__empty">
                          <span className="t3-mpop__empty-title" role="status">{showNative && (snap.modelsLoading || loading) ? 'Loading models…' : search ? 'No matching models' : effectiveRail === 'favorites' ? 'No favorite models yet' : 'No models discovered'}</span>
                          {effectiveRail === 'favorites' && !search && <span>Star a model in its runtime list to find it here</span>}
                          {effectiveRail === 'xerxes' && Boolean(ext) && !search && <button type="button" className="t3-mpop__primary" disabled={snap.turnActive || connecting} onClick={() => void store.disconnectAcpAgent()}>Switch to Xerxes</button>}
                          {effectiveRail === 'xerxes' && !ext && !search && <button type="button" className="t3-mpop__link" disabled={loading} onClick={retry}>Refresh</button>}
                        </div>
                      ) : groups.map(group => (
                        <div className="t3-mpop__section" role="group" aria-label={group.label} key={group.key}>
                          {(all || effectiveRail === 'favorites' || groups.length > 1) &&
                            <div className="t3-mpop__group" role="presentation" title={group.label}>{group.label}</div>}
                          {group.entries.map((e, offset) => {
                            const idx = group.start + offset, focused = idx === activeCursor
                            const starred = isFavorite(e), favEff = preferredFavoriteEffort(favoriteEfforts, e.runtimeId, e.id)
                            return <div key={e.key} className="t3-mpop__row-wrap" role="none">
                              <button id={`${listId}-opt-${idx}`} type="button" role="option" aria-selected={e.active} data-option-index={idx} data-focused={focused ? 'true' : undefined}
                                aria-label={e.connectOnly ? e.name : `${e.name}, ${e.group}`} disabled={!online || e.unavailable || snap.turnActive || connecting || selecting} className={`t3-mpop__row${e.active ? ' is-active' : ''}${focused ? ' is-focused' : ''}`}
                                title={e.connectOnly ? `Connect to ${e.group} to load its models` : favEff ? `${e.id} · Favorite effort: ${reasoningLevelLabel(favEff)}` : e.id} onMouseMove={() => setCursorKey(e.key)} onClick={() => void pickModelEntry(e)}>
                                <RuntimeBrandIcon provider={e.provider} size={14} className="t3-mpop__row-ico" /><span className="t3-mpop__row-name">{e.name}</span>
                                {e.unavailable && <span className="t3-mpop__row-effort">Unavailable</span>}
                                {!e.unavailable && effectiveRail === 'favorites' && favEff && <span className="t3-mpop__row-effort" title="Favorite thinking effort">{reasoningLevelLabel(favEff)}</span>}
                                {e.active && !e.unavailable && <T3Icon name="check" size={13} className="t3-mpop__row-check" />}
                                {!e.unavailable && idx < 8 && <kbd className="t3-mpop__kbd">⌘{idx + 1}</kbd>}
                              </button>
                              {!e.connectOnly && <button type="button" className={`t3-mpop__star${starred ? ' is-starred' : ''}`} title={starred ? 'Remove from favorites' : 'Pin to favorites'} aria-label={starred ? `Unfavorite ${e.name}` : `Favorite ${e.name}`} onClick={ev => { ev.stopPropagation(); toggleFav(e) }}><T3Icon name="star" size={11} /></button>}
                            </div>
                          })}
                        </div>
                      ))}
                  </div>)}
                </div>

                <div className="t3-mpop__effort" data-model-picker-effort="true">
                  <div className="t3-mpop__col-head"><span>Thinking level</span><span className="t3-mpop__col-model" title={fullModelLabel}>{shortModelLabel}</span></div>
                  <div className="t3-mpop__effort-list" role="radiogroup" aria-label="Thinking level">
                    {needsReconnect ? <div className="t3-mpop__effort-empty" role="status">{connecting ? 'Connecting…' : 'Thinking levels will appear after reconnecting.'}</div>
                      : thinkingLevels.length ? thinkingLevels.map(l => {
                        const star = Boolean(activeEffortModelId && favoriteEfforts.includes(favoriteEffortKey(activeRuntimeId, activeEffortModelId, l.id)))
                        return (
                          <div key={l.id} className="t3-mpop__effort-wrap" role="none">
                            <button type="button" role="radio" aria-checked={l.active} disabled={snap.turnActive || connecting || !online} className={`t3-mpop__effort-row${l.active ? ' is-active' : ''}`} title={l.description} onClick={() => { if (ext) void store.setAcpThoughtLevel(l.id); else store.pickReasoning(l.id) }}><span>{l.label}</span>{l.active && <T3Icon name="check" size={13} />}</button>
                            <button type="button" className={`t3-mpop__effort-star${star ? ' is-starred' : ''}`} title={star ? 'Remove from favorite thinking efforts' : 'Pin as favorite thinking effort'} aria-label={star ? `Unfavorite ${l.label} thinking effort` : `Favorite ${l.label} thinking effort`} onClick={e => { e.stopPropagation(); toggleFavEffort(l.id) }}><T3Icon name="star" size={11} /></button>
                          </div>
                        )
                      }) : <div className="t3-mpop__effort-empty" role="status">{displayExt?.current_model_unavailable ? 'This model is unavailable in your Codex session. Choose another model to continue.' : displayExt ? (connecting ? 'Connecting…' : 'This runtime does not offer thinking levels for this model.') : snap.reasoningLoading ? 'Loading levels…' : snap.reasoningNote || 'Default reasoning'}</div>}
                  </div>

                  {ext && extraOpts.length > 0 && (
                    <div className="t3-mpop__extras">{extraOpts.map(opt => {
                      if (opt.type === 'boolean') {
                        const on = isAcpConfigOptionEnabled(opt)
                        return <div key={opt.id} className="t3-mpop__extra-group t3-mpop__extra-group--bool" data-config-id={opt.id}><button type="button" role="switch" aria-checked={on} aria-label={opt.name} className={`t3-mpop__extra-btn t3-mpop__extra-toggle${on ? ' is-on' : ''}`} disabled={snap.turnActive || !online} title={opt.description || `${opt.name}: ${activeAcpConfigOptionLabel(opt)}`} onClick={() => void store.setAcpConfigOption(opt.id, !on)}><span>{opt.name}</span><span className="t3-mpop__extra-val">{activeAcpConfigOptionLabel(opt)}</span></button></div>
                      }
                      if (ext.provider === 'codex' && opt.id === 'collaboration_mode' && opt.options.length === 2 && opt.options.every(c => !c.group)) return (
                        <div key={opt.id} className="t3-mpop__extra-group" data-config-id={opt.id}>
                          <span className="t3-mpop__extra-label">{opt.name}</span>
                          <div className="t3-mpop__collaboration" role="radiogroup" aria-label={opt.name}>{opt.options.map(c => <label key={c.value} title={c.description || c.name}><input type="radio" name={`${listId}-collaboration`} value={c.value} checked={c.value === opt.current_value} disabled={snap.turnActive || connecting || !online} onChange={() => void store.setAcpConfigOption(opt.id, c.value)} /><span>{c.name}</span></label>)}</div>
                        </div>
                      )
                      const menuOpen = openExtraId === opt.id, grouped = groupAcpConfigSelectOptions(opt.options), hasGroups = grouped.some(b => b.group !== null), activeVal = String(opt.current_value ?? '')
                      return (
                        <div key={opt.id} className="t3-mpop__extra-group" data-config-id={opt.id}>
                          <span className="t3-mpop__extra-label">{opt.name}</span>
                          <button type="button" className={`t3-mpop__extra-btn${menuOpen ? ' is-on' : ''}`} aria-haspopup="listbox" aria-expanded={menuOpen} aria-label={`${opt.name}: ${activeAcpConfigOptionLabel(opt)}`} disabled={snap.turnActive || !online} onClick={() => setOpenExtraId(c => (c === opt.id ? null : opt.id))}><span>{activeAcpConfigOptionLabel(opt)}</span><T3Icon name={menuOpen ? 'chevronDown' : 'chevronRight'} size={11} /></button>
                          {menuOpen && (
                            <div className="t3-mpop__extra-menu" role="listbox" aria-label={opt.name}>{grouped.map(b => (
                              <div key={b.group ?? '__default__'} className="t3-mpop__extra-section" role={hasGroups && b.group ? 'group' : undefined} aria-label={hasGroups && b.group ? b.group : undefined}>
                                {hasGroups && b.group && <div className="t3-mpop__extra-group-head" role="presentation">{b.group}</div>}
                                {b.options.map(c => { const sel = c.value === activeVal; return <button key={c.value} type="button" role="option" aria-selected={sel} className={`t3-mpop__effort-row${sel ? ' is-active' : ''}`} title={c.description || c.value} disabled={snap.turnActive || !online} onClick={() => { setOpenExtraId(null); void store.setAcpConfigOption(opt.id, c.value) }}><span>{c.name}</span>{sel && <T3Icon name="check" size={12} />}</button> })}
                              </div>
                            ))}</div>
                          )}
                        </div>
                      )
                    })}</div>
                  )}

                  {!ext && (
                    <div className="t3-mpop__extras">
                      <button type="button" className={`t3-mpop__extra-btn${snap.planMode ? ' is-on' : ''}`} aria-pressed={snap.planMode} onClick={() => store.togglePlanMode()}><span>Plan first</span>{snap.planMode && <T3Icon name="check" size={12} />}</button>
                      <button type="button" className="t3-mpop__extra-btn" title="Cycle multi-agent delegation eagerness" onClick={() => { const i = DELEGATION_CHOICES.findIndex(c => c.mode === snap.delegationMode); void store.setDelegationMode(DELEGATION_CHOICES[(i + 1) % DELEGATION_CHOICES.length]!.mode) }}><span>Agents</span><span className="t3-mpop__extra-val">{cap(snap.delegationMode)}</span></button>
                    </div>
                  )}
                </div>
              </div>
            )}

            {permsOpen && (!ext || acpModes.length > 0) && (
              <div className="t3-mpop__perms" role="radiogroup" aria-label={ext ? 'Runtime mode' : 'Permissions'}>
                {ext && acpModes.length ? acpModes.map(m => <button key={m.id} type="button" role="radio" aria-checked={m.id === ext.current_mode} className={`t3-mpop__perm-pill${m.id === ext.current_mode ? ' is-on' : ''}`} onClick={() => { void store.setAcpMode(m.id); setFooterPanel(null) }}>{m.name}</button>)
                  : PERMISSION_OPTIONS.map(o => <button key={o.id} type="button" role="radio" aria-checked={snap.permissionMode === o.id} title={o.description} className={`t3-mpop__perm-pill${snap.permissionMode === o.id ? ' is-on' : ''}`} onClick={() => { store.setPermissionMode(o.id); setFooterPanel(null) }}>{o.short}</button>)}
              </div>
            )}

            {harnessMode && snap.harnessModeError && <p className="t3-mpop__error" role="alert">{snap.harnessModeError}</p>}
            {harnessMode && <div hidden={!harnessOpen} id={harnessId}>
              <div ref={harnessChoices} className="t3-mpop__perms" role="radiogroup" aria-label="Harness mode">
                {(['lean', 'full'] as const).map(mode => <button key={mode} type="button" role="radio" aria-checked={mode === harnessMode}
                  className={`t3-mpop__perm-pill${mode === harnessMode ? ' is-on' : ''}`} disabled={!harnessEnabled}
                  title={mode === 'lean' ? 'Compact instructions and tool descriptions' : 'Complete instructions and full tool descriptions'}
                  onClick={() => { setFooterPanel(null); harnessTrigger.current?.focus(); void store.setHarnessMode(mode) }}>{cap(mode)}</button>)}
              </div>
            </div>}

            <div className="t3-mpop__foot">
              {ext && !acpModes.length
                ? <span className="t3-mpop__foot-btn" aria-label={`Runtime: ${footerLabel}`}><T3Icon name="shieldCheck" size={13} /><span>{footerLabel}</span></span>
                : <button type="button" className={`t3-mpop__foot-btn${permsOpen ? ' is-open' : ''}`} aria-expanded={permsOpen} onClick={() => setFooterPanel(permsOpen ? null : 'permissions')}><T3Icon name="shieldCheck" size={13} /><span>{footerLabel}</span><T3Icon name={permsOpen ? 'chevronDown' : 'chevronUp'} size={12} /></button>}
              <button type="button" className="t3-mpop__foot-btn" title="Import existing chat history from Antigravity, Claude Code, Codex, or ACP" aria-label="Import chat from runtime" disabled={!online} onClick={() => { const t = effectiveRail !== 'favorites' && effectiveRail !== 'xerxes' ? effectiveRail : activeRuntimeId !== 'xerxes' ? activeRuntimeId : 'all'; close(); openImportChatModal(t) }}><T3Icon name="download" size={13} /><span>Import chat</span></button>
              {harnessMode && <button ref={harnessTrigger} type="button" className={`t3-mpop__foot-btn${harnessOpen ? ' is-open' : ''}`}
                aria-controls={harnessId} aria-expanded={harnessOpen} aria-busy={snap.harnessModePending} aria-disabled={!harnessEnabled}
                title="Choose a harness for this chat starting next turn. Permissions stay unchanged."
                onClick={() => { if (harnessEnabled) setFooterPanel(harnessOpen ? null : 'harness') }}>
                <span>{`Harness mode: ${cap(harnessMode)}`}</span><T3Icon name={harnessOpen ? 'chevronDown' : 'chevronUp'} size={12} />
              </button>}
            </div>
          </div>
        </div>
      </>}</PickerLayer>
      <AntigravityLoginDialog open={agyOpen} onClose={() => setAgyOpen(false)} onSuccess={() => store.connectAcpAgent('antigravity')} />
    </div>
  )
}, (p, n) => p.defaultOpen === n.defaultOpen && p.defaultOpenExtraConfigId === n.defaultOpenExtraConfigId && pickerFields.every(k => p.snap[k] === n.snap[k]))
