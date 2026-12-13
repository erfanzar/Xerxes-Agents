// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { KeyEvent } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { isExternalAcpBinding as isClientExternalAcpBinding } from '../../client/acpProtocol.js'
import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiState, $uiTheme, patchUiState } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { providerDisplayNames } from '../domain/providers.js'
import { TUI_SESSION_MODEL_FLAG } from '../domain/slash.js'
import type {
  AcpAgentsResponse, AcpAuthMethodInfo, AcpAuthenticateResponse, AcpCatalogResponse, AcpConnectResponse,
  AcpDisconnectResponse, AcpExternalAgentInfo, AcpExternalConfigOption, AcpExternalModelOption,
  AcpLoginPhase, AcpLoginResponse, AcpSessionBinding, AcpSetModelResponse,
  ModelCapabilityOption, ModelModelsResponse, ModelOptionProvider, ModelOptionsResponse
} from '../gatewayTypes.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { compactPreview } from '../lib/text.js'
import type { Theme } from '../theme.js'
import { BOLD, clampIndex, consumeKey, SelectableRow, useAliveRef } from './overlayKit.js'
import { windowItems } from './overlayLayout.js'
import { InfoRow, ModalShell, type KeyboardHint } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'

const MAX_DRAWER_HEIGHT = 16, MAX_VISIBLE = 10, MIN_PANEL_WIDTH = 40, MAX_PANEL_WIDTH = 110
const TWO_PANE_MIN_WIDTH = 84, DISCOVERY_DEBOUNCE_MS = 180, ACP_LOGIN_POLL_MS = 1000
type Stage = 'provider' | 'model'

interface CoreAcpSpec {
  readonly id: 'claude-code' | 'antigravity' | 'codex'; readonly label: 'Claude-ACP' | 'AGY-ACP' | 'Codex-ACP'
  readonly binary: 'claude' | 'agy' | 'codex'; readonly provider: AcpExternalAgentInfo['provider']
  readonly transport: AcpExternalAgentInfo['transport']; readonly defaultInstallHint: string; readonly description: string
}

const CORE_ACP_SPECS: readonly CoreAcpSpec[] = [
  { id: 'claude-code', label: 'Claude-ACP', binary: 'claude', provider: 'claude-code', transport: 'claude-stream-json', defaultInstallHint: 'npm i -g @anthropic-ai/claude-code  (or @zed-industries/claude-agent-acp)', description: 'Anthropic Claude Code external ACP runtime' },
  { id: 'antigravity', label: 'AGY-ACP', binary: 'agy', provider: 'antigravity', transport: 'acp', defaultInstallHint: 'Install Antigravity CLI (agy) on PATH or set XERXES_ANTIGRAVITY_ACP_CMD', description: 'Google Antigravity external ACP runtime' },
  { id: 'codex', label: 'Codex-ACP', binary: 'codex', provider: 'codex', transport: 'codex-exec-json', defaultInstallHint: 'npm i -g @openai/codex  (or @agentclientprotocol/codex-acp)', description: 'OpenAI Codex external ACP runtime' }
] as const

interface NativeSourceRow { readonly kind: 'native'; readonly key: string; readonly name: string; readonly provider: ModelOptionProvider }
interface AcpSourceRow { readonly kind: 'acp'; readonly key: string; readonly agentId: string; readonly label: string; readonly binary: string; readonly agent: AcpExternalAgentInfo; readonly installHint: string }
type PickerSourceRow = NativeSourceRow | AcpSourceRow
interface ModelDiscovery { catalog: ModelCapabilityOption[]; error?: string; models: string[]; requestId: number; source?: string; status: 'error' | 'loading' | 'partial' | 'ready'; warning?: string }
interface ModelRow { custom: boolean; model: string }
interface AcpLoginFlowState { readonly authorizationUrl?: string; readonly code: string; readonly error?: string; readonly loginId: string; readonly needsCode: boolean; readonly phase: AcpLoginPhase; readonly submitting: boolean; readonly terminalHint?: string }
interface AcpAgentRuntimeState { readonly authMethods: readonly AcpAuthMethodInfo[]; readonly binding?: AcpSessionBinding; readonly catalogLoaded: boolean; readonly error?: string; readonly installHint?: string; readonly login?: AcpLoginFlowState; readonly models: readonly AcpExternalModelOption[]; readonly status: 'auth_required' | 'connecting' | 'error' | 'idle' | 'ready' }
type AcpStep2Item =
  | { readonly kind: 'acp_model'; readonly model: AcpExternalModelOption }
  | { readonly kind: 'acp_disconnect' } | { readonly kind: 'acp_connect' }
  | { readonly kind: 'acp_auth_method'; readonly method: AcpAuthMethodInfo }
  | { readonly kind: 'acp_login_start' } | { readonly kind: 'acp_retry_connect' } | { readonly kind: 'acp_recheck' }
interface CapacityEditorState { busy: boolean; context: string; contextHint?: number; error?: string; field: 'context' | 'output'; model: string; output: string; outputHint?: number; profile: string }

export interface ModelPickerTarget {
  readonly title?: string; readonly activeProfile?: string; readonly activeModel?: string
  readonly hideAcp?: boolean; readonly scopeLabel?: string; readonly onEffort?: () => void
  readonly onPick: (choice: { profile: string; model: string }) => Promise<void> | void
}
export interface ModelPickerProps {
  allowPersistGlobal?: boolean; initialFilter?: string; onCancel?: () => void
  onSelect: (value: string) => void; sessionId?: null | string; t?: Theme; target?: ModelPickerTarget
}

const EMPTY_ACP_STATE: AcpAgentRuntimeState = { status: 'idle', models: [], authMethods: [], catalogLoaded: false }
const isExternalAcpBinding = (b: AcpSessionBinding | null | undefined): b is AcpSessionBinding => isClientExternalAcpBinding(b)
const uniqueModels = (vals: readonly (null | string | undefined)[]) => [...new Set(vals.map(v => v?.trim()).filter((v): v is string => Boolean(v)))]
const looksLikeAuthFailure = (err?: string) => Boolean(err && /\b(auth|authenticate|authentication|unauthenticated|unauthorized|sign[\s-]?in|log[\s-]?in|oauth|credential|api[\s-]?key)\b/i.test(err))
const capacityInput = (v: string): number | null | undefined => {
  const tr = v.trim(); if (!tr) return null; if (!/^\d+$/u.test(tr)) return undefined
  const n = Number(tr); return Number.isSafeInteger(n) && n > 0 ? n : undefined
}
const modelLabel = (model: string, catalog?: readonly { id: string; display_name?: string; description?: string }[]) => {
  const e = catalog?.find(c => c.id === model)
  return !e?.display_name ? model : e.description ? `${e.display_name} · ${e.description}` : e.display_name
}
const acpModelLabel = (m: AcpExternalModelOption) => {
  const n = m.name?.trim() || m.id, d = m.description?.trim()
  return d && d !== n ? `${n} · ${d}` : n
}

function extractAcpModels(binding: AcpSessionBinding | null | undefined, configOptions?: readonly AcpExternalConfigOption[]): AcpExternalModelOption[] {
  const seen = new Set<string>(), out: AcpExternalModelOption[] = []
  const push = (id: string, name?: string, description?: string) => {
    const clean = id.trim(); if (!clean || seen.has(clean)) return; seen.add(clean)
    out.push({ id: clean, name: name?.trim() || clean, ...(description?.trim() ? { description: description.trim() } : {}) })
  }
  for (const m of binding?.models ?? []) push(m.id, m.name, m.description)
  if (!out.length) {
    const opts = configOptions?.length ? configOptions : binding?.config_options ?? []
    const mOpt = opts.find(o => o.category === 'model' || o.id === 'model' || o.id === binding?.model_config_id)
    for (const c of mOpt?.options ?? []) push(c.value, c.name, c.description)
  }
  if (binding?.current_model && !seen.has(binding.current_model.trim())) {
    out.unshift({ id: binding.current_model.trim(), name: binding.current_model_name?.trim() || binding.current_model.trim() })
  }
  return out
}

function buildAcpSourceRows(discovered: readonly AcpExternalAgentInfo[], activeBinding: AcpSessionBinding | null): AcpSourceRow[] {
  const byId = new Map<string, AcpExternalAgentInfo>()
  for (const a of discovered) if (a?.id && a.id !== 'xerxes' && a.transport !== 'native') byId.set(a.id, a)
  const rows: AcpSourceRow[] = CORE_ACP_SPECS.map(spec => {
    const found = byId.get(spec.id); byId.delete(spec.id)
    const active = Boolean(isExternalAcpBinding(activeBinding) && activeBinding.agent_id === spec.id)
    const base: AcpExternalAgentInfo = found ?? { id: spec.id, name: spec.label, provider: spec.provider, transport: spec.transport, available: false, installHint: spec.defaultInstallHint, description: spec.description }
    return { kind: 'acp', key: `acp:${spec.id}`, agentId: spec.id, label: spec.label, binary: spec.binary, agent: { ...base, available: base.available || active }, installHint: found?.installHint?.trim() || spec.defaultInstallHint }
  })
  for (const extra of byId.values()) {
    const raw = extra.name?.trim() || extra.id, cmdBase = extra.command?.trim().split(/[\\/]/).pop() || extra.id
    rows.push({ kind: 'acp', key: `acp:${extra.id}`, agentId: extra.id, label: /acp$/i.test(raw) ? raw : `${raw}-ACP`, binary: cmdBase, agent: extra, installHint: extra.installHint?.trim() || `Ensure \`${cmdBase}\` is installed and on PATH` })
  }
  return rows
}

const familyOf = (model: string): string => {
  const id = model.startsWith('~') ? model.slice(1) : model, slash = id.indexOf('/')
  if (slash > 0) return id.slice(0, slash)
  const parts = id.split('-')
  return parts.length > 1 && /^\d/.test(parts[parts.length - 1] ?? '') ? parts.slice(0, -1).join('-') : id
}

function groupByFamily(rows: readonly ModelRow[]): ModelRow[] {
  const map = new Map<string, ModelRow[]>()
  for (const r of rows) { const k = r.model ? familyOf(r.model) : ''; const b = map.get(k); if (b) b.push(r); else map.set(k, [r]) }
  return [...map.values()].flat()
}

function indexedDisplayRows(rows: readonly ModelRow[]): Array<{ caption?: string; row?: ModelRow; index: number }> {
  const counts = new Map<string, number>()
  for (const r of rows) if (r.model) counts.set(familyOf(r.model), (counts.get(familyOf(r.model)) ?? 0) + 1)
  const out: Array<{ caption?: string; row?: ModelRow; index: number }> = []
  let prev: string | null = null, cursor = 0
  for (const row of rows) {
    if (row.model) {
      const fam = familyOf(row.model), size = counts.get(fam) ?? 1
      if (fam !== prev && size > 1) { out.push({ caption: `${fam} · ${size}`, index: -1 }); prev = fam }
    }
    out.push({ row, index: cursor++ })
  }
  return out
}

const pagerCaption = (offset: number, hiddenBelow: number, idx: number, total: number) =>
  `${offset > 0 ? `↑ ${offset}` : ''}${offset > 0 && hiddenBelow > 0 ? '  ' : ''}${hiddenBelow > 0 ? `↓ ${hiddenBelow}` : ''}  ${idx + 1}/${total}`

export function ModelPicker({ allowPersistGlobal = false, initialFilter = '', onCancel, onSelect, sessionId, t: suppliedTheme, target }: ModelPickerProps) {
  const { gw } = useGateway()
  const storeSessionId = useStore($uiSessionId), storeUiState = useStore($uiState), storeTheme = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const t = suppliedTheme ?? storeTheme
  const effectiveSessionId = sessionId === undefined ? storeSessionId : sessionId
  const hideAcp = target?.hideAcp === true, pickerTitle = target?.title ?? 'Model', twoPane = width >= TWO_PANE_MIN_WIDTH

  const [providers, setProviders] = useState<ModelOptionProvider[]>([])
  const [acpAgents, setAcpAgents] = useState<AcpExternalAgentInfo[]>([])
  const [acpSupported, setAcpSupported] = useState(false)
  const [acpActiveBinding, setAcpActiveBinding] = useState<AcpSessionBinding | null>(isExternalAcpBinding(storeUiState.acpBinding) ? storeUiState.acpBinding : null)
  const [acpStates, setAcpStates] = useState<Record<string, AcpAgentRuntimeState>>({})
  const [acpBusy, setAcpBusy] = useState(false)
  const [acpRechecking, setAcpRechecking] = useState(false)
  const [capacityEditor, setCapacityEditor] = useState<CapacityEditorState | null>(null)
  const [currentModel, setCurrentModel] = useState('')
  const [discoveryVersion, setDiscoveryVersion] = useState(0)
  const [filter, setFilter] = useState('')
  const [modelIdx, setModelIdx] = useState(0)
  const [selectedSourceKey, setSelectedSourceKey] = useState<null | string>(null)
  const [optionsError, setOptionsError] = useState('')
  const [optionsLoading, setOptionsLoading] = useState(true)
  const [optionsRequest, setOptionsRequest] = useState(0)
  const [persistGlobal, setPersistGlobal] = useState(false)
  const [providerIdx, setProviderIdx] = useState(0)
  const [stage, setStage] = useState<Stage>('provider')
  const browsedRef = useRef(false), discoveries = useRef(new Map<string, ModelDiscovery>()), nextDiscoveryRequest = useRef(0)
  const mountedRef = useAliveRef(), loginPollRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const activeLoginRef = useRef<{ agentId: string; loginId: string } | null>(null)
  const sessionParams = useMemo(() => (effectiveSessionId ? { session_id: effectiveSessionId } : {}), [effectiveSessionId])

  const stopLoginPoll = useCallback(() => {
    if (loginPollRef.current !== null) { clearInterval(loginPollRef.current); loginPollRef.current = null }
  }, [])
  const cancelActiveLogin = useCallback(() => {
    stopLoginPoll()
    const cur = activeLoginRef.current; activeLoginRef.current = null
    if (cur?.loginId) void gw.request<AcpLoginResponse>('acp.login', { action: 'cancel', login_id: cur.loginId, ...sessionParams }).catch(() => null)
  }, [gw, sessionParams, stopLoginPoll])

  useEffect(() => () => { nextDiscoveryRequest.current += 1; discoveries.current.clear(); cancelActiveLogin() }, [cancelActiveLogin])

  const close = useCallback(() => { cancelActiveLogin(); if (!target) patchOverlayState({ modelPicker: false }); onCancel?.() }, [cancelActiveLogin, onCancel, target])
  const select = useCallback((value: string) => { cancelActiveLogin(); if (!target) patchOverlayState({ modelPicker: false }); onSelect(value) }, [cancelActiveLogin, onSelect, target])

  const selectNativeModel = useCallback((profileSlug: string, model: string) => {
    if (target) { cancelActiveLogin(); void Promise.resolve(target.onPick({ profile: profileSlug, model })); return }
    const value = `${model} --provider ${profileSlug}${allowPersistGlobal && persistGlobal ? ' --global' : ` ${TUI_SESSION_MODEL_FLAG}`}`
    if (isExternalAcpBinding(acpActiveBinding)) {
      setAcpBusy(true)
      void gw.request<AcpDisconnectResponse>('acp.disconnect', sessionParams).catch(() => null).finally(() => {
        if (mountedRef.current) { setAcpBusy(false); setAcpActiveBinding(null) }
        patchUiState({ acpBinding: null }); select(value)
      })
      return
    }
    select(value)
  }, [acpActiveBinding, allowPersistGlobal, cancelActiveLogin, gw, mountedRef, persistGlobal, select, sessionParams, target])

  const patchAcpState = useCallback((agentId: string, updater: (prev: AcpAgentRuntimeState) => AcpAgentRuntimeState) => {
    setAcpStates(cur => ({ ...cur, [agentId]: updater(cur[agentId] ?? EMPTY_ACP_STATE) }))
  }, [])
  const patchLogin = useCallback((agentId: string, fn: (l: AcpLoginFlowState) => AcpLoginFlowState) => {
    patchAcpState(agentId, prev => ({ ...prev, ...(prev.login ? { login: fn(prev.login) } : {}) }))
  }, [patchAcpState])

  const refreshAcpAgents = useCallback(async () => {
    try {
      const res = asRpcResult<AcpAgentsResponse>(await gw.request<AcpAgentsResponse>('acp.agents', sessionParams))
      if (!res || !Array.isArray(res.agents)) return { agents: [] as AcpExternalAgentInfo[], active: null as AcpSessionBinding | null, supported: false }
      return { agents: res.agents, active: isExternalAcpBinding(res.active) ? res.active : null, supported: true }
    } catch { return { agents: [] as AcpExternalAgentInfo[], active: null as AcpSessionBinding | null, supported: false } }
  }, [gw, sessionParams])

  const loadAcpCatalog = useCallback(async (agentId: string, seed?: AcpSessionBinding | null) => {
    try {
      const res = asRpcResult<AcpCatalogResponse>(await gw.request<AcpCatalogResponse>('acp.catalog', sessionParams))
      if (!mountedRef.current) return
      const binding = isExternalAcpBinding(res?.binding) ? res.binding : isExternalAcpBinding(seed) ? seed : undefined
      const models = extractAcpModels(binding, res?.config_options)
      if (binding) { setAcpActiveBinding(binding); patchUiState({ acpBinding: binding }) }
      patchAcpState(agentId, p => ({ ...p, status: 'ready', catalogLoaded: true, models: models.length ? models : p.models, ...(binding ? { binding } : p.binding ? { binding: p.binding } : {}) }))
    } catch {
      if (!mountedRef.current) return
      const fallback = extractAcpModels(seed)
      patchAcpState(agentId, p => ({ ...p, status: 'ready', catalogLoaded: true, models: fallback.length ? fallback : p.models, ...(seed ? { binding: seed } : p.binding ? { binding: p.binding } : {}) }))
    }
  }, [gw, mountedRef, patchAcpState, sessionParams])

  useEffect(() => {
    let active = true
    setOptionsLoading(true); setOptionsError('')
    const optP = gw.request<ModelOptionsResponse>('model.options', sessionParams).then(raw => ({ ok: true as const, raw })).catch((reason: unknown) => ({ ok: false as const, reason }))
    const acpP = hideAcp ? Promise.resolve({ agents: [] as AcpExternalAgentInfo[], active: null, supported: false }) : refreshAcpAgents()
    void Promise.all([optP, acpP]).then(([optRes, acpRes]) => {
      if (!active) return
      const resolvedActive = hideAcp ? null : acpRes.supported ? acpRes.active : isExternalAcpBinding(storeUiState.acpBinding) ? storeUiState.acpBinding : null
      setAcpSupported(acpRes.supported); setAcpAgents(acpRes.agents); setAcpActiveBinding(resolvedActive)
      if (resolvedActive) {
        const seedModels = extractAcpModels(resolvedActive)
        setAcpStates(p => ({ ...p, [resolvedActive.agent_id]: { status: 'ready', binding: resolvedActive, models: seedModels, authMethods: resolvedActive.capabilities?.auth_methods ?? [], catalogLoaded: seedModels.length > 0 } }))
      }
      if (!optRes.ok) {
        setOptionsError(rpcErrorMessage(optRes.reason)); setProviders([]); setCurrentModel(resolvedActive?.current_model ?? '')
        setProviderIdx(0); setModelIdx(0); setSelectedSourceKey(null); setStage('provider'); setFilter(''); setOptionsLoading(false); return
      }
      const res = asRpcResult<ModelOptionsResponse>(optRes.raw)
      if (!res) { setOptionsError('invalid response: model.options'); setOptionsLoading(false); return }
      const rawNext = res.providers ?? []
      const next = target?.activeProfile ? rawNext.map(i => ({ ...i, is_current: i.slug === target.activeProfile })) : rawNext
      discoveries.current.clear(); setDiscoveryVersion(v => v + 1); setProviders(next)
      setCurrentModel(target?.activeModel !== undefined ? target.activeModel : String(res.model ?? ''))
      const initIdx = resolvedActive
        ? (() => { const pos = buildAcpSourceRows(acpRes.agents, resolvedActive).findIndex(r => r.agentId === resolvedActive.agent_id); return pos >= 0 ? next.length + pos : 0 })()
        : Math.max(0, next.findIndex(p => p.is_current))
      if (resolvedActive) void loadAcpCatalog(resolvedActive.agent_id, resolvedActive)
      setProviderIdx(initIdx); setModelIdx(0)
      const trimmed = initialFilter.trim()
      if (trimmed && next[initIdx]) { setSelectedSourceKey(next[initIdx]!.slug); setStage('model'); setFilter(trimmed) }
      else { setSelectedSourceKey(null); setStage('provider'); setFilter('') }
      setOptionsLoading(false)
    })
    return () => { active = false }
  }, [effectiveSessionId, gw, hideAcp, initialFilter, loadAcpCatalog, optionsRequest, refreshAcpAgents, sessionParams, target?.activeModel, target?.activeProfile])

  const discoverModels = useCallback((selected: ModelOptionProvider, refresh = false) => {
    const cached = discoveries.current.get(selected.slug)
    if (!refresh && cached && (cached.status === 'loading' || cached.status === 'ready')) return
    const requestId = ++nextDiscoveryRequest.current
    discoveries.current.set(selected.slug, { catalog: cached?.catalog ?? [], models: cached?.models ?? [], requestId, status: 'loading' })
    setDiscoveryVersion(v => v + 1)
    void gw.request<ModelModelsResponse>('model.models', { profile_name: selected.slug }).then(raw => {
      if (discoveries.current.get(selected.slug)?.requestId !== requestId) return
      const res = asRpcResult<ModelModelsResponse>(raw); if (!res) throw new Error('invalid response: model.models')
      const warning = res.warning?.trim()
      discoveries.current.set(selected.slug, { catalog: res.catalog ?? [], models: uniqueModels(res.models ?? []), requestId, ...(res.source !== undefined ? { source: res.source } : {}), status: warning ? 'partial' : 'ready', ...(warning ? { warning } : {}) })
      setDiscoveryVersion(v => v + 1)
    }).catch((reason: unknown) => {
      if (discoveries.current.get(selected.slug)?.requestId !== requestId) return
      discoveries.current.set(selected.slug, { catalog: cached?.catalog ?? [], error: rpcErrorMessage(reason), models: cached?.models ?? [], requestId, status: 'error' })
      setDiscoveryVersion(v => v + 1)
    })
  }, [gw])

  const connectAcp = useCallback(async (row: AcpSourceRow) => {
    cancelActiveLogin(); setAcpBusy(true)
    patchAcpState(row.agentId, p => ({ status: 'connecting', models: p.models, authMethods: p.authMethods, catalogLoaded: p.catalogLoaded, ...(p.binding ? { binding: p.binding } : {}) }))
    try {
      const res = asRpcResult<AcpConnectResponse>(await gw.request<AcpConnectResponse>('acp.connect', { ...sessionParams, agent_id: row.agentId }))
      if (!mountedRef.current) return
      if (!res) throw new Error('invalid response: acp.connect')
      if (res.ok && res.binding) {
        const b = res.binding; setAcpActiveBinding(b); patchUiState({ acpBinding: b })
        setAcpStates(c => ({ ...c, [row.agentId]: { status: 'ready', binding: b, models: extractAcpModels(b), authMethods: b.capabilities?.auth_methods ?? [], catalogLoaded: false } }))
        setModelIdx(0); await loadAcpCatalog(row.agentId, b); return
      }
      const errText = res.error?.trim() || `Could not connect ${row.label}`, authMethods = res.auth_methods ?? []
      const needsAuth = res.auth_required === true || authMethods.length > 0 || looksLikeAuthFailure(errText)
      patchAcpState(row.agentId, p => ({ status: needsAuth ? 'auth_required' : 'error', models: p.models, authMethods: authMethods.length ? authMethods : p.authMethods, catalogLoaded: false, error: errText, ...(res.install_hint ? { installHint: res.install_hint } : {}) }))
      setModelIdx(0)
    } catch (reason: unknown) {
      if (!mountedRef.current) return
      const errText = rpcErrorMessage(reason)
      patchAcpState(row.agentId, p => ({ status: looksLikeAuthFailure(errText) ? 'auth_required' : 'error', models: p.models, authMethods: p.authMethods, catalogLoaded: false, error: errText }))
    } finally { if (mountedRef.current) setAcpBusy(false) }
  }, [cancelActiveLogin, gw, loadAcpCatalog, mountedRef, patchAcpState, sessionParams])

  const startAcpLoginFlow = useCallback(async (row: AcpSourceRow) => {
    cancelActiveLogin(); setAcpBusy(true)
    const setLogin = (login: AcpLoginFlowState) => patchAcpState(row.agentId, p => ({ ...p, status: 'auth_required', login }))
    setLogin({ loginId: '', phase: 'starting', needsCode: false, code: '', submitting: false })
    try {
      const res = asRpcResult<AcpLoginResponse>(await gw.request<AcpLoginResponse>('acp.login', { action: 'start', agent_id: row.agentId, ...sessionParams }))
      if (!mountedRef.current) return
      if (!res) throw new Error('invalid response: acp.login')
      if (res.phase === 'done') { setAcpBusy(false); void connectAcp(row); return }
      if (!res.ok || res.phase === 'error') {
        setLogin({ loginId: res.login_id ?? '', phase: 'error', needsCode: false, code: '', submitting: false, error: res.error?.trim() || `Could not start ${row.label} sign-in` })
        setAcpBusy(false); return
      }
      const loginId = res.login_id ?? ''
      activeLoginRef.current = loginId ? { agentId: row.agentId, loginId } : null
      setLogin({ loginId, phase: res.phase, needsCode: res.needs_code === true, code: '', submitting: false, ...(res.authorization_url ? { authorizationUrl: res.authorization_url } : {}) })
      setAcpBusy(false)
      if (loginId) {
        stopLoginPoll()
        const timer = setInterval(() => {
          if (!mountedRef.current || activeLoginRef.current?.loginId !== loginId) { stopLoginPoll(); return }
          void gw.request<AcpLoginResponse>('acp.login', { action: 'status', login_id: loginId, ...sessionParams }).then(raw => {
            if (!mountedRef.current || activeLoginRef.current?.loginId !== loginId) return
            const poll = asRpcResult<AcpLoginResponse>(raw); if (!poll) return
            if (poll.phase === 'done') { stopLoginPoll(); activeLoginRef.current = null; void connectAcp(row); return }
            if (!poll.ok || poll.phase === 'error' || poll.phase === 'cancelled') {
              stopLoginPoll(); activeLoginRef.current = null
              patchLogin(row.agentId, l => ({ ...l, phase: poll.phase === 'cancelled' ? 'cancelled' : 'error', submitting: false, ...(poll.error ? { error: poll.error } : {}) }))
              return
            }
            patchLogin(row.agentId, l => ({ ...l, phase: poll.phase, needsCode: poll.needs_code === true || l.needsCode, ...(poll.authorization_url ? { authorizationUrl: poll.authorization_url } : l.authorizationUrl ? { authorizationUrl: l.authorizationUrl } : {}) }))
          }).catch(() => undefined)
        }, ACP_LOGIN_POLL_MS)
        timer.unref?.(); loginPollRef.current = timer
      }
    } catch (reason: unknown) {
      if (!mountedRef.current) return
      setLogin({ loginId: '', phase: 'error', needsCode: false, code: '', submitting: false, error: rpcErrorMessage(reason) }); setAcpBusy(false)
    }
  }, [cancelActiveLogin, connectAcp, gw, mountedRef, patchAcpState, patchLogin, sessionParams, stopLoginPoll])

  const submitAcpLoginCode = useCallback(async (row: AcpSourceRow, login: AcpLoginFlowState) => {
    const code = login.code.trim()
    if (!code || !login.loginId) { patchLogin(row.agentId, l => ({ ...l, error: 'Paste the authorization code first.' })); return }
    setAcpBusy(true)
    patchLogin(row.agentId, l => ({ loginId: l.loginId, phase: 'verifying', needsCode: l.needsCode, code: l.code, submitting: true, ...(l.authorizationUrl ? { authorizationUrl: l.authorizationUrl } : {}) }))
    try {
      const res = asRpcResult<AcpLoginResponse>(await gw.request<AcpLoginResponse>('acp.login', { action: 'submit', login_id: login.loginId, code, ...sessionParams }))
      if (!mountedRef.current) return
      if (!res) throw new Error('invalid response: acp.login')
      if (res.phase === 'done') { stopLoginPoll(); activeLoginRef.current = null; setAcpBusy(false); void connectAcp(row); return }
      patchLogin(row.agentId, l => !res.ok || res.phase === 'error'
        ? { ...l, phase: 'awaiting_code', submitting: false, error: res.error?.trim() || 'Could not verify authorization code.' }
        : { ...l, phase: res.phase, submitting: false })
    } catch (reason: unknown) {
      if (mountedRef.current) patchLogin(row.agentId, l => ({ ...l, phase: 'awaiting_code', submitting: false, error: rpcErrorMessage(reason) }))
    } finally { if (mountedRef.current) setAcpBusy(false) }
  }, [connectAcp, gw, mountedRef, patchLogin, sessionParams, stopLoginPoll])

  const runAcpAuthMethod = useCallback(async (row: AcpSourceRow, method: AcpAuthMethodInfo) => {
    if (row.agentId === 'antigravity' && (method.type === 'terminal' || method.args?.includes('--login'))) { void startAcpLoginFlow(row); return }
    setAcpBusy(true)
    try {
      const res = asRpcResult<AcpAuthenticateResponse>(await gw.request<AcpAuthenticateResponse>('acp.authenticate', { ...sessionParams, agent_id: row.agentId, method_id: method.id }))
      if (!mountedRef.current) return
      if (!res) throw new Error('invalid response: acp.authenticate')
      if (res.ok && res.mode === 'agent') { setAcpBusy(false); void connectAcp(row); return }
      if (res.ok && res.mode === 'terminal') {
        if (row.agentId === 'antigravity' || res.args?.includes('--login')) { setAcpBusy(false); void startAcpLoginFlow(row); return }
        const cmd = [res.command, ...(res.args ?? [])].filter(Boolean).join(' ').trim()
        patchAcpState(row.agentId, p => ({ ...p, status: 'auth_required', login: { loginId: '', phase: 'waiting_browser', needsCode: false, code: '', submitting: false, terminalHint: cmd || `Run ${row.binary} login in your terminal` } }))
        return
      }
      patchAcpState(row.agentId, p => ({ ...p, status: 'auth_required', error: res.error?.trim() || 'Authentication failed' }))
    } catch (reason: unknown) {
      if (mountedRef.current) patchAcpState(row.agentId, p => ({ ...p, status: 'auth_required', error: rpcErrorMessage(reason) }))
    } finally { if (mountedRef.current) setAcpBusy(false) }
  }, [connectAcp, gw, mountedRef, patchAcpState, sessionParams, startAcpLoginFlow])

  const selectAcpModel = useCallback(async (row: AcpSourceRow, modelId: string) => {
    setAcpBusy(true)
    try {
      const res = asRpcResult<AcpSetModelResponse>(await gw.request<AcpSetModelResponse>('acp.set_model', { ...sessionParams, model_id: modelId }))
      if (!mountedRef.current) return
      if (!res?.ok) throw new Error(res?.error?.trim() || `Could not switch ${row.label} model`)
      if (res.binding) { setAcpActiveBinding(res.binding); patchUiState({ acpBinding: res.binding }) }
      setAcpBusy(false); close()
    } catch (reason: unknown) {
      if (mountedRef.current) { patchAcpState(row.agentId, p => ({ ...p, error: rpcErrorMessage(reason) })); setAcpBusy(false) }
    }
  }, [close, gw, mountedRef, patchAcpState, sessionParams])

  const disconnectAcp = useCallback(async (agentId: string) => {
    cancelActiveLogin(); setAcpBusy(true)
    try {
      await gw.request<AcpDisconnectResponse>('acp.disconnect', sessionParams)
      if (!mountedRef.current) return
      setAcpActiveBinding(null); patchUiState({ acpBinding: null })
      setAcpStates(c => ({ ...c, [agentId]: EMPTY_ACP_STATE }))
      setFilter(''); setModelIdx(0); setStage('provider')
    } catch (reason: unknown) {
      if (mountedRef.current) patchAcpState(agentId, p => ({ ...p, error: rpcErrorMessage(reason) }))
    } finally { if (mountedRef.current) setAcpBusy(false) }
  }, [cancelActiveLogin, gw, mountedRef, patchAcpState, sessionParams])

  const recheckAcpAgents = useCallback(async () => {
    setAcpRechecking(true)
    const res = await refreshAcpAgents()
    if (!mountedRef.current) return
    if (res.supported) { setAcpSupported(true); setAcpAgents(res.agents); setAcpActiveBinding(res.active) }
    setAcpRechecking(false)
  }, [mountedRef, refreshAcpAgents])

  const providerNames = useMemo(() => providerDisplayNames(providers), [providers])
  const nativeSourceRows = useMemo<NativeSourceRow[]>(() => providers.map((provider, i) => ({ kind: 'native', key: provider.slug, name: providerNames[i] ?? provider.name ?? provider.slug, provider })), [providerNames, providers])
  const showAcpRows = !hideAcp && (acpSupported || providers.length > 0 || Boolean(acpActiveBinding) || !optionsError)
  const acpSourceRows = useMemo<AcpSourceRow[]>(() => (showAcpRows ? buildAcpSourceRows(acpAgents, acpActiveBinding) : []), [acpActiveBinding, acpAgents, showAcpRows])
  const sourceRows = useMemo<PickerSourceRow[]>(() => [...nativeSourceRows, ...acpSourceRows], [acpSourceRows, nativeSourceRows])
  const filteredSourceRows = useMemo(() => stage !== 'provider' || !filter.trim() ? sourceRows : fuzzyRank(sourceRows, filter, r => r.kind === 'native' ? `${r.name} ${r.provider.slug} ${r.provider.provider_type ?? ''} ${r.provider.configured_model ?? ''}` : `${r.label} ${r.agentId} ${r.agent.name} ${r.binary} acp ${r.agent.description}`).map(r => r.item), [filter, sourceRows, stage])
  const activeSource = useMemo(() => stage === 'model' ? sourceRows.find(c => c.key === selectedSourceKey) : filteredSourceRows[providerIdx], [filteredSourceRows, providerIdx, selectedSourceKey, sourceRows, stage])
  const provider = activeSource?.kind === 'native' ? activeSource.provider : undefined
  const activeAcpSource = activeSource?.kind === 'acp' ? activeSource : undefined
  const activeSourceTitle = !activeSource ? '(unknown provider)' : activeSource.kind === 'native' ? activeSource.name : activeSource.label
  const isAcpRowActive = useCallback((id: string) => isExternalAcpBinding(acpActiveBinding) && acpActiveBinding.agent_id === id, [acpActiveBinding])

  const buildNativeRows = useCallback((prov: ModelOptionProvider | undefined, disc: ModelDiscovery | undefined, applyFilter: boolean): ModelRow[] => {
    if (!prov) return []
    const all = uniqueModels([...(prov.is_current && !isExternalAcpBinding(acpActiveBinding) ? [currentModel] : []), ...(disc?.models ?? []), prov.configured_model])
    const filtered = applyFilter && filter.trim() ? fuzzyRank(all, filter, m => m).map(r => r.item) : all
    if (filtered.length) return groupByFamily(filtered.map(model => ({ custom: false, model })))
    return applyFilter && filter.trim() ? [{ custom: true, model: filter.trim() }] : []
  }, [acpActiveBinding, currentModel, filter])

  const discovery = useMemo(() => (activeSource?.kind === 'native' ? discoveries.current.get(activeSource.provider.slug) : undefined), [activeSource, discoveryVersion])
  const modelRows = useMemo(() => buildNativeRows(provider, discovery, stage === 'model' && activeSource?.kind === 'native'), [activeSource, buildNativeRows, discovery, provider, stage])

  const buildAcpStep2Items = useCallback((row: AcpSourceRow, applyFilter: boolean): AcpStep2Item[] => {
    const rt = acpStates[row.agentId], active = isAcpRowActive(row.agentId)
    if (active) {
      const models = rt?.models.length ? rt.models : extractAcpModels(acpActiveBinding)
      const q = applyFilter ? filter.trim() : ''
      const list = q ? fuzzyRank(models, q, m => `${m.id} ${m.name} ${m.description ?? ''}`).map(r => r.item) : models
      const items: AcpStep2Item[] = list.map(model => ({ kind: 'acp_model', model }))
      if (!q || 'disconnect'.includes(q.toLowerCase())) items.push({ kind: 'acp_disconnect' })
      return items
    }
    if (!row.agent.available) return [{ kind: 'acp_recheck' }]
    if (rt?.status === 'connecting') return []
    if (rt?.status === 'auth_required') {
      if (rt.login && rt.login.phase !== 'cancelled') return []
      const items: AcpStep2Item[] = rt.authMethods.map(method => ({ kind: 'acp_auth_method', method }))
      if (!rt.authMethods.length || (row.agentId === 'antigravity' && !rt.authMethods.some(m => m.type === 'terminal'))) items.push({ kind: 'acp_login_start' })
      items.push({ kind: 'acp_retry_connect' })
      return items
    }
    if (rt?.status === 'error') return [{ kind: 'acp_connect' }, ...(row.agentId === 'antigravity' ? [{ kind: 'acp_login_start' as const }] : [])]
    return [{ kind: 'acp_connect' }]
  }, [acpActiveBinding, acpStates, filter, isAcpRowActive])

  const activeAcpItems = useMemo(() => (activeAcpSource ? buildAcpStep2Items(activeAcpSource, stage === 'model') : []), [activeAcpSource, buildAcpStep2Items, stage])
  const activeAcpRuntime = activeAcpSource ? acpStates[activeAcpSource.agentId] : undefined
  const activeAcpLogin = activeAcpRuntime?.login && activeAcpRuntime.login.phase !== 'cancelled' ? activeAcpRuntime.login : undefined

  useEffect(() => { setProviderIdx(i => clampIndex(i, filteredSourceRows.length)) }, [filteredSourceRows.length])
  useEffect(() => { setModelIdx(i => clampIndex(i, activeAcpSource ? activeAcpItems.length : modelRows.length)) }, [activeAcpItems.length, activeAcpSource, modelRows.length])

  const back = useCallback(() => {
    if (activeAcpSource && activeAcpLogin) {
      cancelActiveLogin()
      patchAcpState(activeAcpSource.agentId, p => ({ status: p.status, models: p.models, authMethods: p.authMethods, catalogLoaded: p.catalogLoaded, ...(p.binding ? { binding: p.binding } : {}), ...(p.error ? { error: p.error } : {}) }))
      return
    }
    if (filter) { setFilter(''); setModelIdx(0); if (stage === 'provider') setProviderIdx(0); return }
    if (stage === 'model') { setProviderIdx(Math.max(0, sourceRows.findIndex(r => r.key === selectedSourceKey))); setModelIdx(0); setSelectedSourceKey(null); setStage('provider'); return }
    close()
  }, [activeAcpLogin, activeAcpSource, cancelActiveLogin, close, filter, patchAcpState, selectedSourceKey, sourceRows, stage])

  const openCapacityEditor = useCallback((profile: string, model: string) => {
    const disc = discoveries.current.get(profile)
    if (disc?.source === 'approved_local_setup' || providers.find(c => c.slug === profile)?.provider_type === 'local relay') return
    const cap = disc?.catalog.find(e => e.id === model)
    setCapacityEditor({
      busy: false, field: 'context', model, profile,
      context: cap?.context_source === 'override' && cap.context_limit !== undefined ? String(cap.context_limit) : '',
      output: cap?.output_source === 'override' && cap.max_output_tokens !== undefined ? String(cap.max_output_tokens) : '',
      ...(cap?.context_limit === undefined ? {} : { contextHint: cap.context_limit }),
      ...(cap?.max_output_tokens === undefined ? {} : { outputHint: cap.max_output_tokens })
    })
  }, [providers])

  const saveCapacityEditor = useCallback((ed: CapacityEditorState) => {
    const context_limit = capacityInput(ed.context), max_output_tokens = capacityInput(ed.output)
    if (context_limit === undefined || max_output_tokens === undefined) { setCapacityEditor({ ...ed, error: 'Use positive whole numbers, or blank to inherit.' }); return }
    setCapacityEditor({ busy: true, context: ed.context, field: ed.field, model: ed.model, output: ed.output, profile: ed.profile, ...(ed.contextHint === undefined ? {} : { contextHint: ed.contextHint }), ...(ed.outputHint === undefined ? {} : { outputHint: ed.outputHint }) })
    void gw.request('provider_model_override', { profile_name: ed.profile, model: ed.model, context_limit, max_output_tokens }).then(raw => {
      const res = asRpcResult(raw)
      if (!res || res.ok === false) throw new Error(res?.error ? String(res.error) : 'capacity update refused')
      setCapacityEditor(null)
      const sel = providers.find(c => c.slug === ed.profile); if (sel) discoverModels(sel, true)
    }).catch((r: unknown) => setCapacityEditor(c => (c ? { ...c, busy: false, error: rpcErrorMessage(r) } : c)))
  }, [discoverModels, gw, providers])

  const enterSource = useCallback((key: string, index = 0) => {
    const idx = sourceRows.findIndex(r => r.key === key), row = sourceRows[idx]; if (!row) return
    setProviderIdx(idx); setSelectedSourceKey(key); setFilter(''); setModelIdx(index); setStage('model')
    if (row.kind === 'native') { discoverModels(row.provider); return }
    const rt = acpStates[row.agentId]
    if (isAcpRowActive(row.agentId)) { if (!rt?.catalogLoaded) void loadAcpCatalog(row.agentId, acpActiveBinding); return }
    if (row.agent.available && rt?.status !== 'auth_required' && rt?.status !== 'connecting') void connectAcp(row)
  }, [acpActiveBinding, acpStates, connectAcp, discoverModels, isAcpRowActive, loadAcpCatalog, sourceRows])

  const activateAcpStep2Item = useCallback((row: AcpSourceRow, item: AcpStep2Item | undefined) => {
    if (!item || acpBusy) return
    if (item.kind === 'acp_model') void selectAcpModel(row, item.model.id)
    else if (item.kind === 'acp_disconnect') void disconnectAcp(row.agentId)
    else if (item.kind === 'acp_connect' || item.kind === 'acp_retry_connect') void connectAcp(row)
    else if (item.kind === 'acp_auth_method') void runAcpAuthMethod(row, item.method)
    else if (item.kind === 'acp_login_start') void startAcpLoginFlow(row)
    else void recheckAcpAgents()
  }, [acpBusy, connectAcp, disconnectAcp, recheckAcpAgents, runAcpAuthMethod, selectAcpModel, startAcpLoginFlow])

  const refreshAcpRow = useCallback((row: AcpSourceRow) => {
    if (isAcpRowActive(row.agentId)) void loadAcpCatalog(row.agentId, acpActiveBinding)
    else if (row.agent.available) void connectAcp(row)
    else void recheckAcpAgents()
  }, [acpActiveBinding, connectAcp, isAcpRowActive, loadAcpCatalog, recheckAcpAgents])

  useKeyboard(useCallback((event: KeyEvent) => {
    const name = event.name.toLowerCase(), seq = event.sequence ?? ''
    const isEsc = name === 'escape', isRet = isAcceptKey(event), isClose = event.ctrl && name === 'c', isRefresh = event.ctrl && name === 'r'
    const acceptTyped = event.ctrl && stage === 'model' && !activeAcpSource && isAcceptKey({ ...event, name, ctrl: false })

    if (capacityEditor) {
      if (isClose) { consumeKey(event); close(); return }
      if (isEsc) { consumeKey(event); setCapacityEditor(null); return }
      if (capacityEditor.busy) return
      const clearErr = (c: CapacityEditorState, patch: Partial<CapacityEditorState>): CapacityEditorState => {
        const next: CapacityEditorState = { busy: patch.busy ?? c.busy, context: patch.context ?? c.context, field: patch.field ?? c.field, model: c.model, output: patch.output ?? c.output, profile: c.profile, ...(c.contextHint === undefined ? {} : { contextHint: c.contextHint }), ...(c.outputHint === undefined ? {} : { outputHint: c.outputHint }) }
        return next
      }
      if (isRet) { consumeKey(event); saveCapacityEditor(capacityEditor); return }
      if (name === 'tab' || name === 'up' || name === 'down') { consumeKey(event); setCapacityEditor(c => (c ? clearErr(c, { field: c.field === 'context' ? 'output' : 'context' }) : c)); return }
      if (event.ctrl && name === 'u') { consumeKey(event); setCapacityEditor(c => (c ? clearErr(c, { context: '', output: '' }) : c)); return }
      if (name === 'backspace' || name === 'delete') { consumeKey(event); setCapacityEditor(c => (c ? clearErr(c, { [c.field]: c[c.field].slice(0, -1) }) : c)); return }
      if (!event.ctrl && !event.meta && !event.super && /^\d$/u.test(seq)) { consumeKey(event); setCapacityEditor(c => (c ? clearErr(c, { [c.field]: c[c.field] + seq }) : c)) }
      return
    }
    if (isClose) { consumeKey(event); close(); return }
    if (optionsLoading) { if (isEsc) { consumeKey(event); close() }; return }

    if (stage === 'model' && activeAcpSource && activeAcpLogin) {
      if (isEsc) { consumeKey(event); back(); return }
      if (activeAcpLogin.terminalHint) { if (isRet || name === 'r' || isRefresh) { consumeKey(event); void connectAcp(activeAcpSource) }; return }
      if (activeAcpLogin.phase === 'error') { if (isRet || name === 'r' || isRefresh) { consumeKey(event); void startAcpLoginFlow(activeAcpSource) }; return }
      if (activeAcpLogin.needsCode || activeAcpLogin.phase === 'awaiting_code' || activeAcpLogin.authorizationUrl) {
        if (isRet) { consumeKey(event); if (!activeAcpLogin.submitting) void submitAcpLoginCode(activeAcpSource, activeAcpLogin); return }
        if (name === 'backspace' || name === 'delete') { consumeKey(event); patchLogin(activeAcpSource.agentId, l => ({ ...l, code: l.code.slice(0, -1), ...(l.error ? { error: '' } : {}) })); return }
        if (event.ctrl && name === 'u') { consumeKey(event); patchLogin(activeAcpSource.agentId, l => ({ ...l, code: '' })); return }
        const clean = seq.replace(/[\r\n]/g, '')
        if (!event.ctrl && !event.meta && !event.super && clean.length >= 1 && !/[\x00-\x1f]/u.test(clean)) { consumeKey(event); patchLogin(activeAcpSource.agentId, l => ({ ...l, code: l.code + clean })) }
      }
      return
    }

    if (event.ctrl && name === 'e') {
      if (target?.onEffort) { consumeKey(event); target.onEffort(); return }
      if (stage === 'model' && activeSource?.kind === 'native' && selectedSourceKey && modelRows[modelIdx]?.model) {
        consumeKey(event); openCapacityEditor(selectedSourceKey, modelRows[modelIdx]!.model)
      }
      return
    }
    if (stage === 'model' && activeAcpSource && !activeAcpSource.agent.available && !isAcpRowActive(activeAcpSource.agentId) && ((!event.ctrl && !event.meta && !event.super && name === 'r') || isRefresh)) {
      consumeKey(event); void recheckAcpAgents(); return
    }
    if (isEsc) {
      consumeKey(event)
      if (twoPane && sourceRows.length > 0) { if (filter) { setFilter(''); setModelIdx(0) } else close() }
      else back()
      return
    }
    if (twoPane && sourceRows.length > 0) {
      if (name === 'right' && stage === 'provider') { consumeKey(event); const f = filteredSourceRows[providerIdx]; if (f) enterSource(f.key); return }
      if (name === 'left' && stage === 'model') { consumeKey(event); setFilter(''); setStage('provider'); return }
    }
    if (isRefresh) {
      if (!sourceRows.length) { consumeKey(event); setOptionsRequest(r => r + 1); return }
      if (activeAcpSource && (!twoPane || stage === 'model')) { consumeKey(event); refreshAcpRow(activeAcpSource); return }
      if (provider) { consumeKey(event); if (discovery?.status !== 'loading') discoverModels(provider, true); return }
    }
    if (name === 'up' || name === 'down' || isPageUpKey(event) || isPageDownKey(event)) {
      consumeKey(event)
      const step = Math.max(1, Math.min(10, height - (twoPane ? 12 : 14)))
      const delta = name === 'up' ? -1 : name === 'down' ? 1 : isPageUpKey(event) ? -step : step
      if (stage === 'provider') setProviderIdx(i => clampIndex(i + delta, filteredSourceRows.length))
      else setModelIdx(i => clampIndex(i + delta, activeAcpSource ? activeAcpItems.length : modelRows.length))
      return
    }
    if (isRet || acceptTyped) {
      consumeKey(event)
      if (stage === 'provider') { const f = filteredSourceRows[providerIdx]; if (f) enterSource(f.key); return }
      if (activeAcpSource) { activateAcpStep2Item(activeAcpSource, activeAcpItems[modelIdx]); return }
      const model = event.ctrl && filter.trim() ? filter.trim() : modelRows[modelIdx]?.model
      const slug = twoPane ? selectedSourceKey : provider?.slug
      if (slug && model) selectNativeModel(slug, model)
      return
    }
    if (allowPersistGlobal && !(stage === 'model' && activeAcpSource) && event.ctrl && name === 'g') { consumeKey(event); setPersistGlobal(v => !v); return }

    const canFilter = stage === 'provider' || activeSource?.kind === 'native' || (activeAcpSource ? isAcpRowActive(activeAcpSource.agentId) : false)
    if (!canFilter) return
    const resetIdx = () => (stage === 'provider' ? setProviderIdx(0) : setModelIdx(0))
    if (name === 'backspace' || name === 'delete') { consumeKey(event); setFilter(v => v.slice(0, -1)); resetIdx(); return }
    if (event.ctrl && name === 'u') { consumeKey(event); setFilter(''); resetIdx(); return }
    if (!event.ctrl && !event.meta && !event.super && seq.length === 1 && seq >= ' ') { consumeKey(event); setFilter(v => v + seq); resetIdx() }
  }, [activateAcpStep2Item, activeAcpItems, activeAcpLogin, activeAcpSource, activeSource, allowPersistGlobal, back, capacityEditor, close, connectAcp, discoverModels, discovery, enterSource, filter, filteredSourceRows, height, isAcpRowActive, modelIdx, modelRows, openCapacityEditor, optionsLoading, patchLogin, provider, providerIdx, recheckAcpAgents, refreshAcpRow, saveCapacityEditor, selectNativeModel, selectedSourceKey, sourceRows.length, stage, startAcpLoginFlow, submitAcpLoginCode, target, twoPane]))

  const panelWidth = Math.max(1, Math.min(MAX_PANEL_WIDTH, Math.max(MIN_PANEL_WIDTH, width - 6), Math.max(1, width - 2)))
  const drawerCap = Math.max(6, Math.min(height, MAX_DRAWER_HEIGHT))
  const singlePaneChrome = stage === 'provider' ? 9 : 8
  const visible = Math.max(1, Math.min(MAX_VISIBLE, drawerCap - singlePaneChrome - (optionsError ? 1 : 0)))
  const panelHeight = Math.min(drawerCap, visible + singlePaneChrome + (optionsError ? 1 : 0))
  const escHint = filter ? 'Esc clear' : stage === 'model' && !twoPane ? ESC_BACK_HINT : ESC_CLOSE_HINT
  const escPair: KeyboardHint = activeAcpLogin ? { key: 'Esc', label: 'cancel sign-in' } : filter ? { key: 'Esc', label: 'clear' } : stage === 'model' && !twoPane ? { key: 'Esc', label: 'back' } : { key: 'Esc', label: 'close' }

  useEffect(() => {
    if (!twoPane || stage !== 'provider' || optionsLoading) return
    const focused = filteredSourceRows[providerIdx]
    if ((focused?.key ?? null) !== selectedSourceKey) { setSelectedSourceKey(focused?.key ?? null); setModelIdx(0) }
  }, [filteredSourceRows, optionsLoading, providerIdx, selectedSourceKey, stage, twoPane])

  useEffect(() => {
    const discoverInit = stage === 'model' && Boolean(initialFilter.trim())
    if ((!twoPane && !discoverInit) || (stage !== 'provider' && !discoverInit) || optionsLoading || !selectedSourceKey) return
    const focused = sourceRows.find(c => c.key === selectedSourceKey)
    if (!focused || focused.kind !== 'native') return
    const delay = browsedRef.current && !discoverInit ? DISCOVERY_DEBOUNCE_MS : 0
    browsedRef.current = true
    const timer = setTimeout(() => discoverModels(focused.provider), delay)
    return () => clearTimeout(timer)
  }, [discoverModels, initialFilter, optionsLoading, selectedSourceKey, sourceRows, stage, twoPane])

  const renderAcpStep2Body = (row: AcpSourceRow, focusedPane: boolean, maxRows: number) => {
    const rt = acpStates[row.agentId], active = isAcpRowActive(row.agentId)
    const login = rt?.login && rt.login.phase !== 'cancelled' ? rt.login : undefined
    const items = buildAcpStep2Items(row, focusedPane)
    const clickItem = (idx: number, item: AcpStep2Item) => () => { if (focusedPane) { setModelIdx(idx); activateAcpStep2Item(row, item) } else enterSource(row.key, idx) }

    if (login) {
      const acceptsCode = login.needsCode || login.phase === 'awaiting_code' || Boolean(login.authorizationUrl)
      const heading = login.terminalHint ? `Sign in to ${row.label} in your terminal:` : login.phase === 'starting' ? `Starting ${row.label} sign-in…` : login.phase === 'verifying' ? 'Verifying authorization code…' : login.phase === 'error' ? `Sign-in error: ${login.error ?? 'failed'}` : `Sign in to ${row.label}`
      return (
        <>
          <Text color={login.phase === 'error' ? t.color.error : t.color.accent} wrap="truncate-end">{heading}</Text>
          {login.terminalHint ? <><Text color={t.ds.strong} wrap="truncate-end">{`  ${login.terminalHint}`}</Text><Text color={t.color.muted} wrap="truncate-end">Press Enter or R after signing in to connect.</Text></> : null}
          {login.authorizationUrl ? <Text color={t.ds.strong} wrap="wrap">{`Open: ${login.authorizationUrl}`}</Text> : null}
          {acceptsCode ? <Text color={t.color.accent} wrap="truncate-end">{`> Code: ${login.code || '(paste code, Enter to submit)'}▎`}</Text> : null}
          {login.error && login.phase !== 'error' ? <Text color={t.color.error} wrap="truncate-end">{login.error}</Text> : null}
          {login.phase === 'error' ? <Text color={t.color.muted} wrap="truncate-end">Press Enter or R to retry · Esc back</Text> : null}
        </>
      )
    }
    if (!row.agent.available && !active) {
      return (
        <>
          <Text color={t.ds.secondary} wrap="wrap">{`${row.label} is disabled because its CLI binary (${row.binary}) is not installed or not on PATH.`}</Text>
          <Text color={t.color.muted} wrap="wrap">{`Install: ${row.installHint}`}</Text>
          {items[0] ? <SelectableRow label={acpRechecking ? 'Checking PATH for ACP runtimes…' : 'Re-check availability (R)'} labelColor={t.color.muted} onClick={clickItem(0, items[0])} padX={0} selected={focusedPane && modelIdx === 0} t={t} /> : null}
        </>
      )
    }
    if (rt?.status === 'connecting') return <Text color={t.color.muted} wrap="truncate-end">{`Connecting ${row.label} & loading live models…`}</Text>
    if (rt?.status === 'auth_required') {
      return (
        <>
          <Text color={t.color.warn} wrap="truncate-end">{`${row.label} requires sign-in before loading models`}</Text>
          {rt.error ? <Text color={t.color.muted} wrap="truncate-end">{compactPreview(rt.error, 72)}</Text> : null}
          {items.map((item, idx) => <SelectableRow key={`${row.agentId}:auth:${idx}`} label={item.kind === 'acp_auth_method' ? `Sign in: ${item.method.name}${item.method.description ? ` · ${item.method.description}` : ''}` : item.kind === 'acp_login_start' ? `Sign in with ${row.label}` : 'Retry connect'} onClick={clickItem(idx, item)} padX={0} selected={focusedPane && idx === modelIdx} t={t} />)}
        </>
      )
    }
    if (!active) {
      return (
        <>
          <Text color={t.ds.secondary} wrap="truncate-end">{`${row.label} is disabled for this session${row.agent.binaryPath ? ` · ${compactPreview(row.agent.binaryPath, 34)}` : ''}`}</Text>
          {rt?.error ? <Text color={t.color.error} wrap="truncate-end">{`error: ${compactPreview(rt.error, 68)}`}</Text> : null}
          {items.map((item, idx) => <SelectableRow key={`${row.agentId}:idle:${idx}`} label={item.kind === 'acp_login_start' ? `Sign in with ${row.label}` : `Connect ${row.label} & load models`} labelColor={t.color.accent} onClick={clickItem(idx, item)} padX={0} selected={focusedPane && idx === modelIdx} t={t} />)}
        </>
      )
    }
    const listBudget = Math.max(1, maxRows - (rt?.error ? 1 : 0) - (acpBusy ? 1 : 0))
    const { items: vis, offset } = windowItems(items, modelIdx, Math.max(1, listBudget - Number(items.length > listBudget)))
    const hiddenBelow = items.length - offset - vis.length
    const activeModelId = acpActiveBinding?.current_model ?? rt?.binding?.current_model ?? ''
    return (
      <>
        {rt?.error ? <Text color={t.color.error} wrap="truncate-end">{`error: ${rt.error}`}</Text> : null}
        {acpBusy ? <Text color={t.color.muted} wrap="truncate-end">updating ACP runtime…</Text> : null}
        {!items.length ? <Text color={t.color.muted} wrap="truncate-end">{filter.trim() ? 'no matching ACP models' : 'no models reported by ACP runtime'}</Text> : vis.map((item, i) => {
          const abs = offset + i, sel = focusedPane && abs === modelIdx
          if (item.kind === 'acp_disconnect') {
            return <Box flexShrink={0} key={`${row.agentId}:disconnect`} onMouseDown={clickItem(abs, item)}><Text wrap="truncate-end"><Span bold={sel} color={t.color.accent}>{sel ? '> ' : '  '}</Span><Span bold={sel} color={sel ? t.color.warn : t.color.muted}>Disconnect ACP (return to native Xerxes)</Span></Text></Box>
          }
          if (item.kind !== 'acp_model') return null
          const isCur = Boolean(activeModelId) && item.model.id === activeModelId
          return <SelectableRow key={`${row.agentId}:model:${item.model.id}`} label={acpModelLabel(item.model)} onClick={clickItem(abs, item)} padX={0} selected={sel} {...(isCur ? { suffix: <Span color={t.color.ok}>{' ✔'}</Span> } : {})} t={t} />
        })}
        {offset > 0 || hiddenBelow > 0 ? <Text color={t.ds.caption} wrap="truncate-end">{pagerCaption(offset, hiddenBelow, modelIdx, items.length)}</Text> : null}
      </>
    )
  }

  if (capacityEditor) {
    const ctx = capacityEditor.field === 'context'
    return (
      <ModalShell height={height} keyboardHints={[{ key: 'Tab/↑↓', label: 'field' }, { key: 'Ctrl+U', label: 'inherit' }, { key: 'Enter', label: 'save' }, { key: 'Esc', label: 'back' }]} panelHeight={Math.min(drawerCap, 11)} panelWidth={panelWidth} t={t} title="Edit model limits" width={width}>
        <InfoRow color={t.ds.secondary}>{capacityEditor.profile} · {capacityEditor.model}</InfoRow>
        <InfoRow color={t.color.muted}>Blank inherits discovered/Pi metadata; no generic limit is invented.</InfoRow>
        <InfoRow color={ctx ? t.color.accent : t.color.text}>{ctx ? '>' : ' '} Input / context tokens: {capacityEditor.context || `(inherit${capacityEditor.contextHint === undefined ? '' : `: ${capacityEditor.contextHint.toLocaleString()}`})`}{ctx ? '▎' : ''}</InfoRow>
        <InfoRow color={!ctx ? t.color.accent : t.color.text}>{!ctx ? '>' : ' '} Maximum output tokens: {capacityEditor.output || `(inherit${capacityEditor.outputHint === undefined ? '' : `: ${capacityEditor.outputHint.toLocaleString()}`})`}{!ctx ? '▎' : ''}</InfoRow>
        {capacityEditor.error || capacityEditor.busy ? <InfoRow color={capacityEditor.error ? t.color.error : t.color.muted}>{capacityEditor.error ?? 'saving…'}</InfoRow> : null}
      </ModalShell>
    )
  }

  if (optionsLoading) {
    return (
      <ModalShell height={height} keyboardHints={[{ key: 'Esc', label: 'close' }]} panelHeight={Math.min(drawerCap, 6)} panelWidth={panelWidth} t={t} title={target?.title ?? 'Select model'} width={width}>
        <InfoRow color={t.color.muted}>loading provider profiles…</InfoRow>
      </ModalShell>
    )
  }

  const displayedCurrentModel = isExternalAcpBinding(acpActiveBinding)
    ? acpActiveBinding.current_model_name || acpActiveBinding.current_model || acpActiveBinding.name
    : currentModel || 'unknown'
  const scopeRow = target
    ? `scope: ${target.scopeLabel ?? 'superagent'}${target.onEffort ? ' · Ctrl+E effort' : ''}`
    : allowPersistGlobal ? `persist: ${persistGlobal ? 'global' : 'live runtime'} · Ctrl+G set as default` : 'scope: live runtime'

  if (twoPane && sourceRows.length > 0) {
    const focused = filteredSourceRows[providerIdx]
    const rightSource = stage === 'provider' ? focused : sourceRows.find(c => c.key === selectedSourceKey)
    const rightNative = rightSource?.kind === 'native' ? rightSource.provider : undefined
    const rightAcp = rightSource?.kind === 'acp' ? rightSource : undefined
    const rightSlug = rightNative?.slug ?? null
    const rightDiscovery = discoveryVersion >= 0 && rightSlug ? discoveries.current.get(rightSlug) : undefined
    const rightRows = buildNativeRows(rightNative, rightDiscovery, stage === 'model')
    const rightDisplay = indexedDisplayRows(rightRows)
    const WIDE_CHROME = 5, paneRows = Math.max(3, Math.min(MAX_VISIBLE, drawerCap - WIDE_CHROME - 1))
    const providerRowsVisible = Math.min(filteredSourceRows.length, paneRows)
    const statusRow = rightNative && rightDiscovery && rightDiscovery.status !== 'ready' ? 1 : 0
    const modelBudget = Math.max(1, paneRows - statusRow)
    const modelRowsVisible = Math.min(rightDisplay.length, Math.max(1, modelBudget - Number(rightDisplay.length > modelBudget)))
    const rightSel = Math.max(0, rightDisplay.findIndex(e => e.index === modelIdx && !e.caption))
    const rightStart = Math.max(0, Math.min(rightSel - Math.floor(modelRowsVisible / 2), rightDisplay.length - modelRowsVisible))
    const rightWindow = rightDisplay.slice(rightStart, rightStart + modelRowsVisible)
    const rightHidden = rightDisplay.length - rightStart - rightWindow.length
    const rightAcpItems = rightAcp ? buildAcpStep2Items(rightAcp, stage === 'model') : []
    const rightContentRows = rightAcp ? Math.min(paneRows, Math.max(4, rightAcpItems.length + 2)) : Math.min(paneRows, rightDisplay.length + statusRow)
    const widePanelHeight = Math.min(drawerCap, Math.max(8, Math.max(providerRowsVisible, rightContentRows) + 1 + WIDE_CHROME))
    const filterLabel = stage === 'model' && rightAcp && !isAcpRowActive(rightAcp.agentId)
      ? (activeAcpLogin ? 'acp · sign in' : !rightAcp.agent.available ? 'acp · not installed' : 'acp · setup')
      : filter ? `> ${filter}▎` : `${stage === 'provider' ? 'profiles' : 'models'} · type to filter`
    const isLocalLimits = rightNative?.provider_type === 'local relay' || rightDiscovery?.source === 'approved_local_setup'
    const acpUnavailableStage2 = Boolean(rightAcp && !rightAcp.agent.available && !isAcpRowActive(rightAcp.agentId) && stage === 'model')
    const wideHints: KeyboardHint[] = [
      ...(stage === 'provider'
        ? [...(focused ? [{ key: '↑/↓', label: 'Navigate' }, { key: 'Enter/→', label: focused.kind === 'acp' && !isAcpRowActive(focused.agentId) && focused.agent.available ? 'Connect' : 'Browse' }] : []), ...(target?.onEffort ? [{ key: 'Ctrl+E', label: 'effort' }] : [])]
        : rightAcp
          ? activeAcpLogin ? [{ key: 'Enter', label: activeAcpLogin.terminalHint ? 'retry' : 'submit' }, escPair]
            : acpUnavailableStage2 ? [{ key: '←', label: 'providers' }, { key: 'R', label: 're-check' }, escPair]
            : [{ key: '←', label: 'providers' }, { key: '↑/↓', label: 'Navigate' }, { key: 'Enter', label: isAcpRowActive(rightAcp.agentId) ? 'use' : 'continue' }]
          : [{ key: '←', label: 'providers' }, { key: '↑/↓', label: 'Navigate' }, { key: 'Enter', label: 'use' }, target?.onEffort ? { key: 'Ctrl+E', label: 'effort' } : isLocalLimits ? { key: '', label: 'limits set locally' } : { key: 'Ctrl+E', label: 'edit limits' }]),
      ...(allowPersistGlobal && !rightAcp ? [{ key: 'Ctrl+G', label: 'set as default' }] : []),
      ...(rightNative && rightDiscovery?.status === 'error' ? [{ key: 'Ctrl+R', label: 'retry' }] : []),
      { key: 'current', label: `${compactPreview(displayedCurrentModel, 18)} (${isExternalAcpBinding(acpActiveBinding) ? 'acp' : target ? (target.scopeLabel ?? 'superagent') : persistGlobal ? 'default' : 'session'})` },
      ...(activeAcpLogin || acpUnavailableStage2 ? [] : [escPair])
    ]

    return (
      <ModalShell headerRight={<Text color={filter ? t.color.accent : t.color.muted}>{filterLabel}</Text>} height={height} keyboardHints={wideHints} panelHeight={widePanelHeight} panelWidth={panelWidth} t={t} title={pickerTitle} titleDetail={activeSourceTitle} width={width}>
        <Box flexDirection="row" flexGrow={1} flexShrink={1} minHeight={0} paddingLeft={1} paddingRight={1}>
          <Box flexDirection="column" flexShrink={0} minHeight={0} overflow="hidden" paddingRight={2} width={34}>
            <Text wrap="truncate-end"><Span color={t.ds.caption}>STEP 1 </Span><Span color={stage === 'provider' ? t.color.accent : t.ds.secondary}>provider</Span><Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span><Span color={t.ds.caption}>{filteredSourceRows.length}</Span></Text>
            {windowItems(filteredSourceRows, providerIdx, providerRowsVisible).items.map(row => {
              const sel = row.key === focused?.key
              const onClick = () => { setStage('provider'); setProviderIdx(filteredSourceRows.indexOf(row)); if (stage !== 'provider') setFilter('') }
              if (row.kind === 'acp') {
                const active = isAcpRowActive(row.agentId), needsAuth = acpStates[row.agentId]?.status === 'auth_required'
                const dotColor = active ? t.color.ok : needsAuth ? t.color.warn : t.color.muted
                const badge = active ? 'active' : needsAuth ? 'acp · sign in' : (row.agent.available || active) ? 'acp · disabled' : 'acp · install'
                return (
                  <Box flexDirection="row" flexShrink={0} key={row.key} onMouseDown={onClick}>
                    <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                      <Text wrap="truncate-end"><Span bold={sel} color={t.color.accent}>{sel ? '> ' : '  '}</Span><Span color={dotColor} dimColor={!active && !needsAuth}>{`${active ? GLYPH.state : '○'} `}</Span><Span bold={sel} color={sel ? t.ds.strong : active ? t.ds.title : t.color.muted} dimColor={!sel && !active}>{compactPreview(row.label, 14)}</Span></Text>
                    </Box>
                    <Box flexShrink={0}><Text color={dotColor} dimColor={!active && !needsAuth}>{compactPreview(badge, 14)}</Text></Box>
                  </Box>
                )
              }
              const offline = discoveries.current.get(row.provider.slug)?.status === 'error'
              const active = Boolean(row.provider.is_current) && !isExternalAcpBinding(acpActiveBinding)
              const meta = offline ? 'offline' : active ? 'active' : row.provider.provider_type?.trim() || row.provider.auth_type?.trim() || ''
              return (
                <Box flexDirection="row" flexShrink={0} key={row.key} onMouseDown={onClick}>
                  <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                    <Text wrap="truncate-end"><Span bold={sel} color={t.color.accent}>{sel ? '> ' : '  '}</Span><Span color={offline ? t.ds.failed : active ? t.ds.working : t.ds.done}>{`${GLYPH.state} `}</Span><Span bold={sel} color={sel ? t.ds.strong : offline ? t.ds.secondary : active ? t.ds.title : t.ds.secondary}>{compactPreview(row.name, meta ? 17 : 23)}</Span></Text>
                  </Box>
                  {meta ? <Box flexShrink={0}><Text color={offline ? t.color.error : active ? t.color.ok : t.color.muted} dimColor={!offline && !active}>{compactPreview(meta, 8)}</Text></Box> : null}
                </Box>
              )
            })}
          </Box>
          <Box borderColor={t.ds.divider} borderSides={['left']} flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingLeft={2}>
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>STEP 2 </Span><Span color={stage === 'model' ? t.color.accent : t.ds.secondary}>{rightAcp ? (isAcpRowActive(rightAcp.agentId) ? 'model' : 'acp') : 'model'}</Span>
              <Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span>
              <Span color={t.ds.caption}>{rightAcp ? (isAcpRowActive(rightAcp.agentId) ? rightAcpItems.filter(i => i.kind === 'acp_model').length : rightAcp.agent.available ? 'setup' : 'disabled') : rightRows.length}</Span>
            </Text>
            {rightAcp ? renderAcpStep2Body(rightAcp, stage === 'model', paneRows) : (
              <>
                {rightDiscovery?.status === 'loading' ? <Text color={t.color.muted} wrap="truncate-end">discovering models…</Text> : null}
                {rightDiscovery?.status === 'error' ? <Text color={t.color.error} wrap="truncate-end">discovery failed — type a full model ID</Text> : null}
                {rightWindow.map((entry, idx) => {
                  if (entry.caption) return <Text color={t.color.muted} dimColor key={`family-${idx}-${entry.caption}`} wrap="truncate-end">{`  ${entry.caption}`}</Text>
                  const isSel = entry.index === modelIdx && stage === 'model'
                  const isCur = !isExternalAcpBinding(acpActiveBinding) && Boolean(entry.row?.model) && entry.row?.model === currentModel
                  return <SelectableRow key={`${rightSlug}:${entry.row?.model ?? idx}`} label={entry.row?.custom ? `Use "${entry.row.model}"` : entry.row?.model ? modelLabel(entry.row.model, rightDiscovery?.catalog) : ' '} onClick={() => { if (stage === 'model') setModelIdx(entry.index); else if (focused) enterSource(focused.key, entry.index) }} padX={0} selected={isSel} {...(isCur ? { suffix: <Span color={t.color.ok}>{' ✔'}</Span> } : {})} t={t} />
                })}
                {rightStart > 0 || rightHidden > 0 ? <Text color={t.ds.caption} wrap="truncate-end">{pagerCaption(rightStart, rightHidden, modelIdx, rightRows.length)}</Text> : null}
                {rightDiscovery?.status === 'partial' ? <Text color={t.color.warn} wrap="truncate-end">{rightDiscovery.warning}</Text> : null}
              </>
            )}
          </Box>
        </Box>
      </ModalShell>
    )
  }

  if (stage === 'provider') {
    const { items, offset } = windowItems(filteredSourceRows, providerIdx, visible)
    const hints: KeyboardHint[] = [...(!sourceRows.length || (provider && discoveries.current.get(provider.slug)?.status === 'error') ? [{ key: 'Ctrl+R', label: 'retry' }] : [{ key: '↑/↓', label: 'Navigate' }, { key: 'Enter', label: activeAcpSource ? 'configure' : 'discover' }]), escPair]
    return (
      <ModalShell height={height} keyboardHints={hints} panelHeight={panelHeight} panelWidth={panelWidth} t={t} title={pickerTitle} width={width}>
        <InfoRow color={t.ds.secondary}>step 1/2 · provider · Enter to continue</InfoRow>
        <InfoRow color={t.color.muted}>Current: {displayedCurrentModel || '(unknown)'}</InfoRow>
        {optionsError ? <InfoRow color={t.color.error}>error: {optionsError}</InfoRow> : null}
        <InfoRow color={filter ? t.color.accent : t.color.muted}>{filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}</InfoRow>
        {provider?.warning ? <InfoRow color={t.color.warn}>{`warning: ${provider.warning}`}</InfoRow> : null}
        {offset > 0 ? <InfoRow color={t.color.muted}>{`↑ ${offset} more`}</InfoRow> : null}
        {!items.length ? <InfoRow color={t.color.muted}>{filter.trim() ? 'no providers match' : 'no providers available'}</InfoRow> : items.map((row, idx) => {
          const abs = offset + idx, sel = abs === providerIdx
          if (row.kind === 'acp') {
            const active = isAcpRowActive(row.agentId), needsAuth = acpStates[row.agentId]?.status === 'auth_required'
            const accent = active ? t.color.ok : needsAuth ? t.color.warn : t.color.muted
            const suffix = active ? 'acp · active' : needsAuth ? 'acp · sign in' : (row.agent.available || active) ? 'acp · disabled' : 'acp · install'
            const rowColor = sel ? t.ds.strong : active ? t.color.text : needsAuth ? t.color.warn : t.color.muted
            return (
              <box flexShrink={0} height={1} key={row.key} onMouseDown={() => setProviderIdx(abs)} paddingLeft={1} paddingRight={1} width="100%">
                <text fg={rowColor} flexShrink={0} truncate width="100%" wrapMode="none">
                  <span attributes={sel ? BOLD : undefined} fg={t.color.accent}>{sel ? '> ' : '  '}</span>
                  <span attributes={sel ? BOLD : undefined} fg={rowColor}>{`${abs + 1}. `}</span>
                  <span fg={accent}>{`${active ? GLYPH.state : '○'} `}</span>
                  <span attributes={sel ? BOLD : undefined} fg={rowColor}>{row.label}</span>
                  {active ? <span fg={t.color.ok}>{' ✔'}</span> : null}
                  <span fg={accent}>{` · ${suffix}`}</span>
                </text>
              </box>
            )
          }
          const cached = discoveries.current.get(row.provider.slug)
          const suffix = cached?.status === 'ready' ? `${cached.models.length} available` : cached?.status === 'loading' ? 'discovering…' : cached?.status === 'partial' ? `incomplete · ${cached.warning ?? 'retry available'}` : cached?.status === 'error' ? 'discovery failed' : 'discover models'
          const active = Boolean(row.provider.is_current) && !isExternalAcpBinding(acpActiveBinding)
          const rowColor = sel ? t.color.accent : cached?.status === 'partial' ? t.color.warn : cached?.status === 'error' ? t.color.error : t.color.text
          return (
            <box flexShrink={0} height={1} key={row.key} onMouseDown={() => setProviderIdx(abs)} paddingLeft={1} paddingRight={1} width="100%">
              <text fg={sel ? t.ds.strong : rowColor} flexShrink={0} truncate width="100%" wrapMode="none">
                <span attributes={sel ? BOLD : undefined} fg={t.color.accent}>{sel ? '> ' : '  '}</span>
                <span attributes={sel ? BOLD : undefined} fg={sel ? t.ds.strong : rowColor}>{`${abs + 1}. ${row.name}`}</span>
                {active ? <span fg={t.color.ok}>{' ✔'}</span> : null}
                <span fg={sel ? t.ds.secondary : t.color.muted}>{` · ${suffix}`}</span>
              </text>
            </box>
          )
        })}
        {offset + visible < filteredSourceRows.length ? <InfoRow color={t.color.muted}>{`↓ ${filteredSourceRows.length - offset - visible} more`}</InfoRow> : null}
        <InfoRow color={t.color.muted}>{scopeRow}</InfoRow>
      </ModalShell>
    )
  }

  if (activeAcpSource) {
    const active = isAcpRowActive(activeAcpSource.agentId)
    const acpHints: KeyboardHint[] = activeAcpLogin ? [{ key: 'Enter', label: activeAcpLogin.terminalHint ? 'retry' : 'submit' }, escPair] : !activeAcpSource.agent.available && !active ? [{ key: 'R', label: 're-check' }, escPair] : [{ key: '↑/↓', label: 'Navigate' }, { key: 'Enter', label: active ? 'switch' : 'continue' }, escPair]
    return (
      <ModalShell height={height} keyboardHints={acpHints} panelHeight={Math.min(drawerCap, 13)} panelWidth={panelWidth} t={t} title={pickerTitle} titleDetail={activeAcpSource.label} width={width}>
        <InfoRow color={t.ds.secondary}>step 2/2 · {escHint}</InfoRow>
        {active ? <InfoRow color={filter ? t.color.accent : t.color.muted}>{filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}</InfoRow> : null}
        <Box flexDirection="column" flexGrow={1} minHeight={0} paddingLeft={1} paddingRight={1}>{renderAcpStep2Body(activeAcpSource, true, Math.max(3, visible))}</Box>
      </ModalShell>
    )
  }

  const allDisplay = indexedDisplayRows(modelRows)
  const { items: displayRows, offset } = windowItems(allDisplay, Math.max(0, allDisplay.findIndex(r => r.index === modelIdx)), visible)
  const discoveryMessage = discovery?.status === 'loading' ? 'discovering models from this profile…' : discovery?.status === 'error' ? `discovery failed: ${discovery.error ?? 'unknown error'}` : discovery?.status === 'partial' ? `warning: ${discovery.warning}` : discovery?.source ? `source: ${discovery.source === 'approved_local_setup' ? 'approved local setup · configured models' : discovery.source}` : ''
  const modelHints: KeyboardHint[] = [
    ...(discovery?.status === 'loading' ? [{ key: 'Enter', label: 'fallback' }, { key: '', label: 'type full ID' }]
      : discovery?.status === 'error' || discovery?.status === 'partial' ? [{ key: '', label: discovery.status === 'partial' ? 'fallback available' : 'type full ID' }, { key: 'Ctrl+R', label: 'retry' }]
      : discovery?.source === 'approved_local_setup' ? [{ key: 'Enter', label: 'switch' }, target?.onEffort ? { key: 'Ctrl+E', label: 'effort' } : { key: '', label: 'limits set locally' }]
      : [{ key: 'Enter', label: 'switch' }, target?.onEffort ? { key: 'Ctrl+E', label: 'effort' } : { key: 'Ctrl+E', label: 'edit limits' }, { key: 'Ctrl+R', label: 'refresh' }, { key: 'Ctrl+Enter', label: 'typed ID' }]),
    escPair
  ]
  return (
    <ModalShell height={height} keyboardHints={modelHints} panelHeight={panelHeight} panelWidth={panelWidth} t={t} title={pickerTitle} titleDetail={activeSourceTitle} width={width}>
      <InfoRow color={t.ds.secondary}>step 2/2 · {escHint}</InfoRow>
      <InfoRow color={filter ? t.color.accent : t.color.muted}>{filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}</InfoRow>
      {discovery?.status !== 'error' && provider?.warning ? <InfoRow color={t.color.warn}>{`warning: ${provider.warning}`}</InfoRow> : discoveryMessage ? <InfoRow color={discovery?.status === 'error' ? t.color.error : discovery?.warning ? t.color.warn : t.color.muted}>{discoveryMessage}</InfoRow> : null}
      {offset > 0 ? <InfoRow color={t.color.muted}>{`↑ ${offset} more`}</InfoRow> : null}
      {!displayRows.length ? <InfoRow color={t.color.muted}>{filter.trim() ? `Use Ctrl+Enter to select "${filter.trim()}"` : discovery?.status === 'loading' ? 'discovering models…' : 'no models discovered · type a full model ID'}</InfoRow> : displayRows.map((entry, idx) => {
        if (entry.caption) return <box flexShrink={0} height={1} key={`family-${entry.caption}`} paddingLeft={2} paddingRight={2} width="100%"><text fg={t.color.muted} flexShrink={0} truncate width="100%" wrapMode="none">{entry.caption}</text></box>
        const model = entry.row?.model, sel = entry.index === modelIdx, isCur = !isExternalAcpBinding(acpActiveBinding) && Boolean(model) && model === currentModel
        return (
          <box flexShrink={0} height={1} key={model ? `${provider?.slug ?? 'provider'}:${model}` : `model-pad-${idx}`} onMouseDown={() => { if (entry.row) setModelIdx(entry.index) }} paddingLeft={1} paddingRight={1} width="100%">
            <text fg={sel ? t.ds.strong : t.color.text} flexShrink={0} truncate width="100%" wrapMode="none">
              <span attributes={sel ? BOLD : undefined} fg={t.color.accent}>{sel ? '> ' : '  '}</span>
              <span attributes={sel ? BOLD : undefined} fg={sel ? t.ds.strong : t.color.text}>{`${entry.index + 1}. ${entry.row?.custom ? `Use "${model}"` : model ? modelLabel(model, discovery?.catalog) : ''}`}</span>
              {isCur ? <span fg={t.color.ok}>{' ✔'}</span> : null}
            </text>
          </box>
        )
      })}
      {offset + visible < allDisplay.length ? <InfoRow color={t.color.muted}>{`↓ ${allDisplay.length - offset - visible} more`}</InfoRow> : null}
      <InfoRow color={t.color.muted}>{scopeRow}</InfoRow>
    </ModalShell>
  )
}
