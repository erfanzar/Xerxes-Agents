// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
import type { KeyEvent } from '@opentui/core'
import { createTextAttributes } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiState, $uiTheme, patchUiState } from '../app/uiStore.js'
import { providerDisplayNames } from '../domain/providers.js'
import { TUI_SESSION_MODEL_FLAG } from '../domain/slash.js'
import type {
  AcpAgentsResponse,
  AcpAuthMethodInfo,
  AcpAuthenticateResponse,
  AcpCatalogResponse,
  AcpConnectResponse,
  AcpDisconnectResponse,
  AcpExternalAgentInfo,
  AcpExternalConfigOption,
  AcpExternalModelOption,
  AcpLoginPhase,
  AcpLoginResponse,
  AcpSessionBinding,
  AcpSetModelResponse,
  ModelCapabilityOption,
  ModelModelsResponse,
  ModelOptionProvider,
  ModelOptionsResponse
} from '../gatewayTypes.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { compactPreview } from '../lib/text.js'
import type { Theme } from '../theme.js'

import { GLYPH } from '../domain/nocturne.js'
import { Box, Span, Text } from './primitives.js'
import { windowItems } from './overlayLayout.js'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { InfoRow, ModalShell, type KeyboardHint } from './pickerChrome.js'

const BOLD = createTextAttributes({ bold: true })

/**
 * Row cap for the picker's list panes.
 *
 * This used to be 12 regardless of the terminal, so a provider with 14 models
 * on a 90-row screen showed three or four of them under a mostly empty panel.
 * The cap now only exists to stop the modal swallowing a very tall terminal;
 * the real budget is the height.
 */
const MAX_DRAWER_HEIGHT = 16
const MAX_VISIBLE = 10
const MIN_PANEL_WIDTH = 40
// Match the other primary overlays: wide enough for two readable panes, but
// still bounded so the transcript remains recognizable behind the scrim.
const MAX_PANEL_WIDTH = 110
/** At this width the picker switches to mockup 09's side-by-side layout. */
const TWO_PANE_MIN_WIDTH = 84
/**
 * Settle time before the highlighted provider's models are discovered.
 *
 * Long enough that walking the list costs nothing, short enough that stopping
 * on a row feels immediate.
 */
const DISCOVERY_DEBOUNCE_MS = 180
const ACP_LOGIN_POLL_MS = 1000

type Stage = 'provider' | 'model'

interface CoreAcpSpec {
  readonly id: 'claude-code' | 'antigravity' | 'codex'
  readonly label: 'Claude-ACP' | 'AGY-ACP' | 'Codex-ACP'
  readonly binary: 'claude' | 'agy' | 'codex'
  readonly provider: AcpExternalAgentInfo['provider']
  readonly transport: AcpExternalAgentInfo['transport']
  readonly defaultInstallHint: string
  readonly description: string
}

const CORE_ACP_SPECS: readonly CoreAcpSpec[] = [
  {
    id: 'claude-code',
    label: 'Claude-ACP',
    binary: 'claude',
    provider: 'claude-code',
    transport: 'claude-stream-json',
    defaultInstallHint: 'npm i -g @anthropic-ai/claude-code  (or @zed-industries/claude-agent-acp)',
    description: 'Anthropic Claude Code external ACP runtime'
  },
  {
    id: 'antigravity',
    label: 'AGY-ACP',
    binary: 'agy',
    provider: 'antigravity',
    transport: 'acp',
    defaultInstallHint: 'Install Antigravity CLI (agy) on PATH or set XERXES_ANTIGRAVITY_ACP_CMD',
    description: 'Google Antigravity external ACP runtime'
  },
  {
    id: 'codex',
    label: 'Codex-ACP',
    binary: 'codex',
    provider: 'codex',
    transport: 'codex-exec-json',
    defaultInstallHint: 'npm i -g @openai/codex  (or @agentclientprotocol/codex-acp)',
    description: 'OpenAI Codex external ACP runtime'
  }
] as const

const CORE_ACP_BY_ID = new Map<string, CoreAcpSpec>(CORE_ACP_SPECS.map(spec => [spec.id, spec]))

interface NativeSourceRow {
  readonly kind: 'native'
  readonly key: string
  readonly name: string
  readonly provider: ModelOptionProvider
}

interface AcpSourceRow {
  readonly kind: 'acp'
  readonly key: string
  readonly agentId: string
  readonly label: string
  readonly binary: string
  readonly agent: AcpExternalAgentInfo
  readonly installHint: string
}

type PickerSourceRow = NativeSourceRow | AcpSourceRow

interface ModelDiscovery {
  catalog: ModelCapabilityOption[]
  error?: string
  models: string[]
  requestId: number
  source?: string
  status: 'error' | 'loading' | 'partial' | 'ready'
  warning?: string
}

interface ModelRow {
  custom: boolean
  model: string
}

interface AcpLoginFlowState {
  readonly authorizationUrl?: string
  readonly code: string
  readonly error?: string
  readonly loginId: string
  readonly needsCode: boolean
  readonly phase: AcpLoginPhase
  readonly submitting: boolean
  readonly terminalHint?: string
}

interface AcpAgentRuntimeState {
  readonly authMethods: readonly AcpAuthMethodInfo[]
  readonly binding?: AcpSessionBinding
  readonly catalogLoaded: boolean
  readonly error?: string
  readonly installHint?: string
  readonly login?: AcpLoginFlowState
  readonly models: readonly AcpExternalModelOption[]
  readonly status: 'auth_required' | 'connecting' | 'error' | 'idle' | 'ready'
}

type AcpStep2Item =
  | { readonly kind: 'acp_model'; readonly model: AcpExternalModelOption }
  | { readonly kind: 'acp_disconnect' }
  | { readonly kind: 'acp_connect' }
  | { readonly kind: 'acp_auth_method'; readonly method: AcpAuthMethodInfo }
  | { readonly kind: 'acp_login_start' }
  | { readonly kind: 'acp_retry_connect' }
  | { readonly kind: 'acp_recheck' }

interface CapacityEditorState {
  busy: boolean
  context: string
  contextHint?: number
  error?: string
  field: 'context' | 'output'
  model: string
  output: string
  outputHint?: number
  profile: string
}

/** The provider's own name for a model ("Opus (1M context) · Opus 5.5 …"), else its id. */
function modelLabel(model: string, catalog: readonly { id: string; display_name?: string; description?: string }[] | undefined): string {
  const entry = catalog?.find(candidate => candidate.id === model)
  if (!entry?.display_name) return model
  return entry.description ? `${entry.display_name} · ${entry.description}` : entry.display_name
}

function acpModelLabel(model: AcpExternalModelOption): string {
  const name = model.name?.trim() || model.id
  const desc = model.description?.trim()
  return desc && desc !== name ? `${name} · ${desc}` : name
}

function extractAcpModels(
  binding: AcpSessionBinding | null | undefined,
  configOptions?: readonly AcpExternalConfigOption[]
): AcpExternalModelOption[] {
  const seen = new Set<string>()
  const out: AcpExternalModelOption[] = []
  const push = (id: string, name?: string, description?: string) => {
    const clean = id.trim()
    if (!clean || seen.has(clean)) return
    seen.add(clean)
    out.push({
      id: clean,
      name: name?.trim() || clean,
      ...(description?.trim() ? { description: description.trim() } : {})
    })
  }

  for (const model of binding?.models ?? []) {
    push(model.id, model.name, model.description)
  }

  if (out.length === 0) {
    const opts = configOptions && configOptions.length > 0 ? configOptions : binding?.config_options ?? []
    const modelOpt = opts.find(opt => opt.category === 'model' || opt.id === 'model' || opt.id === binding?.model_config_id)
    for (const choice of modelOpt?.options ?? []) {
      push(choice.value, choice.name, choice.description)
    }
  }

  if (binding?.current_model && !seen.has(binding.current_model.trim())) {
    out.unshift({
      id: binding.current_model.trim(),
      name: binding.current_model_name?.trim() || binding.current_model.trim()
    })
  }

  return out
}

function looksLikeAuthFailure(error: string | undefined): boolean {
  if (!error) return false
  return /\b(auth|authenticate|authentication|unauthenticated|unauthorized|sign[\s-]?in|log[\s-]?in|oauth|credential|api[\s-]?key)\b/i.test(error)
}

function defaultAcpAgentInfo(spec: CoreAcpSpec): AcpExternalAgentInfo {
  return {
    id: spec.id,
    name: spec.label,
    provider: spec.provider,
    transport: spec.transport,
    available: false,
    installHint: spec.defaultInstallHint,
    description: spec.description
  }
}

function buildAcpSourceRows(
  discovered: readonly AcpExternalAgentInfo[],
  activeBinding: AcpSessionBinding | null
): AcpSourceRow[] {
  const byId = new Map<string, AcpExternalAgentInfo>()
  for (const agent of discovered) {
    if (!agent?.id || agent.id === 'xerxes' || agent.transport === 'native') continue
    byId.set(agent.id, agent)
  }

  const rows: AcpSourceRow[] = []
  for (const spec of CORE_ACP_SPECS) {
    const found = byId.get(spec.id)
    byId.delete(spec.id)
    const isActive = Boolean(activeBinding?.connected && activeBinding.transport !== 'native' && activeBinding.agent_id === spec.id)
    const agent: AcpExternalAgentInfo = found
      ? { ...found, available: found.available || isActive }
      : { ...defaultAcpAgentInfo(spec), available: isActive }
    rows.push({
      kind: 'acp',
      key: `acp:${spec.id}`,
      agentId: spec.id,
      label: spec.label,
      binary: spec.binary,
      agent,
      installHint: found?.installHint?.trim() || spec.defaultInstallHint
    })
  }

  for (const extra of byId.values()) {
    const rawName = extra.name?.trim() || extra.id
    const label = /acp$/i.test(rawName) ? rawName : `${rawName}-ACP`
    const cmdBase = extra.command?.trim().split(/[\\/]/).pop() || extra.id
    rows.push({
      kind: 'acp',
      key: `acp:${extra.id}`,
      agentId: extra.id,
      label,
      binary: cmdBase,
      agent: extra,
      installHint: extra.installHint?.trim() || `Ensure \`${cmdBase}\` is installed and on PATH`
    })
  }

  return rows
}

function isExternalAcpBinding(binding: AcpSessionBinding | null | undefined): binding is AcpSessionBinding {
  return Boolean(binding && binding.connected && binding.transport !== 'native' && binding.agent_id && binding.agent_id !== 'xerxes')
}

export interface ModelPickerTarget {
  readonly title?: string
  readonly activeProfile?: string
  readonly activeModel?: string
  readonly hideAcp?: boolean
  readonly scopeLabel?: string
  readonly onEffort?: () => void
  readonly onPick: (choice: { profile: string; model: string }) => Promise<void> | void
}

export interface ModelPickerProps {
  allowPersistGlobal?: boolean
  initialFilter?: string
  onCancel?: () => void
  onSelect: (value: string) => void
  sessionId?: null | string
  t?: Theme
  target?: ModelPickerTarget
}

const consume = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

const uniqueModels = (values: readonly (null | string | undefined)[]) => [
  ...new Set(values.map(value => value?.trim()).filter((value): value is string => Boolean(value)))
]

const capacityInput = (value: string): number | null | undefined => {
  const trimmed = value.trim()
  if (!trimmed) return null
  if (!/^\d+$/u.test(trimmed)) return undefined
  const parsed = Number(trimmed)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : undefined
}

/**
 * The group a model belongs to.
 *
 * Vendor-prefixed ids (`meta/llama-3.3-70b`, `deepseek/deepseek-v4`) group by
 * VENDOR — that is the only grouping that means anything across a 400-model
 * OpenRouter catalogue. Bare ids fall back to stripping a trailing version
 * segment, which is what turns `k3` and `k3-256k` into one family.
 */
const familyOf = (model: string): string => {
  const id = model.startsWith('~') ? model.slice(1) : model
  const slash = id.indexOf('/')

  if (slash > 0) {
    return id.slice(0, slash)
  }

  const parts = id.split('-')

  return parts.length > 1 && /^\d/.test(parts[parts.length - 1] ?? '')
    ? parts.slice(0, -1).join('-')
    : id
}

/** Sort rows so each family is contiguous, keeping first-appearance order. */
const groupByFamily = (rows: readonly ModelRow[]): ModelRow[] => {
  const families = new Map<string, ModelRow[]>()

  for (const row of rows) {
    const key = row.model ? familyOf(row.model) : ''
    const bucket = families.get(key)

    if (bucket) {
      bucket.push(row)
    } else {
      families.set(key, [row])
    }
  }

  return [...families.values()].flat()
}

/** Window entries with family captions interleaved, per the mockup's mgroups. */
const familyDisplayRows = (
  rows: readonly ModelRow[]
): Array<{ caption?: string; row?: ModelRow }> => {
  const counts = new Map<string, number>()

  for (const row of rows) {
    if (row.model) counts.set(familyOf(row.model), (counts.get(familyOf(row.model)) ?? 0) + 1)
  }

  const display: Array<{ caption?: string; row?: ModelRow }> = []
  let previousFamily: null | string = null

  for (const row of rows) {
    if (!row.model) {
      display.push({ row })
      continue
    }

    const family = familyOf(row.model)
    const size = counts.get(family) ?? 1

    if (family !== previousFamily && size > 1) {
      display.push({ caption: `${family} · ${size}` })
      previousFamily = family
    }

    display.push({ row })
  }

  return display
}

export function ModelPicker({
  allowPersistGlobal = false,
  initialFilter = '',
  onCancel,
  onSelect,
  sessionId,
  t: suppliedTheme,
  target
}: ModelPickerProps) {
  const { gw } = useGateway()
  const storeSessionId = useStore($uiSessionId)
  const storeUiState = useStore($uiState)
  const storeTheme = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const t = suppliedTheme ?? storeTheme
  const effectiveSessionId = sessionId === undefined ? storeSessionId : sessionId
  const hideAcp = target?.hideAcp === true
  const pickerTitle = target?.title ?? 'Model'

  // Mockup 09: on a wide terminal both stages sit side by side. Narrow
  // terminals keep the sequential wizard.
  const twoPane = width >= TWO_PANE_MIN_WIDTH

  const [providers, setProviders] = useState<ModelOptionProvider[]>([])
  const [acpAgents, setAcpAgents] = useState<AcpExternalAgentInfo[]>([])
  const [acpSupported, setAcpSupported] = useState(false)
  const [acpActiveBinding, setAcpActiveBinding] = useState<AcpSessionBinding | null>(
    isExternalAcpBinding(storeUiState.acpBinding) ? storeUiState.acpBinding : null
  )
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
  const browsedRef = useRef(false)
  const discoveries = useRef(new Map<string, ModelDiscovery>())
  const nextDiscoveryRequest = useRef(0)
  const mountedRef = useRef(true)
  const loginPollRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const activeLoginRef = useRef<{ agentId: string; loginId: string } | null>(null)

  const sessionParams = useMemo(
    () => (effectiveSessionId ? { session_id: effectiveSessionId } : {}),
    [effectiveSessionId]
  )

  const stopLoginPoll = useCallback(() => {
    if (loginPollRef.current !== null) {
      clearInterval(loginPollRef.current)
      loginPollRef.current = null
    }
  }, [])

  const cancelActiveLogin = useCallback(() => {
    stopLoginPoll()
    const current = activeLoginRef.current
    activeLoginRef.current = null
    if (current?.loginId) {
      void gw
        .request<AcpLoginResponse>('acp.login', {
          action: 'cancel',
          login_id: current.loginId,
          ...sessionParams
        })
        .catch(() => null)
    }
  }, [gw, sessionParams, stopLoginPoll])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      nextDiscoveryRequest.current += 1
      discoveries.current.clear()
      cancelActiveLogin()
    }
  }, [cancelActiveLogin])

  const close = useCallback(() => {
    cancelActiveLogin()
    if (!target) {
      patchOverlayState({ modelPicker: false })
    }
    onCancel?.()
  }, [cancelActiveLogin, onCancel, target])

  const select = useCallback(
    (value: string) => {
      cancelActiveLogin()
      if (!target) {
        patchOverlayState({ modelPicker: false })
      }
      onSelect(value)
    },
    [cancelActiveLogin, onSelect, target]
  )

  const selectNativeModel = useCallback(
    (profileSlug: string, model: string) => {
      if (target) {
        cancelActiveLogin()
        void Promise.resolve(target.onPick({ profile: profileSlug, model }))
        return
      }
      const value = `${model} --provider ${profileSlug}${
        allowPersistGlobal && persistGlobal ? ' --global' : ` ${TUI_SESSION_MODEL_FLAG}`
      }`
      if (isExternalAcpBinding(acpActiveBinding)) {
        setAcpBusy(true)
        void gw
          .request<AcpDisconnectResponse>('acp.disconnect', sessionParams)
          .catch(() => null)
          .finally(() => {
            if (mountedRef.current) {
              setAcpBusy(false)
              setAcpActiveBinding(null)
            }
            patchUiState({ acpBinding: null })
            select(value)
          })
        return
      }
      select(value)
    },
    [acpActiveBinding, allowPersistGlobal, cancelActiveLogin, gw, persistGlobal, select, sessionParams, target]
  )

  const patchAcpState = useCallback(
    (agentId: string, updater: (prev: AcpAgentRuntimeState) => AcpAgentRuntimeState) => {
      setAcpStates(current => {
        const prev: AcpAgentRuntimeState = current[agentId] ?? {
          status: 'idle',
          models: [],
          authMethods: [],
          catalogLoaded: false
        }
        return {
          ...current,
          [agentId]: updater(prev)
        }
      })
    },
    []
  )

  const refreshAcpAgents = useCallback(async (): Promise<{
    agents: AcpExternalAgentInfo[]
    active: AcpSessionBinding | null
    supported: boolean
  }> => {
    try {
      const raw = await gw.request<AcpAgentsResponse>('acp.agents', sessionParams)
      const result = asRpcResult<AcpAgentsResponse>(raw)
      if (!result || !Array.isArray(result.agents)) {
        return { agents: [], active: null, supported: false }
      }
      const active = isExternalAcpBinding(result.active) ? result.active : null
      return {
        agents: result.agents,
        active,
        supported: true
      }
    } catch {
      return { agents: [], active: null, supported: false }
    }
  }, [gw, sessionParams])

  const loadAcpCatalog = useCallback(
    async (agentId: string, seedBinding?: AcpSessionBinding | null) => {
      try {
        const raw = await gw.request<AcpCatalogResponse>('acp.catalog', sessionParams)
        if (!mountedRef.current) return
        const result = asRpcResult<AcpCatalogResponse>(raw)
        const binding = isExternalAcpBinding(result?.binding)
          ? result.binding
          : isExternalAcpBinding(seedBinding)
            ? seedBinding
            : undefined
        const models = extractAcpModels(binding, result?.config_options)
        if (binding) {
          setAcpActiveBinding(binding)
          patchUiState({ acpBinding: binding })
        }
        patchAcpState(agentId, prev => ({
          ...prev,
          status: 'ready',
          catalogLoaded: true,
          models: models.length > 0 ? models : prev.models,
          ...(binding ? { binding } : prev.binding ? { binding: prev.binding } : {})
        }))
      } catch {
        if (!mountedRef.current) return
        const fallbackModels = extractAcpModels(seedBinding)
        patchAcpState(agentId, prev => ({
          ...prev,
          status: 'ready',
          catalogLoaded: true,
          models: fallbackModels.length > 0 ? fallbackModels : prev.models,
          ...(seedBinding ? { binding: seedBinding } : prev.binding ? { binding: prev.binding } : {})
        }))
      }
    },
    [gw, patchAcpState, sessionParams]
  )

  useEffect(() => {
    let active = true

    setOptionsLoading(true)
    setOptionsError('')

    const optionsPromise = gw
      .request<ModelOptionsResponse>('model.options', sessionParams)
      .then(raw => ({ ok: true as const, raw }))
      .catch((reason: unknown) => ({ ok: false as const, reason }))

    const acpPromise = hideAcp
      ? Promise.resolve({ agents: [] as AcpExternalAgentInfo[], active: null, supported: false })
      : refreshAcpAgents()

    void Promise.all([optionsPromise, acpPromise]).then(([optRes, acpRes]) => {
      if (!active) return

      const resolvedActive = hideAcp
        ? null
        : acpRes.supported
          ? acpRes.active
          : isExternalAcpBinding(storeUiState.acpBinding)
            ? storeUiState.acpBinding
            : null

      setAcpSupported(acpRes.supported)
      setAcpAgents(acpRes.agents)
      setAcpActiveBinding(resolvedActive)

      if (resolvedActive) {
        const seedModels = extractAcpModels(resolvedActive)
        setAcpStates(prev => ({
          ...prev,
          [resolvedActive.agent_id]: {
            status: 'ready',
            binding: resolvedActive,
            models: seedModels,
            authMethods: resolvedActive.capabilities?.auth_methods ?? [],
            catalogLoaded: seedModels.length > 0
          }
        }))
      }

      if (!optRes.ok) {
        setOptionsError(rpcErrorMessage(optRes.reason))
        setProviders([])
        setCurrentModel(resolvedActive?.current_model ?? '')
        setProviderIdx(0)
        setModelIdx(0)
        setSelectedSourceKey(null)
        setStage('provider')
        setFilter('')
        setOptionsLoading(false)
        return
      }

      const result = asRpcResult<ModelOptionsResponse>(optRes.raw)
      if (!result) {
        setOptionsError('invalid response: model.options')
        setOptionsLoading(false)
        return
      }

      const rawNext = result.providers ?? []
      const next = target?.activeProfile
        ? rawNext.map(item => ({ ...item, is_current: item.slug === target.activeProfile }))
        : rawNext
      discoveries.current.clear()
      setDiscoveryVersion(version => version + 1)
      setProviders(next)
      setCurrentModel(target?.activeModel !== undefined ? target.activeModel : String(result.model ?? ''))

      const initialIdx = resolvedActive
        ? (() => {
            const acpRows = buildAcpSourceRows(acpRes.agents, resolvedActive)
            const activeAcpPos = acpRows.findIndex(row => row.agentId === resolvedActive.agent_id)
            return activeAcpPos >= 0 ? next.length + activeAcpPos : 0
          })()
        : Math.max(0, next.findIndex(provider => provider.is_current))

      if (resolvedActive) {
        void loadAcpCatalog(resolvedActive.agent_id, resolvedActive)
      }

      setProviderIdx(initialIdx)
      setModelIdx(0)
      const trimmedInitFilter = initialFilter.trim()
      if (trimmedInitFilter && next[initialIdx]) {
        setSelectedSourceKey(next[initialIdx]!.slug)
        setStage('model')
        setFilter(trimmedInitFilter)
      } else {
        setSelectedSourceKey(null)
        setStage('provider')
        setFilter('')
      }
      setOptionsLoading(false)
    })

    return () => {
      active = false
    }
  }, [effectiveSessionId, gw, hideAcp, initialFilter, loadAcpCatalog, optionsRequest, refreshAcpAgents, sessionParams, target?.activeModel, target?.activeProfile])

  const discoverModels = useCallback(
    (selected: ModelOptionProvider, refresh = false) => {
      const cached = discoveries.current.get(selected.slug)
      if (!refresh && cached && (cached.status === 'loading' || cached.status === 'ready')) {
        return
      }

      const requestId = ++nextDiscoveryRequest.current
      discoveries.current.set(selected.slug, {
        catalog: cached?.catalog ?? [],
        models: cached?.models ?? [],
        requestId,
        status: 'loading'
      })
      setDiscoveryVersion(version => version + 1)

      void gw
        .request<ModelModelsResponse>('model.models', {
          profile_name: selected.slug
        })
        .then(raw => {
          if (discoveries.current.get(selected.slug)?.requestId !== requestId) {
            return
          }
          const result = asRpcResult<ModelModelsResponse>(raw)
          if (!result) {
            throw new Error('invalid response: model.models')
          }
          const warning = result.warning?.trim()
          discoveries.current.set(selected.slug, {
            catalog: result.catalog ?? [],
            models: uniqueModels(result.models ?? []),
            requestId,
            source: result.source,
            status: warning ? 'partial' : 'ready',
            ...(warning ? { warning } : {})
          })
          setDiscoveryVersion(version => version + 1)
        })
        .catch((reason: unknown) => {
          if (discoveries.current.get(selected.slug)?.requestId !== requestId) {
            return
          }
          discoveries.current.set(selected.slug, {
            catalog: cached?.catalog ?? [],
            error: rpcErrorMessage(reason),
            models: cached?.models ?? [],
            requestId,
            status: 'error'
          })
          setDiscoveryVersion(version => version + 1)
        })
    },
    [gw]
  )

  const connectAcp = useCallback(
    async (row: AcpSourceRow) => {
      cancelActiveLogin()
      setAcpBusy(true)
      setAcpStates(current => {
        const prev = current[row.agentId]
        return {
          ...current,
          [row.agentId]: {
            status: 'connecting',
            models: prev?.models ?? [],
            authMethods: prev?.authMethods ?? [],
            catalogLoaded: prev?.catalogLoaded ?? false,
            ...(prev?.binding ? { binding: prev.binding } : {})
          }
        }
      })

      try {
        const raw = await gw.request<AcpConnectResponse>('acp.connect', {
          ...sessionParams,
          agent_id: row.agentId
        })
        if (!mountedRef.current) return
        const res = asRpcResult<AcpConnectResponse>(raw)
        if (!res) {
          throw new Error('invalid response: acp.connect')
        }

        if (res.ok && res.binding) {
          const binding = res.binding
          setAcpActiveBinding(binding)
          patchUiState({ acpBinding: binding })
          const seedModels = extractAcpModels(binding)
          setAcpStates(current => ({
            ...current,
            [row.agentId]: {
              status: 'ready',
              binding,
              models: seedModels,
              authMethods: binding.capabilities?.auth_methods ?? [],
              catalogLoaded: false
            }
          }))
          setModelIdx(0)
          await loadAcpCatalog(row.agentId, binding)
          if (mountedRef.current) setAcpBusy(false)
          return
        }

        const errText = res.error?.trim() || `Could not connect ${row.label}`
        const authMethods = res.auth_methods ?? []
        const needsAuth = res.auth_required === true || authMethods.length > 0 || looksLikeAuthFailure(errText)
        setAcpStates(current => {
          const prev = current[row.agentId]
          return {
            ...current,
            [row.agentId]: {
              status: needsAuth ? 'auth_required' : 'error',
              models: prev?.models ?? [],
              authMethods: authMethods.length > 0 ? authMethods : prev?.authMethods ?? [],
              catalogLoaded: false,
              error: errText,
              ...(res.install_hint ? { installHint: res.install_hint } : {})
            }
          }
        })
        setModelIdx(0)
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        const errText = rpcErrorMessage(reason)
        const needsAuth = looksLikeAuthFailure(errText)
        setAcpStates(current => {
          const prev = current[row.agentId]
          return {
            ...current,
            [row.agentId]: {
              status: needsAuth ? 'auth_required' : 'error',
              models: prev?.models ?? [],
              authMethods: prev?.authMethods ?? [],
              catalogLoaded: false,
              error: errText
            }
          }
        })
      } finally {
        if (mountedRef.current) setAcpBusy(false)
      }
    },
    [cancelActiveLogin, gw, loadAcpCatalog, sessionParams]
  )

  const startAcpLoginFlow = useCallback(
    async (row: AcpSourceRow) => {
      cancelActiveLogin()
      setAcpBusy(true)
      patchAcpState(row.agentId, prev => ({
        ...prev,
        status: 'auth_required',
        login: {
          loginId: '',
          phase: 'starting',
          needsCode: false,
          code: '',
          submitting: false
        }
      }))

      try {
        const raw = await gw.request<AcpLoginResponse>('acp.login', {
          action: 'start',
          agent_id: row.agentId,
          ...sessionParams
        })
        if (!mountedRef.current) return
        const res = asRpcResult<AcpLoginResponse>(raw)
        if (!res) {
          throw new Error('invalid response: acp.login')
        }

        if (res.phase === 'done') {
          setAcpBusy(false)
          void connectAcp(row)
          return
        }

        if (!res.ok || res.phase === 'error') {
          const err = res.error?.trim() || `Could not start ${row.label} sign-in`
          patchAcpState(row.agentId, prev => ({
            ...prev,
            status: 'auth_required',
            login: {
              loginId: res.login_id ?? '',
              phase: 'error',
              needsCode: false,
              code: '',
              submitting: false,
              error: err
            }
          }))
          setAcpBusy(false)
          return
        }

        const loginId = res.login_id ?? ''
        activeLoginRef.current = loginId ? { agentId: row.agentId, loginId } : null
        patchAcpState(row.agentId, prev => ({
          ...prev,
          status: 'auth_required',
          login: {
            loginId,
            phase: res.phase,
            needsCode: res.needs_code === true,
            code: '',
            submitting: false,
            ...(res.authorization_url ? { authorizationUrl: res.authorization_url } : {})
          }
        }))
        setAcpBusy(false)

        if (loginId) {
          stopLoginPoll()
          const timer = setInterval(() => {
            const current = activeLoginRef.current
            if (!mountedRef.current || !current || current.loginId !== loginId) {
              stopLoginPoll()
              return
            }
            void gw
              .request<AcpLoginResponse>('acp.login', {
                action: 'status',
                login_id: loginId,
                ...sessionParams
              })
              .then(pollRaw => {
                if (!mountedRef.current || activeLoginRef.current?.loginId !== loginId) return
                const poll = asRpcResult<AcpLoginResponse>(pollRaw)
                if (!poll) return
                if (poll.phase === 'done') {
                  stopLoginPoll()
                  activeLoginRef.current = null
                  void connectAcp(row)
                  return
                }
                if (!poll.ok || poll.phase === 'error' || poll.phase === 'cancelled') {
                  stopLoginPoll()
                  activeLoginRef.current = null
                  patchAcpState(row.agentId, prev => ({
                    ...prev,
                    login: prev.login
                      ? {
                          ...prev.login,
                          phase: poll.phase === 'cancelled' ? 'cancelled' : 'error',
                          submitting: false,
                          ...(poll.error ? { error: poll.error } : {})
                        }
                      : undefined
                  }))
                  return
                }
                patchAcpState(row.agentId, prev => ({
                  ...prev,
                  login: prev.login
                    ? {
                        ...prev.login,
                        phase: poll.phase,
                        needsCode: poll.needs_code === true || prev.login.needsCode,
                        ...(poll.authorization_url
                          ? { authorizationUrl: poll.authorization_url }
                          : prev.login.authorizationUrl
                            ? { authorizationUrl: prev.login.authorizationUrl }
                            : {})
                      }
                    : undefined
                }))
              })
              .catch(() => undefined)
          }, ACP_LOGIN_POLL_MS)
          timer.unref?.()
          loginPollRef.current = timer
        }
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        patchAcpState(row.agentId, prev => ({
          ...prev,
          status: 'auth_required',
          login: {
            loginId: '',
            phase: 'error',
            needsCode: false,
            code: '',
            submitting: false,
            error: rpcErrorMessage(reason)
          }
        }))
        setAcpBusy(false)
      }
    },
    [cancelActiveLogin, connectAcp, gw, patchAcpState, sessionParams, stopLoginPoll]
  )

  const submitAcpLoginCode = useCallback(
    async (row: AcpSourceRow, login: AcpLoginFlowState) => {
      const code = login.code.trim()
      if (!code || !login.loginId) {
        patchAcpState(row.agentId, prev => ({
          ...prev,
          login: prev.login ? { ...prev.login, error: 'Paste the authorization code first.' } : prev.login
        }))
        return
      }
      setAcpBusy(true)
      patchAcpState(row.agentId, prev => ({
        ...prev,
        login: prev.login
          ? {
              loginId: prev.login.loginId,
              phase: 'verifying',
              needsCode: prev.login.needsCode,
              code: prev.login.code,
              submitting: true,
              ...(prev.login.authorizationUrl ? { authorizationUrl: prev.login.authorizationUrl } : {})
            }
          : prev.login
      }))

      try {
        const raw = await gw.request<AcpLoginResponse>('acp.login', {
          action: 'submit',
          login_id: login.loginId,
          code,
          ...sessionParams
        })
        if (!mountedRef.current) return
        const res = asRpcResult<AcpLoginResponse>(raw)
        if (!res) throw new Error('invalid response: acp.login')
        if (res.phase === 'done') {
          stopLoginPoll()
          activeLoginRef.current = null
          setAcpBusy(false)
          void connectAcp(row)
          return
        }
        if (!res.ok || res.phase === 'error') {
          patchAcpState(row.agentId, prev => ({
            ...prev,
            login: prev.login
              ? {
                  ...prev.login,
                  phase: 'awaiting_code',
                  submitting: false,
                  error: res.error?.trim() || 'Could not verify authorization code.'
                }
              : prev.login
          }))
        } else {
          patchAcpState(row.agentId, prev => ({
            ...prev,
            login: prev.login
              ? {
                  ...prev.login,
                  phase: res.phase,
                  submitting: false
                }
              : prev.login
          }))
        }
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        patchAcpState(row.agentId, prev => ({
          ...prev,
          login: prev.login
            ? {
                ...prev.login,
                phase: 'awaiting_code',
                submitting: false,
                error: rpcErrorMessage(reason)
              }
            : prev.login
        }))
      } finally {
        if (mountedRef.current) setAcpBusy(false)
      }
    },
    [connectAcp, gw, patchAcpState, sessionParams, stopLoginPoll]
  )

  const runAcpAuthMethod = useCallback(
    async (row: AcpSourceRow, method: AcpAuthMethodInfo) => {
      if (row.agentId === 'antigravity' && (method.type === 'terminal' || method.args?.includes('--login'))) {
        void startAcpLoginFlow(row)
        return
      }
      setAcpBusy(true)
      try {
        const raw = await gw.request<AcpAuthenticateResponse>('acp.authenticate', {
          ...sessionParams,
          agent_id: row.agentId,
          method_id: method.id
        })
        if (!mountedRef.current) return
        const res = asRpcResult<AcpAuthenticateResponse>(raw)
        if (!res) throw new Error('invalid response: acp.authenticate')

        if (res.ok && res.mode === 'agent') {
          setAcpBusy(false)
          void connectAcp(row)
          return
        }
        if (res.ok && res.mode === 'terminal') {
          if (row.agentId === 'antigravity' || res.args?.includes('--login')) {
            setAcpBusy(false)
            void startAcpLoginFlow(row)
            return
          }
          const cmd = [res.command, ...(res.args ?? [])].filter(Boolean).join(' ').trim()
          patchAcpState(row.agentId, prev => ({
            ...prev,
            status: 'auth_required',
            login: {
              loginId: '',
              phase: 'waiting_browser',
              needsCode: false,
              code: '',
              submitting: false,
              terminalHint: cmd || `Run ${row.binary} login in your terminal`
            }
          }))
          setAcpBusy(false)
          return
        }
        patchAcpState(row.agentId, prev => ({
          ...prev,
          status: 'auth_required',
          error: res.error?.trim() || 'Authentication failed'
        }))
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        patchAcpState(row.agentId, prev => ({
          ...prev,
          status: 'auth_required',
          error: rpcErrorMessage(reason)
        }))
      } finally {
        if (mountedRef.current) setAcpBusy(false)
      }
    },
    [connectAcp, gw, patchAcpState, sessionParams, startAcpLoginFlow]
  )

  const selectAcpModel = useCallback(
    async (row: AcpSourceRow, modelId: string) => {
      setAcpBusy(true)
      try {
        const raw = await gw.request<AcpSetModelResponse>('acp.set_model', {
          ...sessionParams,
          model_id: modelId
        })
        if (!mountedRef.current) return
        const res = asRpcResult<AcpSetModelResponse>(raw)
        if (!res || !res.ok) {
          throw new Error(res?.error?.trim() || `Could not switch ${row.label} model`)
        }
        if (res.binding) {
          setAcpActiveBinding(res.binding)
          patchUiState({ acpBinding: res.binding })
        }
        setAcpBusy(false)
        close()
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        patchAcpState(row.agentId, prev => ({
          ...prev,
          error: rpcErrorMessage(reason)
        }))
        setAcpBusy(false)
      }
    },
    [close, gw, patchAcpState, sessionParams]
  )

  const disconnectAcp = useCallback(
    async (agentId: string) => {
      cancelActiveLogin()
      setAcpBusy(true)
      try {
        await gw.request<AcpDisconnectResponse>('acp.disconnect', sessionParams)
        if (!mountedRef.current) return
        setAcpActiveBinding(null)
        patchUiState({ acpBinding: null })
        setAcpStates(current => ({
          ...current,
          [agentId]: {
            status: 'idle',
            models: [],
            authMethods: [],
            catalogLoaded: false
          }
        }))
        setFilter('')
        setModelIdx(0)
        setStage('provider')
      } catch (reason: unknown) {
        if (!mountedRef.current) return
        patchAcpState(agentId, prev => ({
          ...prev,
          error: rpcErrorMessage(reason)
        }))
      } finally {
        if (mountedRef.current) setAcpBusy(false)
      }
    },
    [cancelActiveLogin, gw, patchAcpState, sessionParams]
  )

  const recheckAcpAgents = useCallback(async () => {
    setAcpRechecking(true)
    const res = await refreshAcpAgents()
    if (!mountedRef.current) return
    if (res.supported) {
      setAcpSupported(true)
      setAcpAgents(res.agents)
      setAcpActiveBinding(res.active)
    }
    setAcpRechecking(false)
  }, [refreshAcpAgents])

  const providerNames = useMemo(() => providerDisplayNames(providers), [providers])
  const nativeSourceRows = useMemo<NativeSourceRow[]>(
    () =>
      providers.map((provider, index) => ({
        kind: 'native',
        key: provider.slug,
        name: providerNames[index] ?? provider.name ?? provider.slug,
        provider
      })),
    [providerNames, providers]
  )

  const showAcpRows = !hideAcp && (acpSupported || providers.length > 0 || Boolean(acpActiveBinding) || !optionsError)
  const acpSourceRows = useMemo<AcpSourceRow[]>(
    () => (showAcpRows ? buildAcpSourceRows(acpAgents, acpActiveBinding) : []),
    [acpActiveBinding, acpAgents, showAcpRows]
  )

  const sourceRows = useMemo<PickerSourceRow[]>(
    () => [...nativeSourceRows, ...acpSourceRows],
    [acpSourceRows, nativeSourceRows]
  )

  const filteredSourceRows = useMemo(() => {
    if (stage !== 'provider' || !filter.trim()) {
      return sourceRows
    }

    return fuzzyRank(sourceRows, filter, row =>
      row.kind === 'native'
        ? `${row.name} ${row.provider.slug} ${row.provider.provider_type ?? ''} ${row.provider.configured_model ?? ''}`
        : `${row.label} ${row.agentId} ${row.agent.name} ${row.binary} acp ${row.agent.description}`
    ).map(result => result.item)
  }, [filter, sourceRows, stage])

  const activeSource = useMemo<PickerSourceRow | undefined>(() => {
    if (stage === 'model') {
      return sourceRows.find(candidate => candidate.key === selectedSourceKey)
    }
    return filteredSourceRows[providerIdx]
  }, [filteredSourceRows, providerIdx, selectedSourceKey, sourceRows, stage])

  const provider = activeSource?.kind === 'native' ? activeSource.provider : undefined
  const activeAcpSource = activeSource?.kind === 'acp' ? activeSource : undefined

  const activeSourceTitle = useMemo(() => {
    if (!activeSource) return '(unknown provider)'
    return activeSource.kind === 'native' ? activeSource.name : activeSource.label
  }, [activeSource])

  const isAcpRowActive = useCallback(
    (agentId: string) => isExternalAcpBinding(acpActiveBinding) && acpActiveBinding.agent_id === agentId,
    [acpActiveBinding]
  )

  const discovery = useMemo(
    () => (activeSource?.kind === 'native' ? discoveries.current.get(activeSource.provider.slug) : undefined),
    [activeSource, discoveryVersion]
  )
  const allModels = useMemo(
    () =>
      uniqueModels([
        ...(provider?.is_current && !isExternalAcpBinding(acpActiveBinding) ? [currentModel] : []),
        ...(discovery?.models ?? []),
        provider?.configured_model
      ]),
    [acpActiveBinding, currentModel, discovery, provider]
  )
  const filteredModels = useMemo(() => {
    if (stage !== 'model' || activeSource?.kind !== 'native' || !filter.trim()) {
      return allModels
    }

    return fuzzyRank(allModels, filter, model => model).map(result => result.item)
  }, [activeSource, allModels, filter, stage])
  const modelRows = useMemo<ModelRow[]>(() => {
    if (filteredModels.length > 0) {
      return groupByFamily(filteredModels.map(model => ({ custom: false, model })))
    }
    const custom = filter.trim()

    return custom ? [{ custom: true, model: custom }] : []
  }, [filter, filteredModels])

  const buildAcpStep2Items = useCallback(
    (row: AcpSourceRow, applyFilter: boolean): AcpStep2Item[] => {
      const runtime = acpStates[row.agentId]
      const active = isAcpRowActive(row.agentId)

      if (active) {
        const models = runtime?.models.length
          ? runtime.models
          : extractAcpModels(acpActiveBinding)
        const filtered =
          applyFilter && filter.trim()
            ? fuzzyRank(models, filter, m => `${m.id} ${m.name} ${m.description ?? ''}`).map(r => r.item)
            : models
        const items: AcpStep2Item[] = filtered.map(model => ({ kind: 'acp_model', model }))
        if (!applyFilter || !filter.trim() || 'disconnect'.includes(filter.trim().toLowerCase())) {
          items.push({ kind: 'acp_disconnect' })
        }
        return items
      }

      if (!row.agent.available) {
        return [{ kind: 'acp_recheck' }]
      }

      if (runtime?.status === 'connecting') {
        return []
      }

      if (runtime?.status === 'auth_required') {
        if (runtime.login && runtime.login.phase !== 'cancelled') {
          return []
        }
        const items: AcpStep2Item[] = []
        for (const method of runtime.authMethods) {
          items.push({ kind: 'acp_auth_method', method })
        }
        const hasInteractiveLogin =
          row.agentId === 'antigravity' ||
          runtime.authMethods.length === 0 ||
          runtime.authMethods.some(m => m.type === 'terminal')
        if (hasInteractiveLogin && runtime.authMethods.length === 0) {
          items.push({ kind: 'acp_login_start' })
        } else if (row.agentId === 'antigravity' && !runtime.authMethods.some(m => m.type === 'terminal')) {
          items.push({ kind: 'acp_login_start' })
        }
        items.push({ kind: 'acp_retry_connect' })
        return items
      }

      if (runtime?.status === 'error') {
        return [
          { kind: 'acp_connect' },
          ...(row.agentId === 'antigravity' ? [{ kind: 'acp_login_start' as const }] : [])
        ]
      }

      return [{ kind: 'acp_connect' }]
    },
    [acpActiveBinding, acpStates, filter, isAcpRowActive]
  )

  const activeAcpItems = useMemo<AcpStep2Item[]>(
    () => (activeAcpSource ? buildAcpStep2Items(activeAcpSource, stage === 'model') : []),
    [activeAcpSource, buildAcpStep2Items, stage]
  )

  const activeAcpRuntime = activeAcpSource ? acpStates[activeAcpSource.agentId] : undefined
  const activeAcpLogin = activeAcpRuntime?.login && activeAcpRuntime.login.phase !== 'cancelled'
    ? activeAcpRuntime.login
    : undefined

  useEffect(() => {
    setProviderIdx(index => Math.max(0, Math.min(index, Math.max(0, filteredSourceRows.length - 1))))
  }, [filteredSourceRows.length])

  useEffect(() => {
    const count = activeAcpSource ? activeAcpItems.length : modelRows.length
    setModelIdx(index => Math.max(0, Math.min(index, Math.max(0, count - 1))))
  }, [activeAcpItems.length, activeAcpSource, modelRows.length])

  const back = useCallback(() => {
    if (activeAcpSource && activeAcpLogin) {
      cancelActiveLogin()
      patchAcpState(activeAcpSource.agentId, prev => ({
        status: prev.status,
        models: prev.models,
        authMethods: prev.authMethods,
        catalogLoaded: prev.catalogLoaded,
        ...(prev.binding ? { binding: prev.binding } : {}),
        ...(prev.error ? { error: prev.error } : {})
      }))
      return
    }

    if (filter) {
      setFilter('')
      setModelIdx(0)

      if (stage === 'provider') {
        setProviderIdx(0)
      }

      return
    }

    if (stage === 'model') {
      const fullIndex = sourceRows.findIndex(row => row.key === selectedSourceKey)
      setProviderIdx(Math.max(0, fullIndex))
      setModelIdx(0)
      setSelectedSourceKey(null)
      setStage('provider')

      return
    }

    close()
  }, [activeAcpLogin, activeAcpSource, cancelActiveLogin, close, filter, patchAcpState, selectedSourceKey, sourceRows, stage])

  const openCapacityEditor = useCallback((profile: string, model: string) => {
    const discovered = discoveries.current.get(profile)
    if (discovered?.source === 'approved_local_setup' || providers.find(candidate => candidate.slug === profile)?.provider_type === 'local relay') return
    const capability = discovered?.catalog.find(entry => entry.id === model)
    setCapacityEditor({
      busy: false,
      context: capability?.context_source === 'override' && capability.context_limit !== undefined
        ? String(capability.context_limit)
        : '',
      ...(capability?.context_limit === undefined ? {} : { contextHint: capability.context_limit }),
      field: 'context',
      model,
      output: capability?.output_source === 'override' && capability.max_output_tokens !== undefined
        ? String(capability.max_output_tokens)
        : '',
      ...(capability?.max_output_tokens === undefined ? {} : { outputHint: capability.max_output_tokens }),
      profile
    })
  }, [providers])

  const saveCapacityEditor = useCallback((editor: CapacityEditorState) => {
    const contextLimit = capacityInput(editor.context)
    const maxOutputTokens = capacityInput(editor.output)
    if (contextLimit === undefined || maxOutputTokens === undefined) {
      setCapacityEditor({ ...editor, error: 'Use positive whole numbers, or blank to inherit.' })
      return
    }
    setCapacityEditor({ ...editor, busy: true, error: undefined })
    void gw.request('provider_model_override', {
      profile_name: editor.profile,
      model: editor.model,
      context_limit: contextLimit,
      max_output_tokens: maxOutputTokens
    }).then(raw => {
      const result = asRpcResult(raw)
      if (!result || result.ok === false) throw new Error(result?.error ? String(result.error) : 'capacity update refused')
      setCapacityEditor(null)
      const selected = providers.find(candidate => candidate.slug === editor.profile)
      if (selected) discoverModels(selected, true)
    }).catch((reason: unknown) => {
      setCapacityEditor(current => current
        ? { ...current, busy: false, error: rpcErrorMessage(reason) }
        : current)
    })
  }, [discoverModels, gw, providers])

  const enterSource = useCallback((key: string, index = 0) => {
    const sourceIndex = sourceRows.findIndex(row => row.key === key)
    const row = sourceRows[sourceIndex]
    if (!row) return
    setProviderIdx(sourceIndex)
    setSelectedSourceKey(key)
    setFilter('')
    setModelIdx(index)
    setStage('model')

    if (row.kind === 'native') {
      discoverModels(row.provider)
      return
    }

    const active = isAcpRowActive(row.agentId)
    const runtime = acpStates[row.agentId]
    if (active) {
      if (!runtime?.catalogLoaded) {
        void loadAcpCatalog(row.agentId, acpActiveBinding)
      }
      return
    }
    if (row.agent.available && runtime?.status !== 'auth_required' && runtime?.status !== 'connecting') {
      void connectAcp(row)
    }
  }, [acpActiveBinding, acpStates, connectAcp, discoverModels, isAcpRowActive, loadAcpCatalog, sourceRows])

  const activateAcpStep2Item = useCallback(
    (row: AcpSourceRow, item: AcpStep2Item | undefined) => {
      if (!item || acpBusy) return
      switch (item.kind) {
        case 'acp_model':
          void selectAcpModel(row, item.model.id)
          return
        case 'acp_disconnect':
          void disconnectAcp(row.agentId)
          return
        case 'acp_connect':
        case 'acp_retry_connect':
          void connectAcp(row)
          return
        case 'acp_auth_method':
          void runAcpAuthMethod(row, item.method)
          return
        case 'acp_login_start':
          void startAcpLoginFlow(row)
          return
        case 'acp_recheck':
          void recheckAcpAgents()
          return
      }
    },
    [acpBusy, connectAcp, disconnectAcp, recheckAcpAgents, runAcpAuthMethod, selectAcpModel, startAcpLoginFlow]
  )

  const handleKey = useCallback(
    (event: KeyEvent) => {
      const name = event.name.toLowerCase()
      const sequence = event.sequence ?? ''
      const isEscape = name === 'escape'
      const isReturn = isAcceptKey(event)
      const acceptTyped = event.ctrl && stage === 'model' && !activeAcpSource && isAcceptKey({ ...event, name, ctrl: false })
      const isClose = event.ctrl && name === 'c'
      const isRefresh = event.ctrl && name === 'r'

      if (capacityEditor) {
        if (isClose) {
          consume(event)
          close()
          return
        }
        if (isEscape) {
          consume(event)
          setCapacityEditor(null)
          return
        }
        if (capacityEditor.busy) return
        if (isReturn) {
          consume(event)
          saveCapacityEditor(capacityEditor)
          return
        }
        if (name === 'tab' || name === 'up' || name === 'down') {
          consume(event)
          setCapacityEditor(current => current
            ? {
                ...current,
                field: current.field === 'context' ? 'output' : 'context',
                error: undefined
              }
            : current)
          return
        }
        if (event.ctrl && name === 'u') {
          consume(event)
          setCapacityEditor(current => current
            ? { ...current, context: '', output: '', error: undefined }
            : current)
          return
        }
        if (name === 'backspace' || name === 'delete') {
          consume(event)
          setCapacityEditor(current => current
            ? {
                ...current,
                [current.field]: current[current.field].slice(0, -1),
                error: undefined
              }
            : current)
          return
        }
        if (!event.ctrl && !event.meta && !event.super && /^\d$/u.test(sequence)) {
          consume(event)
          setCapacityEditor(current => current
            ? {
                ...current,
                [current.field]: current[current.field] + sequence,
                error: undefined
              }
            : current)
        }
        return
      }

      if (isClose) {
        consume(event)
        close()
        return
      }

      if (optionsLoading) {
        if (isEscape) {
          consume(event)
          close()
        }
        return
      }

      // Interactive ACP sign-in flow key handler (code paste/submit, retry, cancel).
      if (stage === 'model' && activeAcpSource && activeAcpLogin) {
        if (isEscape) {
          consume(event)
          back()
          return
        }
        if (activeAcpLogin.terminalHint) {
          if (isReturn || name === 'r' || isRefresh) {
            consume(event)
            void connectAcp(activeAcpSource)
          }
          return
        }
        if (activeAcpLogin.phase === 'error') {
          if (isReturn || name === 'r' || isRefresh) {
            consume(event)
            void startAcpLoginFlow(activeAcpSource)
          }
          return
        }
        const acceptsCode = activeAcpLogin.needsCode || activeAcpLogin.phase === 'awaiting_code' || Boolean(activeAcpLogin.authorizationUrl)
        if (acceptsCode) {
          if (isReturn) {
            consume(event)
            if (!activeAcpLogin.submitting) {
              void submitAcpLoginCode(activeAcpSource, activeAcpLogin)
            }
            return
          }
          if (name === 'backspace' || name === 'delete') {
            consume(event)
            patchAcpState(activeAcpSource.agentId, prev => ({
              ...prev,
              login: prev.login
                ? {
                    ...prev.login,
                    code: prev.login.code.slice(0, -1),
                    ...(prev.login.error ? { error: '' } : {})
                  }
                : prev.login
            }))
            return
          }
          if (event.ctrl && name === 'u') {
            consume(event)
            patchAcpState(activeAcpSource.agentId, prev => ({
              ...prev,
              login: prev.login ? { ...prev.login, code: '' } : prev.login
            }))
            return
          }
          const cleanPaste = sequence.replace(/[\r\n]/g, '')
          if (!event.ctrl && !event.meta && !event.super && cleanPaste.length >= 1 && !/[\x00-\x1f]/u.test(cleanPaste)) {
            consume(event)
            patchAcpState(activeAcpSource.agentId, prev => ({
              ...prev,
              login: prev.login
                ? {
                    ...prev.login,
                    code: prev.login.code + cleanPaste
                  }
                : prev.login
            }))
            return
          }
        }
        return
      }

      if (event.ctrl && name === 'e' && target?.onEffort) {
        consume(event)
        target.onEffort()
        return
      }

      if (event.ctrl && name === 'e' && stage === 'model' && activeSource?.kind === 'native') {
        const selectedModel = modelRows[modelIdx]?.model
        if (selectedSourceKey && selectedModel) {
          consume(event)
          openCapacityEditor(selectedSourceKey, selectedModel)
        }
        return
      }

      // Unavailable ACP in STEP 2: plain 'r' / 'R' or Ctrl+R re-checks availability.
      if (stage === 'model' && activeAcpSource && !activeAcpSource.agent.available && !isAcpRowActive(activeAcpSource.agentId)) {
        if ((!event.ctrl && !event.meta && !event.super && name === 'r') || isRefresh) {
          consume(event)
          void recheckAcpAgents()
          return
        }
      }

      // Two-pane keys: ←→ moves between the provider rail and the model pane;
      // each pane keeps its own selection. Enter on the rail dives right.
      if (twoPane && sourceRows.length > 0) {
        const focusedSource = filteredSourceRows[providerIdx]

        if (isEscape) {
          consume(event)

          if (filter) {
            setFilter('')
            setModelIdx(0)
          } else {
            close()
          }

          return
        }

        if ((name === 'right' || isReturn) && stage === 'provider') {
          consume(event)
          if (focusedSource) enterSource(focusedSource.key)
          return
        }

        if (name === 'left' && stage === 'model') {
          consume(event)
          setFilter('')
          setStage('provider')
          return
        }

        if (isRefresh && stage === 'model' && activeAcpSource) {
          consume(event)
          if (isAcpRowActive(activeAcpSource.agentId)) {
            void loadAcpCatalog(activeAcpSource.agentId, acpActiveBinding)
          } else if (activeAcpSource.agent.available) {
            void connectAcp(activeAcpSource)
          } else {
            void recheckAcpAgents()
          }
          return
        }

        if (name === 'up' || name === 'down' || isPageUpKey(event) || isPageDownKey(event)) {
          consume(event)
          const pageStep = Math.max(1, Math.min(10, height - 12))
          const delta =
            name === 'up' ? -1 : name === 'down' ? 1 : isPageUpKey(event) ? -pageStep : pageStep

          if (stage === 'provider') {
            setProviderIdx(index => Math.max(0, Math.min(filteredSourceRows.length - 1, index + delta)))
          } else {
            const maxIdx = Math.max(0, (activeAcpSource ? activeAcpItems.length : modelRows.length) - 1)
            setModelIdx(index => Math.max(0, Math.min(maxIdx, index + delta)))
          }

          return
        }

        if (isReturn || acceptTyped) {
          consume(event)

          if (activeAcpSource) {
            activateAcpStep2Item(activeAcpSource, activeAcpItems[modelIdx])
            return
          }

          const model = event.ctrl && filter.trim() ? filter.trim() : modelRows[modelIdx]?.model

          if (selectedSourceKey && model) {
            selectNativeModel(selectedSourceKey, model)
          }

          return
        }
      }

      if (sourceRows.length === 0 && isRefresh) {
        consume(event)
        setOptionsRequest(request => request + 1)
        return
      }

      if (isEscape) {
        consume(event)
        back()
        return
      }

      if (isRefresh) {
        if (activeAcpSource) {
          consume(event)
          if (isAcpRowActive(activeAcpSource.agentId)) {
            void loadAcpCatalog(activeAcpSource.agentId, acpActiveBinding)
          } else if (activeAcpSource.agent.available) {
            void connectAcp(activeAcpSource)
          } else {
            void recheckAcpAgents()
          }
          return
        }
        if (provider) {
          consume(event)
          if (discovery?.status !== 'loading') {
            discoverModels(provider, true)
          }
          return
        }
      }

      if (name === 'up' || isPageUpKey(event)) {
        consume(event)
        const step = isPageUpKey(event) ? Math.max(1, Math.min(10, height - 14)) : 1

        if (stage === 'provider') {
          setProviderIdx(index => Math.max(0, index - step))
        } else {
          setModelIdx(index => Math.max(0, index - step))
        }

        return
      }

      if (name === 'down' || isPageDownKey(event)) {
        consume(event)
        const step = isPageDownKey(event) ? Math.max(1, Math.min(10, height - 14)) : 1

        if (stage === 'provider') {
          setProviderIdx(index => Math.min(Math.max(0, filteredSourceRows.length - 1), index + step))
        } else {
          const maxIdx = Math.max(0, (activeAcpSource ? activeAcpItems.length : modelRows.length) - 1)
          setModelIdx(index => Math.min(maxIdx, index + step))
        }

        return
      }

      if (isReturn || acceptTyped) {
        consume(event)

        if (stage === 'provider') {
          const selected = filteredSourceRows[providerIdx]
          if (!selected) return
          enterSource(selected.key)
          return
        }

        if (activeAcpSource) {
          activateAcpStep2Item(activeAcpSource, activeAcpItems[modelIdx])
          return
        }

        const model = event.ctrl && filter.trim() ? filter.trim() : modelRows[modelIdx]?.model
        if (!provider || !model) return

        selectNativeModel(provider.slug, model)

        return
      }

      // Only allow filter typing when in STEP 1 or on a filterable model list.
      const canFilterStep2 =
        stage === 'provider' ||
        activeSource?.kind === 'native' ||
        (activeAcpSource ? isAcpRowActive(activeAcpSource.agentId) : false)

      if (name === 'backspace' || name === 'delete') {
        if (!canFilterStep2) return
        consume(event)
        setFilter(value => value.slice(0, -1))
        if (stage === 'provider') setProviderIdx(0)
        else setModelIdx(0)
        return
      }

      if (event.ctrl && name === 'u') {
        if (!canFilterStep2) return
        consume(event)
        setFilter('')
        if (stage === 'provider') setProviderIdx(0)
        else setModelIdx(0)
        return
      }

      if (allowPersistGlobal && !(stage === 'model' && activeAcpSource) && event.ctrl && name === 'g') {
        consume(event)
        setPersistGlobal(value => !value)
        return
      }

      if (canFilterStep2 && !event.ctrl && !event.meta && !event.super && sequence.length === 1 && sequence >= ' ') {
        consume(event)
        setFilter(value => value + sequence)
        if (stage === 'provider') setProviderIdx(0)
        else setModelIdx(0)
      }
    },
    [
      acpActiveBinding,
      activateAcpStep2Item,
      activeAcpItems,
      activeAcpLogin,
      activeAcpSource,
      activeSource,
      allowPersistGlobal,
      back,
      capacityEditor,
      close,
      connectAcp,
      discoverModels,
      discovery,
      enterSource,
      filter,
      filteredSourceRows,
      height,
      isAcpRowActive,
      loadAcpCatalog,
      modelIdx,
      modelRows,
      openCapacityEditor,
      optionsLoading,
      patchAcpState,
      persistGlobal,
      provider,
      providerIdx,
      recheckAcpAgents,
      saveCapacityEditor,
      selectNativeModel,
      selectedSourceKey,
      sourceRows.length,
      stage,
      startAcpLoginFlow,
      submitAcpLoginCode,
      target,
      twoPane
    ]
  )

  useKeyboard(handleKey)

  const panelWidth = Math.max(
    1,
    Math.min(MAX_PANEL_WIDTH, Math.max(MIN_PANEL_WIDTH, width - 6), Math.max(1, width - 2))
  )
  const drawerCap = Math.max(6, Math.min(height, MAX_DRAWER_HEIGHT))
  const singlePaneChrome = stage === 'provider' ? 9 : 8
  const visible = Math.max(1, Math.min(MAX_VISIBLE, drawerCap - singlePaneChrome - (optionsError ? 1 : 0)))
  const panelHeight = Math.min(drawerCap, visible + singlePaneChrome + (optionsError ? 1 : 0))
  const escHint = filter ? 'Esc clear' : stage === 'model' && !twoPane ? ESC_BACK_HINT : ESC_CLOSE_HINT
  const escPair: KeyboardHint = activeAcpLogin
    ? { key: 'Esc', label: 'cancel sign-in' }
    : filter
      ? { key: 'Esc', label: 'clear' }
      : stage === 'model' && !twoPane
        ? { key: 'Esc', label: 'back' }
        : { key: 'Esc', label: 'close' }

  // Keep the right pane pointed at whichever provider/ACP row is highlighted.
  useEffect(() => {
    if (!twoPane || stage !== 'provider' || optionsLoading) {
      return
    }

    const focused = filteredSourceRows[providerIdx]

    if ((focused?.key ?? null) !== selectedSourceKey) {
      setSelectedSourceKey(focused?.key ?? null)
      setModelIdx(0)
    }
  }, [filteredSourceRows, optionsLoading, providerIdx, selectedSourceKey, stage, twoPane])

  useEffect(() => {
    const discoverForInitFilter = stage === 'model' && Boolean(initialFilter.trim())
    if ((!twoPane && !discoverForInitFilter) || (stage !== 'provider' && !discoverForInitFilter) || optionsLoading || !selectedSourceKey) {
      return
    }

    const focused = sourceRows.find(candidate => candidate.key === selectedSourceKey)
    if (!focused || focused.kind !== 'native') {
      return
    }

    const delay = browsedRef.current && !discoverForInitFilter ? DISCOVERY_DEBOUNCE_MS : 0
    browsedRef.current = true
    const timer = setTimeout(() => discoverModels(focused.provider), delay)

    return () => clearTimeout(timer)
  }, [discoverModels, initialFilter, optionsLoading, selectedSourceKey, sourceRows, stage, twoPane])

  const renderAcpStep2Body = (row: AcpSourceRow, isFocusedPane: boolean, maxRows: number) => {
    const runtime = acpStates[row.agentId]
    const active = isAcpRowActive(row.agentId)
    const login = runtime?.login && runtime.login.phase !== 'cancelled' ? runtime.login : undefined
    const items = buildAcpStep2Items(row, isFocusedPane)

    if (login) {
      const acceptsCode = login.needsCode || login.phase === 'awaiting_code' || Boolean(login.authorizationUrl)
      return (
        <>
          <Text color={login.phase === 'error' ? t.color.error : t.color.accent} wrap="truncate-end">
            {login.terminalHint
              ? `Sign in to ${row.label} in your terminal:`
              : login.phase === 'starting'
                ? `Starting ${row.label} sign-in…`
                : login.phase === 'verifying'
                  ? 'Verifying authorization code…'
                  : login.phase === 'error'
                    ? `Sign-in error: ${login.error ?? 'failed'}`
                    : `Sign in to ${row.label}`}
          </Text>
          {login.terminalHint ? (
            <>
              <Text color={t.ds.strong} wrap="truncate-end">{`  ${login.terminalHint}`}</Text>
              <Text color={t.color.muted} wrap="truncate-end">Press Enter or R after signing in to connect.</Text>
            </>
          ) : null}
          {login.authorizationUrl ? (
            <Text color={t.ds.strong} wrap="wrap">
              {`Open: ${login.authorizationUrl}`}
            </Text>
          ) : null}
          {acceptsCode ? (
            <Text color={t.color.accent} wrap="truncate-end">
              {`> Code: ${login.code || '(paste code, Enter to submit)'}▎`}
            </Text>
          ) : null}
          {login.error && login.phase !== 'error' ? (
            <Text color={t.color.error} wrap="truncate-end">{login.error}</Text>
          ) : null}
          {login.phase === 'error' ? (
            <Text color={t.color.muted} wrap="truncate-end">Press Enter or R to retry · Esc back</Text>
          ) : null}
        </>
      )
    }

    if (!row.agent.available && !active) {
      const actionItem = items[0]
      const selected = isFocusedPane && modelIdx === 0
      return (
        <>
          <Text color={t.ds.secondary} wrap="wrap">
            {`${row.label} is disabled because its CLI binary (${row.binary}) is not installed or not on PATH.`}
          </Text>
          <Text color={t.color.muted} wrap="wrap">
            {`Install: ${row.installHint}`}
          </Text>
          {actionItem ? (
            <Box
              flexShrink={0}
              onMouseDown={() => {
                if (isFocusedPane) activateAcpStep2Item(row, actionItem)
                else enterSource(row.key)
              }}
            >
              <Text wrap="truncate-end">
                <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                <Span bold={selected} color={selected ? t.ds.strong : t.color.muted}>
                  {acpRechecking ? 'Checking PATH for ACP runtimes…' : 'Re-check availability (R)'}
                </Span>
              </Text>
            </Box>
          ) : null}
        </>
      )
    }

    if (runtime?.status === 'connecting') {
      return (
        <Text color={t.color.muted} wrap="truncate-end">
          {`Connecting ${row.label} & loading live models…`}
        </Text>
      )
    }

    if (runtime?.status === 'auth_required') {
      return (
        <>
          <Text color={t.color.warn} wrap="truncate-end">
            {`${row.label} requires sign-in before loading models`}
          </Text>
          {runtime.error ? (
            <Text color={t.color.muted} wrap="truncate-end">
              {compactPreview(runtime.error, 72)}
            </Text>
          ) : null}
          {items.map((item, idx) => {
            const selected = isFocusedPane && idx === modelIdx
            const label =
              item.kind === 'acp_auth_method'
                ? `Sign in: ${item.method.name}${item.method.description ? ` · ${item.method.description}` : ''}`
                : item.kind === 'acp_login_start'
                  ? `Sign in with ${row.label}`
                  : 'Retry connect'
            return (
              <Box
                flexShrink={0}
                key={`${row.agentId}:auth:${idx}`}
                onMouseDown={() => {
                  if (isFocusedPane) {
                    setModelIdx(idx)
                    activateAcpStep2Item(row, item)
                  } else {
                    enterSource(row.key, idx)
                  }
                }}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{label}</Span>
                </Text>
              </Box>
            )
          })}
        </>
      )
    }

    if (!active) {
      return (
        <>
          <Text color={t.ds.secondary} wrap="truncate-end">
            {`${row.label} is disabled for this session${row.agent.binaryPath ? ` · ${compactPreview(row.agent.binaryPath, 34)}` : ''}`}
          </Text>
          {runtime?.error ? (
            <Text color={t.color.error} wrap="truncate-end">
              {`error: ${compactPreview(runtime.error, 68)}`}
            </Text>
          ) : null}
          {items.map((item, idx) => {
            const selected = isFocusedPane && idx === modelIdx
            const label =
              item.kind === 'acp_login_start'
                ? `Sign in with ${row.label}`
                : `Connect ${row.label} & load models`
            return (
              <Box
                flexShrink={0}
                key={`${row.agentId}:idle:${idx}`}
                onMouseDown={() => {
                  if (isFocusedPane) {
                    setModelIdx(idx)
                    activateAcpStep2Item(row, item)
                  } else {
                    enterSource(row.key, idx)
                  }
                }}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : t.color.accent}>{label}</Span>
                </Text>
              </Box>
            )
          })}
        </>
      )
    }

    // Active ACP session: show live models + Disconnect ACP action at the bottom.
    const statusLines = (runtime?.error ? 1 : 0) + (acpBusy ? 1 : 0)
    const listBudget = Math.max(1, maxRows - statusLines)
    const { items: visibleItems, offset } = windowItems(
      items,
      modelIdx,
      Math.max(1, listBudget - Number(items.length > listBudget))
    )
    const hiddenBelow = items.length - offset - visibleItems.length
    const activeModelId = acpActiveBinding?.current_model ?? runtime?.binding?.current_model ?? ''

    return (
      <>
        {runtime?.error ? (
          <Text color={t.color.error} wrap="truncate-end">{`error: ${runtime.error}`}</Text>
        ) : null}
        {acpBusy ? (
          <Text color={t.color.muted} wrap="truncate-end">updating ACP runtime…</Text>
        ) : null}
        {items.length === 0 ? (
          <Text color={t.color.muted} wrap="truncate-end">
            {filter.trim() ? 'no matching ACP models' : 'no models reported by ACP runtime'}
          </Text>
        ) : (
          visibleItems.map((item, localIdx) => {
            const absIdx = offset + localIdx
            const selected = isFocusedPane && absIdx === modelIdx
            if (item.kind === 'acp_disconnect') {
              return (
                <Box
                  flexShrink={0}
                  key={`${row.agentId}:disconnect`}
                  onMouseDown={() => {
                    if (isFocusedPane) {
                      setModelIdx(absIdx)
                      activateAcpStep2Item(row, item)
                    } else {
                      enterSource(row.key, absIdx)
                    }
                  }}
                >
                  <Text wrap="truncate-end">
                    <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                    <Span bold={selected} color={selected ? t.color.warn : t.color.muted}>
                      Disconnect ACP (return to native Xerxes)
                    </Span>
                  </Text>
                </Box>
              )
            }
            if (item.kind !== 'acp_model') return null
            const isCurrent = Boolean(activeModelId) && item.model.id === activeModelId
            return (
              <Box
                flexShrink={0}
                key={`${row.agentId}:model:${item.model.id}`}
                onMouseDown={() => {
                  if (isFocusedPane) {
                    setModelIdx(absIdx)
                    activateAcpStep2Item(row, item)
                  } else {
                    enterSource(row.key, absIdx)
                  }
                }}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>
                    {acpModelLabel(item.model)}
                  </Span>
                  {isCurrent ? <Span color={t.color.ok}>{' ✔'}</Span> : null}
                </Text>
              </Box>
            )
          })
        )}
        {offset > 0 || hiddenBelow > 0 ? (
          <Text color={t.ds.caption} wrap="truncate-end">
            {`${offset > 0 ? `↑ ${offset}` : ''}${offset > 0 && hiddenBelow > 0 ? '  ' : ''}${
              hiddenBelow > 0 ? `↓ ${hiddenBelow}` : ''
            }  ${modelIdx + 1}/${items.length}`}
          </Text>
        ) : null}
      </>
    )
  }

  if (capacityEditor) {
    const contextActive = capacityEditor.field === 'context'
    return (
      <ModalShell
        height={height}
        keyboardHints={[
          { key: 'Tab/↑↓', label: 'field' },
          { key: 'Ctrl+U', label: 'inherit' },
          { key: 'Enter', label: 'save' },
          { key: 'Esc', label: 'back' }
        ]}
        panelHeight={Math.min(drawerCap, 11)}
        panelWidth={panelWidth}
        t={t}
        title="Edit model limits"
        width={width}
      >
        <InfoRow color={t.ds.secondary}>{capacityEditor.profile} · {capacityEditor.model}</InfoRow>
        <InfoRow color={t.color.muted}>Blank inherits discovered/Pi metadata; no generic limit is invented.</InfoRow>
        <InfoRow color={contextActive ? t.color.accent : t.color.text}>
          {contextActive ? '>' : ' '} Input / context tokens: {capacityEditor.context || `(inherit${capacityEditor.contextHint === undefined ? '' : `: ${capacityEditor.contextHint.toLocaleString()}`})`}{contextActive ? '▎' : ''}
        </InfoRow>
        <InfoRow color={!contextActive ? t.color.accent : t.color.text}>
          {!contextActive ? '>' : ' '} Maximum output tokens: {capacityEditor.output || `(inherit${capacityEditor.outputHint === undefined ? '' : `: ${capacityEditor.outputHint.toLocaleString()}`})`}{!contextActive ? '▎' : ''}
        </InfoRow>
        {capacityEditor.error || capacityEditor.busy ? (
          <InfoRow color={capacityEditor.error ? t.color.error : t.color.muted}>
            {capacityEditor.error ?? 'saving…'}
          </InfoRow>
        ) : null}
      </ModalShell>
    )
  }

  if (optionsLoading) {
    return (
      <ModalShell
        height={height}
        keyboardHints={[{ key: 'Esc', label: 'close' }]}
        panelHeight={Math.min(drawerCap, 6)}
        panelWidth={panelWidth}
        t={t}
        title={target?.title ?? 'Select model'}
        width={width}
      >
        <InfoRow color={t.color.muted}>loading provider profiles…</InfoRow>
      </ModalShell>
    )
  }

  const displayedCurrentModel = isExternalAcpBinding(acpActiveBinding)
    ? acpActiveBinding.current_model_name || acpActiveBinding.current_model || acpActiveBinding.name
    : currentModel || 'unknown'

  // Mockup 09's wide layout: provider + ACP rail left, focused source's models
  // or ACP setup/login right, both visible at once.
  if (twoPane && sourceRows.length > 0) {
    const focused = filteredSourceRows[providerIdx]
    const rightSource =
      stage === 'provider'
        ? focused
        : sourceRows.find(candidate => candidate.key === selectedSourceKey)
    const rightNative = rightSource?.kind === 'native' ? rightSource.provider : undefined
    const rightAcp = rightSource?.kind === 'acp' ? rightSource : undefined
    const rightSlug = rightNative?.slug ?? null
    const rightDiscovery = discoveryVersion >= 0 && rightSlug ? discoveries.current.get(rightSlug) : undefined
    const rightAllModels = rightNative
      ? uniqueModels([
          ...(rightNative.is_current && !isExternalAcpBinding(acpActiveBinding) ? [currentModel] : []),
          ...(rightDiscovery?.models ?? []),
          rightNative.configured_model
        ])
      : []
    const rightFiltered =
      stage === 'model' && rightNative && filter.trim()
        ? fuzzyRank(rightAllModels, filter, model => model).map(result => result.item)
        : rightAllModels
    const rightRows: ModelRow[] =
      rightFiltered.length > 0
        ? groupByFamily(rightFiltered.map(model => ({ custom: false, model })))
        : stage === 'model' && rightNative && filter.trim()
          ? [{ custom: true, model: filter.trim() }]
          : []
    let cursor = 0
    const rightDisplay = familyDisplayRows(rightRows).map(entry => {
      if (entry.caption) {
        return { ...entry, index: -1 }
      }
      const index = cursor
      cursor += 1
      return { ...entry, index }
    })

    const WIDE_PANEL_CHROME = 5
    const paneRows = Math.max(3, Math.min(MAX_VISIBLE, drawerCap - WIDE_PANEL_CHROME - 1))
    const providerRowsVisible = Math.min(filteredSourceRows.length, paneRows)
    const statusRow = rightNative && rightDiscovery && rightDiscovery.status !== 'ready' ? 1 : 0
    const modelBudget = Math.max(1, paneRows - statusRow)
    const modelRowsVisible = Math.min(rightDisplay.length, Math.max(1, modelBudget - Number(rightDisplay.length > modelBudget)))
    const rightSelected = Math.max(
      0,
      rightDisplay.findIndex(entry => entry.index === modelIdx && !entry.caption)
    )
    const rightStart = Math.max(
      0,
      Math.min(rightSelected - Math.floor(modelRowsVisible / 2), rightDisplay.length - modelRowsVisible)
    )
    const rightWindow = rightDisplay.slice(rightStart, rightStart + modelRowsVisible)
    const rightHidden = rightDisplay.length - rightStart - rightWindow.length
    const rightAcpItemCount = rightAcp ? Math.max(4, buildAcpStep2Items(rightAcp, stage === 'model').length + 2) : 0
    const rightContentRows = rightAcp
      ? Math.min(paneRows, rightAcpItemCount)
      : Math.min(paneRows, rightDisplay.length + statusRow)
    const widePanelHeight = Math.min(
      drawerCap,
      Math.max(8, Math.max(providerRowsVisible, rightContentRows) + 1 + WIDE_PANEL_CHROME)
    )
    const paneLabel = stage === 'provider' ? 'profiles' : 'models'
    const filterLabel =
      stage === 'model' && rightAcp && !isAcpRowActive(rightAcp.agentId)
        ? activeAcpLogin
          ? 'acp · sign in'
          : !rightAcp.agent.available
            ? 'acp · not installed'
            : 'acp · setup'
        : filter
          ? `> ${filter}▎`
          : `${paneLabel} · type to filter`
    const isLocalLimits =
      rightNative?.provider_type === 'local relay' || rightDiscovery?.source === 'approved_local_setup'

    const wideKeyboardHints: KeyboardHint[] = [
      ...(stage === 'provider'
        ? focused
          ? [
              { key: '↑/↓', label: 'Navigate' },
              {
                key: 'Enter/→',
                label:
                  focused.kind === 'acp' && !isAcpRowActive(focused.agentId) && focused.agent.available
                    ? 'Connect'
                    : 'Browse'
              },
              ...(target?.onEffort ? [{ key: 'Ctrl+E', label: 'effort' }] : [])
            ]
          : [...(target?.onEffort ? [{ key: 'Ctrl+E', label: 'effort' }] : [])]
        : rightAcp
          ? activeAcpLogin
            ? [
                { key: 'Enter', label: activeAcpLogin.terminalHint ? 'retry' : 'submit' },
                escPair
              ]
            : !rightAcp.agent.available && !isAcpRowActive(rightAcp.agentId)
              ? [
                  { key: '←', label: 'providers' },
                  { key: 'R', label: 're-check' },
                  escPair
                ]
              : [
                  { key: '←', label: 'providers' },
                  { key: '↑/↓', label: 'Navigate' },
                  { key: 'Enter', label: isAcpRowActive(rightAcp.agentId) ? 'use' : 'continue' }
                ]
          : [
              { key: '←', label: 'providers' },
              { key: '↑/↓', label: 'Navigate' },
              { key: 'Enter', label: 'use' },
              target?.onEffort
                ? { key: 'Ctrl+E', label: 'effort' }
                : isLocalLimits
                  ? { key: '', label: 'limits set locally' }
                  : { key: 'Ctrl+E', label: 'edit limits' }
            ]),
      ...(allowPersistGlobal && !rightAcp ? [{ key: 'Ctrl+G', label: 'set as default' }] : []),
      ...(rightNative && rightDiscovery?.status === 'error' ? [{ key: 'Ctrl+R', label: 'retry' }] : []),
      {
        key: 'current',
        label: `${compactPreview(displayedCurrentModel, 18)} (${
          isExternalAcpBinding(acpActiveBinding)
            ? 'acp'
            : target
              ? (target.scopeLabel ?? 'superagent')
              : persistGlobal
                ? 'default'
                : 'session'
        })`
      },
      ...(activeAcpLogin || (rightAcp && !rightAcp.agent.available && !isAcpRowActive(rightAcp.agentId) && stage === 'model')
        ? []
        : [escPair])
    ]

    const rightAcpCount = rightAcp && isAcpRowActive(rightAcp.agentId)
      ? Math.max(0, buildAcpStep2Items(rightAcp, stage === 'model').filter(i => i.kind === 'acp_model').length)
      : 0

    return (
      <ModalShell
        headerRight={<Text color={filter ? t.color.accent : t.color.muted}>{filterLabel}</Text>}
        height={height}
        keyboardHints={wideKeyboardHints}
        panelHeight={widePanelHeight}
        panelWidth={panelWidth}
        t={t}
        title={pickerTitle}
        titleDetail={activeSourceTitle}
        width={width}
      >
        <Box flexDirection="row" flexGrow={1} flexShrink={1} minHeight={0} paddingLeft={1} paddingRight={1}>
          {/* Provider + ACP rail: left column. */}
          <Box flexDirection="column" flexShrink={0} minHeight={0} overflow="hidden" paddingRight={2} width={34}>
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>STEP 1 </Span>
              <Span color={stage === 'provider' ? t.color.accent : t.ds.secondary}>provider</Span>
              <Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span>
              <Span color={t.ds.caption}>{filteredSourceRows.length}</Span>
            </Text>
            {windowItems(filteredSourceRows, providerIdx, providerRowsVisible).items.map(row => {
              const selected = row.key === focused?.key

              if (row.kind === 'acp') {
                const active = isAcpRowActive(row.agentId)
                const runtime = acpStates[row.agentId]
                const needsAuth = runtime?.status === 'auth_required'
                const available = row.agent.available || active
                const dotGlyph = active ? GLYPH.state : '○'
                const dotColor = active
                  ? t.color.ok
                  : needsAuth
                    ? t.color.warn
                    : t.color.muted
                const badgeText = active
                  ? 'active'
                  : needsAuth
                    ? 'acp · sign in'
                    : available
                      ? 'acp · disabled'
                      : 'acp · install'
                const badgeColor = active
                  ? t.color.ok
                  : needsAuth
                    ? t.color.warn
                    : t.color.muted
                const labelColor = selected
                  ? t.ds.strong
                  : active
                    ? t.ds.title
                    : t.color.muted

                return (
                  <Box
                    flexDirection="row"
                    flexShrink={0}
                    key={row.key}
                    onMouseDown={() => {
                      setStage('provider')
                      setProviderIdx(filteredSourceRows.indexOf(row))
                      if (stage !== 'provider') setFilter('')
                    }}
                  >
                    <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                      <Text wrap="truncate-end">
                        <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                        <Span color={dotColor} dimColor={!active && !needsAuth}>{`${dotGlyph} `}</Span>
                        <Span bold={selected} color={labelColor} dimColor={!selected && !active}>
                          {compactPreview(row.label, 14)}
                        </Span>
                      </Text>
                    </Box>
                    <Box flexShrink={0}>
                      <Text color={badgeColor} dimColor={!active && !needsAuth}>
                        {compactPreview(badgeText, 14)}
                      </Text>
                    </Box>
                  </Box>
                )
              }

              const known = discoveries.current.get(row.provider.slug)
              const offline = known?.status === 'error'
              const isNativeActive = Boolean(row.provider.is_current) && !isExternalAcpBinding(acpActiveBinding)
              const nameColor = offline
                ? t.ds.secondary
                : selected
                  ? t.color.accent
                  : isNativeActive
                    ? t.ds.title
                    : t.ds.secondary
              const providerMeta = offline
                ? 'offline'
                : isNativeActive
                  ? 'active'
                  : row.provider.provider_type?.trim() || row.provider.auth_type?.trim() || ''

              return (
                <Box
                  flexDirection="row"
                  flexShrink={0}
                  key={row.key}
                  onMouseDown={() => {
                    setStage('provider')
                    setProviderIdx(filteredSourceRows.indexOf(row))
                    if (stage !== 'provider') setFilter('')
                  }}
                >
                  <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                    <Text wrap="truncate-end">
                      <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                      <Span color={offline ? t.ds.failed : isNativeActive ? t.ds.working : t.ds.done}>
                        {`${GLYPH.state} `}
                      </Span>
                      <Span bold={selected} color={selected ? t.ds.strong : nameColor}>
                        {compactPreview(row.name, providerMeta ? 17 : 23)}
                      </Span>
                    </Text>
                  </Box>
                  {providerMeta ? (
                    <Box flexShrink={0}>
                      <Text color={offline ? t.color.error : isNativeActive ? t.color.ok : t.color.muted} dimColor={!offline && !isNativeActive}>
                        {compactPreview(providerMeta, 8)}
                      </Text>
                    </Box>
                  ) : null}
                </Box>
              )
            })}
          </Box>

          {/* Right pane: native models OR interactive ACP setup/login/models. */}
          <Box
            borderColor={t.ds.divider}
            borderSides={['left']}
            flexDirection="column"
            flexGrow={1}
            flexShrink={1}
            minHeight={0}
            overflow="hidden"
            paddingLeft={2}
          >
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>STEP 2 </Span>
              <Span color={stage === 'model' ? t.color.accent : t.ds.secondary}>
                {rightAcp ? (isAcpRowActive(rightAcp.agentId) ? 'model' : 'acp') : 'model'}
              </Span>
              <Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span>
              <Span color={t.ds.caption}>
                {rightAcp
                  ? isAcpRowActive(rightAcp.agentId)
                    ? rightAcpCount
                    : rightAcp.agent.available
                      ? 'setup'
                      : 'disabled'
                  : rightRows.length}
              </Span>
            </Text>

            {rightAcp ? (
              renderAcpStep2Body(rightAcp, stage === 'model', paneRows)
            ) : (
              <>
                {rightDiscovery?.status === 'loading' ? (
                  <Text color={t.color.muted} wrap="truncate-end">
                    discovering models…
                  </Text>
                ) : null}
                {rightDiscovery?.status === 'error' ? (
                  <Text color={t.color.error} wrap="truncate-end">
                    discovery failed — type a full model ID
                  </Text>
                ) : null}
                {rightWindow.map((entry, index) => {
                  if (entry.caption) {
                    return (
                      <Text color={t.color.muted} dimColor key={`family-${index}-${entry.caption}`} wrap="truncate-end">
                        {`  ${entry.caption}`}
                      </Text>
                    )
                  }
                  const isSelected = entry.index === modelIdx && stage === 'model'
                  const isCurrent =
                    !isExternalAcpBinding(acpActiveBinding) &&
                    Boolean(entry.row?.model) &&
                    entry.row?.model === currentModel

                  return (
                    <Box
                      flexShrink={0}
                      key={`${rightSlug}:${entry.row?.model ?? index}`}
                      onMouseDown={() => {
                        if (stage === 'model') setModelIdx(entry.index)
                        else if (focused) enterSource(focused.key, entry.index)
                      }}
                    >
                      <Text wrap="truncate-end">
                        <Span bold={isSelected} color={t.color.accent}>{isSelected ? '> ' : '  '}</Span>
                        <Span bold={isSelected} color={isSelected ? t.ds.strong : t.color.text}>
                          {entry.row?.custom
                            ? `Use "${entry.row.model}"`
                            : entry.row?.model
                              ? modelLabel(entry.row.model, rightDiscovery?.catalog)
                              : ' '}
                        </Span>
                        {isCurrent ? <Span color={t.color.ok}>{' ✔'}</Span> : null}
                      </Text>
                    </Box>
                  )
                })}
                {rightStart > 0 || rightHidden > 0 ? (
                  <Text color={t.ds.caption} wrap="truncate-end">
                    {`${rightStart > 0 ? `↑ ${rightStart}` : ''}${rightStart > 0 && rightHidden > 0 ? '  ' : ''}${
                      rightHidden > 0 ? `↓ ${rightHidden}` : ''
                    }  ${modelIdx + 1}/${rightRows.length}`}
                  </Text>
                ) : null}
                {rightDiscovery?.status === 'partial' ? (
                  <Text color={t.color.warn} wrap="truncate-end">
                    {rightDiscovery.warning}
                  </Text>
                ) : null}
              </>
            )}
          </Box>
        </Box>
      </ModalShell>
    )
  }

  // Narrow / sequential wizard — STEP 1 (providers + ACP runtimes).
  if (stage === 'provider') {
    const { items, offset } = windowItems(filteredSourceRows, providerIdx, visible)
    const providerKeyboardHints: KeyboardHint[] = [
      ...(sourceRows.length === 0 || (provider && discoveries.current.get(provider.slug)?.status === 'error')
        ? [{ key: 'Ctrl+R', label: 'retry' }]
        : [
            { key: '↑/↓', label: 'Navigate' },
            { key: 'Enter', label: activeAcpSource ? 'configure' : 'discover' }
          ]),
      escPair
    ]

    return (
      <ModalShell
        height={height}
        keyboardHints={providerKeyboardHints}
        panelHeight={panelHeight}
        panelWidth={panelWidth}
        t={t}
        title={pickerTitle}
        width={width}
      >
        <InfoRow color={t.ds.secondary}>step 1/2 · provider · Enter to continue</InfoRow>
        <InfoRow color={t.color.muted}>Current: {displayedCurrentModel || '(unknown)'}</InfoRow>
        {optionsError ? <InfoRow color={t.color.error}>error: {optionsError}</InfoRow> : null}
        <InfoRow color={filter ? t.color.accent : t.color.muted}>
          {filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}
        </InfoRow>
        {provider?.warning ? <InfoRow color={t.color.warn}>{`warning: ${provider.warning}`}</InfoRow> : null}
        {offset > 0 ? <InfoRow color={t.color.muted}>{`↑ ${offset} more`}</InfoRow> : null}

        {items.length === 0 ? (
          <InfoRow color={t.color.muted}>{filter.trim() ? 'no providers match' : 'no providers available'}</InfoRow>
        ) : (
          items.map((row, index) => {
            const absoluteIndex = offset + index
            const selected = absoluteIndex === providerIdx

            if (row.kind === 'acp') {
              const active = isAcpRowActive(row.agentId)
              const runtime = acpStates[row.agentId]
              const needsAuth = runtime?.status === 'auth_required'
              const available = row.agent.available || active
              const suffix = active
                ? 'acp · active'
                : needsAuth
                  ? 'acp · sign in'
                  : available
                    ? 'acp · disabled'
                    : 'acp · install'
              const rowColor = selected
                ? t.ds.strong
                : active
                  ? t.color.text
                  : needsAuth
                    ? t.color.warn
                    : t.color.muted

              return (
                <box
                  flexShrink={0}
                  height={1}
                  key={row.key}
                  onMouseDown={() => setProviderIdx(absoluteIndex)}
                  paddingLeft={1}
                  paddingRight={1}
                  width="100%"
                >
                  <text
                    fg={rowColor}
                    flexShrink={0}
                    truncate
                    width="100%"
                    wrapMode="none"
                  >
                    <span attributes={selected ? BOLD : undefined} fg={t.color.accent}>{selected ? '> ' : '  '}</span>
                    <span attributes={selected ? BOLD : undefined} fg={rowColor}>
                      {`${absoluteIndex + 1}. `}
                    </span>
                    <span fg={active ? t.color.ok : needsAuth ? t.color.warn : t.color.muted}>
                      {`${active ? GLYPH.state : '○'} `}
                    </span>
                    <span attributes={selected ? BOLD : undefined} fg={rowColor}>
                      {row.label}
                    </span>
                    {active ? <span fg={t.color.ok}>{' ✔'}</span> : null}
                    <span fg={active ? t.color.ok : needsAuth ? t.color.warn : t.color.muted}>{` · ${suffix}`}</span>
                  </text>
                </box>
              )
            }

            const cached = discoveries.current.get(row.provider.slug)
            const suffix =
              cached?.status === 'ready'
                ? `${cached.models.length} available`
                : cached?.status === 'loading'
                  ? 'discovering…'
                  : cached?.status === 'partial'
                    ? `incomplete · ${cached.warning ?? 'retry available'}`
                    : cached?.status === 'error'
                      ? 'discovery failed'
                      : 'discover models'
            const isNativeActive = Boolean(row.provider.is_current) && !isExternalAcpBinding(acpActiveBinding)
            const rowColor = selected
              ? t.color.accent
              : cached?.status === 'partial'
                ? t.color.warn
                : cached?.status === 'error'
                  ? t.color.error
                  : t.color.text

            return (
              <box
                flexShrink={0}
                height={1}
                key={row.key}
                onMouseDown={() => setProviderIdx(absoluteIndex)}
                paddingLeft={1}
                paddingRight={1}
                width="100%"
              >
                <text
                  fg={selected ? t.ds.strong : rowColor}
                  flexShrink={0}
                  truncate
                  width="100%"
                  wrapMode="none"
                >
                  <span attributes={selected ? BOLD : undefined} fg={t.color.accent}>{selected ? '> ' : '  '}</span>
                  <span attributes={selected ? BOLD : undefined} fg={selected ? t.ds.strong : rowColor}>
                    {`${absoluteIndex + 1}. ${row.name}`}
                  </span>
                  {isNativeActive ? <span fg={t.color.ok}>{' ✔'}</span> : null}
                  <span fg={selected ? t.ds.secondary : t.color.muted}>{` · ${suffix}`}</span>
                </text>
              </box>
            )
          })
        )}

        {offset + visible < filteredSourceRows.length ? (
          <InfoRow color={t.color.muted}>{`↓ ${filteredSourceRows.length - offset - visible} more`}</InfoRow>
        ) : null}
        <InfoRow color={t.color.muted}>
          {target
            ? `scope: ${target.scopeLabel ?? 'superagent'}${target.onEffort ? ' · Ctrl+E effort' : ''}`
            : allowPersistGlobal
              ? `persist: ${persistGlobal ? 'global' : 'live runtime'} · Ctrl+G set as default`
              : 'scope: live runtime'}
        </InfoRow>
      </ModalShell>
    )
  }

  // Narrow / sequential wizard — STEP 2 for ACP entries.
  if (activeAcpSource) {
    const active = isAcpRowActive(activeAcpSource.agentId)
    const acpHints: KeyboardHint[] = activeAcpLogin
      ? [
          { key: 'Enter', label: activeAcpLogin.terminalHint ? 'retry' : 'submit' },
          escPair
        ]
      : !activeAcpSource.agent.available && !active
        ? [
            { key: 'R', label: 're-check' },
            escPair
          ]
        : [
            { key: '↑/↓', label: 'Navigate' },
            { key: 'Enter', label: active ? 'switch' : 'continue' },
            escPair
          ]

    return (
      <ModalShell
        height={height}
        keyboardHints={acpHints}
        panelHeight={Math.min(drawerCap, 13)}
        panelWidth={panelWidth}
        t={t}
        title={pickerTitle}
        titleDetail={activeAcpSource.label}
        width={width}
      >
        <InfoRow color={t.ds.secondary}>step 2/2 · {escHint}</InfoRow>
        {active ? (
          <InfoRow color={filter ? t.color.accent : t.color.muted}>
            {filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}
          </InfoRow>
        ) : null}
        <Box flexDirection="column" flexGrow={1} minHeight={0} paddingLeft={1} paddingRight={1}>
          {renderAcpStep2Body(activeAcpSource, true, Math.max(3, visible))}
        </Box>
      </ModalShell>
    )
  }

  // Narrow / sequential wizard — STEP 2 for native provider models.
  let sequentialIndex = 0
  const allDisplayRows = familyDisplayRows(modelRows).map(entry => {
    if (entry.caption) {
      return { ...entry, absoluteIndex: -1 }
    }
    const absoluteIndex = sequentialIndex
    sequentialIndex += 1
    return { ...entry, absoluteIndex }
  })
  const { items: displayRows, offset } = windowItems(allDisplayRows, Math.max(0, allDisplayRows.findIndex(row => row.absoluteIndex === modelIdx)), visible)
  const discoveryMessage =
    discovery?.status === 'loading'
      ? 'discovering models from this profile…'
      : discovery?.status === 'error'
        ? `discovery failed: ${discovery.error ?? 'unknown error'}`
        : discovery?.status === 'partial'
          ? `warning: ${discovery.warning}`
          : discovery?.source
            ? `source: ${discovery.source === 'approved_local_setup' ? 'approved local setup · configured models' : discovery.source}`
            : ''
  const discoveryColor =
    discovery?.status === 'error' ? t.color.error : discovery?.warning ? t.color.warn : t.color.muted
  const modelKeyboardHints: KeyboardHint[] = [
    ...(discovery?.status === 'loading'
      ? [
          { key: 'Enter', label: 'fallback' },
          { key: '', label: 'type full ID' }
        ]
      : discovery?.status === 'error' || discovery?.status === 'partial'
        ? [
            { key: '', label: discovery.status === 'partial' ? 'fallback available' : 'type full ID' },
            { key: 'Ctrl+R', label: 'retry' }
          ]
        : discovery?.source === 'approved_local_setup'
          ? [
              { key: 'Enter', label: 'switch' },
              target?.onEffort ? { key: 'Ctrl+E', label: 'effort' } : { key: '', label: 'limits set locally' }
            ]
          : [
              { key: 'Enter', label: 'switch' },
              target?.onEffort ? { key: 'Ctrl+E', label: 'effort' } : { key: 'Ctrl+E', label: 'edit limits' },
              { key: 'Ctrl+R', label: 'refresh' },
              { key: 'Ctrl+Enter', label: 'typed ID' }
            ]),
    escPair
  ]

  return (
    <ModalShell
      height={height}
      keyboardHints={modelKeyboardHints}
      panelHeight={panelHeight}
      panelWidth={panelWidth}
      t={t}
      title={pickerTitle}
      titleDetail={activeSourceTitle}
      width={width}
    >
      <InfoRow color={t.ds.secondary}>step 2/2 · {escHint}</InfoRow>
      <InfoRow color={filter ? t.color.accent : t.color.muted}>
        {filter ? `> filter: ${filter}▎` : '> type to filter · ↑/↓ select'}
      </InfoRow>
      {discovery?.status !== 'error' && provider?.warning ? (
        <InfoRow color={t.color.warn}>{`warning: ${provider.warning}`}</InfoRow>
      ) : discoveryMessage ? (
        <InfoRow color={discoveryColor}>{discoveryMessage}</InfoRow>
      ) : null}
      {offset > 0 ? <InfoRow color={t.color.muted}>{`↑ ${offset} more`}</InfoRow> : null}

      {displayRows.length === 0 ? (
        <InfoRow color={t.color.muted}>
          {filter.trim()
            ? `Use Ctrl+Enter to select "${filter.trim()}"`
            : discovery?.status === 'loading'
              ? 'discovering models…'
              : 'no models discovered · type a full model ID'}
        </InfoRow>
      ) : (
        displayRows.map((entry, index) => {
          const row = entry.row
          const model = row?.model
          const absoluteIndex = entry.absoluteIndex
          const selected = absoluteIndex === modelIdx
          const isCurrent =
            !isExternalAcpBinding(acpActiveBinding) &&
            Boolean(model) &&
            model === currentModel

          if (entry.caption) {
            return (
              <box flexShrink={0} height={1} key={`family-${entry.caption}`} paddingLeft={2} paddingRight={2} width="100%">
                <text fg={t.color.muted} flexShrink={0} truncate width="100%" wrapMode="none">
                  {entry.caption}
                </text>
              </box>
            )
          }

          return (
            <box
              flexShrink={0}
              height={1}
              key={model ? `${provider?.slug ?? 'provider'}:${model}` : `model-pad-${index}`}
              onMouseDown={() => { if (row) setModelIdx(absoluteIndex) }}
              paddingLeft={1}
              paddingRight={1}
              width="100%"
            >
              <text fg={selected ? t.ds.strong : t.color.text} flexShrink={0} truncate width="100%" wrapMode="none">
                <span attributes={selected ? BOLD : undefined} fg={t.color.accent}>{selected ? '> ' : '  '}</span>
                <span attributes={selected ? BOLD : undefined} fg={selected ? t.ds.strong : t.color.text}>
                  {`${absoluteIndex + 1}. ${
                    row?.custom ? `Use "${model}"` : model ? modelLabel(model, discovery?.catalog) : ''
                  }`}
                </span>
                {isCurrent ? <span fg={t.color.ok}>{' ✔'}</span> : null}
              </text>
            </box>
          )
        })
      )}

      {offset + visible < allDisplayRows.length ? (
        <InfoRow color={t.color.muted}>{`↓ ${allDisplayRows.length - offset - visible} more`}</InfoRow>
      ) : null}
      <InfoRow color={t.color.muted}>
        {target
          ? `scope: ${target.scopeLabel ?? 'superagent'}${target.onEffort ? ' · Ctrl+E effort' : ''}`
          : allowPersistGlobal
            ? `persist: ${persistGlobal ? 'global' : 'live runtime'} · Ctrl+G set as default`
            : 'scope: live runtime'}
      </InfoRow>
    </ModalShell>
  )
}
