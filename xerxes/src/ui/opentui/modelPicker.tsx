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
import { $uiSessionId, $uiTheme } from '../app/uiStore.js'
import { providerDisplayNames } from '../domain/providers.js'
import { TUI_SESSION_MODEL_FLAG } from '../domain/slash.js'
import type {
  ModelCapabilityOption,
  ModelModelsResponse,
  ModelOptionProvider,
  ModelOptionsResponse,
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

type Stage = 'provider' | 'model'

interface ProviderRow {
  name: string
  provider: ModelOptionProvider
}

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

export interface ModelPickerProps {
  allowPersistGlobal?: boolean
  onCancel?: () => void
  onSelect: (value: string) => void
  sessionId?: null | string
  t?: Theme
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

/** Mockup 09 groups models by family (`opus`, `sonnet`, …) derived from the ID. */
/**
 * The group a model belongs to.
 *
 * Vendor-prefixed ids (`meta/llama-3.3-70b`, `deepseek/deepseek-v4`) group by
 * VENDOR — that is the only grouping that means anything across a 400-model
 * OpenRouter catalogue. Bare ids fall back to stripping a trailing version
 * segment, which is what turns `k3` and `k3-256k` into one family.
 *
 * This used to strip the version segment only, so `kimi-for-coding` and
 * `meta/muse-spark-1.2-contributor` were each their own family of one — and
 * every one of them printed a caption naming the single row underneath it.
 */
const familyOf = (model: string): string => {
  // A leading `~` marks the profile's configured model; it is a badge on the
  // row, not part of its vendor, and leaving it in gave that one model a
  // family of its own next to the vendor it actually belongs to.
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

/**
 * Sort rows so each family is contiguous.
 *
 * The captions are emitted whenever the family CHANGES, so an unsorted list
 * produces a caption almost every row: a 422-model OpenRouter catalogue came
 * out with `qwen · 51` printed twice over two rows, `deepseek · 14` three
 * times, and a `~z-ai/…` model sitting under `tencent`. The counts were
 * right and the groups were fiction.
 *
 * Families keep the order they FIRST appear in, and members keep their order
 * within a family, so whatever ranking the provider returned still decides
 * what you see first — it is grouped, not re-sorted.
 */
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

    // A caption for a family of ONE is the model's own name printed twice,
    // once with `· 1` under it. It cost a row per model, which is why a
    // provider with four models filled the pane with two of them.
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
  onCancel,
  onSelect,
  sessionId,
  t: suppliedTheme
}: ModelPickerProps) {
  const { gw } = useGateway()
  const storeSessionId = useStore($uiSessionId)
  const storeTheme = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const t = suppliedTheme ?? storeTheme
  const effectiveSessionId = sessionId === undefined ? storeSessionId : sessionId

  // Mockup 09: on a wide terminal both stages sit side by side. Narrow
  // terminals keep the sequential wizard.
  const twoPane = width >= TWO_PANE_MIN_WIDTH

  const [providers, setProviders] = useState<ModelOptionProvider[]>([])
  const [capacityEditor, setCapacityEditor] = useState<CapacityEditorState | null>(null)
  const [currentModel, setCurrentModel] = useState('')
  const [discoveryVersion, setDiscoveryVersion] = useState(0)
  const [filter, setFilter] = useState('')
  const [modelIdx, setModelIdx] = useState(0)
  const [modelProviderSlug, setModelProviderSlug] = useState<null | string>(null)
  const [optionsError, setOptionsError] = useState('')
  const [optionsLoading, setOptionsLoading] = useState(true)
  const [optionsRequest, setOptionsRequest] = useState(0)
  const [persistGlobal, setPersistGlobal] = useState(false)
  const [providerIdx, setProviderIdx] = useState(0)
  const [stage, setStage] = useState<Stage>('provider')
  const browsedRef = useRef(false)
  const discoveries = useRef(new Map<string, ModelDiscovery>())
  const nextDiscoveryRequest = useRef(0)

  useEffect(
    () => () => {
      nextDiscoveryRequest.current += 1
      discoveries.current.clear()
    },
    []
  )

  const close = useCallback(() => {
    patchOverlayState({ modelPicker: false })
    onCancel?.()
  }, [onCancel])

  const select = useCallback(
    (value: string) => {
      patchOverlayState({ modelPicker: false })
      onSelect(value)
    },
    [onSelect]
  )

  useEffect(() => {
    let active = true

    setOptionsLoading(true)
    setOptionsError('')

    gw.request<ModelOptionsResponse>('model.options', effectiveSessionId ? { session_id: effectiveSessionId } : {})
      .then(raw => {
        if (!active) {
          return
        }

        const result = asRpcResult<ModelOptionsResponse>(raw)

        if (!result) {
          setOptionsError('invalid response: model.options')
          setOptionsLoading(false)

          return
        }

        const next = result.providers ?? []
        discoveries.current.clear()
        setDiscoveryVersion(version => version + 1)
        setProviders(next)
        setCurrentModel(String(result.model ?? ''))
        setProviderIdx(
          Math.max(
            0,
            next.findIndex(provider => provider.is_current)
          )
        )
        setModelIdx(0)
        setModelProviderSlug(null)
        setStage('provider')
        setFilter('')
        setOptionsLoading(false)
      })
      .catch((reason: unknown) => {
        if (!active) {
          return
        }

        setOptionsError(rpcErrorMessage(reason))
        setOptionsLoading(false)
      })

    return () => {
      active = false
    }
  }, [effectiveSessionId, gw, optionsRequest])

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

  const providerNames = useMemo(() => providerDisplayNames(providers), [providers])
  const providerRows = useMemo<ProviderRow[]>(
    () =>
      providers.map((provider, index) => ({
        name: providerNames[index] ?? provider.name ?? provider.slug,
        provider
      })),
    [providerNames, providers]
  )

  const filteredProviderRows = useMemo(() => {
    if (stage !== 'provider' || !filter.trim()) {
      return providerRows
    }

    return fuzzyRank(
      providerRows,
      filter,
      row =>
        `${row.name} ${row.provider.slug} ${row.provider.provider_type ?? ''} ${row.provider.configured_model ?? ''}`
    ).map(result => result.item)
  }, [filter, providerRows, stage])

  const provider = useMemo(() => {
    if (stage === 'model') {
      return providers.find(candidate => candidate.slug === modelProviderSlug)
    }

    return filteredProviderRows[providerIdx]?.provider
  }, [filteredProviderRows, modelProviderSlug, providerIdx, providers, stage])

  const providerName = useMemo(() => {
    if (!provider) {
      return '(unknown provider)'
    }

    const index = providers.findIndex(candidate => candidate.slug === provider.slug)

    return providerNames[index] ?? provider.name ?? provider.slug
  }, [provider, providerNames, providers])

  const discovery = useMemo(
    () => (modelProviderSlug ? discoveries.current.get(modelProviderSlug) : undefined),
    [discoveryVersion, modelProviderSlug]
  )
  const allModels = useMemo(
    () =>
      uniqueModels([
        ...(provider?.is_current ? [currentModel] : []),
        ...(discovery?.models ?? []),
        provider?.configured_model
      ]),
    [currentModel, discovery, provider]
  )
  const filteredModels = useMemo(() => {
    if (stage !== 'model' || !filter.trim()) {
      return allModels
    }

    return fuzzyRank(allModels, filter, model => model).map(result => result.item)
  }, [allModels, filter, stage])
  const modelRows = useMemo<ModelRow[]>(() => {
    if (filteredModels.length > 0) {
      return groupByFamily(filteredModels.map(model => ({ custom: false, model })))
    }
    const custom = filter.trim()

    return custom ? [{ custom: true, model: custom }] : []
  }, [filter, filteredModels])

  useEffect(() => {
    setProviderIdx(index => Math.max(0, Math.min(index, Math.max(0, filteredProviderRows.length - 1))))
  }, [filteredProviderRows.length])

  useEffect(() => {
    setModelIdx(index => Math.max(0, Math.min(index, Math.max(0, modelRows.length - 1))))
  }, [modelRows.length])

  const back = useCallback(() => {
    if (filter) {
      setFilter('')
      setModelIdx(0)

      if (stage === 'provider') {
        setProviderIdx(0)
      }

      return
    }

    if (stage === 'model') {
      const fullIndex = providerRows.findIndex(row => row.provider.slug === modelProviderSlug)
      setProviderIdx(Math.max(0, fullIndex))
      setModelIdx(0)
      setModelProviderSlug(null)
      setStage('provider')

      return
    }

    close()
  }, [close, filter, modelProviderSlug, providerRows, stage])

  const openCapacityEditor = useCallback((profile: string, model: string) => {
    const discovered = discoveries.current.get(profile)
    // These limits belong to the local workstation. A remote override with the
    // same profile name would edit a different provider's configuration.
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
      profile,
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
      max_output_tokens: maxOutputTokens,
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

  const enterModels = useCallback((slug: string, index = 0) => {
    const providerIndex = providerRows.findIndex(row => row.provider.slug === slug)
    const row = providerRows[providerIndex]
    if (!row) return
    setProviderIdx(providerIndex)
    setModelProviderSlug(slug)
    setFilter('')
    setModelIdx(index)
    setStage('model')
    discoverModels(row.provider)
  }, [discoverModels, providerRows])

  const handleKey = useCallback(
    (event: KeyEvent) => {
      const name = event.name.toLowerCase()
      const sequence = event.sequence ?? ''
      const isEscape = name === 'escape'
      const isReturn = isAcceptKey(event)
      const acceptTyped = event.ctrl && stage === 'model' && isAcceptKey({ ...event, name, ctrl: false })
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
                error: undefined,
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
                error: undefined,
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
                error: undefined,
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

      if (event.ctrl && name === 'e' && stage === 'model') {
        const selectedModel = modelRows[modelIdx]?.model
        if (modelProviderSlug && selectedModel) {
          consume(event)
          openCapacityEditor(modelProviderSlug, selectedModel)
        }
        return
      }

      // Two-pane keys: ←→ moves between the provider rail and the model pane;
      // each pane keeps its own selection. Enter on the rail dives right.
      if (twoPane && providers.length > 0) {
        const focusedProvider = filteredProviderRows[providerIdx]?.provider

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
          if (focusedProvider) enterModels(focusedProvider.slug)

          return
        }

        if (name === 'left' && stage === 'model') {
          consume(event)
          setFilter('')
          setStage('provider')

          return
        }

        if (name === 'up' || name === 'down' || isPageUpKey(event) || isPageDownKey(event)) {
          consume(event)
          const pageStep = Math.max(1, Math.min(10, height - 12))
          const delta =
            name === 'up' ? -1 : name === 'down' ? 1 : isPageUpKey(event) ? -pageStep : pageStep

          if (stage === 'provider') {
            setProviderIdx(index => Math.max(0, Math.min(filteredProviderRows.length - 1, index + delta)))
          } else {
            setModelIdx(index => Math.max(0, Math.min(modelRows.length - 1, index + delta)))
          }

          return
        }

        if (isReturn || acceptTyped) {
          consume(event)

          const model = event.ctrl && filter.trim() ? filter.trim() : modelRows[modelIdx]?.model

          if (modelProviderSlug && model) {
            select(
              `${model} --provider ${modelProviderSlug}${
                allowPersistGlobal && persistGlobal ? ' --global' : ` ${TUI_SESSION_MODEL_FLAG}`
              }`
            )
          }

          return
        }
      }

      // With no provider profiles (initial load failed or none configured)
      // Ctrl+R retries model.options. Every other key keeps its normal
      // meaning — the error stays inline and never becomes a modal takeover
      // where Esc destroys the whole picker.
      if (providers.length === 0 && isRefresh) {
        consume(event)
        setOptionsRequest(request => request + 1)

        return
      }

      if (isEscape) {
        consume(event)
        back()

        return
      }

      if (isRefresh && provider) {
        consume(event)
        if (discovery?.status !== 'loading') {
          discoverModels(provider, true)
        }

        return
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
          setProviderIdx(index => Math.min(Math.max(0, filteredProviderRows.length - 1), index + step))
        } else {
          setModelIdx(index => Math.min(Math.max(0, modelRows.length - 1), index + step))
        }

        return
      }

      if (isReturn || acceptTyped) {
        consume(event)

        if (stage === 'provider') {
          const selected = filteredProviderRows[providerIdx]?.provider

          if (!selected) {
            return
          }

          enterModels(selected.slug)

          return
        }

        const model = event.ctrl && filter.trim() ? filter.trim() : modelRows[modelIdx]?.model

        if (!provider || !model) {
          return
        }

        select(
          `${model} --provider ${provider.slug}${
            allowPersistGlobal && persistGlobal ? ' --global' : ` ${TUI_SESSION_MODEL_FLAG}`
          }`
        )

        return
      }

      if (name === 'backspace' || name === 'delete') {
        consume(event)
        setFilter(value => value.slice(0, -1))

        if (stage === 'provider') {
          setProviderIdx(0)
        } else {
          setModelIdx(0)
        }

        return
      }

      if (event.ctrl && name === 'u') {
        consume(event)
        setFilter('')

        if (stage === 'provider') {
          setProviderIdx(0)
        } else {
          setModelIdx(0)
        }

        return
      }

      if (allowPersistGlobal && event.ctrl && name === 'g') {
        consume(event)
        setPersistGlobal(value => !value)

        return
      }

      if (!event.ctrl && !event.meta && !event.super && sequence.length === 1 && sequence >= ' ') {
        consume(event)
        setFilter(value => value + sequence)

        if (stage === 'provider') {
          setProviderIdx(0)
        } else {
          setModelIdx(0)
        }
      }
    },
    [
      allowPersistGlobal,
      back,
      capacityEditor,
      close,
      discoverModels,
      discovery,
      enterModels,
      filter,
      filteredProviderRows,
      height,
      modelIdx,
      modelProviderSlug,
      twoPane,
      modelRows,
      openCapacityEditor,
      optionsLoading,
      persistGlobal,
      provider,
      providerIdx,
      providers.length,
      saveCapacityEditor,
      select,
      stage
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
  const escPair: KeyboardHint = filter
    ? { key: 'Esc', label: 'clear' }
    : stage === 'model' && !twoPane
      ? { key: 'Esc', label: 'back' }
      : { key: 'Esc', label: 'close' }

  // Mockup 09: on a wide terminal both stages sit side by side — profiles and
  // providers in the left rail, the focused profile's models on the right —
  // so browsing models never loses your provider place. Narrow terminals
  // keep the sequential wizard.

  // Keep the right pane pointed at whichever provider row is highlighted.
  //
  // The pane follows the cursor immediately, but discovery is debounced: each
  // one is a live call to that provider's endpoint, and holding ↓ through the
  // list otherwise fires a network request per keystroke — for a profile set
  // with an unreachable endpoint, several seconds of work nobody asked for
  // just to pass over a row.
  useEffect(() => {
    if (!twoPane || stage !== 'provider' || optionsLoading) {
      return
    }

    const focused = filteredProviderRows[providerIdx]?.provider

    if ((focused?.slug ?? null) !== modelProviderSlug) {
      setModelProviderSlug(focused?.slug ?? null)
      setModelIdx(0)
    }
  }, [filteredProviderRows, modelProviderSlug, optionsLoading, providerIdx, stage, twoPane])

  useEffect(() => {
    if (!twoPane || stage !== 'provider' || optionsLoading || !modelProviderSlug) {
      return
    }

    const focused = providers.find(candidate => candidate.slug === modelProviderSlug)
    if (!focused) {
      return
    }

    // The provider the picker opens on is discovered at once — waiting there
    // would just be latency, since no cursor movement is coming. Only moving
    // the cursor pays the settle time.
    const delay = browsedRef.current ? DISCOVERY_DEBOUNCE_MS : 0
    browsedRef.current = true
    const timer = setTimeout(() => discoverModels(focused), delay)

    return () => clearTimeout(timer)
  }, [discoverModels, modelProviderSlug, optionsLoading, providers, stage, twoPane])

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
        title="Select model"
        width={width}
      >
        <InfoRow color={t.color.muted}>loading provider profiles…</InfoRow>
      </ModalShell>
    )
  }

  // Mockup 09's wide layout: provider rail left, focused profile's models
  // right, both visible at once. The rail is `stage === 'provider'`.
  if (twoPane && providers.length > 0) {
    const focused = filteredProviderRows[providerIdx]?.provider
    const rightSlug = stage === 'provider' ? focused?.slug ?? null : modelProviderSlug
    const rightProvider = providers.find(candidate => candidate.slug === rightSlug)
    const rightDiscovery = discoveryVersion >= 0 && rightSlug ? discoveries.current.get(rightSlug) : undefined
    const rightAllModels = uniqueModels([
      ...(rightProvider?.is_current ? [currentModel] : []),
      ...(rightDiscovery?.models ?? []),
      rightProvider?.configured_model
    ])
    const rightFiltered =
      stage === 'model' && filter.trim()
        ? fuzzyRank(rightAllModels, filter, model => model).map(result => result.item)
        : rightAllModels
    const rightRows: ModelRow[] =
      rightFiltered.length > 0
        ? groupByFamily(rightFiltered.map(model => ({ custom: false, model })))
        : stage === 'model' && filter.trim()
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
    // Rows the borderless drawer's own chrome costs: header (1) + footer (2) +
    // top/bottom padding (2) = 5 rows.
    const WIDE_PANEL_CHROME = 5
    // One shared budget, derived from the capped drawer height, minus the pane's STEP caption.
    const paneRows = Math.max(3, Math.min(MAX_VISIBLE, drawerCap - WIDE_PANEL_CHROME - 1))
    const providerRowsVisible = Math.min(filteredProviderRows.length, paneRows)
    // Budgeted in DISPLAY entries — family captions included, because they
    // occupy rows too.
    const statusRow = rightDiscovery && rightDiscovery.status !== 'ready' ? 1 : 0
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
    const widePanelHeight = Math.min(
      drawerCap,
      Math.max(8, Math.max(providerRowsVisible, Math.min(paneRows, rightDisplay.length + statusRow)) + 1 + WIDE_PANEL_CHROME)
    )
    const paneLabel = stage === 'provider' ? 'profiles' : 'models'
    const filterLabel = filter ? `> ${filter}▎` : `${paneLabel} · type to filter`
    const isLocalLimits =
      rightProvider?.provider_type === 'local relay' || rightDiscovery?.source === 'approved_local_setup'
    const wideKeyboardHints: KeyboardHint[] = [
      ...(stage === 'provider'
        ? focused
          ? [
              { key: '↑/↓', label: 'Navigate' },
              { key: 'Enter/→', label: 'Browse' }
            ]
          : []
        : [
            { key: '←', label: 'providers' },
            { key: '↑/↓', label: 'Navigate' },
            { key: 'Enter', label: 'use' },
            isLocalLimits ? { key: '', label: 'limits set locally' } : { key: 'Ctrl+E', label: 'edit limits' }
          ]),
      ...(allowPersistGlobal ? [{ key: 'Ctrl+G', label: 'set as default' }] : []),
      ...(rightDiscovery?.status === 'error' ? [{ key: 'Ctrl+R', label: 'retry' }] : []),
      { key: 'current', label: `${compactPreview(currentModel || 'unknown', 18)} (${persistGlobal ? 'default' : 'session'})` },
      escPair
    ]

    return (
      <ModalShell
        headerRight={<Text color={filter ? t.color.accent : t.color.muted}>{filterLabel}</Text>}
        height={height}
        keyboardHints={wideKeyboardHints}
        panelHeight={widePanelHeight}
        panelWidth={panelWidth}
        t={t}
        title="Model"
        titleDetail={providerName}
        width={width}
      >
        <Box flexDirection="row" flexGrow={1} flexShrink={1} minHeight={0} paddingLeft={1} paddingRight={1}>
          {/* Provider rail: left column. */}
          <Box flexDirection="column" flexShrink={0} minHeight={0} overflow="hidden" paddingRight={2} width={34}>
            {/* Both stages stay on screen. A wizard that replaces the
                provider list with the model list makes you remember which
                provider you picked, and back out to check. */}
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>STEP 1 </Span>
              <Span color={stage === 'provider' ? t.color.accent : t.ds.secondary}>provider</Span>
              <Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span>
              <Span color={t.ds.caption}>{filteredProviderRows.length}</Span>
            </Text>
            {windowItems(filteredProviderRows, providerIdx, providerRowsVisible).items.map(row => {
              const selected = row.provider.slug === focused?.slug
              // Mockup 09: health before commitment. A profile whose discovery
              // already failed shows red ✗ plus an offline tag and a grayed
              // name BEFORE you select it. Only what discovery already knows
              // is surfaced here — no reachability probes are invented.
              // "No models" is usually a key problem, not an empty
              // catalogue — so the row carries a reachability dot and where
              // the credential came from, before you commit to opening it.
              const known = discoveries.current.get(row.provider.slug)
              const offline = known?.status === 'error'
              const nameColor = offline
                ? t.ds.secondary
                : selected
                  ? t.color.accent
                  : row.provider.is_current
                    ? t.ds.title
                    : t.ds.secondary
              const providerMeta = offline
                ? 'offline'
                : row.provider.is_current
                  ? 'active'
                  : row.provider.provider_type?.trim() || row.provider.auth_type?.trim() || ''

              return (
                <Box
                  flexDirection="row"
                  flexShrink={0}
                  key={row.provider.slug}
                  onMouseDown={() => { setStage('provider'); setProviderIdx(filteredProviderRows.indexOf(row)); if (stage !== 'provider') setFilter('') }}
                >
                  <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                    <Text wrap="truncate-end">
                      <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                      {/* One dot, three meanings, the same three everywhere
                          else in the product: red is broken, green is
                          reachable, accent is the one in use. */}
                      <Span color={offline ? t.ds.failed : row.provider.is_current ? t.ds.working : t.ds.done}>
                        {`${GLYPH.state} `}
                      </Span>
                      <Span bold={selected} color={selected ? t.ds.strong : nameColor}>{compactPreview(row.name, providerMeta ? 17 : 23)}</Span>
                    </Text>
                  </Box>
                  {providerMeta ? (
                    <Box flexShrink={0}>
                      <Text color={offline ? t.color.error : row.provider.is_current ? t.color.ok : t.color.muted} dimColor={!offline && !row.provider.is_current}>
                        {compactPreview(providerMeta, 8)}
                      </Text>
                    </Box>
                  ) : null}
                </Box>
              )
            })}
          </Box>
          {/* Model pane: the highlighted profile's models, family-grouped. */}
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
              <Span color={stage === 'model' ? t.color.accent : t.ds.secondary}>model</Span>
              <Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span>
              <Span color={t.ds.caption}>{rightRows.length}</Span>
            </Text>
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
              const isCurrent = Boolean(entry.row?.model) && entry.row?.model === currentModel

              return (
                <Box
                  flexShrink={0}
                  key={`${rightSlug}:${entry.row?.model ?? index}`}
                  onMouseDown={() => {
                    if (stage === 'model') setModelIdx(entry.index)
                    else if (focused) enterModels(focused.slug, entry.index)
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
            {/* How much is off-screen, in both directions — otherwise a
                windowed list is indistinguishable from a truncated one. */}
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
          </Box>
        </Box>
      </ModalShell>
    )
  }

  // A failed model.options load (or a genuinely empty profile list) renders
  // through the normal provider stage below: the error shows inline and the
  // picker keeps its usual browsing keys instead of taking over the screen.
  if (stage === 'provider') {
    const rows = filteredProviderRows.map(({ name, provider: item }) => {
      const cached = discoveries.current.get(item.slug)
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

      return {
        discovery: cached,
        id: item.slug,
        item,
        name,
        suffix
      }
    })
    const { items, offset } = windowItems(rows, providerIdx, visible)
    const providerKeyboardHints: KeyboardHint[] = [
      ...(providers.length === 0 || (provider && discoveries.current.get(provider.slug)?.status === 'error')
        ? [{ key: 'Ctrl+R', label: 'retry' }]
        : [
            { key: '↑/↓', label: 'Navigate' },
            { key: 'Enter', label: 'discover' }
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
        title="Model"
        width={width}
      >
        <InfoRow color={t.ds.secondary}>step 1/2 · provider · Enter to continue</InfoRow>
        <InfoRow color={t.color.muted}>Current: {currentModel || '(unknown)'}</InfoRow>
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
            const rowColor = selected
              ? t.color.accent
              : row.discovery?.status === 'partial'
                ? t.color.warn
                : row.discovery?.status === 'error'
                  ? t.color.error
                  : t.color.text

            return (
              <box
                flexShrink={0}
                height={1}
                key={row.id}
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
                  {row.item.is_current ? <span fg={t.color.ok}>{' ✔'}</span> : null}
                  <span fg={selected ? t.ds.secondary : t.color.muted}>{` · ${row.suffix}`}</span>
                </text>
              </box>
            )
          })
        )}

        {offset + visible < rows.length ? (
          <InfoRow color={t.color.muted}>{`↓ ${rows.length - offset - visible} more`}</InfoRow>
        ) : null}
        <InfoRow color={t.color.muted}>
          {allowPersistGlobal
            ? `persist: ${persistGlobal ? 'global' : 'live runtime'} · Ctrl+G set as default`
            : 'scope: live runtime'}
        </InfoRow>
      </ModalShell>
    )
  }

  // Mockup 09's grouped model pane: family captions interleaved with rows,
  // derived from IDs only — no invented context windows or pricing badges.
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
              { key: '', label: 'limits set locally' }
            ]
          : [
              { key: 'Enter', label: 'switch' },
              { key: 'Ctrl+E', label: 'edit limits' },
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
      title="Model"
      titleDetail={providerName}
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
          const isCurrent = Boolean(model) && model === currentModel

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
        {allowPersistGlobal
          ? `persist: ${persistGlobal ? 'global' : 'live runtime'} · Ctrl+G set as default`
          : 'scope: live runtime'}
      </InfoRow>
    </ModalShell>
  )
}
