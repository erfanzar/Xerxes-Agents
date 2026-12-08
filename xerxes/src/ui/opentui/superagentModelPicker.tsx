// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { MachinesState, SupervisorConfigState } from '../../client/hubStore.js'
import type { MachineView, WorkspaceView } from '../../client/hubTypes.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { compactPreview } from '../lib/text.js'
import {
  detectLocalMachineId,
  loadSuperagentConfig,
  loadSuperagentModelOptions,
  saveSuperagentConfig,
  setSuperagentNotice,
  type SuperagentPickerMode
} from '../superagent/superagentSession.js'
import type { Theme } from '../theme.js'

import { GLYPH } from '../domain/nocturne.js'
import { KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { windowItems } from './overlayLayout.js'
import { Box, Span, Text } from './primitives.js'

export interface SuperagentModelPickerProps {
  readonly config: SupervisorConfigState
  readonly initialFilter?: string
  readonly localMachineId?: string
  readonly machines: MachinesState
  readonly mode: SuperagentPickerMode
  readonly onClose: () => void
  readonly onSwitchMode?: (mode: SuperagentPickerMode) => void
  readonly preferLocalMachine?: boolean
  readonly t: Theme
  readonly workspaces?: Readonly<Record<string, WorkspaceView>>
}

const TWO_PANE_MIN_WIDTH = 80
const MAX_VISIBLE_ROWS = 8

function rankMachines(
  list: readonly MachineView[],
  opts: { readonly localMachineId?: string; readonly savedMachineId?: string }
): MachineView[] {
  return [...list].sort((a, b) => {
    const score = (m: MachineView): number => {
      if (opts.localMachineId && m.id === opts.localMachineId) return 0
      if (opts.savedMachineId && m.id === opts.savedMachineId) return 1
      if (m.modelsSupported && m.health === 'online') return 2
      if (m.modelsSupported) return 3
      return 4
    }
    return score(a) - score(b)
  })
}

function isLocalShortcutFilter(value: string): boolean {
  const lower = value.trim().toLowerCase()
  return lower === 'local' || lower === 'this'
}

export function resolveInitialPickerMachine(opts: {
  readonly config: SupervisorConfigState
  readonly initialFilter: string
  readonly localMachineId?: string
  readonly preferLocalMachine: boolean
  readonly sortedMachines: readonly MachineView[]
}): { readonly machineId: string; readonly useSavedProfile: boolean } {
  const { config, initialFilter, localMachineId, preferLocalMachine, sortedMachines } = opts
  const wantsLocal = isLocalShortcutFilter(initialFilter)
  const localMachine = localMachineId ? sortedMachines.find(m => m.id === localMachineId) : undefined
  const localReady = Boolean(localMachine && localMachine.health === 'online' && localMachine.modelsSupported)
  const savedId = config.config?.machineId
  const savedMachine = savedId ? sortedMachines.find(m => m.id === savedId) : undefined
  const savedOffline = Boolean(savedMachine && savedMachine.health !== 'online')
  const shouldFallbackLocal =
    !config.config ||
    config.status !== 'configured' ||
    savedOffline ||
    preferLocalMachine

  if (wantsLocal && localMachine) {
    return {
      machineId: localMachine.id,
      useSavedProfile: Boolean(savedId && savedId === localMachine.id)
    }
  }
  if (shouldFallbackLocal && localReady && localMachine) {
    return {
      machineId: localMachine.id,
      useSavedProfile: Boolean(savedId && savedId === localMachine.id)
    }
  }
  if (savedId) {
    return { machineId: savedId, useSavedProfile: true }
  }
  const fallback =
    sortedMachines.find(m => m.modelsSupported && m.health === 'online')?.id ??
    sortedMachines[0]?.id ??
    ''
  return { machineId: fallback, useSavedProfile: false }
}

function machineChipLabel(machine: MachineView, localMachineId: string | undefined): string {
  const base = compactPreview(machine.label || machine.id, 22)
  const offlineSuffix = machine.health !== 'online' ? ' (offline)' : ''
  if (!localMachineId) return `${base}${offlineSuffix}`
  return machine.id === localMachineId
    ? `${base} (this machine)${offlineSuffix}`
    : `${base} (remote)${offlineSuffix}`
}

export function SuperagentModelPicker({
  config,
  initialFilter = '',
  localMachineId: suppliedLocalMachineId,
  machines,
  mode,
  onClose,
  onSwitchMode,
  preferLocalMachine = false,
  t,
  workspaces
}: SuperagentModelPickerProps) {
  const { width } = useTerminalDimensions()
  const twoPane = width >= TWO_PANE_MIN_WIDTH
  const detectedLocalId = useMemo(
    () => suppliedLocalMachineId ?? detectLocalMachineId(machines.list, workspaces ?? {}),
    [machines.list, suppliedLocalMachineId, workspaces]
  )
  const sortedMachines = useMemo(
    () =>
      rankMachines(machines.list, {
        ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}),
        ...(config.config?.machineId ? { savedMachineId: config.config.machineId } : {})
      }),
    [config.config?.machineId, detectedLocalId, machines.list]
  )

  const initialResolution = resolveInitialPickerMachine({
    config,
    initialFilter,
    ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}),
    preferLocalMachine,
    sortedMachines
  })
  const effectiveInitialFilter = isLocalShortcutFilter(initialFilter) ? '' : initialFilter

  const [machineId, setMachineId] = useState(initialResolution.machineId)
  const [profileName, setProfileName] = useState(
    initialResolution.useSavedProfile ? (config.config?.profile ?? '') : ''
  )
  const [focusCol, setFocusCol] = useState<'profile' | 'model'>(effectiveInitialFilter ? 'model' : 'profile')
  const [profileIdx, setProfileIdx] = useState(0)
  const [modelIdx, setModelIdx] = useState(0)
  const [effortIdx, setEffortIdx] = useState(0)
  const [filter, setFilter] = useState(effectiveInitialFilter)
  const [saving, setSaving] = useState(false)
  const userPickedMachineRef = useRef(false)
  const requestedKeyRef = useRef('')

  useEffect(() => {
    void loadSuperagentConfig()
  }, [])

  // Once machines finish loading, apply smart initial selection unless the user manually picked a machine.
  useEffect(() => {
    if (userPickedMachineRef.current) return
    const next = resolveInitialPickerMachine({
      config,
      initialFilter,
      ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}),
      preferLocalMachine,
      sortedMachines
    })
    if (next.machineId && next.machineId !== machineId) {
      setMachineId(next.machineId)
      setProfileName(next.useSavedProfile ? (config.config?.profile ?? '') : '')
      setProfileIdx(0)
      setModelIdx(0)
      requestedKeyRef.current = ''
    }
  }, [config, detectedLocalId, initialFilter, machineId, preferLocalMachine, sortedMachines])

  const options = config.options.options
  const forMachine = options !== undefined && options.machineId === machineId ? options : undefined
  const profiles = forMachine?.profiles ?? []

  // Auto-pick profile once machine options arrive.
  useEffect(() => {
    if (!profileName && forMachine?.profile) {
      setProfileName(forMachine.profile)
    } else if (!profileName && profiles[0]?.name) {
      setProfileName(profiles[0].name)
    }
  }, [forMachine?.profile, profileName, profiles])

  // Keep profileIdx synced to active profileName.
  useEffect(() => {
    const idx = profiles.findIndex(p => p.name === profileName)
    if (idx >= 0) setProfileIdx(idx)
  }, [profileName, profiles])

  // Request options whenever machine, profile, or effort-mode target changes.
  useEffect(() => {
    if (!machineId) return
    const targetModel = mode === 'effort' ? config.config?.model : undefined
    const key = `${mode}|${machineId}|${profileName}|${targetModel ?? ''}`
    if (requestedKeyRef.current === key) return
    requestedKeyRef.current = key
    void loadSuperagentModelOptions({
      machineId,
      ...(profileName ? { profile: profileName } : {}),
      ...(targetModel ? { model: targetModel } : {})
    })
  }, [config.config?.model, machineId, mode, profileName])

  const forProfile =
    forMachine !== undefined && (!profileName || forMachine.profile === profileName)
      ? forMachine
      : undefined
  const rawModels = forProfile?.models ?? []
  const filteredModels = useMemo(() => {
    const query = filter.trim()
    if (!query) return rawModels
    return fuzzyRank(rawModels, query, item => `${item.id} ${item.label}`).map(hit => hit.item)
  }, [filter, rawModels])

  useEffect(() => {
    setModelIdx(idx => Math.max(0, Math.min(idx, Math.max(0, filteredModels.length - 1))))
  }, [filteredModels.length])

  const effortChoices = useMemo(() => {
    const defaultLabel = forMachine?.defaultEffort
      ? `Default (${forMachine.defaultEffort})`
      : 'Default'
    const rawEfforts =
      forMachine?.efforts && forMachine.efforts.length > 0
        ? forMachine.efforts
        : config.config?.machineId === 'local'
          ? [
              { effort: 'low', label: 'low', description: 'Fast, light reasoning' },
              { effort: 'medium', label: 'medium', description: 'Balanced reasoning' },
              { effort: 'high', label: 'high', description: 'Deep reasoning' },
              { effort: 'xhigh', label: 'xhigh', description: 'Maximum reasoning effort' }
            ]
          : []
    return [
      { value: '', label: defaultLabel, description: 'Use the provider default thinking effort' },
      ...rawEfforts.map(item => ({
        value: item.effort,
        label: item.label || item.effort,
        description: item.description ?? ''
      }))
    ]
  }, [config.config?.machineId, forMachine?.defaultEffort, forMachine?.efforts])

  useEffect(() => {
    if (mode !== 'effort') return
    const current = config.config?.effort ?? ''
    const idx = effortChoices.findIndex(choice => choice.value === current)
    if (idx >= 0) setEffortIdx(idx)
  }, [config.config?.effort, effortChoices, mode])

  const selectMachine = (nextMachineId: string) => {
    if (!nextMachineId || nextMachineId === machineId) return
    userPickedMachineRef.current = true
    setMachineId(nextMachineId)
    setProfileName('')
    setProfileIdx(0)
    setModelIdx(0)
    setFilter('')
    setFocusCol('profile')
    requestedKeyRef.current = ''
  }

  const cycleMachine = (delta: number) => {
    if (sortedMachines.length <= 1) return
    const currentIdx = Math.max(0, sortedMachines.findIndex(m => m.id === machineId))
    const next = sortedMachines[(currentIdx + delta + sortedMachines.length) % sortedMachines.length]
    if (next) selectMachine(next.id)
  }

  const selectProfileAt = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(profiles.length - 1, nextIdx))
    setProfileIdx(clamped)
    const chosen = profiles[clamped]
    if (chosen && chosen.name !== profileName) {
      setProfileName(chosen.name)
      setModelIdx(0)
    }
  }

  const commitModel = async (chosenModelId: string) => {
    if (!config.canEdit || !machineId || !profileName || !chosenModelId || saving) return
    setSaving(true)
    const sameChoice =
      config.config?.machineId === machineId &&
      config.config?.profile === profileName &&
      config.config?.model === chosenModelId
    const nextEffort = sameChoice ? (config.config?.effort ?? null) : null
    const ok = await saveSuperagentConfig({
      machineId,
      profile: profileName,
      model: chosenModelId,
      effort: nextEffort
    })
    setSaving(false)
    if (ok) {
      const targetMachine = sortedMachines.find(m => m.id === machineId)
      const where = targetMachine ? ` @${targetMachine.label}` : ''
      setSuperagentNotice(`XERXES model set to ${chosenModelId} (${profileName}${where}).`)
      onClose()
    }
  }

  const commitEffort = async (nextEffort: string) => {
    const saved = config.config
    if (!config.canEdit || !saved || saving) return
    setSaving(true)
    const ok = await saveSuperagentConfig({
      machineId: saved.machineId,
      profile: saved.profile,
      model: saved.model,
      effort: nextEffort === '' ? null : nextEffort
    })
    setSaving(false)
    if (ok) {
      setSuperagentNotice(`XERXES thinking effort set to ${nextEffort || 'default'}.`)
      onClose()
    }
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name.toLowerCase()
    const seq = event.sequence ?? ''
    event.preventDefault()
    event.stopPropagation()

    if (key === 'escape') {
      if (mode === 'model' && filter) {
        setFilter('')
        setModelIdx(0)
        return
      }
      if (mode === 'model' && !twoPane && focusCol === 'model') {
        setFocusCol('profile')
        return
      }
      onClose()
      return
    }

    if (mode === 'effort') {
      if (key === 'up' || seq === 'k') {
        setEffortIdx(idx => Math.max(0, idx - 1))
        return
      }
      if (key === 'down' || seq === 'j') {
        setEffortIdx(idx => Math.min(effortChoices.length - 1, idx + 1))
        return
      }
      if (isAcceptKey(event)) {
        const chosen = effortChoices[effortIdx]
        if (chosen) void commitEffort(chosen.value)
      }
      return
    }

    // Model picker navigation: Tab / Shift+Tab cycles machines cleanly.
    if (key === 'tab') {
      if (sortedMachines.length > 1) {
        cycleMachine(event.shift ? -1 : 1)
      } else {
        setFocusCol(col => (col === 'profile' ? 'model' : 'profile'))
      }
      return
    }

    if (event.ctrl && key === 'e' && config.config && onSwitchMode) {
      onSwitchMode('effort')
      return
    }

    if (key === 'right' && focusCol === 'profile') {
      setFocusCol('model')
      return
    }
    if (key === 'left' && focusCol === 'model' && !filter) {
      setFocusCol('profile')
      return
    }

    if (key === 'up' || key === 'down' || isPageUpKey(event) || isPageDownKey(event)) {
      const delta =
        key === 'up' ? -1 : key === 'down' ? 1 : isPageUpKey(event) ? -MAX_VISIBLE_ROWS : MAX_VISIBLE_ROWS
      if (focusCol === 'profile') {
        selectProfileAt(profileIdx + delta)
      } else {
        setModelIdx(idx => Math.max(0, Math.min(Math.max(0, filteredModels.length - 1), idx + delta)))
      }
      return
    }

    if (isAcceptKey(event)) {
      if (focusCol === 'profile') {
        if (profiles[profileIdx]) {
          selectProfileAt(profileIdx)
          setFocusCol('model')
        }
        return
      }
      const chosen = filteredModels[modelIdx]
      if (chosen) {
        void commitModel(chosen.id)
      }
      return
    }

    if (key === 'backspace' || key === 'delete') {
      setFocusCol('model')
      setFilter(prev => prev.slice(0, -1))
      setModelIdx(0)
      return
    }

    if (event.ctrl && key === 'u') {
      setFilter('')
      setModelIdx(0)
      return
    }

    if (!event.ctrl && !event.meta && !event.super && seq.length === 1 && seq >= ' ') {
      setFocusCol('model')
      setFilter(prev => prev + seq)
      setModelIdx(0)
    }
  })

  const loading = machines.phase === 'loading' || config.options.phase === 'loading'
  const activeMachine = sortedMachines.find(m => m.id === machineId)
  const contentWidth = Math.max(24, width - 6)

  if (mode === 'effort') {
    const saved = config.config
    const hints: KeyboardHint[] = [
      { key: '↑/↓', label: 'select' },
      { key: 'Enter', label: saving ? 'saving…' : 'save' },
      { key: 'Esc', label: 'back to chat' }
    ]

    return (
      <Box
        borderColor={t.ds.divider}
        borderSides={['top']}
        flexDirection="column"
        flexShrink={0}
        marginTop={1}
        paddingTop={1}
        width="100%"
      >
        <Text wrap="truncate-end">
          <Span bold color={t.ds.strong}>{'XERXES Thinking Effort'}</Span>
          {saved ? <Span color={t.ds.secondary}>{`  · ${saved.model} (${saved.profile})`}</Span> : null}
        </Text>
        {!config.canEdit ? (
          <Text color={t.ds.meta} wrap="wrap">{'Only the Hub owner can change XERXES effort.'}</Text>
        ) : null}
        {!saved ? (
          <Text color={t.color.warn} wrap="wrap">{'Choose XERXES’s model first with /model.'}</Text>
        ) : loading && effortChoices.length <= 1 ? (
          <Text color={t.ds.meta}>{'Loading effort levels…'}</Text>
        ) : (
          effortChoices.map((choice, idx) => {
            const selected = idx === effortIdx
            const isActive = (saved.effort ?? '') === choice.value
            return (
              <Box
                flexShrink={0}
                key={choice.value || 'default'}
                onMouseDown={() => {
                  setEffortIdx(idx)
                  void commitEffort(choice.value)
                }}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                  <Span color={isActive ? t.color.ok : t.ds.meta}>{isActive ? `${GLYPH.state} ` : '○ '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{choice.label}</Span>
                  {choice.description ? <Span color={t.ds.meta}>{`  · ${choice.description}`}</Span> : null}
                </Text>
              </Box>
            )
          })
        )}
        {config.saveError ? <Text color={t.color.error} wrap="wrap">{config.saveError}</Text> : null}
        <KeyboardFooter hints={hints} padX={0} t={t} width={contentWidth} />
      </Box>
    )
  }

  // Fit visible machine chips into the horizontal strip while always keeping active + local visible.
  const activeMachineIdx = Math.max(0, sortedMachines.findIndex(m => m.id === machineId))
  const maxChips = width >= 130 ? 4 : width >= 96 ? 3 : 2
  const visibleMachines = windowItems(sortedMachines, activeMachineIdx, maxChips).items
  const hiddenMachinesCount = Math.max(0, sortedMachines.length - visibleMachines.length)

  const profileWindow = windowItems(profiles, profileIdx, MAX_VISIBLE_ROWS)
  const modelWindow = windowItems(filteredModels, modelIdx, MAX_VISIBLE_ROWS)
  const hints: KeyboardHint[] = [
    ...(sortedMachines.length > 1 ? [{ key: 'Tab/⇧Tab', label: 'machine' }] : []),
    { key: '←/→', label: 'pane' },
    { key: '↑/↓', label: 'navigate' },
    { key: 'Enter', label: saving ? 'saving…' : focusCol === 'profile' ? 'models' : 'save' },
    ...(config.config && onSwitchMode ? [{ key: 'Ctrl+E', label: 'effort' }] : []),
    { key: 'Esc', label: filter ? 'clear' : 'back to chat' }
  ]

  const activeLocality =
    activeMachine && detectedLocalId
      ? activeMachine.id === detectedLocalId
        ? ' (this machine)'
        : ' (remote)'
      : ''

  return (
    <Box
      borderColor={t.ds.divider}
      borderSides={['top']}
      flexDirection="column"
      flexShrink={0}
      marginTop={1}
      paddingTop={1}
      width="100%"
    >
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Text wrap="truncate-end">
          <Span bold color={t.ds.strong}>{'XERXES Model'}</Span>
          {activeMachine ? (
            <Span color={t.ds.secondary}>{`  · ${activeMachine.label}${activeLocality}`}</Span>
          ) : null}
        </Text>
        <Text color={filter ? t.color.accent : t.ds.meta} wrap="truncate-end">
          {filter ? `> ${filter}▎` : 'type to filter models'}
        </Text>
      </Box>

      {/* First-class visible horizontal machine bar when >1 machine is linked to the Hub. */}
      {sortedMachines.length > 1 ? (
        <Box flexDirection="row" flexShrink={0} gap={2} marginTop={0} width="100%">
          <Text color={t.ds.caption} wrap="truncate-end">{'Machine:'}</Text>
          {visibleMachines.map(machine => {
            const selected = machine.id === machineId
            const online = machine.health === 'online'
            const dotColor = selected ? t.color.accent : online ? t.color.ok : t.ds.meta
            return (
              <Box
                flexShrink={0}
                key={machine.id}
                onMouseDown={() => selectMachine(machine.id)}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={dotColor}>{selected ? `${GLYPH.state} ` : '○ '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : online ? t.ds.secondary : t.ds.meta}>
                    {machineChipLabel(machine, detectedLocalId)}
                  </Span>
                </Text>
              </Box>
            )
          })}
          {hiddenMachinesCount > 0 ? (
            <Text color={t.ds.meta} wrap="truncate-end">{`+${hiddenMachinesCount} more (Tab)`}</Text>
          ) : null}
        </Box>
      ) : null}

      {!config.canEdit ? (
        <Text color={t.ds.meta} wrap="wrap">{'Only the Hub owner can change XERXES’s model. Showing current options.'}</Text>
      ) : null}
      {machines.error ? <Text color={t.color.error} wrap="wrap">{machines.error}</Text> : null}
      {config.options.error ? <Text color={t.color.error} wrap="wrap">{config.options.error}</Text> : null}
      {config.saveError ? <Text color={t.color.error} wrap="wrap">{config.saveError}</Text> : null}

      {machines.phase === 'ready' && sortedMachines.length === 0 ? (
        <Text color={t.color.warn} wrap="wrap">
          {'No machine is linked to this Hub yet. Link a machine with a running Xerxes daemon first.'}
        </Text>
      ) : twoPane ? (
        <Box flexDirection="row" flexShrink={0} marginTop={1} width="100%">
          {/* Left rail: Provider profiles */}
          <Box flexDirection="column" flexShrink={0} paddingRight={2} width={30}>
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>{'STEP 1 '}</Span>
              <Span color={focusCol === 'profile' ? t.color.accent : t.ds.secondary}>{'profile'}</Span>
              <Span color={t.ds.caption}>{` · ${profiles.length}`}</Span>
            </Text>
            {loading && profiles.length === 0 ? (
              <Text color={t.ds.meta}>{'Loading profiles…'}</Text>
            ) : profiles.length === 0 ? (
              <Text color={t.ds.meta}>{'No provider profiles'}</Text>
            ) : (
              profileWindow.items.map((item, localIdx) => {
                const absIdx = profileWindow.offset + localIdx
                const selected = absIdx === profileIdx
                const isCurrent = config.config?.machineId === machineId && config.config?.profile === item.name
                return (
                  <Box
                    flexShrink={0}
                    key={item.name}
                    onMouseDown={() => {
                      selectProfileAt(absIdx)
                      setFocusCol('model')
                    }}
                  >
                    <Text wrap="truncate-end">
                      <Span bold={selected && focusCol === 'profile'} color={t.color.accent}>
                        {selected ? '> ' : '  '}
                      </Span>
                      <Span color={isCurrent ? t.color.ok : t.ds.meta}>{isCurrent ? `${GLYPH.state} ` : '○ '}</Span>
                      <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>
                        {compactPreview(item.label || item.name, 22)}
                      </Span>
                    </Text>
                  </Box>
                )
              })
            )}
          </Box>

          {/* Right pane: Models for selected profile */}
          <Box
            borderColor={t.ds.divider}
            borderSides={['left']}
            flexDirection="column"
            flexGrow={1}
            flexShrink={1}
            minWidth={0}
            paddingLeft={2}
          >
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>{'STEP 2 '}</Span>
              <Span color={focusCol === 'model' ? t.color.accent : t.ds.secondary}>{'model'}</Span>
              <Span color={t.ds.caption}>{` · ${filteredModels.length}`}</Span>
            </Text>
            {loading && filteredModels.length === 0 ? (
              <Text color={t.ds.meta}>{'Loading models…'}</Text>
            ) : filteredModels.length === 0 ? (
              <Text color={t.ds.meta}>
                {filter.trim() ? `No models match "${filter.trim()}"` : 'This profile lists no models.'}
              </Text>
            ) : (
              modelWindow.items.map((item, localIdx) => {
                const absIdx = modelWindow.offset + localIdx
                const selected = focusCol === 'model' && absIdx === modelIdx
                const isActive =
                  config.config?.machineId === machineId &&
                  config.config?.profile === profileName &&
                  config.config?.model === item.id
                const display = item.label && item.label !== item.id ? `${item.label} · ${item.id}` : item.id
                return (
                  <Box
                    flexShrink={0}
                    key={item.id}
                    onMouseDown={() => {
                      setFocusCol('model')
                      setModelIdx(absIdx)
                      void commitModel(item.id)
                    }}
                  >
                    <Text wrap="truncate-end">
                      <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                      <Span color={isActive ? t.color.ok : t.ds.meta}>{isActive ? `${GLYPH.state} ` : '  '}</Span>
                      <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{display}</Span>
                      {isActive ? <Span color={t.color.ok}>{' active'}</Span> : null}
                    </Text>
                  </Box>
                )
              })
            )}
          </Box>
        </Box>
      ) : (
        <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
          <Text color={t.ds.secondary} wrap="truncate-end">
            {focusCol === 'profile'
              ? `Step 1/2 · Profile (${profiles.length})`
              : `Step 2/2 · Model (${filteredModels.length}) · ${profileName}`}
          </Text>
          {focusCol === 'profile'
            ? profileWindow.items.map((item, localIdx) => {
                const absIdx = profileWindow.offset + localIdx
                const selected = absIdx === profileIdx
                return (
                  <Text key={item.name} wrap="truncate-end">
                    <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                    <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{item.label || item.name}</Span>
                  </Text>
                )
              })
            : modelWindow.items.map((item, localIdx) => {
                const absIdx = modelWindow.offset + localIdx
                const selected = absIdx === modelIdx
                const isActive =
                  config.config?.machineId === machineId &&
                  config.config?.profile === profileName &&
                  config.config?.model === item.id
                return (
                  <Text key={item.id} wrap="truncate-end">
                    <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                    <Span color={isActive ? t.color.ok : t.ds.meta}>{isActive ? `${GLYPH.state} ` : '  '}</Span>
                    <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{item.label || item.id}</Span>
                  </Text>
                )
              })}
        </Box>
      )}

      <KeyboardFooter hints={hints} padX={0} t={t} width={contentWidth} />
    </Box>
  )
}
