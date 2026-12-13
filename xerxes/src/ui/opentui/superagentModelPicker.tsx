// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { MachinesState, SupervisorConfigState } from '../../client/hubStore.js'
import type { MachineView, WorkspaceView } from '../../client/hubTypes.js'
import { GLYPH } from '../domain/nocturne.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { compactPreview } from '../lib/text.js'
import { detectLocalMachineId, loadSuperagentConfig, loadSuperagentModelOptions, saveSuperagentConfig, setSuperagentNotice, type SuperagentPickerMode } from '../superagent/superagentSession.js'
import type { Theme } from '../theme.js'
import { KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { applyTextEditKey, clampIndex, consumeKey, SelectableRow, stepIndex } from './overlayKit.js'
import { windowItems } from './overlayLayout.js'
import { Box, Span, Text } from './primitives.js'

export interface SuperagentModelPickerProps {
  readonly config: SupervisorConfigState; readonly initialFilter?: string; readonly localMachineId?: string
  readonly machines: MachinesState; readonly mode: SuperagentPickerMode; readonly onClose: () => void
  readonly onSwitchMode?: (mode: SuperagentPickerMode) => void; readonly preferLocalMachine?: boolean
  readonly t: Theme; readonly workspaces?: Readonly<Record<string, WorkspaceView>>
}

const TWO_PANE_MIN_WIDTH = 80, MAX_VISIBLE_ROWS = 8
const LOCAL_EFFORTS = [
  { effort: 'low', label: 'low', description: 'Fast, light reasoning' },
  { effort: 'medium', label: 'medium', description: 'Balanced reasoning' },
  { effort: 'high', label: 'high', description: 'Deep reasoning' },
  { effort: 'xhigh', label: 'xhigh', description: 'Maximum reasoning effort' }
] as const
const isLocalShortcut = (value: string) => { const l = value.trim().toLowerCase(); return l === 'local' || l === 'this' }

function rankMachines(list: readonly MachineView[], opts: { readonly localMachineId?: string; readonly savedMachineId?: string }): MachineView[] {
  const score = (m: MachineView) => opts.localMachineId && m.id === opts.localMachineId ? 0 : opts.savedMachineId && m.id === opts.savedMachineId ? 1 : m.modelsSupported && m.health === 'online' ? 2 : m.modelsSupported ? 3 : 4
  return [...list].sort((a, b) => score(a) - score(b))
}

export function resolveInitialPickerMachine(opts: {
  readonly config: SupervisorConfigState; readonly initialFilter: string; readonly localMachineId?: string
  readonly preferLocalMachine: boolean; readonly sortedMachines: readonly MachineView[]
}): { readonly machineId: string; readonly useSavedProfile: boolean } {
  const { config, initialFilter, localMachineId, preferLocalMachine, sortedMachines } = opts
  const localMachine = localMachineId ? sortedMachines.find(m => m.id === localMachineId) : undefined
  const localReady = Boolean(localMachine && localMachine.health === 'online' && localMachine.modelsSupported)
  const savedId = config.config?.machineId
  const savedOffline = Boolean(savedId && sortedMachines.find(m => m.id === savedId)?.health !== 'online')
  const fallbackLocal = !config.config || config.status !== 'configured' || savedOffline || preferLocalMachine
  if (localMachine && (isLocalShortcut(initialFilter) || (fallbackLocal && localReady))) {
    return { machineId: localMachine.id, useSavedProfile: Boolean(savedId && savedId === localMachine.id) }
  }
  if (savedId) return { machineId: savedId, useSavedProfile: true }
  return { machineId: sortedMachines.find(m => m.modelsSupported && m.health === 'online')?.id ?? sortedMachines[0]?.id ?? '', useSavedProfile: false }
}

const machineChipLabel = (m: MachineView, localId?: string) =>
  `${compactPreview(m.label || m.id, 22)}${localId ? (m.id === localId ? ' (this machine)' : ' (remote)') : ''}${m.health !== 'online' ? ' (offline)' : ''}`

export function SuperagentModelPicker(props: SuperagentModelPickerProps) {
  const { config, initialFilter = '', localMachineId: suppliedLocalId, machines, mode, onClose, onSwitchMode, preferLocalMachine = false, t, workspaces } = props
  const { width } = useTerminalDimensions()
  const twoPane = width >= TWO_PANE_MIN_WIDTH
  const detectedLocalId = useMemo(() => suppliedLocalId ?? detectLocalMachineId(machines.list, workspaces ?? {}), [machines.list, suppliedLocalId, workspaces])
  const sortedMachines = useMemo(() => rankMachines(machines.list, {
    ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}),
    ...(config.config?.machineId ? { savedMachineId: config.config.machineId } : {})
  }), [config.config?.machineId, detectedLocalId, machines.list])
  const initRes = resolveInitialPickerMachine({ config, initialFilter, ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}), preferLocalMachine, sortedMachines })
  const initFilter = isLocalShortcut(initialFilter) ? '' : initialFilter

  const [machineId, setMachineId] = useState(initRes.machineId)
  const [profileName, setProfileName] = useState(initRes.useSavedProfile ? (config.config?.profile ?? '') : '')
  const [focusCol, setFocusCol] = useState<'profile' | 'model'>(initFilter ? 'model' : 'profile')
  const [profileIdx, setProfileIdx] = useState(0)
  const [modelIdx, setModelIdx] = useState(0)
  const [effortIdx, setEffortIdx] = useState(0)
  const [filter, setFilter] = useState(initFilter)
  const [saving, setSaving] = useState(false)
  const userPickedMachineRef = useRef(false)
  const requestedKeyRef = useRef('')

  useEffect(() => { void loadSuperagentConfig() }, [])
  useEffect(() => {
    if (userPickedMachineRef.current) return
    const next = resolveInitialPickerMachine({ config, initialFilter, ...(detectedLocalId ? { localMachineId: detectedLocalId } : {}), preferLocalMachine, sortedMachines })
    if (next.machineId && next.machineId !== machineId) {
      setMachineId(next.machineId); setProfileName(next.useSavedProfile ? (config.config?.profile ?? '') : '')
      setProfileIdx(0); setModelIdx(0); requestedKeyRef.current = ''
    }
  }, [config, detectedLocalId, initialFilter, machineId, preferLocalMachine, sortedMachines])

  const options = config.options.options
  const forMachine = options && options.machineId === machineId ? options : undefined
  const profiles = forMachine?.profiles ?? []
  useEffect(() => { if (!profileName && (forMachine?.profile || profiles[0]?.name)) setProfileName(forMachine?.profile ?? profiles[0]!.name) }, [forMachine?.profile, profileName, profiles])
  useEffect(() => { const i = profiles.findIndex(p => p.name === profileName); if (i >= 0) setProfileIdx(i) }, [profileName, profiles])
  useEffect(() => {
    if (!machineId) return
    const targetModel = mode === 'effort' ? config.config?.model : undefined
    const key = `${mode}|${machineId}|${profileName}|${targetModel ?? ''}`
    if (requestedKeyRef.current === key) return
    requestedKeyRef.current = key
    void loadSuperagentModelOptions({ machineId, ...(profileName ? { profile: profileName } : {}), ...(targetModel ? { model: targetModel } : {}) })
  }, [config.config?.model, machineId, mode, profileName])

  const rawModels = forMachine && (!profileName || forMachine.profile === profileName) ? forMachine.models : []
  const filteredModels = useMemo(() => { const q = filter.trim(); return q ? fuzzyRank(rawModels, q, i => `${i.id} ${i.label}`).map(h => h.item) : rawModels }, [filter, rawModels])
  useEffect(() => { setModelIdx(i => clampIndex(i, filteredModels.length)) }, [filteredModels.length])

  const effortChoices = useMemo(() => {
    const raw = forMachine?.efforts?.length ? forMachine.efforts : config.config?.machineId === 'local' ? LOCAL_EFFORTS : []
    return [{ value: '', label: forMachine?.defaultEffort ? `Default (${forMachine.defaultEffort})` : 'Default', description: 'Use the provider default thinking effort' }, ...raw.map(i => ({ value: i.effort, label: i.label || i.effort, description: i.description ?? '' }))]
  }, [config.config?.machineId, forMachine?.defaultEffort, forMachine?.efforts])
  useEffect(() => { if (mode === 'effort') { const i = effortChoices.findIndex(c => c.value === (config.config?.effort ?? '')); if (i >= 0) setEffortIdx(i) } }, [config.config?.effort, effortChoices, mode])

  const selectMachine = (nextId: string) => {
    if (!nextId || nextId === machineId) return
    userPickedMachineRef.current = true
    setMachineId(nextId); setProfileName(''); setProfileIdx(0); setModelIdx(0); setFilter(''); setFocusCol('profile'); requestedKeyRef.current = ''
  }
  const selectProfileAt = (idx: number) => {
    const clamped = clampIndex(idx, profiles.length)
    setProfileIdx(clamped)
    const chosen = profiles[clamped]
    if (chosen && chosen.name !== profileName) { setProfileName(chosen.name); setModelIdx(0) }
  }
  const commitModel = async (chosenModelId: string) => {
    if (!config.canEdit || !machineId || !profileName || !chosenModelId || saving) return
    setSaving(true)
    const same = config.config?.machineId === machineId && config.config?.profile === profileName && config.config?.model === chosenModelId
    const ok = await saveSuperagentConfig({ machineId, profile: profileName, model: chosenModelId, effort: same ? (config.config?.effort ?? null) : null })
    setSaving(false)
    if (ok) {
      const target = sortedMachines.find(m => m.id === machineId)
      setSuperagentNotice(`XERXES model set to ${chosenModelId} (${profileName}${target ? ` @${target.label}` : ''}).`); onClose()
    }
  }
  const commitEffort = async (nextEffort: string) => {
    const saved = config.config
    if (!config.canEdit || !saved || saving) return
    setSaving(true)
    const ok = await saveSuperagentConfig({ machineId: saved.machineId, profile: saved.profile, model: saved.model, effort: nextEffort || null })
    setSaving(false)
    if (ok) { setSuperagentNotice(`XERXES thinking effort set to ${nextEffort || 'default'}.`); onClose() }
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name.toLowerCase(), seq = event.sequence ?? ''
    consumeKey(event)
    if (key === 'escape') {
      if (mode === 'model' && filter) { setFilter(''); setModelIdx(0); return }
      if (mode === 'model' && !twoPane && focusCol === 'model') { setFocusCol('profile'); return }
      onClose(); return
    }
    if (mode === 'effort') {
      if (key === 'up' || seq === 'k') setEffortIdx(i => clampIndex(i - 1, effortChoices.length))
      else if (key === 'down' || seq === 'j') setEffortIdx(i => clampIndex(i + 1, effortChoices.length))
      else if (isAcceptKey(event) && effortChoices[effortIdx]) void commitEffort(effortChoices[effortIdx]!.value)
      return
    }
    if (key === 'tab') {
      if (sortedMachines.length > 1) {
        const next = sortedMachines[stepIndex(Math.max(0, sortedMachines.findIndex(m => m.id === machineId)), event.shift ? -1 : 1, sortedMachines.length, true)]
        if (next) selectMachine(next.id)
      } else setFocusCol(c => (c === 'profile' ? 'model' : 'profile'))
      return
    }
    if (event.ctrl && key === 'e' && config.config && onSwitchMode) { onSwitchMode('effort'); return }
    if (key === 'right' && focusCol === 'profile') { setFocusCol('model'); return }
    if (key === 'left' && focusCol === 'model' && !filter) { setFocusCol('profile'); return }
    if (key === 'up' || key === 'down' || isPageUpKey(event) || isPageDownKey(event)) {
      const delta = key === 'up' ? -1 : key === 'down' ? 1 : isPageUpKey(event) ? -MAX_VISIBLE_ROWS : MAX_VISIBLE_ROWS
      if (focusCol === 'profile') selectProfileAt(profileIdx + delta); else setModelIdx(i => clampIndex(i + delta, filteredModels.length))
      return
    }
    if (isAcceptKey(event)) {
      if (focusCol === 'profile') { if (profiles[profileIdx]) { selectProfileAt(profileIdx); setFocusCol('model') } }
      else if (filteredModels[modelIdx]) void commitModel(filteredModels[modelIdx]!.id)
      return
    }
    const edited = applyTextEditKey(filter, event)
    if (edited !== null) { if (!(event.ctrl && key === 'u')) setFocusCol('model'); setFilter(edited); setModelIdx(0) }
  })

  const loading = machines.phase === 'loading' || config.options.phase === 'loading'
  const activeMachine = sortedMachines.find(m => m.id === machineId), contentWidth = Math.max(24, width - 6)

  if (mode === 'effort') {
    const saved = config.config
    return (
      <Box borderColor={t.ds.divider} borderSides={['top']} flexDirection="column" flexShrink={0} marginTop={1} paddingTop={1} width="100%">
        <Text wrap="truncate-end"><Span bold color={t.ds.strong}>{'XERXES Thinking Effort'}</Span>{saved ? <Span color={t.ds.secondary}>{`  · ${saved.model} (${saved.profile})`}</Span> : null}</Text>
        {!config.canEdit ? <Text color={t.ds.meta} wrap="wrap">{'Only the Hub owner can change XERXES effort.'}</Text> : null}
        {!saved ? <Text color={t.color.warn} wrap="wrap">{'Choose XERXES’s model first with /model.'}</Text>
          : loading && effortChoices.length <= 1 ? <Text color={t.ds.meta}>{'Loading effort levels…'}</Text>
          : effortChoices.map((c, idx) => {
              const active = (saved.effort ?? '') === c.value
              return <SelectableRow {...(c.description ? { detail: `  · ${c.description}` } : {})} key={c.value || 'default'} label={c.label} onClick={() => { setEffortIdx(idx); void commitEffort(c.value) }} padX={0} prefix={<Span color={active ? t.color.ok : t.ds.meta}>{active ? `${GLYPH.state} ` : '○ '}</Span>} selected={idx === effortIdx} t={t} />
            })}
        {config.saveError ? <Text color={t.color.error} wrap="wrap">{config.saveError}</Text> : null}
        <KeyboardFooter hints={[{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: saving ? 'saving…' : 'save' }, { key: 'Esc', label: 'back to chat' }]} padX={0} t={t} width={contentWidth} />
      </Box>
    )
  }

  const visibleMachines = windowItems(sortedMachines, Math.max(0, sortedMachines.findIndex(m => m.id === machineId)), width >= 130 ? 4 : width >= 96 ? 3 : 2).items
  const hiddenMachines = Math.max(0, sortedMachines.length - visibleMachines.length)
  const profileWin = windowItems(profiles, profileIdx, MAX_VISIBLE_ROWS), modelWin = windowItems(filteredModels, modelIdx, MAX_VISIBLE_ROWS)
  const hints: KeyboardHint[] = [
    ...(sortedMachines.length > 1 ? [{ key: 'Tab/⇧Tab', label: 'machine' }] : []),
    { key: '←/→', label: 'pane' }, { key: '↑/↓', label: 'navigate' },
    { key: 'Enter', label: saving ? 'saving…' : focusCol === 'profile' ? 'models' : 'save' },
    ...(config.config && onSwitchMode ? [{ key: 'Ctrl+E', label: 'effort' }] : []),
    { key: 'Esc', label: filter ? 'clear' : 'back to chat' }
  ]
  const locality = activeMachine && detectedLocalId ? (activeMachine.id === detectedLocalId ? ' (this machine)' : ' (remote)') : ''
  const renderProfiles = (wide: boolean) => profileWin.items.map((item, i) => {
    const abs = profileWin.offset + i, isCur = config.config?.machineId === machineId && config.config?.profile === item.name
    return <SelectableRow key={item.name} label={wide ? compactPreview(item.label || item.name, 22) : (item.label || item.name)} {...(wide ? { onClick: () => { selectProfileAt(abs); setFocusCol('model') }, prefix: <Span color={isCur ? t.color.ok : t.ds.meta}>{isCur ? `${GLYPH.state} ` : '○ '}</Span> } : {})} padX={0} selected={abs === profileIdx} t={t} />
  })
  const renderModels = (wide: boolean) => modelWin.items.map((item, i) => {
    const abs = modelWin.offset + i, isAct = config.config?.machineId === machineId && config.config?.profile === profileName && config.config?.model === item.id
    return <SelectableRow key={item.id} label={wide && item.label && item.label !== item.id ? `${item.label} · ${item.id}` : (item.label || item.id)} {...(wide ? { onClick: () => { setFocusCol('model'); setModelIdx(abs); void commitModel(item.id) } } : {})} padX={0} prefix={<Span color={isAct ? t.color.ok : t.ds.meta}>{isAct ? `${GLYPH.state} ` : '  '}</Span>} selected={(!wide || focusCol === 'model') && abs === modelIdx} {...(wide && isAct ? { suffix: <Span color={t.color.ok}>{' active'}</Span> } : {})} t={t} />
  })

  return (
    <Box borderColor={t.ds.divider} borderSides={['top']} flexDirection="column" flexShrink={0} marginTop={1} paddingTop={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Text wrap="truncate-end"><Span bold color={t.ds.strong}>{'XERXES Model'}</Span>{activeMachine ? <Span color={t.ds.secondary}>{`  · ${activeMachine.label}${locality}`}</Span> : null}</Text>
        <Text color={filter ? t.color.accent : t.ds.meta} wrap="truncate-end">{filter ? `> ${filter}▎` : 'type to filter models'}</Text>
      </Box>
      {sortedMachines.length > 1 ? (
        <Box flexDirection="row" flexShrink={0} gap={2} width="100%">
          <Text color={t.ds.caption} wrap="truncate-end">{'Machine:'}</Text>
          {visibleMachines.map(m => {
            const sel = m.id === machineId, online = m.health === 'online'
            return <Box flexShrink={0} key={m.id} onMouseDown={() => selectMachine(m.id)}><Text wrap="truncate-end"><Span bold={sel} color={sel ? t.color.accent : online ? t.color.ok : t.ds.meta}>{sel ? `${GLYPH.state} ` : '○ '}</Span><Span bold={sel} color={sel ? t.ds.strong : online ? t.ds.secondary : t.ds.meta}>{machineChipLabel(m, detectedLocalId)}</Span></Text></Box>
          })}
          {hiddenMachines > 0 ? <Text color={t.ds.meta} wrap="truncate-end">{`+${hiddenMachines} more (Tab)`}</Text> : null}
        </Box>
      ) : null}
      {!config.canEdit ? <Text color={t.ds.meta} wrap="wrap">{'Only the Hub owner can change XERXES’s model. Showing current options.'}</Text> : null}
      {[machines.error, config.options.error, config.saveError].filter(Boolean).map((err, i) => <Text color={t.color.error} key={i} wrap="wrap">{err}</Text>)}
      {machines.phase === 'ready' && !sortedMachines.length ? <Text color={t.color.warn} wrap="wrap">{'No machine is linked to this Hub yet. Link a machine with a running Xerxes daemon first.'}</Text> : twoPane ? (
        <Box flexDirection="row" flexShrink={0} marginTop={1} width="100%">
          <Box flexDirection="column" flexShrink={0} paddingRight={2} width={30}>
            <Text wrap="truncate-end"><Span color={t.ds.caption}>{'STEP 1 '}</Span><Span color={focusCol === 'profile' ? t.color.accent : t.ds.secondary}>{'profile'}</Span><Span color={t.ds.caption}>{` · ${profiles.length}`}</Span></Text>
            {loading && !profiles.length ? <Text color={t.ds.meta}>{'Loading profiles…'}</Text> : !profiles.length ? <Text color={t.ds.meta}>{'No provider profiles'}</Text> : renderProfiles(true)}
          </Box>
          <Box borderColor={t.ds.divider} borderSides={['left']} flexDirection="column" flexGrow={1} flexShrink={1} minWidth={0} paddingLeft={2}>
            <Text wrap="truncate-end"><Span color={t.ds.caption}>{'STEP 2 '}</Span><Span color={focusCol === 'model' ? t.color.accent : t.ds.secondary}>{'model'}</Span><Span color={t.ds.caption}>{` · ${filteredModels.length}`}</Span></Text>
            {loading && !filteredModels.length ? <Text color={t.ds.meta}>{'Loading models…'}</Text> : !filteredModels.length ? <Text color={t.ds.meta}>{filter.trim() ? `No models match "${filter.trim()}"` : 'This profile lists no models.'}</Text> : renderModels(true)}
          </Box>
        </Box>
      ) : (
        <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
          <Text color={t.ds.secondary} wrap="truncate-end">{focusCol === 'profile' ? `Step 1/2 · Profile (${profiles.length})` : `Step 2/2 · Model (${filteredModels.length}) · ${profileName}`}</Text>
          {focusCol === 'profile' ? renderProfiles(false) : renderModels(false)}
        </Box>
      )}
      <KeyboardFooter hints={hints} padX={0} t={t} width={contentWidth} />
    </Box>
  )
}
