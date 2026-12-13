// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useKeyboard } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { isAcceptKey } from '../lib/keyHints.js'
import type { Theme } from '../theme.js'
import { DialogSection, FullScreenCanvasShell, SettingRow, type KeyboardHint } from './dialogChrome.js'
import { BorderedTextarea, StatusMessage, consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { Box, Text } from './primitives.js'
import { RoutingNoteEditor } from './routingNoteEditor.js'
import { useDiscardGuard } from './settingsFormLayout.js'
const TIERS = ['light', 'balanced', 'smart'] as const, KEYS = ['provider_profile', 'model', 'reasoning_effort'] as const
const LABELS = ['Provider profile', 'Model ID', 'Reasoning effort'] as const, PLACEHOLDERS = ['Provider profile (blank to inherit)…', 'Model ID…', 'Reasoning effort (blank to inherit)…'] as const
const HINTS: readonly KeyboardHint[] = [{ key: 'Tab', label: 'field/mode' }, { key: 'F2', label: 'default' }, { key: 'F4', label: 'disable' }, { key: 'F6', label: 'routing notes' }, { key: 'Enter', label: 'save' }, { key: 'Esc', label: 'close' }]
type Tier = { model: string; provider_profile: string; reasoning_effort: string }
type Response = { ok: boolean; revision: number; settings?: { default?: string; light?: string | Partial<Tier>; balanced?: string | Partial<Tier>; smart?: string | Partial<Tier> }; profiles?: { name: string; provider: string; model: string }[]; error?: string }
export function AgentSettingsOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway(), pending = useRef(false), alive = useAliveRef(), input = useRef<TextareaRenderable | null>(null), discard = useDiscardGuard()
  const [rows, setRows] = useState<Tier[]>(() => TIERS.map(() => ({ model: '', provider_profile: '', reasoning_effort: '' }))), [noteTarget, setNoteTarget] = useState<{ profile: string; model: string } | null>(null), [field, setField] = useState(0), [loaded, setLoaded] = useState<Response | null>(null)
  const [defaultMode, setDefaultMode] = useState('inherit'), [error, setError] = useState(''), [busy, setBusy] = useState(false), [efforts, setEfforts] = useState<string[]>([]), [optionsError, setOptionsError] = useState(''), [models, setModels] = useState<string[]>([]), [modelStatus, setModelStatus] = useState(''), [modelRefresh, setModelRefresh] = useState(0)
  const snapshot = JSON.stringify([defaultMode, rows.map(r => [r.model, r.provider_profile, r.reasoning_effort])]), baseline = useRef(snapshot)
  const row = Math.floor(field / 3), key = KEYS[field % 3]!, selected = rows[row]!, setCell = (val: string) => setRows(c => c.map((r, i) => i === row ? { ...r, [key]: val } : r))
  useEffect(() => {
    void gateway?.rpc<Response>('agent.settings.get', {}).then(res => {
      if (!alive.current) return; if (!res?.ok) throw new Error(res?.error || 'Could not load settings')
      const loadedRows = TIERS.map(tier => { const v = res.settings?.[tier]; return { provider_profile: '', reasoning_effort: '', model: '', ...(typeof v === 'string' ? { model: v } : v) } })
      baseline.current = JSON.stringify([res.settings?.default ?? 'inherit', loadedRows.map(r => [r.model, r.provider_profile, r.reasoning_effort])])
      setLoaded(res); setDefaultMode(res.settings?.default ?? 'inherit'); setRows(loadedRows)
    }).catch(e => { if (alive.current) setError(String(e)) })
  }, [gateway])
  useEffect(() => { input.current?.setText(rows[row]?.[key] ?? '') }, [field, loaded, noteTarget])
  useEffect(() => {
    let cancelled = false; setModels([]); setModelStatus(''); if (!loaded || !gateway || key !== 'model') return; setModelStatus('Loading models…')
    const p = selected.provider_profile.trim()
    void gateway.rpc<{ ok: boolean; models?: string[]; warning?: string; error?: string }>('fetch_models', p ? { profile_name: p } : {}).then(r => {
      if (cancelled) return; if (!r?.ok) throw new Error(r?.error || 'Could not load models')
      const avail = [...new Set(r.models ?? [])].filter(Boolean); setModels(avail); setModelStatus(r.warning || (avail.length ? `${avail.length} models · F5 refresh` : 'No models returned; enter a model ID.'))
    }).catch(e => { if (!cancelled) setModelStatus(`${String(e)} · F5 retry or enter a model ID`) })
    return () => { cancelled = true }
  }, [gateway, loaded, key, selected.provider_profile, modelRefresh])
  useEffect(() => {
    let cancelled = false; setEfforts([]); setOptionsError(''); if (!loaded || !gateway || key !== 'reasoning_effort') return
    void gateway.rpc<{ ok: boolean; reasoning_efforts?: string[]; error?: string }>('agent.settings.options', { provider_profile: selected.provider_profile.trim(), model: selected.model.trim() })
      .then(r => { if (cancelled) return; if (!r?.ok) throw new Error(r?.error || 'Could not load reasoning choices'); setEfforts(r.reasoning_efforts ?? []) }).catch(e => { if (!cancelled) setOptionsError(String(e)) })
    return () => { cancelled = true }
  }, [gateway, loaded, row, key, selected.provider_profile, selected.model])
  const choices = key === 'provider_profile' ? ['', ...(loaded?.profiles?.map(p => p.name) ?? [])] : key === 'reasoning_effort' ? ['', ...efforts] : models
  const save = () => {
    if (!loaded || !gateway || pending.current) return
    const settings: Record<string, unknown> = { default: defaultMode }
    for (let i = 0; i < TIERS.length; i++) {
      const v = rows[i]!; if (!v.model.trim()) { if (v.provider_profile.trim() || v.reasoning_effort.trim()) { setField(i * 3 + 1); setError(`Enter a model for ${TIERS[i]}`); return }; continue }
      settings[TIERS[i]!] = { model: v.model.trim(), ...(v.provider_profile.trim() ? { provider_profile: v.provider_profile.trim() } : {}), ...(v.reasoning_effort.trim() ? { reasoning_effort: v.reasoning_effort.trim() } : {}) }
    }
    if (defaultMode !== 'inherit' && !settings[defaultMode]) { const idx = TIERS.indexOf(defaultMode as (typeof TIERS)[number]); if (idx >= 0) setField(idx * 3 + 1); setError(`Enter a model for ${defaultMode} or choose inherit with F2`); return }
    pending.current = true; setBusy(true); setError('')
    void gateway.rpc<Response>('agent.settings.save', { revision: loaded.revision, settings }).then(r => {
      if (!r?.ok) throw new Error(r?.error || 'Could not save settings')
      if (alive.current) { baseline.current = snapshot; setLoaded({ ...r, profiles: loaded.profiles }); setError('Saved. New turns use these settings; running agents are unchanged.') }
    }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { pending.current = false; if (alive.current) setBusy(false) })
  }
  useKeyboard(e => {
    if (noteTarget || e.eventType === 'release' || discard.handles(e)) return
    if (e.name === 'f6' || e.name === 'f2' || e.name === 'f4') {
      consumeKey(e); if (!loaded || busy) return
      if (e.name === 'f6') { const p = selected.provider_profile.trim(); if (!loaded.profiles?.some(v => v.name === p)) { setError('Select an explicit provider profile before editing routing notes.'); return }; setNoteTarget({ profile: p, model: selected.model.trim() }) }
      else if (e.name === 'f2') { const modes = ['inherit', ...TIERS.filter((_, i) => rows[i]!.model.trim())]; setDefaultMode(c => modes[(modes.indexOf(c) + 1) % modes.length]!); setError('') }
      else { setRows(c => c.map((v, i) => i === row ? { model: '', provider_profile: '', reasoning_effort: '' } : v)); input.current?.setText(''); if (defaultMode === TIERS[row]) setDefaultMode('inherit'); setError(`${TIERS[row]} disabled in draft. Enter saves; Esc discards.`) }
      return
    }
    if (e.name === 'f5' && key === 'model') { consumeKey(e); if (!busy) setModelRefresh(v => v + 1); return }
    if ((e.name === 'up' || e.name === 'down') && choices.length > 0 && loaded) { consumeKey(e); if (busy) return; const idx = choices.indexOf(selected[key]), next = choices[idx < 0 ? (e.name === 'up' ? choices.length - 1 : 0) : stepIndex(idx, e.name === 'up' ? -1 : 1, choices.length, true)]!; setCell(next); input.current?.setText(next); return }
    if (!isAcceptKey(e) && e.name !== 'escape' && e.name !== 'tab') return; consumeKey(e); if (busy) return
    if (e.name === 'escape') discard.request(snapshot !== baseline.current, () => patchOverlayState({ agentSettings: false }))
    else if (e.name === 'tab') setField(v => stepIndex(v, e.shift ? -1 : 1, 9, true)); else save()
  })
  if (noteTarget) return <FullScreenCanvasShell t={t}><RoutingNoteEditor {...noteTarget} onClose={() => setNoteTarget(null)} t={t} /></FullScreenCanvasShell>
  const winStart = Math.max(0, choices.indexOf(selected[key]) - 2)
  return (
    <FullScreenCanvasShell {...(discard.prompt || busy ? { footer: <Text color={discard.prompt ? t.color.warn : t.ds.secondary} wrap="wrap">{discard.prompt || 'Saving…'}</Text> } : { keyboardHints: HINTS })} subtitle="Match each task to the right amount of intelligence." t={t} title="Configuration · Agent modes" titleMeta={`default: ${defaultMode}`}>
      <Box flexDirection="row" flexShrink={0} gap={2}>{TIERS.map((tier, i) => <Box key={tier}><Text bold={i === row} color={i === row ? t.color.accent : t.ds.secondary}>{i === row ? `[${tier.toUpperCase()}]` : tier}</Text></Box>)}</Box>
      <Text wrap="wrap">Default: {defaultMode} · F2 change · F4 disable selected mode</Text>
      <scrollbox contentOptions={{ flexDirection: 'column' }} style={{ flexGrow: 1, minHeight: 0 }}><Text color={t.ds.secondary} wrap="wrap">Blank provider/effort: inherit. Empty tier: disabled.</Text><Text wrap="wrap">Provider profiles: {loaded ? (loaded.profiles?.map(p => `${p.name} (${p.provider})`).join(' · ') || 'None configured') : 'Loading…'}</Text><Box flexDirection="column" marginTop={1}><DialogSection t={t}>{TIERS[row]!.toUpperCase()}</DialogSection>{KEYS.map((k, j) => <SettingRow key={k} label={LABELS[j]!} selected={field === row * 3 + j} t={t}>{selected[k] || '(inherit / unset)'}</SettingRow>)}</Box></scrollbox>
      {loaded ? <BorderedTextarea focused={!busy} inputRef={input} key={field} maxHeight={2} minHeight={1} onContentChange={() => setCell(input.current?.plainText ?? '')} placeholder={PLACEHOLDERS[field % 3]!} t={t} /> : null}
      {choices.length > 0 ? <Text color={t.ds.secondary} wrap="wrap">↑/↓ choose: {choices.slice(winStart, winStart + 6).map(v => v || '(inherit)').join(' · ')}{choices.length > 6 ? ' …' : ''}</Text> : null}
      {key === 'model' ? <StatusMessage t={t} text={modelStatus} /> : null}{key === 'reasoning_effort' ? <StatusMessage t={t} text={optionsError} tone="error" /> : null}
      <StatusMessage t={t} text={error} tone={error.startsWith('Saved.') ? 'ok' : error.includes('disabled in draft') ? 'info' : 'error'} />
    </FullScreenCanvasShell>
  )
}
