// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import { desktopCall, desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { SettingsChoices, SettingsSection } from './panelPrimitives.js'
import { localMachineLabel } from './runModeView.js'
import { ScrollableCombobox } from './ScrollableCombobox.js'
import { SelectField, type SelectFieldOption } from './SelectField.js'
import type { Snapshot } from './store.js'

export const INTELLIGENCE_TIERS = [
  { id: 'light', label: 'Light', hint: 'Quick, cheap work: searches, lookups, mechanical edits.' },
  { id: 'balanced', label: 'Balanced', hint: 'Most agent work: reading, reviewing, implementing.' },
  { id: 'smart', label: 'Smart', hint: 'The hardest calls: design, subtle bugs, final judgement.' },
] as const
export type TierId = typeof INTELLIGENCE_TIERS[number]['id']
export interface TierDraft { readonly provider_profile: string; readonly model: string; readonly reasoning_effort: string }
export interface IntelligenceDraft { readonly default: 'inherit' | TierId; readonly tiers: Readonly<Record<TierId, TierDraft>> }
interface ProfileOption { readonly name: string; readonly label: string; readonly provider: string; readonly model: string }

const EMPTY_TIER: TierDraft = { provider_profile: '', model: '', reasoning_effort: '' }
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [])
const effortKey = (t: TierDraft) => `${t.provider_profile}\n${t.model.trim()}`

export function draftOf(settings: unknown): IntelligenceDraft {
  const rec = settings && typeof settings === 'object' && !Array.isArray(settings) ? settings as Record<string, unknown> : {}
  const tier = (v: unknown): TierDraft => typeof v === 'string' ? { ...EMPTY_TIER, model: v }
    : !v || typeof v !== 'object' ? EMPTY_TIER
    : { provider_profile: str((v as Record<string, unknown>).provider_profile), model: str((v as Record<string, unknown>).model), reasoning_effort: str((v as Record<string, unknown>).reasoning_effort) }
  const lvl = rec.default
  return { default: lvl === 'light' || lvl === 'balanced' || lvl === 'smart' ? lvl : 'inherit', tiers: { light: tier(rec.light), balanced: tier(rec.balanced), smart: tier(rec.smart) } }
}

export function settingsOf(draft: IntelligenceDraft): Record<string, unknown> {
  const out: Record<string, unknown> = { default: draft.default }
  for (const { id } of INTELLIGENCE_TIERS) {
    const t = draft.tiers[id], model = t.model.trim()
    if (model) out[id] = { model, ...(t.provider_profile ? { provider_profile: t.provider_profile } : {}), ...(t.reasoning_effort ? { reasoning_effort: t.reasoning_effort } : {}) }
  }
  return out
}

export const draftProblem = (d: IntelligenceDraft): string | undefined =>
  d.default !== 'inherit' && !d.tiers[d.default].model.trim() ? `Set a model for ${d.default}, or choose another default.` : undefined

export function AgentIntelligenceCard({ snap }: { snap: Snapshot }): ReactElement {
  const key = snap.sessionKey, online = snap.connection === 'online'
  const [draft, setDraft] = useState<IntelligenceDraft | null>(null), [saved, setSaved] = useState<IntelligenceDraft | null>(null)
  const [revision, setRevision] = useState(0), [profiles, setProfiles] = useState<readonly ProfileOption[]>([])
  const [models, setModels] = useState<Readonly<Record<string, readonly string[]>>>({}), [efforts, setEfforts] = useState<Readonly<Record<string, readonly string[]>>>({})
  const [status, setStatus] = useState<{ kind: 'idle' | 'saving' | 'saved' } | { kind: 'error'; message: string }>({ kind: 'idle' }), [loadError, setLoadError] = useState('')

  useEffect(() => {
    if (!online) return
    let live = true
    void desktopCall(window.xerxes, key, 'agent.settings.get').then(res => {
      if (!live) return
      const next = draftOf(res.settings)
      setDraft(next); setSaved(next); setRevision(typeof res.revision === 'number' ? res.revision : 0); setLoadError('')
      setProfiles(Array.isArray(res.profiles) ? res.profiles.flatMap(raw => {
        const r = raw && typeof raw === 'object' ? raw as Record<string, unknown> : {}
        return typeof r.name === 'string' ? [{ name: r.name, label: String(r.label ?? r.name), provider: String(r.provider ?? ''), model: String(r.model ?? '') }] : []
      }) : [])
    }).catch(err => { if (live) setLoadError(desktopError(err)) })
    return () => { live = false }
  }, [key, online])

  const usedProfiles = draft ? [...new Set(INTELLIGENCE_TIERS.map(({ id }) => draft.tiers[id].provider_profile))] : []
  useEffect(() => {
    for (const p of usedProfiles) {
      if (models[p] !== undefined || !online) continue
      setModels(cur => ({ ...cur, [p]: [] }))
      void desktopCall(window.xerxes, key, 'fetch_models', p ? { profile_name: p } : {}).then(r => setModels(cur => ({ ...cur, [p]: strList(r.models) }))).catch(() => {})
    }
  }, [usedProfiles.join('\n'), online])

  useEffect(() => {
    if (!draft || !online) return
    for (const { id } of INTELLIGENCE_TIERS) {
      const t = draft.tiers[id], ck = effortKey(t)
      if (!t.model.trim() || efforts[ck] !== undefined) continue
      setEfforts(cur => ({ ...cur, [ck]: [] }))
      void desktopCall(window.xerxes, key, 'agent.settings.options', { model: t.model.trim(), ...(t.provider_profile ? { provider_profile: t.provider_profile } : {}) })
        .then(r => setEfforts(cur => ({ ...cur, [ck]: strList(r.reasoning_efforts) }))).catch(() => {})
    }
  }, [draft && INTELLIGENCE_TIERS.map(({ id }) => effortKey(draft.tiers[id])).join('|'), online])

  const head = <h2 className="modal__title">Agent intelligence</h2>
  if (!online) return <>{head}<p className="modal__sub">Connect to the runtime to edit agent intelligence.</p></>
  if (loadError) return <>{head}<p role="alert" className="studio-error">{loadError}</p></>
  if (!draft) return <>{head}<p className="modal__sub" role="status">Loading…</p></>

  const setTier = (id: TierId, patch: Partial<TierDraft>) => { setStatus({ kind: 'idle' }); setDraft(cur => cur && { ...cur, tiers: { ...cur.tiers, [id]: { ...cur.tiers[id], ...patch } } }) }
  const problem = draftProblem(draft), dirty = JSON.stringify(settingsOf(draft)) !== JSON.stringify(saved && settingsOf(saved))
  const save = async () => {
    if (problem) return
    setStatus({ kind: 'saving' })
    try { const r = await desktopCall(window.xerxes, key, 'agent.settings.save', { settings: settingsOf(draft), revision }); setRevision(typeof r.revision === 'number' ? r.revision : revision + 1); setSaved(draft); setStatus({ kind: 'saved' }) }
    catch (err) { setStatus({ kind: 'error', message: desktopError(err) }) }
  }
  const activeProfile = profiles.find(p => p.name === snap.providers.find(pr => pr.active)?.name)
  const cloudTiers = INTELLIGENCE_TIERS.filter(({ id }) => { const t = draft.tiers[id]; return t.model.trim() !== '' && t.provider_profile !== '' && snap.providers.find(pr => pr.name === t.provider_profile)?.local === false }).map(({ label }) => label)
  const mode = snap.runMode?.mode ?? null, one = cloudTiers.length === 1
  const providerOptions: SelectFieldOption[] = [
    { value: '', label: activeProfile ? `Active (${activeProfile.label})` : 'Active provider', ...(activeProfile?.provider ? { detail: activeProfile.provider } : {}) },
    ...profiles.map(p => ({ value: p.name, label: p.label, ...(p.provider ? { detail: p.provider } : {}) })),
  ]
  return <>
    {head}
    <SettingsSection title="Default for new agents" description="Used when an agent has no explicit model. Set a model for a tier before making it the default.">
      <SettingsChoices label="Default tier for new agents" value={draft.default} options={[{ value: 'inherit', label: 'Task’s own model' }, ...INTELLIGENCE_TIERS.map(({ id, label }) => ({ value: id, label, disabled: !draft.tiers[id].model.trim() }))]} onChange={next => { setStatus({ kind: 'idle' }); setDraft({ ...draft, default: next }) }} />
      {problem && <p id="tier-problem-error" className="studio-error" role="alert">{problem}</p>}
    </SettingsSection>
    <SettingsSection title="Intelligence tiers" description="Choose the provider, model and reasoning effort used when an agent or workflow step requests a tier.">
      {mode === 'private' && cloudTiers.length > 0 && <p className="studio-error" role="alert">Local mode refuses cloud models, so agents on the {cloudTiers.join(' and ')} tier{one ? '' : 's'} will not run. Point {one ? 'it' : 'them'} at a provider on this machine, or use Hybrid.</p>}
      {mode === 'hybrid' && cloudTiers.length > 0 && snap.runMode?.privacy.allFiles !== true && <p className="row__s">In Hybrid, agents on the {cloudTiers.join(' and ')} tier{one ? '' : 's'} run in the cloud and cannot open the folders you keep private; the others run on the local model on {localMachineLabel()}.</p>}
      {mode === 'hybrid' && cloudTiers.length > 0 && snap.runMode?.privacy.allFiles === true && <p className="row__s">In Hybrid, agents on the {cloudTiers.join(' and ')} tier{one ? '' : 's'} run in the cloud and cannot read your files; the others run on the local model on {localMachineLabel()} and do the file work.</p>}
      <div className="tierlist">{INTELLIGENCE_TIERS.map(({ id, label, hint }) => {
        const tier = draft.tiers[id], choices = efforts[effortKey(tier)] ?? []
        const effortOptions = [{ value: '', label: 'Model default' }, ...choices.map(e => ({ value: e, label: e })), ...(tier.reasoning_effort && !choices.includes(tier.reasoning_effort) ? [{ value: tier.reasoning_effort, label: tier.reasoning_effort }] : [])]
        const invalid = Boolean(problem && draft.default === id)
        const setEffort = (reasoning_effort: string) => setTier(id, { reasoning_effort })
        return <section key={id} className="tiercard" aria-label={`${label} tier`}>
          <header className="tiercard__head">
            <div className="tiercard__title-group"><h4 className="tiercard__name">{label}</h4><span className="tiercard__hint">{hint}</span></div>
            {tier.model && <button type="button" className="chipbtn tiercard__clear" aria-label={`Clear ${label} tier`} onClick={() => setTier(id, EMPTY_TIER)}>Clear</button>}
          </header>
          <div className="tiercard__fields">
            <div className="tiercard__field"><label htmlFor={`tier-provider-${id}`} id={`tier-provider-label-${id}`} className="tiercard__label">Provider</label><SelectField id={`tier-provider-${id}`} ariaLabelledBy={`tier-provider-label-${id}`} listLabel={`${label} tier provider`} value={tier.provider_profile} options={providerOptions} onChange={provider_profile => setTier(id, { provider_profile, reasoning_effort: '' })} /></div>
            <div className="tiercard__field"><label htmlFor={`tier-models-${id}`} className="tiercard__label">Model</label><ScrollableCombobox id={`tier-models-${id}`} variant="field" value={tier.model} options={models[tier.provider_profile] ?? []} placeholder="Choose or type a model ID" ariaInvalid={invalid} {...(invalid ? { ariaDescribedBy: 'tier-problem-error' } : {})} listLabel={`${label} tier models`} toggleLabel={`Show ${label} tier models`} spellCheck={false} onChange={model => setTier(id, { model, reasoning_effort: '' })} /></div>
            <div className="tiercard__field tiercard__field--effort"><span id={`tier-effort-label-${id}`} className="tiercard__label">Reasoning effort</span>{effortOptions.length <= 8
              ? <SettingsChoices label={`${label} tier reasoning effort`} value={tier.reasoning_effort} disabled={!tier.model.trim()} options={effortOptions} onChange={setEffort} />
              : <SelectField id={`tier-effort-${id}`} ariaLabelledBy={`tier-effort-label-${id}`} listLabel={`${label} tier reasoning effort`} value={tier.reasoning_effort} disabled={!tier.model.trim()} options={effortOptions} onChange={setEffort} />}</div>
          </div>
        </section>
      })}</div>
    </SettingsSection>
    {status.kind === 'error' && <p className="studio-error" role="alert">{status.message}</p>}
    <div className="approval__row tieractions">
      {status.kind === 'saved' && !dirty && <span className="tieractions__status" role="status"><Icon name="check" size={12} /> Saved. New agents use these tiers.</span>}
      {dirty && <button type="button" className="btn btn--ghost" disabled={status.kind === 'saving'} onClick={() => { setDraft(saved); setStatus({ kind: 'idle' }) }}>Revert</button>}
      <button type="button" className="btn btn--solid" disabled={!dirty || !!problem || status.kind === 'saving'} onClick={() => void save()}>{status.kind === 'saving' ? 'Saving…' : 'Save changes'}</button>
    </div>
  </>
}
