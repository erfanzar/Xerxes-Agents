// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { ActionDialog } from './ActionDialog.js'
import { CopyButton } from './CopyButton.js'
import { desktopError } from './desktopRpc.js'
import { localMachineLabel } from './runModeView.js'
import { SelectField } from './SelectField.js'
import type { XerxesBridge } from './types.js'
import { compactTokens, resetIn } from '../../auth/usageView.js'
import { LimitMeter } from './UsagePanel.js'

export interface AccountRow { id: string; kind: string; label: string; profileName: string; provider: string; model: string; available: boolean }
export type AgyCredentialMode = 'adc' | 'gemini_api_key' | 'keyring'
export type AgyTransferMode = Exclude<AgyCredentialMode, 'keyring'>
export const AGY_TERMS_URL = 'https://antigravity.google/terms/'

const KIND_LABELS: Readonly<Record<string, string>> = { api_key: 'API key', claude: 'Claude sign-in', 'claude-code': 'Claude Code sign-in', codex: 'Codex sign-in', 'sign-in': 'Sign-in' }
const AGY_MODE_LABELS: Readonly<Record<string, string>> = { adc: 'Google Cloud ADC', gemini_api_key: 'Gemini API key', keyring: 'Antigravity sign-in' }
export const accountKindLabel = (kind: string): string => KIND_LABELS[kind] ?? kind.replace(/[_-]+/g, ' ')
export const agyModeLabel = (mode: string): string => AGY_MODE_LABELS[mode] ?? mode.replace(/[_-]+/g, ' ')

export interface AgySourceView { readonly mode: AgyCredentialMode; readonly label: string; readonly available: boolean; readonly detail: string; readonly headlessSafe: boolean; readonly transferable?: boolean; readonly accountId?: string }
export const isTransferableAgySource = (s: AgySourceView): s is AgySourceView & { readonly mode: AgyTransferMode } => s.available && s.mode !== 'keyring' && s.transferable !== false
export function agyQuickTransferSource(status: AgyStatusView | null | undefined): (AgySourceView & { readonly mode: AgyTransferMode }) | null {
  if (!status?.canSync) return null
  const sources = status.sources.filter(isTransferableAgySource)
  return sources.find(s => s.mode === status.recommendedMode) ?? sources[0] ?? null
}
export interface AgyStatusView {
  readonly agyInstalled: boolean; readonly sources: readonly AgySourceView[]; readonly recommendedMode: AgyTransferMode | null
  readonly canSync: boolean; readonly destination: string | null; readonly syncedDestination: string | null; readonly syncedMode: AgyTransferMode | null
}
export const agyTransferDetail = (mode: AgyTransferMode): string => mode === 'adc'
  ? 'Transfers ~/.config/gcloud/application_default_credentials.json (mode 0600), enables ADC in ~/.gemini/config/config.json, and writes owner-only agy runtime env settings over SSH stdin.'
  : 'Transfers the Gemini API key into owner-only ~/.xerxes/provider-accounts/agy/env.json (mode 0600) and sets modelProvider: "gemini" for agy over SSH stdin.'

export interface AccountSlot { readonly account: AccountRow; readonly usage: ReactNode; readonly busy: boolean; readonly remove?: () => void; readonly sync?: () => void; readonly relogin?: () => void }
interface AccountList { accounts: readonly AccountRow[]; can_sync: boolean; destination: string | null }
interface UsageWindow { label: string; used_percent: number; resets_at: string | null; detail: string | null }
interface RecordedUsage { status: 'available' | 'unavailable'; profile: string; since?: number | null; calls?: number; input_tokens?: number; output_tokens?: number; cache_read_tokens?: number; cache_write_tokens?: number; cost_usd?: number }
type DialogState =
  | { kind: 'sync' | 'remove'; account: AccountRow; phase: 'reviewing' | 'ready' | 'working' | 'done'; review?: string; destination?: string; error: string }
  | { kind: 'agy'; mode: AgyTransferMode; label: string; phase: 'reviewing' | 'ready' | 'working' | 'done'; review?: string; destination?: string; error: string }

export function formatAccountUsageWindow(w: UsageWindow): string {
  if (!Number.isFinite(w.used_percent)) return `${w.label}: usage unavailable`
  const reset = w.resets_at && Number.isFinite(Date.parse(w.resets_at)) ? ` · resets ${new Date(w.resets_at).toLocaleString()}` : ''
  return `${w.label}: ${Math.round(w.used_percent)}% used${reset}`
}

export const ACCOUNT_PROVIDER_OPTIONS = [
  { value: 'claude', label: 'Claude' }, { value: 'codex', label: 'Codex' },
  { value: 'gemini_subscription', label: 'Gemini Subscription (Antigravity)' }, { value: 'gemini', label: 'Gemini (API key)' },
] as const

const AgyTermsLine = (): ReactElement => <>Installing Google Antigravity is subject to the{' '}<a href={AGY_TERMS_URL} target="_blank" rel="noreferrer">Google Antigravity Terms of Service</a>.</>

export function ProviderLoginLink({ url, busy, write }: { url: string; busy: boolean; write?: (text: string) => Promise<unknown> }): ReactElement {
  return (
    <div className="provider-accounts__signin" data-state={busy ? 'waiting' : 'ready'}>
      <strong>{busy ? 'Finish sign-in in your browser' : 'Sign-in link'}</strong>
      <p>Nothing is registered until sign-in completes. If the browser did not open, copy the link and open it yourself.</p>
      {url ? <div className="provider-accounts__signin-link"><input aria-label="Sign-in link" readOnly value={url} spellCheck={false} onFocus={e => e.currentTarget.select()} /><CopyButton text={url} label="Copy sign-in link" {...(write ? { write } : {})} /></div>
        : <p className="studio-muted">Preparing the secure sign-in link…</p>}
    </div>
  )
}

function AccountMeter({ window: w }: { window: UsageWindow }): ReactElement {
  if (!Number.isFinite(w.used_percent)) return <span>{formatAccountUsageWindow(w)}</span>
  const at = w.resets_at ? Date.parse(w.resets_at) : Number.NaN
  return <LimitMeter label={w.label} used={w.used_percent} note={w.detail ?? undefined} reset={Number.isFinite(at) ? resetIn({ resetsAt: at }, undefined) : undefined} />
}

export function AccountRecordedUsage({ report }: { report: RecordedUsage }): ReactElement {
  if (report.status !== 'available') return <span>Recorded usage unavailable on this workspace. No consumption or price estimate was made.</span>
  const since = typeof report.since === 'number' && Number.isFinite(report.since) ? ` since ${new Date(report.since).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}` : ''
  const tokens = (count: number | undefined): string => compactTokens(count ?? 0)
  return (
    <span className="provider-account__recorded">
      Recorded on this workspace for profile {report.profile} (by profile name, not credential){since}: {report.calls} calls · {tokens(report.input_tokens)} input · {tokens(report.output_tokens)} output · {tokens(report.cache_read_tokens)} cache read · {tokens(report.cache_write_tokens)} cache write tokens
      <span>{typeof report.cost_usd === 'number' && Number.isFinite(report.cost_usd) ? `Published-price cost: $${report.cost_usd.toFixed(report.cost_usd < 1 ? 4 : 2)} (not a provider bill)` : 'Price unavailable; no dollar estimate.'}</span>
    </span>
  )
}

export function GeminiAccountForm({ busy, save }: { busy: boolean; save: (label: string, apiKey: string, model: string) => Promise<void> }): ReactElement {
  const [label, setLabel] = useState(''), [apiKey, setApiKey] = useState(''), [model, setModel] = useState('')
  const [pending, setPending] = useState(false), [error, setError] = useState('')
  const baseId = useId(), errId = `${baseId}-err`
  const errProps = { 'aria-invalid': error ? true : undefined, ...(error ? { 'aria-describedby': errId } : {}) }
  const submit = async (): Promise<void> => {
    if (busy || pending) return
    const key = apiKey
    setApiKey(''); setPending(true); setError('')
    try { await save(label, key, model); setLabel('') }
    catch (err) { setError(desktopError(err).split(key || '\0').join('[redacted]')) }
    finally { setPending(false) }
  }
  return (
    <form className="provider-accounts__gemini" aria-label="Add Gemini API-key account" onSubmit={e => { e.preventDefault(); void submit() }}>
      <p>Stored only on this computer in owner-only provider profile storage. No validation or billable model call is made when saving. To transfer a key, review and confirm Sync to SSH separately.</p>
      <div className="field"><label htmlFor={`${baseId}-label`}>Account label</label><input id={`${baseId}-label`} className="palette__in" aria-label="Gemini account label" autoComplete="off" value={label} onChange={e => setLabel(e.target.value)} placeholder="Account label (work, personal…)" maxLength={80} disabled={busy || pending} {...errProps} required /></div>
      <div className="field"><label htmlFor={`${baseId}-key`}>Gemini API key</label><input id={`${baseId}-key`} className="palette__in" type="password" aria-label="Gemini API key" autoComplete="off" spellCheck={false} autoCapitalize="none" value={apiKey} onChange={e => setApiKey(e.target.value)} placeholder="Gemini API key" disabled={busy || pending} {...errProps} required /></div>
      <div className="field"><label htmlFor={`${baseId}-model`}>Model ID</label><input id={`${baseId}-model`} className="palette__in" aria-label="Gemini model id" autoComplete="off" spellCheck={false} value={model} onChange={e => setModel(e.target.value)} placeholder="Model id, e.g. gemini-2.5-flash" maxLength={512} disabled={busy || pending} {...errProps} required /></div>
      <button className="btn btn--solid" type="submit" disabled={busy || pending || !label.trim() || !apiKey.trim() || !model.trim()}>{pending ? 'Saving Gemini account…' : 'Save Gemini account'}</button>
      {error && <p id={errId} role="alert" className="studio-error">{error}</p>}
    </form>
  )
}

export function AgyCredentialCard({ status, selectedMode, onSelectMode, busy, onSync, installing = false, onInstall }: {
  readonly status: AgyStatusView; readonly selectedMode: AgyTransferMode | ''; readonly onSelectMode: (mode: AgyTransferMode) => void
  readonly busy: boolean; readonly onSync: () => void; readonly installing?: boolean; readonly onInstall?: () => void
}): ReactElement {
  const avail = status.sources.filter(s => s.available), transfer = status.sources.filter(isTransferableAgySource)
  const chosen = transfer.find(s => s.mode === selectedMode) ?? transfer[0], shown = chosen ?? avail[0]
  const showInstall = !status.agyInstalled && Boolean(onInstall), showSync = status.canSync && transfer.length > 0
  return (
    <div className="provcard provider-account provider-account--agy" aria-label="Antigravity CLI credentials">
      <div className="provcard__main">
        <span className="provcard__text">
          <span className="provcard__title">
            <span className="provcard__name">Antigravity (agy)</span>
            <span className="provcard__badge provcard__badge--quiet">{status.agyInstalled ? 'CLI ready' : 'Not installed'}</span>
            {status.syncedDestination && status.syncedMode && <span className="provcard__badge provcard__badge--quiet">Synced · {agyModeLabel(status.syncedMode)}</span>}
          </span>
          <span className="provcard__model">{avail.length ? avail.map(s => s.label).join(' · ') : 'No local agy credentials detected yet'}</span>
          <span className="provcard__meta">{shown ? shown.detail : <>Sign in with <code>agy acp --login</code>, run <code>gcloud auth application-default login</code>, or save a Gemini API-key account above.</>}</span>
          {!status.agyInstalled && <span className="provcard__meta"><AgyTermsLine /></span>}
        </span>
        {(showInstall || showSync) && (
          <span className="provcard__tools">
            {showInstall && <button type="button" className="btn" disabled={busy || installing} onClick={onInstall}>{installing ? 'Installing Antigravity…' : 'Install Antigravity'}</button>}
            {showSync && <>
              {transfer.length > 1 && <SelectField ariaLabel="Antigravity credential source" listLabel="Antigravity credential source" value={chosen?.mode ?? ''} disabled={busy} options={transfer.map(s => ({ value: s.mode, label: s.label }))} onChange={v => { if (v === 'adc' || v === 'gemini_api_key') onSelectMode(v) }} />}
              <button type="button" className="btn" disabled={busy || !chosen} onClick={onSync}>Sync to SSH</button>
            </>}
          </span>
        )}
      </div>
    </div>
  )
}

export function ProviderAccountsCenter({ accounts, remote, onAccountLogin, sessionKey, turnActive, changed, rows, shownProfiles }: {
  accounts?: XerxesBridge['accounts']; remote?: XerxesBridge['remote']; onAccountLogin?: XerxesBridge['onAccountLogin']
  sessionKey: string; turnActive: boolean; changed: () => void; rows?: (slots: ReadonlyMap<string, AccountSlot>) => ReactNode; shownProfiles?: ReadonlySet<string>
}): ReactElement {
  const remoteBridge = remote ?? (typeof window === 'undefined' ? undefined : window.xerxes?.remote)
  const alive = useRef(true), loadEpoch = useRef(0), reqRef = useRef(0), loginId = useRef('')
  const [list, setList] = useState<AccountList | null>(null), [usage, setUsage] = useState<Record<string, unknown>>({})
  const [agyStatus, setAgyStatus] = useState<AgyStatusView | null>(null), [agyMode, setAgyMode] = useState<AgyTransferMode | ''>('')
  const [dialog, setDialog] = useState<DialogState | null>(null), [agyInstalling, setAgyInstalling] = useState(false)
  const [kind, setKind] = useState<'claude' | 'codex' | 'gemini_subscription' | 'gemini'>('claude'), [label, setLabel] = useState('')
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState('')
  const [loginUrl, setLoginUrl] = useState(''), [signingIn, setSigningIn] = useState(false)
  const machine = localMachineLabel()
  const closeDialog = (): void => { reqRef.current += 1; setDialog(null) }

  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => onAccountLogin?.(e => { if (alive.current && e.login_id === loginId.current) setLoginUrl(e.url) }), [onAccountLogin])

  const load = async (): Promise<void> => {
    if (!accounts) return
    const epoch = ++loadEpoch.current
    const [res, agy] = await Promise.all([
      accounts('list', {}) as Promise<AccountList & { ok?: boolean; error?: string }>,
      accounts('agy-status', {}).catch(() => null) as Promise<(AgyStatusView & { ok?: boolean }) | null>,
    ])
    if (res.ok === false) throw new Error(res.error || 'Could not load provider accounts')
    if (!alive.current || loadEpoch.current!==epoch) return
    setList(res)
    if (agy && Array.isArray(agy.sources)) {
      setAgyStatus(agy); setAgyMode(c => (c && agy.sources.some(s => s.mode === c && s.available) ? c : (agy.recommendedMode ?? '')))
    } else setAgyStatus(null)
    void Promise.all(res.accounts.map(async a => {
      try { const r = await accounts('usage', { accountId: a.id }); if (alive.current && loadEpoch.current === epoch) setUsage(c => ({ ...c, [a.id]: r })) }
      catch (err) { if (alive.current && loadEpoch.current === epoch) setUsage(c => ({ ...c, [a.id]: { status: 'unknown', reason: desktopError(err) } })) }
    }))
  }

  useEffect(() => { setList(null); setUsage({}); setAgyStatus(null); setError(''); void load().catch(err => { if (alive.current) setError(desktopError(err)) }) }, [accounts,sessionKey])

  const run = async (work: () => Promise<void>): Promise<void> => {
    setBusy(true); setError('')
    try { await work() } catch (err) { if (alive.current) setError(desktopError(err)) } finally { if (alive.current) setBusy(false) }
  }
  const runSignIn = (work: (id: string) => Promise<void>): Promise<void> => run(async () => {
    setSigningIn(true); loginId.current = globalThis.crypto.randomUUID(); setLoginUrl('')
    try { await work(loginId.current); setLoginUrl(''); loginId.current = ''; await load(); changed() }
    catch (err) { setLoginUrl(''); loginId.current = ''; throw err }
    finally { if (alive.current) setSigningIn(false) }
  })
  const startReview = async (next: DialogState, call: () => Promise<{ ok?: boolean; error?: string; review?: string; destination?: string; label?: string }>, fallback: string): Promise<void> => {
    const req = ++reqRef.current; setDialog(next)
    try {
      const r = await call()
      if (r.ok === false || typeof r.review !== 'string') throw new Error(r.error || fallback)
      if (alive.current && reqRef.current === req) {
        const dest = r.destination ? { destination: r.destination } : {}
        setDialog(next.kind === 'agy' ? { ...next, label: r.label || next.label, phase: 'ready', review: r.review, ...dest, error: '' } : { ...next, phase: 'ready', review: r.review, ...dest, error: '' })
      }
    } catch (err) { if (alive.current && reqRef.current === req) setDialog({ ...next, phase: 'ready', error: desktopError(err) }) }
  }
  const reviewAccountSync = (account: AccountRow): Promise<void> =>
    startReview({ kind: 'sync', account, phase: 'reviewing', error: '' }, () => accounts!('sync-review', { accountId: account.id }) as Promise<{ ok?: boolean; error?: string; review?: string; destination?: string }>, 'Could not review sync')
  const reviewAgy = (mode: AgyTransferMode): Promise<void> => {
    const src = agyStatus?.sources.find(s => s.mode === mode)
    return startReview({ kind: 'agy', mode, label: src?.label ?? agyModeLabel(mode), phase: 'reviewing', error: '' },
      () => accounts!('agy-sync-review', { mode, ...(src?.accountId ? { accountId: src.accountId } : {}) }) as Promise<{ ok?: boolean; error?: string; review?: string; destination?: string; label?: string }>,
      'Could not review Antigravity transfer')
  }
  const confirmDialog = async (): Promise<void> => {
    if (!dialog || !accounts) return
    if (dialog.phase === 'done') { closeDialog(); return }
    if (dialog.phase !== 'ready') return
    if (dialog.kind !== 'remove' && !dialog.review) { void (dialog.kind === 'agy' ? reviewAgy(dialog.mode) : reviewAccountSync(dialog.account)); return }
    const req = reqRef.current; setDialog({ ...dialog, phase: 'working', error: '' })
    try {
      const r = await (dialog.kind === 'agy' ? accounts('agy-sync', { review: dialog.review!, confirm: true })
        : dialog.kind === 'sync' ? accounts('sync', { review: dialog.review!, confirm: true })
          : accounts('remove', { accountId: dialog.account.id })) as { ok?: boolean; error?: string }
      if (r.ok === false) throw new Error(r.error || (dialog.kind === 'agy' ? 'Could not transfer Antigravity credentials' : dialog.kind === 'sync' ? 'Could not synchronize account' : 'Could not remove account'))
      if (alive.current && reqRef.current === req) setDialog({ ...dialog, phase: 'done', error: '' })
      await load(); changed()
    } catch (err) {
      if (alive.current && reqRef.current === req) setDialog(dialog.kind === 'agy'
        ? { kind: 'agy', mode: dialog.mode, label: dialog.label, phase: 'ready', error: desktopError(err) }
        : { kind: dialog.kind, account: dialog.account, phase: 'ready', error: desktopError(err) })
    }
  }
  const installAgy = (): Promise<void> => run(async () => {
    if (!remoteBridge) throw new Error('Install Antigravity CLI explicitly with `xerxes install --agy`.')
    setAgyInstalling(true); setNotice('')
    try {
      const r = await remoteBridge('provider-setup', { target: 'agy', acceptTerms: true }) as { ok?: boolean; error?: string; scope?: string }
      if (r && r.ok === false) throw new Error(r.error || 'Could not install Antigravity CLI (agy)')
      if (alive.current) setNotice(r?.scope === 'remote' ? 'Antigravity CLI (agy) installed on this SSH host.' : `Antigravity CLI (agy) installed on ${machine}.`)
      await load(); changed()
    } finally { if (alive.current) setAgyInstalling(false) }
  })

  const usageOf = (a: AccountRow): ReactNode => {
    const r = usage[a.id] as { status?: string; reason?: string; windows?: UsageWindow[]; recorded?: RecordedUsage } | undefined
    if (a.kind === 'api_key' && (!r || r.status === 'unknown') && !r?.recorded) return null
    return (
      <div className="provider-account__usage">
        {r?.windows && r.windows.length > 0 && <div className="provider-account__meters">{r.windows.map(w => <AccountMeter key={w.label} window={w} />)}</div>}
        {(!r || r.status === 'unknown') && <span>{r?.reason || 'Loading usage…'}</span>}
        {r?.recorded && <AccountRecordedUsage report={r.recorded} />}
      </div>
    )
  }
  const removable = (a: AccountRow): boolean => a.kind !== 'api_key' || a.provider === 'gemini'
  const slots = new Map<string, AccountSlot>((list?.accounts ?? []).map(a => [a.profileName, {
    account: a, usage: usageOf(a), busy,
    ...(removable(a) ? { remove: () => { reqRef.current += 1; setDialog({ kind: 'remove', account: a, phase: 'ready', error: '' }) } } : {}),
    ...(list?.can_sync ? { sync: () => void reviewAccountSync(a) } : {}),
    ...(a.kind !== 'api_key' ? { relogin: () => void runSignIn(async id => {
      setNotice('')
      const r = await accounts!('relogin', { accountId: a.id, loginId: id }) as { ok?: boolean; error?: string; synced?: string | null; sync_error?: string }
      if (r.ok === false) throw new Error(r.error || 'Sign-in failed')
      if (alive.current) setNotice(r.synced ? `${a.label} signed in again and synced to ${r.synced}.` : r.sync_error ? `${a.label} signed in again on ${machine}. Sync to SSH failed: ${r.sync_error}` : `${a.label} signed in again.`)
    }) } : {}),
  }]))

  const merged = Boolean(rows), unlisted = (list?.accounts ?? []).filter(a => !shownProfiles?.has(a.profileName))
  const agySignedIn = Boolean(agyStatus?.sources.some(s => s.mode === 'keyring' && s.available))
  const dName = dialog ? (dialog.kind === 'agy' ? `Antigravity (${dialog.label})` : dialog.account.label) : ''
  const dDest = dialog?.destination || (dialog?.kind === 'agy' ? agyStatus?.destination : list?.destination) || 'this SSH host'

  return (
    <section className="provider-accounts" aria-label={merged ? 'Providers' : 'Provider accounts'}>
      <div className="row__t">{merged ? 'Providers' : 'Provider accounts'}</div>
      <p className="modal__sub">{merged
        ? 'Sign in to a Claude, Codex, or Gemini subscription (Antigravity), or save a Gemini API key. For other API keys and endpoints, choose Add provider profile.'
        : `One account center for ${machine} and every SSH workspace. Each Claude/Codex login has isolated credentials. Gemini Subscription signs in via Antigravity (agy) on each computer that runs it; native Gemini is API-key only (no Gemini OAuth quota readback).`}</p>
      <form className="provider-accounts__login" onSubmit={e => { e.preventDefault(); if ((kind === 'claude' || kind === 'codex') && !busy && accounts && label.trim()) void runSignIn(async id => { const r = await accounts('login', { kind, label, loginId: id }) as { ok?: boolean; error?: string }; if (r.ok === false) throw new Error(r.error || 'Sign-in failed'); setLabel('') }) }}>
        <SelectField className="provider-accounts__select" ariaLabel="Account provider" listLabel="Account provider" value={kind} disabled={busy}
          options={ACCOUNT_PROVIDER_OPTIONS} onChange={v => { if (v === 'claude' || v === 'codex' || v === 'gemini_subscription' || v === 'gemini') setKind(v) }} />
        {(kind === 'claude' || kind === 'codex') && <>
          <input className="palette__in" aria-label="OAuth account label" value={label} onChange={e => setLabel(e.target.value)} placeholder="Account label (work, personal…)" disabled={busy} />
          <button type="submit" className="btn btn--solid" disabled={busy || !accounts || !label.trim()}>Sign in to subscription</button>
        </>}
        {kind === 'gemini_subscription' && <button type="button" className="btn" disabled={busy || !accounts} onClick={() => void run(async () => { await load(); changed() })}>Check again</button>}
      </form>
      {kind === 'gemini_subscription' && (
        <div className="provider-accounts__gemini" aria-label="Gemini Subscription (Antigravity)">
          <p>{agySignedIn
            ? 'Signed in to Gemini Subscription (Antigravity) on this computer. The sign-in stays here: on an SSH host, run the command below there. For headless or third-party harness usage, Google recommends a Gemini API key or Google Cloud ADC.'
            : 'Antigravity signs in on its own. Run this in a terminal, finish the Google sign-in in your browser, then select Check again. Xerxes never sees your Google sign-in. For headless or third-party harness usage, Google recommends a Gemini API key or Google Cloud ADC.'}</p>
          <div className="provider-accounts__signin-link"><input aria-label="Antigravity sign-in command" readOnly value="agy acp --login" spellCheck={false} onFocus={e => e.currentTarget.select()} /><CopyButton text="agy acp --login" label="Copy command" /></div>
          {!agyStatus?.agyInstalled && <div className="row__actions">
            {remoteBridge && <button type="button" className="btn" disabled={busy || agyInstalling} onClick={() => void installAgy()}>{agyInstalling ? 'Installing Antigravity…' : 'Install Antigravity'}</button>}
            <p className="studio-muted"><AgyTermsLine /></p>
          </div>}
        </div>
      )}
      {kind === 'gemini' && <GeminiAccountForm busy={busy || !accounts} save={async (lbl, apiKey, model) => { setBusy(true); setError(''); try { const r = await accounts!('create-gemini', { label: lbl, apiKey, model }) as { ok?: boolean; error?: string }; if (r.ok === false) throw new Error(r.error || 'Could not save Gemini account'); await load(); changed() } finally { if (alive.current) setBusy(false) } }} />}
      {(signingIn || loginUrl) && <ProviderLoginLink url={loginUrl} busy={signingIn} write={text => accounts!('copy-login-link', { url: text })} />}
      {error && <p role="alert" className="studio-error">{error}</p>}
      {notice && <p role="status" className="studio-muted">{notice}</p>}
      {rows?.(slots)}
      {unlisted.map(a => (
        <div className="provcard provider-account" key={a.id}>
          <div className="provcard__main">
            <span className="provcard__text">
              <span className="provcard__title"><span className="provcard__name">{a.label}</span><span className="provcard__badge provcard__badge--quiet">{accountKindLabel(a.kind)}</span></span>
              <span className="provcard__model">{a.profileName} · {a.model || 'model chosen when used'}</span>
              <span className="provcard__meta">{a.provider} · {a.available ? 'available on this workspace' : 'not available on this workspace yet'}</span>
            </span>
            <span className="provcard__tools">
              <button type="button" className="btn" disabled={busy || turnActive || !a.available} onClick={() => void run(async () => { const r = await accounts!('activate', { accountId: a.id, sessionKey }) as { ok?: boolean; error?: string }; if (r.ok === false) throw new Error(r.error || 'Could not switch account'); await load(); changed() })}>Use</button>
              {list?.can_sync && <button type="button" className="btn" disabled={busy} onClick={() => void reviewAccountSync(a)}>Sync to SSH</button>}
              {removable(a) && <button type="button" className="btn" disabled={busy} onClick={() => slots.get(a.profileName)?.remove?.()}>Remove account</button>}
            </span>
          </div>
          {usageOf(a)}
        </div>
      ))}
      {!merged && list && !list.accounts.length && <p className="studio-muted">No accounts yet. Sign in above or choose Gemini to save a named API-key account.</p>}
      {agyStatus && <AgyCredentialCard status={agyStatus} selectedMode={agyMode} onSelectMode={setAgyMode} busy={busy} installing={agyInstalling} {...(remoteBridge ? { onInstall: () => void installAgy() } : {})} onSync={() => { const m = agyMode || agyStatus.recommendedMode; if (m) void reviewAgy(m) }} />}
      {dialog && (
        <ActionDialog
          title={dialog.phase === 'done' ? (dialog.kind === 'agy' ? 'Antigravity (agy) synced' : dialog.kind === 'sync' ? 'Account synced' : 'Account removed') : (dialog.kind === 'remove' ? `Remove ${dName}` : `Sync ${dName} to SSH`)}
          confirmLabel={dialog.phase === 'done' ? 'Done' : dialog.kind === 'remove' ? 'Remove account' : !dialog.review && dialog.phase === 'ready' ? (dialog.kind === 'agy' ? 'Review transfer again' : 'Review sync again') : 'Confirm sync'}
          busyLabel={dialog.kind === 'agy' ? 'Transferring agy credentials…' : dialog.kind === 'sync' ? 'Syncing account…' : 'Removing account…'}
          busy={dialog.phase === 'working'} disabled={dialog.phase === 'reviewing'} done={dialog.phase === 'done'} destructive={dialog.kind === 'remove' && dialog.phase !== 'done'}
          error={dialog.error} onConfirm={() => void confirmDialog()} onCancel={closeDialog}>
          {dialog.phase === 'reviewing' ? <p role="status">Preparing transfer review for <strong>{dName}</strong>…</p>
            : dialog.phase === 'done' ? <p role="status">{dialog.kind === 'agy' ? <><strong>{dName}</strong> credentials transferred to <strong>{dDest}</strong>.</> : dialog.kind === 'sync' ? <><strong>{dName}</strong> synced to <strong>{dDest}</strong>.</> : <><strong>{dName}</strong> was removed. Other accounts were not changed.</>}</p>
            : <><p>{dialog.kind === 'agy' ? <>Transfer <strong>{dName}</strong> credentials to <strong>{dDest}</strong>?</> : dialog.kind === 'sync' ? <>Transfer <strong>{dName}</strong> to <strong>{dDest}</strong>?</> : <>Remove <strong>{dName}</strong> and its saved {dialog.account.kind === 'api_key' ? 'API key' : 'sign-in'} from {machine}?</>}</p>
              <p className="studio-muted">{dialog.kind === 'agy' ? agyTransferDetail(dialog.mode) : dialog.kind === 'sync' ? 'Only this account’s credential and linked profile are sent over SSH. A same-named remote profile will be replaced on confirmation. Other accounts are not transferred.' : 'Its local provider profile is also removed. This does not sign out other accounts or delete copies previously synchronized to SSH hosts.'}</p></>}
        </ActionDialog>
      )}
    </section>
  )
}
