// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { ShareableLocalProfile } from '../../protocol/shareableLocalProfiles.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopError } from './desktopRpc.js'
import { AGY_TERMS_URL, type AccountRow, type AgyStatusView } from './ProviderAccountsCenter.js'
import { relaySummary } from './RelayBadge.js'
import { localMachineLabel } from './runModeView.js'
import { SelectField } from './SelectField.js'
import type { ProviderRelayView } from './store.js'
import type { XerxesBridge } from './types.js'

interface SyncItem { readonly kind: 'account' | 'agy'; readonly account: AccountRow; readonly review?: string; readonly error?: string; readonly done?: boolean }
interface SyncAll { readonly phase: 'reviewing' | 'ready' | 'working' | 'done'; readonly items: readonly SyncItem[]; readonly destination: string; readonly error: string }
interface Review { review: string; destination: string; workspace: string; sessionKey: string; profiles: readonly ShareableLocalProfile[]; running: boolean; remoteProfile: string; model: string; source: string; expiresAt?: number; sharedProfiles: string[] }

const DURATION_OPTIONS = [{ value: '60', label: '1 hour' }, { value: '240', label: '4 hours' }, { value: '480', label: '8 hours' }] as const

export function RemoteProviders({ remote, relay, changed, accounts }: { remote?: XerxesBridge['remote']; relay?: ProviderRelayView | null; changed?: () => void; accounts?: XerxesBridge['accounts'] }): ReactElement {
  const [syncAll, setSyncAll] = useState<SyncAll | null>(null), [review, setReview] = useState<Review | null>(null)
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [editing, setEditing] = useState(false)
  const [agyInstalling, setAgyInstalling] = useState(false), [agyInstallNotice, setAgyInstallNotice] = useState('')
  const [confirmRevoke, setConfirmRevoke] = useState(false), [selected, setSelected] = useState<string[]>([]), [primary, setPrimary] = useState('')
  const [minutes, setMinutes] = useState(480), [controlled, setControlled] = useState(false)
  const alive = useRef(false), machine = localMachineLabel()

  const reviewAll = async (): Promise<void> => {
    if (!accounts) return
    setSyncAll({ phase: 'reviewing', items: [], destination: '', error: '' })
    try {
      const [list, agy] = await Promise.all([
        accounts('list', {}) as Promise<{ ok?: boolean; error?: string; accounts?: AccountRow[]; can_sync?: boolean; destination?: string | null }>,
        accounts('agy-status', {}).catch(() => null) as Promise<(AgyStatusView & { ok?: boolean }) | null>,
      ])
      if (list.ok === false) throw new Error(list.error || 'Could not load provider accounts')
      if (!list.can_sync) throw new Error('This workspace cannot receive synced accounts.')
      const items: SyncItem[] = []
      const pushReview = async (kind: 'account' | 'agy', account: AccountRow, call: () => Promise<{ ok?: boolean; error?: string; review?: string }>, fallback: string): Promise<void> => {
        try { const r = await call(); if (r.ok === false || typeof r.review !== 'string') throw new Error(r.error || fallback); items.push({ kind, account, review: r.review }) }
        catch (err) { items.push({ kind, account, error: desktopError(err) }) }
      }
      for (const a of list.accounts ?? []) await pushReview('account', a, () => accounts('sync-review', { accountId: a.id }) as Promise<{ ok?: boolean; error?: string; review?: string }>, 'Could not review sync')
      if (agy?.canSync && agy.recommendedMode) {
        const src = agy.sources.find(s => s.mode === agy.recommendedMode)
        const agyRow: AccountRow = { id: `agy:${agy.recommendedMode}`, kind: 'agy', label: 'Antigravity (agy)', profileName: src?.label ?? agy.recommendedMode, provider: 'antigravity', model: '', available: true }
        await pushReview('agy', agyRow, () => accounts('agy-sync-review', { mode: agy.recommendedMode, ...(src?.accountId ? { accountId: src.accountId } : {}) }) as Promise<{ ok?: boolean; error?: string; review?: string }>, 'Could not review Antigravity sync')
      }
      if (alive.current) setSyncAll({ phase: 'ready', items, destination: list.destination ?? '', error: items.length ? '' : 'There are no accounts to sync.' })
    } catch (err) { if (alive.current) setSyncAll({ phase: 'ready', items: [], destination: '', error: desktopError(err) }) }
  }

  const confirmAll = async (): Promise<void> => {
    if (!syncAll || !accounts) return
    if (syncAll.phase === 'done') { setSyncAll(null); return }
    if (syncAll.phase !== 'ready') return
    setSyncAll({ ...syncAll, phase: 'working' })
    const items: SyncItem[] = []
    for (const item of syncAll.items) {
      if (!item.review) { items.push(item); continue }
      try {
        const r = await accounts(item.kind === 'agy' ? 'agy-sync' : 'sync', { review: item.review, confirm: true }) as { ok?: boolean; error?: string }
        if (r.ok === false) throw new Error(r.error || 'Could not synchronize account')
        items.push({ kind: item.kind, account: item.account, done: true })
      } catch (err) { items.push({ kind: item.kind, account: item.account, error: desktopError(err) }) }
    }
    if (alive.current) { setSyncAll({ ...syncAll, phase: 'done', items }); changed?.() }
  }

  const read = async (reset = false): Promise<void> => {
    if (!remote) throw new Error('Update the desktop app to use local providers over SSH.')
    const r = await remote('provider-review', {}) as Review & { ok?: boolean; error?: string }
    if (r.ok !== true || !Array.isArray(r.profiles)) throw new Error(r.error || 'Provider setup is unavailable. Reconnect and retry.')
    if (!alive.current) return
    setReview(r)
    if (reset) {
      const sup = r.profiles.filter(p => p.supported).slice(0, 32)
      setSelected(sup.map(p => p.name)); setPrimary(sup.find(p => p.name === r.remoteProfile)?.name ?? sup[0]?.name ?? ''); setControlled(false)
    }
  }
  useEffect(() => { alive.current = true; void read(true).catch(err => { if (alive.current) setError(desktopError(err)) }); return () => { alive.current = false } }, [remote])

  const act = async (fn: () => Promise<unknown>): Promise<void> => {
    setBusy(true); setError('')
    try { await fn(); if (alive.current) { await read(); changed?.() } }
    catch (err) { if (alive.current) setError(desktopError(err)) } finally { if (alive.current) setBusy(false) }
  }
  const installRemoteAgy = async (): Promise<void> => {
    if (!remote) return
    setAgyInstalling(true); setError(''); setAgyInstallNotice('')
    try {
      const r = await remote('provider-setup', { target: 'agy', acceptTerms: true }) as { ok?: boolean; error?: string }
      if (r && r.ok === false) throw new Error(r.error || 'Could not install Antigravity CLI (agy) on this SSH host.')
      if (alive.current) { setAgyInstallNotice(`Antigravity CLI (agy) installed on ${review?.destination || 'this SSH host'}.`); changed?.() }
    } catch (err) { if (alive.current) setError(desktopError(err)) } finally { if (alive.current) setAgyInstalling(false) }
  }

  const needsControlled = review?.profiles.some(p => selected.includes(p.name) && p.providerControlledOutput)
  const syncCount = syncAll ? syncAll.items.filter(i => i.review).length : 0

  return (
    <section className="remote-providers" aria-label="SSH provider source">
      <h3>Provider source for this conversation</h3>
      {relay && (
        <div className="remote-providers__activity" data-live={relay.live || relay.reconnecting === true} role="status">
          <strong>{relay.onHost ? `Prompts run on ${relay.destination ?? 'the SSH host'}` : relay.live ? `Prompts run on ${machine}` : relay.reconnecting ? `Reconnecting to ${machine}…` : `${localMachineLabel(true)} is not connected`}</strong>
          {relaySummary(relay).split('\n').slice(0, -1).map(l => <p key={l}>{l}</p>)}
        </div>
      )}
      {error && <div className="row__actions"><p className="studio-error" role="alert">{error}</p><button type="button" className="btn" disabled={busy} onClick={() => void act(() => read(true))}>Refresh setup</button></div>}
      {!review && <p role="status">{error ? 'Provider setup could not be loaded.' : 'Reading local provider setup…'}</p>}
      {(review || remote) && <div className="rowlist settings-group remote-providers__card">
        {review && <div className="row remote-providers__row">
          <div className="row__main">
            <div className="row__t">{review.source === 'remote' ? 'Remote credentials' : review.source === 'local' && (review.expiresAt ?? 0) > Date.now() ? 'Local credentials · access enabled' : 'Local credentials · access needs renewal'}</div>
            <div className="row__s">Code and tools run on {review.destination} · <bdi>{review.workspace}</bdi></div>
            <div className="row__s">{review.source === 'remote' ? `Uses the host’s own saved setup (${review.remoteProfile || 'no profile reported'}). Copy accounts to the host below, or review local access to keep credentials on ${machine}.` : `Provider requests and sign-in run on ${machine}. Access runs until ${review.expiresAt ? new Date(review.expiresAt).toLocaleString() : 'this window disconnects'} and renews while this window stays connected. Remote credentials are never used as a fallback.`}</div>
          </div>
          <div className="settings-row-actions">
            {!editing && <button type="button" className="btn" disabled={busy} onClick={() => void act(async () => { setConfirmRevoke(false); await read(true); setEditing(true) })}>Review local provider access</button>}
            {!editing && review.source === 'local' && (confirmRevoke ? <>
              <button type="button" className="btn btn--danger" disabled={busy} onClick={() => { setConfirmRevoke(false); void act(() => remote!('provider-revoke', { sessionKey: review.sessionKey })) }}>Confirm revoke</button>
              <button type="button" className="btn" disabled={busy} onClick={() => setConfirmRevoke(false)}>Cancel</button>
            </> : <button type="button" className="btn" disabled={busy} onClick={() => setConfirmRevoke(true)}>Revoke local access</button>)}
            <button type="button" className="btn btn--ghost" disabled={busy} title="Refresh provider status" onClick={() => void act(() => read())}>Refresh</button>
          </div>
        </div>}
        {review && accounts && <div className="row remote-providers__row">
          <div className="row__main">
            <div className="row__t">Copy accounts to this host</div>
            <div className="row__s">Copies every signed-in account and saved key from {machine} to {review.destination}. You review the list before anything is sent.</div>
          </div>
          <div className="settings-row-actions"><button type="button" className="btn" disabled={busy || review.running || syncAll !== null} onClick={() => void reviewAll()}>Sync all</button></div>
        </div>}
        {remote && <div className="row remote-providers__row">
          <div className="row__main">
            <div className="row__t">Antigravity CLI</div>
            <div className="row__s">Optional and never installed automatically on SSH hosts. Installing is subject to the{' '}<a href={AGY_TERMS_URL} target="_blank" rel="noreferrer">Google Antigravity Terms of Service</a>.</div>
            {agyInstallNotice && <div role="status" className="row__s">{agyInstallNotice}</div>}
          </div>
          <div className="settings-row-actions"><button type="button" className="btn" disabled={busy || agyInstalling} onClick={() => void installRemoteAgy()}>{agyInstalling ? 'Installing Antigravity…' : 'Install Antigravity on SSH host'}</button></div>
        </div>}
      </div>}
      {review && editing && (
          <fieldset disabled={busy}>
            <legend>Share selected local providers with this task and its agents</legend>
            <p>Keys stay on {machine}. Updated saved keys apply to new requests for the same provider and endpoint. Access lasts up to eight hours and is not saved across app restarts.</p>
            <div className="remote-providers__list">{review.profiles.map(p => (
              <label key={p.name} className="remote-providers__choice">
                <input type="checkbox" checked={selected.includes(p.name)} disabled={!p.supported} onChange={e => { const names = e.target.checked ? [...selected, p.name] : selected.filter(n => n !== p.name); setSelected(names); if (!names.includes(primary)) setPrimary(names[0] ?? '') }} />
                <span><strong>{p.name}</strong> · {p.model}<small>{p.credentialSource}{!p.supported ? ` · ${p.setup}` : ''}</small></span>
              </label>
            ))}</div>
            {!review.profiles.length && <p>No local profiles. Open a local workspace’s Models &amp; Providers settings to add one.</p>}
            <div className="field"><span id="remote-primary-profile" className="tiercard__label">Primary profile</span><SelectField ariaLabelledBy="remote-primary-profile" listLabel="Primary profile" value={primary} disabled={busy || !selected.length} options={selected.map(n => ({ value: n, label: n }))} onChange={setPrimary} /></div>
            <div className="field"><span id="remote-access-duration" className="tiercard__label">Access duration</span><SelectField ariaLabelledBy="remote-access-duration" listLabel="Access duration" value={String(minutes)} disabled={busy} options={DURATION_OPTIONS} onChange={v => setMinutes(Number(v))} /></div>
            <p className="studio-muted">Per provider: 10,000 requests, 16 concurrent requests, and 32,768 output tokens per request where supported. Readiness is configured, not verified by a live provider call.</p>
            {needsControlled && <label className="remote-providers__choice"><input type="checkbox" checked={controlled} onChange={e => setControlled(e.target.checked)} /><span>Allow subscription providers to control output length; the token cap does not apply to them.</span></label>}
            {review.running && <p role="status">This task or its agents are working. Wait until they finish before changing its provider source.</p>}
            <div className="row__actions">
              <button type="button" className="btn btn--solid" disabled={review.running || !selected.length || !primary || selected.length > 32 || Boolean(needsControlled && !controlled)} onClick={() => void act(async () => { const r = await remote!('provider-share', { consent: true, review: review.review, profiles: selected, profile: primary, minutes, providerControlledOutput: controlled }) as { ok?: boolean; error?: string }; if (r.ok !== true) throw new Error(r.error || 'Could not share local providers.'); if (alive.current) setEditing(false) })}>Enable local access for this task</button>
              <button type="button" className="btn" onClick={() => setEditing(false)}>Cancel</button>
            </div>
          </fieldset>
      )}
      {syncAll && (
        <ActionDialog title={syncAll.phase === 'done' ? 'Providers synced' : `Sync all providers to ${syncAll.destination || 'this SSH host'}`}
          confirmLabel={syncAll.phase === 'done' ? 'Done' : `Sync ${syncCount} ${syncCount === 1 ? 'account' : 'accounts'}`}
          busyLabel="Syncing accounts…" busy={syncAll.phase === 'working'} done={syncAll.phase === 'done'} error={syncAll.error}
          disabled={syncAll.phase === 'reviewing' || (syncAll.phase === 'ready' && !syncAll.items.some(i => i.review))}
          onConfirm={() => void confirmAll()} onCancel={() => setSyncAll(null)}>
          {syncAll.phase === 'reviewing' ? <p role="status">Preparing a transfer review for each account…</p> : <>
            <ul className="remote-providers__synclist">{syncAll.items.map(i => <li key={i.account.id}><strong>{i.account.label}</strong> · {i.account.profileName}{i.done ? ' · synced' : i.error ? ` · ${i.error}` : syncAll.phase === 'working' ? ' · …' : ''}</li>)}</ul>
            {syncAll.phase === 'ready' && <p className="studio-muted">Each account’s credential and linked profile are sent over SSH. Same-named remote profiles are replaced.</p>}
          </>}
        </ActionDialog>
      )}
    </section>
  )
}
