// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { HubRequestError } from '../../client/hubConnection.js'
import {
  isSlackClientValue, isSlackConfigToken, isSlackUserId, sameSlackContact, SLACK_CONFIG_TOKEN_PAGE, slackAppManifest, slackCreateAppUrl, slackUnavailable,
  type SlackContact, type SlackDm, type SlackDraft, type SlackIdentity, type SlackStatus, type SupervisorSlackClient,
} from '../../client/supervisorSlack.js'
import { copyToClipboard } from './CopyButton.js'
import { SelectField } from './SelectField.js'

const SLACK_UNAVAILABLE = 'Managed Slack sign-in is currently unavailable.'
const HUB_TOO_OLD = 'Your Hub runs an older Xerxes that can’t connect Slack from this app. Update the Hub, then press Refresh.'
const NO_HTTPS = 'Slack needs this Hub’s HTTPS address to send you back after signing in, and the Hub has none. Give the Hub a public HTTPS address, then press Refresh.'
const SLACK_EXPIRED = 'Slack sign-in expired. Start again to connect.', SLACK_DENIED = 'Slack sign-in was declined. Nothing was connected.'
const REPLY_MODES = [{ value: 'draft', label: 'Drafts for review' }, { value: 'auto', label: 'Auto-reply' }] as const

export function setupError(r: unknown): string {
  if (r instanceof HubRequestError) {
    if (r.code === 'unknown_method' || (r.code === 'invalid_request' && r.message.startsWith('unknown hub method'))) return HUB_TOO_OLD
    if (r.code === 'invalid_request' || r.code === 'conflict' || r.code === 'unconfigured') return r.message
    if (r.code === 'unavailable' || r.code === 'rate_limited' || r.code === 'timeout') return /try again/iu.test(r.message) ? r.message : `${r.message} Try again in a moment.`
  }
  return r instanceof Error && (r.message.startsWith('Paste the Client ID') || r.message.startsWith('Paste the Access Token')) ? r.message : 'Could not save the Slack app. Press Refresh to check the Hub, then try again.'
}
export class BrowserNotOpenedError extends Error { constructor() { super('Browser not opened'); this.name = 'BrowserNotOpenedError' } }
export const connectError = (r: unknown): string => r instanceof BrowserNotOpenedError ? 'Could not open Slack in your browser. Click Sign in with Slack to try again.'
  : slackUnavailable(r) ? SLACK_UNAVAILABLE : r instanceof HubRequestError && r.code === 'conflict' ? r.message : 'Could not open Slack sign-in. Refresh to check its status before trying again.'

export type SlackSignInOutcome = { readonly kind: 'abandoned' } | { readonly kind: 'expired'; readonly note: string }
  | { readonly kind: 'opened'; readonly until: number; readonly note: string; readonly pairing?: { readonly origin: string; readonly code: string } }

export async function launchSlackSignIn(opts: { readonly client: Pick<SupervisorSlackClient, 'connect'>; readonly openOAuth: (url: string) => Promise<boolean>; readonly current: () => boolean; readonly now?: () => number }): Promise<SlackSignInOutcome> {
  const { url, expiresAt, pairingCode } = await opts.client.connect()
  if (!opts.current()) return { kind: 'abandoned' }
  const now = (opts.now ?? Date.now)(), deadline = expiresAt ?? now + (pairingCode === undefined ? 120_000 : 10 * 60_000)
  if (deadline <= now) return { kind: 'expired', note: SLACK_EXPIRED }
  let opened = false; try { opened = await opts.openOAuth(url) } catch { opened = false }
  if (!opened) throw new BrowserNotOpenedError()
  if (!opts.current()) return { kind: 'abandoned' }
  return { kind: 'opened', until: deadline, note: 'Finish signing in to Slack in your browser, then return here to confirm your account.', ...(pairingCode === undefined ? {} : { pairing: { origin: new URL(url).origin, code: pairingCode } }) }
}

export function SlackAppSetup({ redirectUrl, disabled, openApp, openTokenPage, onCreate, onSave }: {
  readonly redirectUrl: string; readonly disabled: boolean; readonly openApp: () => void; readonly openTokenPage: () => void
  readonly onCreate: (configToken: string) => void; readonly onSave: (app: { readonly clientId: string; readonly clientSecret: string }) => void
}): ReactElement {
  const [configToken, setConfigToken] = useState(''), [clientId, setClientId] = useState(''), [secret, setSecret] = useState(''), [copied, setCopied] = useState<string>()
  const baseId = useId(), tok = configToken.trim(), tokOk = isSlackConfigToken(tok), tokBad = Boolean(tok && !tokOk), id = clientId.trim(), val = secret.trim(), ok = isSlackClientValue(id) && isSlackClientValue(val)
  return (
    <div className="xslack__card xslack__setup">
      <form className="xslack__auto" aria-label="Set up Slack automatically" onSubmit={e => { e.preventDefault(); if (!disabled && tokOk) { setConfigToken(''); onCreate(tok) } }}>
        <p>One-time setup. XERXES creates its Slack app for you, then you approve it in Slack.</p>
        <ol className="xslack__steps">
          <li><strong>Get a configuration token from Slack.</strong><span>On the page that opens, scroll to <em>Your App Configuration Tokens</em>, choose <em>Generate Token</em>, pick your workspace, then copy the <em>Access Token</em>.</span><div className="xslack__actions"><button type="button" className="btn" disabled={disabled} onClick={openTokenPage}>Open Slack token page</button></div></li>
          <li>
            <strong>Paste it and let XERXES do the rest.</strong><span>It starts with <code>xoxe.xoxp-</code>. It’s used once to create the app and isn’t stored.</span>
            <label className="sr-only" htmlFor={`${baseId}-token`}>Slack configuration token</label>
            <div className="xslack__fields">
              <input id={`${baseId}-token`} type="password" aria-label="Slack configuration token" value={configToken} placeholder="xoxe.xoxp-…" autoComplete="off" spellCheck={false} aria-invalid={tokBad ? true : undefined} {...(tokBad ? { 'aria-describedby': `${baseId}-token-err` } : {})} disabled={disabled} onChange={e => setConfigToken(e.target.value)} />
              <button type="submit" className="btn btn--solid" disabled={disabled || !tokOk}>Set up automatically</button>
            </div>
            {tokBad && <span id={`${baseId}-token-err`} role="alert" className="studio-error">That isn’t a configuration token. Copy the <em>Access Token</em> (not the Refresh Token); it starts with <code>xoxe.xoxp-</code>.</span>}
          </li>
        </ol>
      </form>
      <details className="xslack__manual">
        <summary>Set it up by hand instead</summary>
        <form aria-label="Set up your XERXES Slack app by hand" onSubmit={e => { e.preventDefault(); if (!disabled && ok) { setSecret(''); onSave({ clientId: id, clientSecret: val }) } }}>
          <ol className="xslack__steps">
            <li>
              <strong>Create your XERXES app in Slack.</strong><span>Slack opens with everything filled in. Pick your workspace, choose <em>Next</em>, then <em>Create</em>.</span>
              <div className="xslack__actions"><button type="button" className="btn" disabled={disabled} onClick={openApp}>Create XERXES app in Slack</button><button type="button" className="btn" disabled={disabled} onClick={() => void copyToClipboard(slackAppManifest(redirectUrl)).then(c => setCopied(c ? 'Manifest copied.' : 'Could not copy the manifest.'))}>Copy manifest</button></div>
              <span className="studio-muted">If Slack opens without the details, choose <em>From a manifest</em> and paste the copied manifest.</span>
              {copied && <span className="studio-muted" role="status">{copied}</span>}
            </li>
            <li>
              <strong>Paste its Client ID and Client Secret.</strong><span>They’re on the app’s <em>Basic Information</em> page under <em>App Credentials</em>. Choose <em>Show</em> to see the secret.</span>
              <div className="xslack__fields">
                <label className="sr-only" htmlFor={`${baseId}-cid`}>Slack Client ID</label><input id={`${baseId}-cid`} aria-label="Slack Client ID" value={clientId} placeholder="Client ID" autoComplete="off" spellCheck={false} disabled={disabled} onChange={e => setClientId(e.target.value)} />
                <label className="sr-only" htmlFor={`${baseId}-sec`}>Slack Client Secret</label><input id={`${baseId}-sec`} type="password" aria-label="Slack Client Secret" value={secret} placeholder="Client Secret" autoComplete="off" spellCheck={false} disabled={disabled} onChange={e => setSecret(e.target.value)} />
                <button type="submit" className="btn btn--solid" disabled={disabled || !ok}>Save</button>
              </div>
            </li>
          </ol>
        </form>
      </details>
      <p className="studio-muted">XERXES acts as you in Slack (no bot), only in direct messages with people you approve, and replies start as drafts for your review. The app’s secret stays on your Hub.</p>
    </div>
  )
}

function useSlackRequest(): { readonly busy: boolean; readonly run: (work: (current: () => boolean) => Promise<void>, onError: (error: unknown) => void) => void } {
  const scope = useRef<object | undefined>(undefined), pending = useRef(false), [busy, setBusy] = useState(false)
  useEffect(() => { scope.current = {}; pending.current = false; return () => { scope.current = undefined } }, [])
  const run = useCallback((work: (cur: () => boolean) => Promise<void>, onError: (err: unknown) => void): void => {
    const tok = scope.current
    if (tok === undefined || pending.current) return
    const cur = (): boolean => scope.current === tok
    pending.current = true; setBusy(true)
    void work(cur).catch(err => { if (cur()) onError(err) }).finally(() => { if (cur()) { pending.current = false; setBusy(false) } })
  }, [])
  return { busy, run }
}

const ExactIds = ({ contact }: { readonly contact: SlackIdentity }): ReactElement => <span className="xslack__ids">Workspace <code>{contact.team_id}</code> · Member <code>{contact.user_id}</code></span>
const ConfirmSlack = ({ title, children, action, destructive = false, disabled, onCancel, onConfirm }: { readonly title: string; readonly children: ReactNode; readonly action: string; readonly destructive?: boolean; readonly disabled: boolean; readonly onCancel: () => void; readonly onConfirm: () => void }): ReactElement => (
  <section className="xslack__card xslack__confirm" aria-label={title}>
    <h4>{title}</h4>{children}
    <div className="xslack__actions"><button type="button" className="btn" disabled={disabled} onClick={onCancel}>Cancel</button><button type="button" className={destructive ? 'btn btn--danger' : 'btn btn--solid'} disabled={disabled} onClick={onConfirm}>{action}</button></div>
  </section>
)

type Change = { kind: 'disconnect' } | { kind: 'remove_app' } | { kind: 'add'; contact: SlackIdentity } | { kind: 'remove' | 'auto'; contact: SlackContact }

export function SupervisorSlack({ client, openOAuth }: { readonly client: SupervisorSlackClient; readonly openOAuth: (url: string) => Promise<boolean> }): ReactElement {
  const { run, busy } = useSlackRequest()
  const [status, setStatus] = useState<SlackStatus>(), [error, setError] = useState<string>(), [oauthUntil, setOAuthUntil] = useState(0)
  const [oauthNote, setOAuthNote] = useState<string>(), [pairing, setPairing] = useState<{ origin: string; code: string }>()
  const [userId, setUserId] = useState(''), [change, setChange] = useState<Change>(), [selected, setSelected] = useState<SlackContact>()
  const account = status?.connection ?? null, pending = status?.pending_identity, appSource = status?.app
  const redirectUrl = status?.redirect_url ?? undefined, browserSignIn = status?.browser_sign_in ?? status?.configured ?? false
  const contact = selected === undefined ? undefined : status?.contacts.find(r => sameSlackContact(r, selected))

  const clearOAuth = (note?: string): void => { setOAuthUntil(0); setOAuthNote(note); setPairing(undefined) }
  const accept = useCallback((next: SlackStatus): void => {
    setStatus(next)
    if (next.connection !== null || next.pending_identity !== undefined || !next.configured) clearOAuth(undefined)
    else if (next.oauth_status === 'denied' || next.oauth_status === 'expired') clearOAuth(next.oauth_status === 'denied' ? SLACK_DENIED : SLACK_EXPIRED)
  }, [])
  const refresh = useCallback((): void => {
    run(async cur => { setChange(undefined); const n = await client.status(); if (cur()) { accept(n); setError(undefined) } },
      r => { setStatus(undefined); setError(slackUnavailable(r) ? SLACK_UNAVAILABLE : 'Could not read Slack status from the Hub.') })
  }, [accept, client, run])
  useEffect(refresh, [refresh])
  useEffect(() => {
    if (oauthUntil === 0 || busy) return
    const t = setTimeout(() => { if (Date.now() >= oauthUntil) clearOAuth('Slack sign-in took too long. Refresh its status or start again.'); refresh() }, Math.max(0, Math.min(3_000, oauthUntil - Date.now())))
    return () => clearTimeout(t)
  }, [busy, oauthUntil, refresh])

  const idleApp = account === null && pending === undefined && oauthUntil === 0
  const beginSignIn = async (cur: () => boolean): Promise<void> => {
    setPairing(undefined)
    const out = await launchSlackSignIn({ client, openOAuth, current: cur })
    if (!cur() || out.kind === 'abandoned') return
    if (out.kind === 'expired') { setOAuthUntil(0); setOAuthNote(out.note) } else { setOAuthUntil(out.until); setPairing(out.pairing); setOAuthNote(out.note) }
  }
  const openExt = (url: string, errText: string): void => run(async () => { setError(undefined); if (!(await openOAuth(url))) throw new BrowserNotOpenedError() }, () => setError(errText))
  const runApp = (fn: () => Promise<SlackStatus>, after?: (c: () => boolean) => Promise<void>): void => {
    if (idleApp) run(async cur => { setError(undefined); setOAuthNote(undefined); const n = await fn(); if (cur()) { accept(n); await after?.(cur) } }, r => setError(setupError(r)))
  }
  const mutate = (fn: () => Promise<SlackStatus>): void => run(
    async cur => { setChange(undefined); setError(undefined); const n = await fn(); if (cur()) { accept(n); setUserId('') } },
    () => { setStatus(undefined); setSelected(undefined); setError('The Hub did not confirm the change. Refresh to check its current state; nothing will be retried automatically.') },
  )

  if (contact !== undefined) return <SlackDirectMessage key={`${account?.user_id}:${contact.team_id}:${contact.user_id}`} contact={contact} client={client} onBack={() => { setSelected(undefined); refresh() }} />
  const matchListed = status?.contacts.some(r => r.user_id === userId.trim()) ?? false, locked = busy || change !== undefined

  return (
    <section className="xslack" aria-label="Slack controls" aria-busy={busy}>
      <header className="xslack__head"><div><h2>Slack</h2><p>Only the Hub owner can manage Slack contacts</p></div><button type="button" className="btn" onClick={refresh} disabled={busy}>Refresh</button></header>
      {error && <p className="notice is-error" role="alert">{error}</p>}
      {status === undefined ? (!error && <p role="status">Reading Slack status…</p>) : <>
        <div className="xslack__card xslack__row">
          <div>
            <h3>{account !== null ? account.team_name || 'Connected to Slack' : pending !== undefined ? 'Awaiting confirmation' : 'Not connected'}</h3>
            {account !== null && <ExactIds contact={account} />}
            {account === null && pending === undefined && <p>{browserSignIn ? 'Sign in with Slack to connect XERXES as you.' : appSource === 'none' ? (redirectUrl === undefined ? NO_HTTPS : 'Set up your XERXES Slack app once. After that, connecting is one click.') : HUB_TOO_OLD}</p>}
          </div>
          {account !== null ? <button type="button" className="btn" disabled={locked} onClick={() => setChange({ kind: 'disconnect' })}>Disconnect</button>
            : pending === undefined && browserSignIn ? <button type="button" className="btn btn--solid" disabled={locked || oauthUntil > 0} onClick={() => { if (browserSignIn && idleApp) run(async cur => { setError(undefined); setOAuthNote(undefined); await beginSignIn(cur) }, r => { setOAuthUntil(0); setPairing(undefined); setError(connectError(r)) }) }}>Sign in with Slack</button> : null}
        </div>
        {idleApp && appSource === 'none' && redirectUrl !== undefined && (
          <SlackAppSetup redirectUrl={redirectUrl} disabled={locked}
            openApp={() => openExt(slackCreateAppUrl(redirectUrl), 'Could not open Slack in your browser. Use Copy manifest and create the app at api.slack.com/apps.')}
            openTokenPage={() => openExt(SLACK_CONFIG_TOKEN_PAGE, 'Could not open Slack in your browser. Open api.slack.com/apps and generate a configuration token there.')}
            onCreate={tok => runApp(() => client.createApp(tok), async cur => { try { await beginSignIn(cur) } catch { if (cur()) clearOAuth('Your XERXES Slack app is ready. Click Sign in with Slack to connect.') } })}
            onSave={app => runApp(() => client.saveApp(app))} />
        )}
        {idleApp && appSource === 'saved' && <p className="studio-muted xslack__appnote">Using your XERXES Slack app.{' '}<button type="button" className="btn btn--link" disabled={locked} onClick={() => setChange({ kind: 'remove_app' })}>Remove saved app</button></p>}
        {account === null && change?.kind === 'remove_app' && <ConfirmSlack title="Remove saved Slack app?" action="Remove saved app" destructive disabled={busy} onCancel={() => setChange(undefined)} onConfirm={() => { setChange(undefined); runApp(() => client.removeApp()) }}><p>This removes the saved Slack app credentials from the Hub. You can connect another app afterward.</p></ConfirmSlack>}
        {pending !== undefined && (
          <section className="xslack__card xslack__confirm" aria-label="Confirm your Slack account">
            <h4>Confirm your Slack account</h4><ExactIds contact={pending} />
            <p>Confirm only if these IDs match the Slack workspace and account you just authorized. If they don’t match, do not confirm.</p>
            <button type="button" className="btn btn--solid" disabled={busy} onClick={() => run(async cur => { setError(undefined); const n = await client.confirmConnection(pending); if (cur()) accept(n) }, () => { setStatus(undefined); setError('Could not confirm this Slack account. Refresh to check whether the request expired or the account is connected.') })}>Confirm Slack account</button>
          </section>
        )}
        {pairing !== undefined && <section className="xslack__card" aria-label="Slack pairing code"><h4>Slack pairing code</h4><p>Enter this code only on <strong>{pairing.origin}</strong> in the browser. Do not share it.</p><code>{pairing.code}</code></section>}
        {oauthNote && <p className="notice" role="status">{oauthNote}</p>}
        {account !== null && change?.kind === 'disconnect' && <ConfirmSlack title="Disconnect this Slack account?" action="Disconnect Slack" destructive disabled={busy} onCancel={() => setChange(undefined)} onConfirm={() => mutate(() => client.disconnect(account))}><ExactIds contact={account} /><p>XERXES will stop replying and drafting in this workspace.</p></ConfirmSlack>}
        {account !== null && <>
          <div className="xslack__list">
            <h3>Approved contacts</h3>
            {!status.contacts.length && <p className="studio-muted">No contacts yet. Add someone by their exact Slack member ID.</p>}
            {status.contacts.map(row => (
              <div className="xslack__card xslack__row" key={row.user_id}>
                <div><strong>{row.display_name || row.user_id}</strong><ExactIds contact={row} /></div>
                <div className="xslack__actions">
                  <SelectField ariaLabel={`Reply mode for ${row.user_id}`} listLabel={`Reply mode for ${row.user_id}`} value={row.mode} disabled={locked} options={REPLY_MODES} onChange={v => { if (v === 'auto') setChange({ kind: 'auto', contact: row }); else mutate(() => client.mode(row, 'draft')) }} />
                  <button type="button" className="btn" aria-label={`Open DM with ${row.user_id}`} disabled={locked} onClick={() => setSelected(row)}>Open DM</button>
                  <button type="button" className="btn" aria-label={`Remove ${row.user_id}`} disabled={locked} onClick={() => setChange({ kind: 'remove', contact: row })}>Remove</button>
                </div>
              </div>
            ))}
            {(change?.kind === 'remove' || change?.kind === 'auto') && (
              <ConfirmSlack title={change.kind === 'remove' ? 'Remove this contact?' : 'Allow automatic Slack replies?'} action={change.kind === 'remove' ? 'Remove contact' : 'Enable auto-reply'} destructive={change.kind === 'remove'} disabled={busy}
                onCancel={() => setChange(undefined)} onConfirm={() => mutate(() => change.kind === 'remove' ? client.remove(change.contact) : client.mode(change.contact, 'auto'))}>
                <strong>{change.contact.display_name || change.contact.user_id}</strong><ExactIds contact={change.contact} />
                <p>{change.kind === 'remove' ? 'XERXES will stop replying to this contact.' : 'XERXES can send replies to this contact without asking you to review them.'}</p>
              </ConfirmSlack>
            )}
          </div>
          <form className="xslack__card" aria-label="Add Slack contact" onSubmit={e => { e.preventDefault(); if (!locked && !matchListed && isSlackUserId(userId.trim())) run(async cur => { setError(undefined); const f = await client.lookup({ team_id: account.team_id, user_id: userId.trim() }); if (cur()) setChange({ kind: 'add', contact: f }) }, () => setError('No exact match could be verified. Check the Slack workspace and member IDs.')) }}>
            <h3>Add a contact</h3><p>In Slack, open the person’s profile and copy their member ID. The workspace ID is <code>{account.team_id}</code>.</p>
            <label htmlFor="xslack-member">Slack member ID</label>
            <div className="xslack__actions">
              <input id="xslack-member" value={userId} placeholder="U… or W…" autoComplete="off" spellCheck={false} disabled={locked} aria-invalid={matchListed ? true : undefined} {...(matchListed ? { 'aria-describedby': 'xslack-member-note' } : {})} onChange={e => setUserId(e.target.value)} />
              <button type="submit" className="btn" disabled={locked || matchListed || !isSlackUserId(userId.trim())}>Look up exact ID</button>
            </div>
            {matchListed && <p id="xslack-member-note" className="studio-muted">This member is already on the list.</p>}
          </form>
          {change?.kind === 'add' && <ConfirmSlack title="Confirm this Slack contact" action="Add contact" disabled={busy} onCancel={() => setChange(undefined)} onConfirm={() => mutate(() => client.confirm(change.contact))}><strong>{change.contact.display_name || change.contact.user_id}</strong><ExactIds contact={change.contact} /><p>Verify both IDs before adding. Replies start as drafts for review.</p></ConfirmSlack>}
        </>}
      </>}
    </section>
  )
}

export function SlackDirectMessage({ client, contact, onBack }: { readonly client: SupervisorSlackClient; readonly contact: SlackContact; readonly onBack: () => void }): ReactElement {
  const { run, busy } = useSlackRequest()
  const [dm, setDm] = useState<SlackDm>(), [review, setReview] = useState<SlackDraft>(), [error, setError] = useState<string>(), [sent, setSent] = useState(false)
  const refresh = useCallback(() => run(async cur => { setReview(undefined); setSent(false); const r = await client.dm(contact); if (cur()) { setDm(r); setError(undefined) } }, () => { setDm(undefined); setError('Could not read this Slack DM. Refresh to try again.') }), [client, contact, run])
  useEffect(refresh, [refresh])
  const send = (d: SlackDraft): void => {
    if (!dm || !sameSlackContact(dm, contact) || !dm.drafts.some(r => r.id === d.id && r.text === d.text)) return
    run(async cur => { setReview(undefined); setSent(false); const r = await client.send(contact, d); if (cur()) { setDm(r); setSent(true) } }, () => { setDm(undefined); setError('The Hub did not confirm whether this draft was sent. Refresh and check the DM before taking any further action. Nothing was retried.') })
  }
  const who = contact.display_name || contact.user_id
  return (
    <section className="xslack" aria-label="Private Slack direct message" aria-busy={busy}>
      <header className="xslack__head"><div><h2>{who}</h2><ExactIds contact={contact} /></div><div className="xslack__actions"><button type="button" className="btn" onClick={onBack} disabled={busy}>Back to Slack</button><button type="button" className="btn" onClick={refresh} disabled={busy}>Refresh DM</button></div></header>
      <p className="studio-muted">Private direct message · Separate from XERXES Chat and Activity</p>
      {error && <p role="alert" className="notice is-error">{error}</p>}
      {sent && <p role="status" className="notice">Draft sent to Slack.</p>}
      {dm === undefined ? (!error && <p role="status">Opening Slack DM…</p>) : <>
        <div className="xslack__list" aria-label="Slack messages">
          <h3>Messages</h3>
          {!dm.messages.length ? <p className="studio-muted">No messages yet.</p> : dm.messages.map(m => (
            <article className="xslack__card" key={m.id}><div className="xslack__message-meta"><strong>{m.direction === 'inbound' ? who : 'XERXES'}</strong>{Number.isFinite(Date.parse(m.created_at)) && <time dateTime={m.created_at}>{new Date(m.created_at).toLocaleString()}</time>}</div><p className="xslack__text">{m.text}</p></article>
          ))}
        </div>
        <div className="xslack__list" aria-label="Slack drafts">
          <h3>Drafts for review</h3>
          {!dm.drafts.length ? <p className="studio-muted">No pending drafts.</p> : dm.drafts.map(d => review?.id === d.id
            ? <ConfirmSlack key={d.id} title="Review before sending" action="Send to Slack" disabled={busy} onCancel={() => setReview(undefined)} onConfirm={() => send(review)}><p>Send to <strong>{who}</strong></p><ExactIds contact={contact} /><p className="xslack__text">{review.text}</p></ConfirmSlack>
            : <article className="xslack__card" key={d.id}><p className="xslack__text">{d.text}</p><button type="button" className="btn" title={review !== undefined ? 'Finish or cancel the open draft review first' : undefined} disabled={busy || review !== undefined} onClick={() => setReview(d)}>Review draft</button></article>)}
        </div>
      </>}
    </section>
  )
}
