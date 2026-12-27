// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Pick a cloud model, then how to reach it. The list shows models by their
 * real names; the next step shows only the sources that serve the one picked:
 * an account to sign in to, an API key, OpenRouter, or an address of your own.
 * First launch, the message box and Settings all use this one flow.
 */

import { useCallback, useEffect, useId, useMemo, useRef, useState, type FormEvent, type ReactElement } from 'react'

import { Icon } from './Icon.js'
import {
  ALL_SOURCES, byMaker, findModel, modelKey, modelRows, shortlist, sourceChoices, sourceIdentity, sourceName, sourceProfileName, sourcesFor, tidyEndpoint,
  type FeaturedMaker, type ModelRow, type SignedOutSource, type SourceModels, type SourceOption, type WantedModel,
} from './modelSources.js'
import { desktopError } from './desktopRpc.js'
import { store, type PickerProfile } from './store.js'
import type { ModelChoice, ProviderRow, ProviderTypeRow } from './types.js'

export interface ModelPick { readonly profile: string; readonly model: string; readonly name: string; readonly source: string }

export type ChooserStep =
  | { readonly at: 'models' }
  | { readonly at: 'sources'; readonly wanted?: WantedModel }
  | { readonly at: 'connect'; readonly option: SourceOption; readonly wanted?: WantedModel }
  | { readonly at: 'offer'; readonly source: SourceModels; readonly wanted?: WantedModel }
  /** Connecting alone: saved, and nothing else changed. */
  | { readonly at: 'connected'; readonly source: SourceModels }

interface PickModelProps {
  readonly featured: readonly FeaturedMaker[]; readonly sources: readonly SourceModels[]; readonly loading: boolean
  /** Accounts set up here whose sign-in is missing or has ended. */
  readonly signedOut?: readonly SignedOutSource[]
  readonly providers: readonly ProviderRow[]; readonly providerTypes: readonly ProviderTypeRow[]
  /** The model in use, by `modelKey`, and the source it runs through. */
  readonly inUse?: string; readonly inUseProfile?: string
  /** First launch asks how to connect every time; the message box takes a connected source as the answer. */
  readonly alwaysAskSource?: boolean
  readonly busy?: boolean; readonly initialStep?: ChooserStep
  /** Where Back leads from the first step, when something came before it. */
  readonly onBack?: () => void
  readonly onPick: (pick: ModelPick) => void
  /** Connect a source without using it: Settings says so and leaves the mode and model alone. Called when that is done. */
  readonly onConnected?: () => void
  /** What picking a model also changes, said above the list. */
  readonly pickNote?: string
}

/** The connected cloud sources with their models, loaded while `active`. With `ask` off they are only named: none of them is contacted. */
export function useConnectedSources(active: boolean, scope: string, ask = true): { readonly sources: readonly PickerProfile[]; readonly signedOut: readonly SignedOutSource[]; readonly loading: boolean; readonly error: string; readonly reload: () => void } {
  const [sources, setSources] = useState<readonly PickerProfile[]>([]), [signedOut, setSignedOut] = useState<readonly SignedOutSource[]>([]), [loading, setLoading] = useState(false), [error, setError] = useState(''), [revision, setRevision] = useState(0)
  useEffect(() => {
    if (!active) return
    const request = new AbortController()
    setLoading(true); setError('')
    void store.loadPickerProfiles(request.signal, (rows, out) => { setSources(rows); setSignedOut(out) }, false, { connectedOnly: true, listOnly: !ask })
      .catch(e => { if (!request.signal.aborted) setError(desktopError(e)) })
      .finally(() => { if (!request.signal.aborted) setLoading(false) })
    return () => request.abort()
  }, [active, scope, revision, ask])
  return { sources, signedOut, loading, error, reload: useCallback(() => setRevision(r => r + 1), []) }
}

const TITLES: Readonly<Record<ChooserStep['at'], string>> = { models: 'Choose a model', sources: 'How do you want to connect?', connect: 'Connect', offer: 'Choose a model', connected: 'Connected' }

export function PickModel(props: PickModelProps): ReactElement {
  const { featured, sources, onPick } = props
  const [step, setStep] = useState<ChooserStep>(props.initialStep ?? { at: 'models' }), start = useRef(step), heading = useRef<HTMLHeadingElement>(null), first = useRef(true)
  // Each step replaces the last, so the heading takes focus: a screen reader hears where it is, and the keyboard starts there.
  useEffect(() => { if (first.current) { first.current = false; return } heading.current?.focus() }, [step.at])

  const pick = (row: ModelRow, source = row.sources[0]!): void => onPick({ profile: source.profile, model: source.model, name: row.name, source: source.name })
  const arrived = (profile: string, label: string, provider: string, models: readonly ModelChoice[], wanted?: WantedModel): void => {
    const source: SourceModels = { name: profile, label, provider, active: false, models }
    if (props.onConnected) { props.onConnected(); setStep({ at: 'connected', source }); return }
    const found = wanted && findModel(models, wanted.key, featured)
    if (found && wanted) { onPick({ profile, model: found.id, name: wanted.name, source: sourceName(source) }); return }
    const choices = sourceChoices(source, featured)
    // An endpoint with one model leaves nothing to choose.
    if (choices.length === 1 && !wanted) { pick(choices[0]!); return }
    setStep({ at: 'offer', source, ...(wanted ? { wanted } : {}) })
  }

  const back = step.at === 'connected' ? undefined : step.at === 'models' || step === start.current ? props.onBack ?? (step.at === 'models' ? undefined : () => setStep({ at: 'models' })) : (): void => setStep(step.at === 'sources' || (step.at === 'offer' && !step.wanted) ? { at: 'models' } : { at: 'sources', ...(step.wanted ? { wanted: step.wanted } : {}) })
  const title = step.at === 'sources' ? step.wanted ? `How do you want to connect to ${step.wanted.name}?` : 'How do you want to connect?'
    : step.at === 'connect' ? step.option.kind === 'key' ? `Add your ${step.option.name}` : step.option.kind === 'custom' ? 'Connect a custom endpoint' : `Sign in to your ${step.option.name}` : TITLES[step.at]

  return (
    <div className="chooser" data-step={step.at}>
      <div className="chooser__head">
        {back && <button type="button" className="chooser__back" onClick={back} disabled={props.busy}><Icon name="chevron" size={12} /><span>Back</span></button>}
        <h3 ref={heading} tabIndex={-1}>{title}</h3>
      </div>
      {step.at === 'models' && <ModelList {...props} pick={pick} ask={wanted => setStep({ at: 'sources', wanted })} other={() => setStep({ at: 'sources' })} />}
      {step.at === 'sources' && <SourceList {...props} {...(step.wanted ? { wanted: step.wanted } : {})} pick={pick}
        connect={option => setStep({ at: 'connect', option, ...(step.wanted ? { wanted: step.wanted } : {}) })}
        browse={source => setStep({ at: 'offer', source, ...(step.wanted ? { wanted: step.wanted } : {}) })} />}
      {step.at === 'connect' && (step.option.kind === 'claude' || step.option.kind === 'chatgpt'
        ? <SignIn option={step.option} arrived={(profile, provider, models) => arrived(profile, profile, provider, models, step.wanted)} cancel={back!} />
        : <KeyForm option={step.option} providers={props.providers} {...(step.wanted ? { wanted: step.wanted } : {})}
            arrived={(profile, models) => arrived(profile, profile, step.option.provider ?? 'custom', models, step.wanted)} />)}
      {step.at === 'connected' && <div className="chooser__panel">
        <p role="status">{sourceName(step.source)} is connected. Nothing else has changed.</p>
        <div className="chooser__actions"><button type="button" className="btn" disabled={props.busy} onClick={() => setStep({ at: 'offer', source: step.source })}>Use one of its models</button>
          {props.onBack && <button type="button" className="btn btn--ghost" onClick={props.onBack}>Done</button>}</div>
      </div>}
      {step.at === 'offer' && props.pickNote && <p className="chooser__note">{props.pickNote}</p>}
      {step.at === 'offer' && <Offer source={step.source} featured={featured} busy={props.busy === true} {...(step.wanted ? { wanted: step.wanted } : {})} pick={pick} />}
      {sources.length === 0 && props.loading && step.at === 'models' && <p className="chooser__note" role="status">Checking which accounts you are signed in to…</p>}
    </div>
  )
}

const matches = (query: string) => (row: { readonly name: string; readonly key: string }): boolean =>
  query.toLowerCase().split(/\s+/).filter(Boolean).every(word => row.name.toLowerCase().includes(word) || row.key.includes(word))

function ModelList({ featured, sources, loading, inUse = '', inUseProfile = '', alwaysAskSource, busy, pick, ask, other }: PickModelProps & {
  readonly pick: (row: ModelRow) => void; readonly ask: (wanted: WantedModel) => void; readonly other: () => void
}): ReactElement {
  const [query, setQuery] = useState('')
  const rows = useMemo(() => {
    const connected = modelRows(sources, featured), have = new Set(connected.map(row => row.key))
    const open: ModelRow[] = featured.flatMap(maker => maker.models.map(m => ({ key: modelKey(m.id), name: m.name, maker: maker.id, sources: [] }))).filter(row => !have.has(row.key))
    if (query.trim()) return [...connected, ...open].filter(matches(query)).slice(0, 60)
    const order = new Map(featured.flatMap(maker => maker.models.map(m => modelKey(m.id))).map((k, index) => [k, index]))
    return [...shortlist(connected, sources, featured, inUse), ...open].sort((a, b) => (order.get(a.key) ?? 1_000) - (order.get(b.key) ?? 1_000))
  }, [featured, sources, query, inUse])
  const groups = useMemo(() => byMaker(rows), [rows])
  const askHow = (row: ModelRow): void => ask({ key: row.key, name: row.name, maker: row.maker })
  const choose = (row: ModelRow): void => row.sources.length && !alwaysAskSource ? pick(row) : askHow(row)
  return (
    <>
      <label className="chooser__search"><Icon name="search" size={13} /><input role="searchbox" value={query} placeholder="Search models" aria-label="Search models" onChange={e => setQuery(e.currentTarget.value)} /></label>
      <div className="chooser__list" role="group" aria-label="Models">
        {groups.map(group => (
          <section key={group.maker} aria-label={group.name}>
            <h4>{group.name}</h4>
            {group.rows.map(row => {
              const on = row.key === inUse, via = row.sources.find(s => on && s.profile === inUseProfile) ?? row.sources[0]
              return (
                <div key={row.key} className={`chooser__row${on ? ' is-on' : ''}`}>
                  <button type="button" className="chooser__pick" disabled={busy} aria-pressed={on} onClick={() => { if (on) askHow(row); else choose(row) }}>
                    <span className="chooser__name">{row.name}</span>
                    <span className="chooser__via">{via ? via.name : loading ? 'Checking…' : 'Connect'}</span>
                    {on && <Icon name="check" size={13} />}
                  </button>
                  {row.sources.length > 0 && !alwaysAskSource && <button type="button" className="chooser__switch" disabled={busy} aria-label={`Change how ${row.name} connects`} onClick={() => askHow(row)}>Change</button>}
                </div>
              )
            })}
          </section>
        ))}
        {!groups.length && <p className="chooser__note">{query.trim() ? 'No model by that name. Connect another source to see what it offers.' : 'Connect a source to see its models.'}</p>}
      </div>
      <button type="button" className="chooser__other" onClick={other} disabled={busy}><span>Other model or custom endpoint</span><Icon name="chevron" size={12} /></button>
    </>
  )
}

const optionProvider = (option: SourceOption): string => option.kind === 'claude' ? 'claude-code' : option.kind === 'chatgpt' ? 'openai-codex' : option.provider ?? 'custom'

/** Provider types with a fixed address and a key that the short list leaves out. */
export function moreProviders(types: readonly ProviderTypeRow[]): SourceOption[] {
  const listed = new Set(ALL_SOURCES.map(optionProvider))
  return types.filter(t => t.baseUrl.startsWith('https://') && t.apiKeyEnv && !listed.has(t.name))
    .map(t => { const name = sourceName({ name: t.name, label: t.name, provider: t.name }).replace(/ key$/, ''); return { id: `${t.name}-key`, kind: 'key' as const, name: `${name} API key`, detail: new URL(t.baseUrl).host, provider: t.name, baseUrl: t.baseUrl } })
    .sort((a, b) => a.name.localeCompare(b.name))
}

/** What clicking a way to connect does next. */
const connectVerb = (option: SourceOption): string => option.kind === 'key' ? 'Add key' : option.kind === 'custom' ? 'Add address' : 'Sign in'

/**
 * Every way to reach a model, in two groups: what is connected, naming the account or key it is, and what can
 * be added. A model that has only one connection still shows the others, so changing it never needs a hunt.
 */
function SourceList({ sources, signedOut = [], featured, wanted, providerTypes, busy, inUse = '', inUseProfile = '', loading, pick, connect, browse }: PickModelProps & {
  readonly wanted?: WantedModel; readonly pick: (row: ModelRow, source: ModelRow['sources'][number]) => void
  readonly connect: (option: SourceOption) => void; readonly browse: (source: SourceModels) => void
}): ReactElement {
  const [more, setMore] = useState(false)
  const cloud = sources.filter(s => !s.local), row = wanted && modelRows(cloud, featured).find(r => r.key === wanted.key), serving = row?.sources ?? []
  const isAccount = (option: SourceOption): boolean => option.kind === 'claude' || option.kind === 'chatgpt'
  const connectedTo = (option: SourceOption): SourceModels | undefined => cloud.find(s => s.provider === optionProvider(option))
  // A second key replaces the first, so a connected key is only offered once; a second account stands beside the first.
  const others = (wanted ? sourcesFor(wanted.maker) : ALL_SOURCES).filter(o => o.kind === 'custom' || isAccount(o) || (wanted ? !serving.some(s => cloud.find(p => p.name === s.profile)?.provider === optionProvider(o)) : !connectedTo(o)))
  const add = (option: SourceOption): ReactElement => {
    const account = isAccount(option) ? connectedTo(option) : undefined, ended = !account && isAccount(option) && signedOut.some(s => s.provider === optionProvider(option))
    return (
      <button key={option.id} type="button" className="chooser__source" disabled={busy} onClick={() => connect(option)}>
        <span className="chooser__name">{account ? `Another ${option.name}` : option.name}</span>
        <span className="chooser__detail">{account ? 'Sign in with a different one' : option.detail}{ended ? '. You are not signed in.' : ''}</span>
        <span className="chooser__use">{connectVerb(option)}</span>
      </button>
    )
  }
  // Signed in, yet without this model: say so, or the account someone knows they have would seem to be missing.
  const without = wanted ? cloud.filter(s => sourcesFor(wanted.maker).some(o => isAccount(o) && optionProvider(o) === s.provider) && !serving.some(r => r.profile === s.name)) : []
  const whyNot = (source: SourceModels): string => loading ? 'Checking its models…' : source.warning ? 'Signed in, but Xerxes could not get its models just now' : `Signed in, but it does not offer ${wanted?.name}`
  const ready = wanted ? serving.length > 0 : cloud.length > 0
  return (
    <div className="chooser__list" role="group" aria-label="Ways to connect">
      {ready && <section aria-label="Connected">
        <h4>Connected</h4>
        {row && serving.map(source => {
          const full = cloud.find(p => p.name === source.profile), current = row.key === inUse && source.profile === inUseProfile
          return (
            <button key={source.profile} type="button" className="chooser__source is-ready" disabled={busy || current} {...(current ? { 'aria-current': true } : {})} onClick={() => pick(row, source)}>
              <span className="chooser__name">{source.name}</span><span className="chooser__detail">{(full && sourceIdentity(full)) || 'Ready to use'}</span><span className="chooser__use">{current ? 'In use' : 'Use this'}</span>
            </button>
          )
        })}
        {!wanted && cloud.map(source => (
          <button key={source.name} type="button" className="chooser__source is-ready" disabled={busy} onClick={() => browse(source)}>
            <span className="chooser__name">{sourceName(source)}</span><span className="chooser__detail">{sourceIdentity(source) || 'Ready to use'}</span><span className="chooser__use">See its models</span>
          </button>
        ))}
      </section>}
      <section aria-label={ready ? 'Connect another way' : 'Choose one'}>
        {ready && <h4>Connect another way</h4>}
        {!ready && loading && <p className="chooser__note" role="status">Checking which accounts you are signed in to…</p>}
        {without.map(source => (
          <button key={source.name} type="button" className="chooser__source" disabled={busy} onClick={() => browse(source)}>
            <span className="chooser__name">{sourceName(source)}</span><span className="chooser__detail">{source.account?.email ? `${source.account.email} · ` : ''}{whyNot(source)}</span><span className="chooser__use">See its models</span>
          </button>
        ))}
        {others.map(add)}
        {!wanted && (more ? moreProviders(providerTypes).map(add) : providerTypes.length > 0 && <button type="button" className="chooser__other" onClick={() => setMore(true)}>More providers</button>)}
      </section>
    </div>
  )
}

function Offer({ source, featured, wanted, busy, pick }: {
  readonly source: SourceModels; readonly featured: readonly FeaturedMaker[]; readonly wanted?: WantedModel; readonly busy: boolean; readonly pick: (row: ModelRow) => void
}): ReactElement {
  const [query, setQuery] = useState(''), all = useMemo(() => sourceChoices(source, featured), [source, featured]), rows = query.trim() ? all.filter(matches(query)) : all
  const name = sourceName(source)
  return (
    <>
      <p className="chooser__note" role="status">{wanted ? `${name} is connected, but it does not offer ${wanted.name}. It has these:` : `${name} is connected. It has these models:`}</p>
      {all.length > 8 && <label className="chooser__search"><Icon name="search" size={13} /><input role="searchbox" value={query} placeholder="Search models" aria-label="Search models" onChange={e => setQuery(e.currentTarget.value)} /></label>}
      <div className="chooser__list" role="group" aria-label={`Models from ${name}`}>
        {rows.slice(0, 80).map(row => <div key={row.key} className="chooser__row"><button type="button" className="chooser__pick" disabled={busy} onClick={() => pick(row)}><span className="chooser__name">{row.name}</span></button></div>)}
        {!rows.length && <p className="chooser__note">{all.length ? 'No model by that name.' : 'It lists no models you can chat with. Go back and choose another way to connect.'}</p>}
      </div>
    </>
  )
}

/** Sign in to an account in the browser. Leaving this step, or Cancel, stops the wait so another try can start at once. */
function SignIn({ option, arrived, cancel }: { readonly option: SourceOption; readonly arrived: (profile: string, provider: string, models: readonly ModelChoice[]) => void; readonly cancel: () => void }): ReactElement {
  const [url, setUrl] = useState(''), [error, setError] = useState(''), [attempt, setAttempt] = useState(0), [copied, setCopied] = useState(false), [loading, setLoading] = useState(false)
  const done = useRef(arrived); done.current = arrived
  useEffect(() => {
    const accounts = window.xerxes.accounts, loginId = crypto.randomUUID()
    if (!accounts) { setError('Signing in to an account needs the Xerxes desktop app. Use an API key here instead.'); return }
    let live = true
    setUrl(''); setError(''); setLoading(false)
    const unsubscribe = window.xerxes.onAccountLogin?.(event => { if (live && event.login_id === loginId) setUrl(event.url) })
    void (async () => {
      try {
        const result = await accounts('login', { kind: option.kind === 'claude' ? 'claude' : 'codex', label: 'account', loginId }) as { account?: { profileName?: string } }
        const profile = result.account?.profileName
        if (!live) return
        if (!profile) throw new Error('Sign-in did not finish.')
        setLoading(true)
        const models = await store.sourceModels(profile)
        void store.loadProviders()
        if (live) done.current(profile, optionProvider(option), models)
      } catch (e) { if (live) setError(signInError(desktopError(e))) }
    })()
    return () => { live = false; unsubscribe?.(); void Promise.resolve(accounts('cancel-login', { loginId })).catch(() => undefined) }
  }, [option, attempt])
  if (error) return (
    <div className="chooser__panel">
      <p className="chooser__error" role="alert">{error}</p>
      <div className="chooser__actions"><button type="button" className="btn btn--solid" onClick={() => setAttempt(a => a + 1)}>Try again</button><button type="button" className="btn" onClick={cancel}>Choose another way</button></div>
    </div>
  )
  return (
    <div className="chooser__panel">
      <p role="status">{loading ? 'Signed in. Getting your models…' : url ? 'Finish signing in in your browser, then come back here. This page moves on by itself.' : option.kind === 'claude' ? 'Getting ready to sign in. The first time can take a minute.' : 'Opening your browser…'}</p>
      {url && !loading && <p className="chooser__note">Your browser may already be signed in. Check that the account it shows is the one you want before you allow access.</p>}
      <div className="chooser__actions">
        <button type="button" className="btn" onClick={cancel} disabled={loading}>Cancel</button>
        {url && !loading && <button type="button" className="btn btn--ghost" onClick={() => { void window.xerxes.accounts?.('copy-login-link', { url }); setCopied(true) }}>{copied ? 'Copied' : 'Copy sign-in link'}</button>}
      </div>
    </div>
  )
}

/** The reason a sign-in failed, in words someone can act on. */
export function signInError(raw: string): string {
  if (/timed? ?out/i.test(raw)) return 'Sign-in took too long and was stopped. Try again.'
  if (/EADDRINUSE|address already in use|port \d+/i.test(raw)) return 'Another sign-in is still open. Close that browser page, wait a moment, then try again.'
  if (/fetch failed|ENOTFOUND|ECONN|network|offline|unable to connect/i.test(raw)) return 'Xerxes could not reach the sign-in page. Check your internet connection, then try again.'
  if (/denied|cancel/i.test(raw)) return 'Sign-in was not completed. Try again when you are ready.'
  return `Sign-in did not work: ${raw.replace(/^Error:\s*/, '').slice(0, 240)}`
}

function KeyForm({ option, providers, wanted, arrived }: { readonly option: SourceOption; readonly providers: readonly ProviderRow[]; readonly wanted?: WantedModel; readonly arrived: (profile: string, models: readonly ModelChoice[]) => void }): ReactElement {
  const custom = option.kind === 'custom', base = useId(), errorId = `${base}-error`
  const [url, setUrl] = useState(''), [apiKey, setApiKey] = useState(''), [model, setModel] = useState(''), [askModel, setAskModel] = useState(false), [checking, setChecking] = useState(false), [error, setError] = useState('')
  const live = useRef(true); useEffect(() => { live.current = true; return () => { live.current = false } }, [])
  const ready = custom ? Boolean(url.trim() && (!askModel || model.trim())) : Boolean(apiKey.trim())
  const submit = async (event: FormEvent): Promise<void> => {
    event.preventDefault()
    if (!ready || checking) return
    const baseUrl = custom ? tidyEndpoint(url) : option.baseUrl ?? ''
    setChecking(true); setError('')
    const result = await store.connectSource({ name: sourceProfileName(option, baseUrl, providers), provider: option.provider ?? 'custom', baseUrl, apiKey: apiKey.trim(), ...(askModel ? { model: model.trim() } : {}) })
    if (!live.current) return
    setChecking(false)
    if (result.ok) { setApiKey(''); arrived(result.profile, result.models); return }
    if (custom && result.problem === 'no_list') setAskModel(true)
    setError(result.error)
  }
  const described = error ? { 'aria-describedby': errorId } : {}
  return (
    <form className="chooser__panel" onSubmit={e => void submit(e)}>
      {custom && <label className="chooser__field"><span>Address</span><input type="text" value={url} autoFocus spellCheck={false} placeholder="https://models.example.com/v1" onChange={e => setUrl(e.currentTarget.value)} {...described} /></label>}
      <label className="chooser__field"><span>{custom ? 'API key, if it needs one' : 'API key'}</span><input type="password" value={apiKey} autoFocus={!custom} autoComplete="off" spellCheck={false} placeholder={custom ? '' : 'Paste your key'} onChange={e => setApiKey(e.currentTarget.value)} {...described} /></label>
      {askModel && <label className="chooser__field"><span>Model name, as the server knows it</span><input type="text" value={model} autoFocus spellCheck={false} onChange={e => setModel(e.currentTarget.value)} {...described} /></label>}
      {option.keyUrl && <a className="chooser__link" href={option.keyUrl} target="_blank" rel="noreferrer">Get a key at {new URL(option.keyUrl).host}</a>}
      {error && <p id={errorId} className="chooser__error" role="alert">{error}</p>}
      <div className="chooser__actions"><button type="submit" className="btn btn--solid" disabled={!ready || checking}>{checking ? 'Checking…' : wanted ? `Use ${wanted.name}` : 'Connect'}</button></div>
      <p className="chooser__note">Your key is saved on this computer and sent only to {custom ? 'that address' : option.name.replace(/ API key$/, '')}.</p>
    </form>
  )
}
