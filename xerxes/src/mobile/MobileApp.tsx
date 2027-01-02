// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useMemo, useRef, useState, type ReactElement, type RefObject } from 'react'

import { connectionBanner, isHubOwner } from '../client/hubStore.js'
import { AppLink } from './components/AppLink.js'
import { AskBar } from './components/AskBar.js'
import { AppCallHost, CallPill } from './components/CallControls.js'
import { DesktopRail } from './components/DesktopRail.js'
import { DevicesPage } from './components/Devices.js'
import { ForYouTab } from './components/ForYou.js'
import { Glyph, type GlyphName } from './components/Glyph.js'
import { InstallHint } from './components/InstallHint.js'
import { trackKeyboardInset } from './components/keyboardInset.js'
import { PairPage } from './components/PairPage.js'
import { SignedOut } from './components/SignedOut.js'
import { TasksTab } from './components/Tasks.js'
import { TaskTab } from './components/TaskTab.js'
import { UsageTab } from './components/UsageTab.js'
import { XerxesTab } from './components/XerxesTab.js'
import { AutopilotPage, ModelPage, SafetyPage, WatchPage, YouTab } from './components/You.js'
import { ServicesProvider, useHubState, useNeeds, useRoute, useServices, type AppServices } from './context.js'
import { homeNeeds } from './needs.js'
import { isTabRoute, tabOf, type Route, type TabName } from './routes.js'
import { reconnectOf } from './viewModel.js'
import { browserVoiceCallService } from './voice/call/browser.js'
import { refusingTranscriber, SPEECH_NEEDS_DIRECT } from './voice/hubTranscriber.js'

const TABS: readonly { readonly name: TabName; readonly label: string; readonly glyph: GlyphName }[] = [
  { name: 'inbox', label: 'For you', glyph: 'inbox' }, { name: 'tasks', label: 'Tasks', glyph: 'tasks' },
  { name: 'you', label: 'You', glyph: 'you' },
]

const routeKey = (r: Route): string => (r.name === 'task' ? `task:${r.workspaceId}:${r.sessionId}` : r.name)

function useScreenMemory(key: string, main: RefObject<HTMLElement | null>): void {
  const { scroll } = useServices()
  const first = useRef(true)
  useEffect(() => {
    const restores = !key.startsWith('task:') && key !== 'xerxes'
    if (restores) window.scrollTo(0, scroll.get(key) ?? 0)
    if (!first.current) main.current?.focus({ preventScroll: true })
    first.current = false
    if (!restores) return undefined
    const record = (): void => { scroll.set(key, window.scrollY) }
    window.addEventListener('scroll', record, { passive: true })
    return () => window.removeEventListener('scroll', record)
  }, [key, scroll, main])
}

function Screen({ route }: { readonly route: Exclude<Route, { readonly name: 'pair' }> }): ReactElement {
  switch (route.name) {
    case 'inbox': return <ForYouTab />
    case 'tasks': return <TasksTab />
    case 'you': return <YouTab />
    case 'task': return <TaskTab workspaceId={route.workspaceId} sessionId={route.sessionId} />
    case 'xerxes': return <XerxesTab />
    case 'usage': return <UsageTab />
    case 'devices': return <DevicesPage />
    case 'model': return <ModelPage />
    case 'autopilot': return <AutopilotPage />
    case 'watch': return <WatchPage />
    case 'safety': return <SafetyPage />
  }
}

function Shell(): ReactElement {
  const route = useRoute(), state = useHubState(), services = useServices(), needs = useNeeds(), owner = isHubOwner(state)
  const { controller } = services
  const main = useRef<HTMLElement>(null)
  const conn = state.connection.state, live = conn === 'live', revoked = conn === 'revoked', pairing = route.name === 'pair'
  useScreenMemory(routeKey(route), main)
  useEffect(() => trackKeyboardInset(window, document.documentElement), [])
  // The Ask bar is on every tab, so Xerxes has to be ready before its own screen opens.
  useEffect(() => { if (live && !pairing) void controller.supervisorOpen() }, [controller, live, pairing])
  useEffect(() => { if (live && owner && !pairing) void controller.needs.load() }, [controller, live, owner, pairing])

  if (route.name === 'pair') {
    return services.pair === undefined
      ? <main className="pair"><h1 className="page-title">Pair this phone</h1><p>Pairing is not available here.</p></main>
      : <PairPage env={services.pair} />
  }
  if (revoked) {
    return <main id="main" ref={main} tabIndex={-1} className="app-main app-main-alone"><SignedOut reason={state.connection.state === 'revoked' ? state.connection.reason : ''} /></main>
  }

  const banner = connectionBanner(state.connection), reconnect = conn === 'reconnecting' || conn === 'closed' ? reconnectOf(controller) : undefined
  const tab = tabOf(route), onTab = isTabRoute(route), { count } = homeNeeds(state, needs)
  return (
    <div className="app" data-view={onTab ? 'tab' : 'detail'}>
      <a className="skip-link" href="#main">Skip to main content</a>
      <div className={banner === undefined ? 'banner is-empty' : `banner banner-${banner.tone}`}>
        <span role="status" aria-live="polite">{banner?.text ?? ''}</span>
        {reconnect === undefined ? null : <button type="button" className="btn btn-small" onClick={reconnect}>Retry</button>}
      </div>
      <main id="main" ref={main} tabIndex={-1} className="app-main">
        {onTab ? null : <CallPill />}
        <Screen route={route} />
        {route.name === 'inbox' ? <InstallHint env={services.install} /> : null}
      </main>
      <div className="app-sidebar">
        <AppLink route={{ name: 'inbox' }} className="app-brand">Xerxes</AppLink>
        {route.name === 'xerxes' ? null : <AskBar />}
        <nav aria-label="Main" className="tabs">
          <ul>
            {TABS.map(({ name, label, glyph }) => (
              <li key={name}>
                <AppLink route={{ name }} className="tab" current={tab === name}>
                  <span className="tab-icon">
                    <Glyph name={glyph} size={24} />
                    {name === 'inbox' && count > 0 ? <span className="tab-count">{count}<span className="visually-hidden"> waiting for you</span></span> : null}
                  </span>
                  <span className="tab-label">{label}</span>
                </AppLink>
              </li>
            ))}
          </ul>
        </nav>
        <DesktopRail />
      </div>
    </div>
  )
}

export function MobileApp({ services }: { services: AppServices }): ReactElement {
  const [call] = useState(() => services.call ?? browserVoiceCallService(services.controller, services.store, services.speech ?? refusingTranscriber(SPEECH_NEEDS_DIRECT), services.voice))
  const appServices = useMemo(() => ({ ...services, call }), [services, call])
  useEffect(() => () => call.dispose(), [call])
  return <ServicesProvider services={appServices}><Shell /><AppCallHost /></ServicesProvider>
}
