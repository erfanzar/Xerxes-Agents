// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, type ReactElement } from 'react'

import { resetIn, windowLabel, type UsageProfileView } from '../../auth/usageView.js'
import { autopilotChipText } from '../../client/autopilot.js'
import { activeAutopilotRows, isHubOwner, workspaceAvailable } from '../../client/hubStore.js'
import { watchChipText } from '../../client/watch.js'
import { useHubState, useServices } from '../context.js'
import type { Route } from '../routes.js'
import { AppLink } from './AppLink.js'
import { AutopilotBody } from './AutopilotSheet.js'
import { Glyph } from './Glyph.js'
import { ModelChooser } from './ModelChooser.js'
import { NavRow, Page } from './Page.js'
import { PushOptIn } from './PushOptIn.js'
import { SafetyPanel } from './Safety.js'
import { WatchBody } from './WatchSheet.js'

const YOU: Route = { name: 'you' }

/** The plan limit closest to running out, from the plan in use when it reports any. */
export function tightestLimit(profiles: readonly UsageProfileView[]): { readonly profile: UsageProfileView; readonly window: UsageProfileView['windows'][number] } | undefined {
  const reporting = profiles.filter(p => p.windows.length > 0)
  const profile = reporting.find(p => p.active) ?? reporting[0]
  const window = profile === undefined ? undefined : [...profile.windows].sort((a, b) => b.usedPercent - a.usedPercent)[0]
  return profile === undefined || window === undefined ? undefined : { profile, window }
}

function UsageRow(): ReactElement {
  const { usage } = useHubState(), { now } = useServices()
  const limit = usage.phase === 'idle' ? undefined : tightestLimit(usage.report?.profiles ?? [])
  if (limit === undefined) return <NavRow route={{ name: 'usage' }} glyph="pulse" title="Usage" note={usage.phase === 'loading' ? 'Loading…' : usage.phase === 'error' ? 'Could not load' : 'Tokens, cost and plan limits'} />
  const pct = Math.round(limit.window.usedPercent), reset = resetIn(limit.window, limit.profile.fetchedAt, now()), label = windowLabel(limit.window)
  return (
    <AppLink route={{ name: 'usage' }} className="row row-usage">
      <span className="row-text">
        <span className="row-title">{limit.profile.label}</span>
        <progress className="meter" max={100} value={pct} aria-label={`${label} usage`} />
        <span className="row-sub">{label}: {pct}% used{reset ? `, resets in ${reset}` : ''}</span>
      </span>
      <Glyph name="chev" size={17} />
    </AppLink>
  )
}

/** Everything about Xerxes itself. Shown under You and behind the settings button in its chat. */
export function XerxesSettingsRows(): ReactElement {
  const state = useHubState(), { config } = state.supervisorConfig
  const autopilot = autopilotChipText(activeAutopilotRows(state), state.autopilot.all)?.replace(/^Autopilot:\s*/, '')
  return (
    <div className="card card-rows">
        <NavRow route={{ name: 'model' }} glyph="chip" title="Model" note={config === undefined ? 'Not chosen yet' : `${config.model} on ${config.machineLabel}`} />
        {state.autopilot.unsupported ? null : <NavRow route={{ name: 'autopilot' }} glyph="auto" title="Autopilot" note={autopilot ?? 'Off'} />}
        {state.watch.unsupported ? null : <NavRow route={{ name: 'watch' }} glyph="eye" title="Watch" note={watchChipText(state.watch.rows) ?? 'Nothing watched'} />}
        {isHubOwner(state) ? <NavRow route={{ name: 'safety' }} glyph="shield" title="Safety and daily limits" /> : null}
    </div>
  )
}

export function YouTab(): ReactElement {
  const state = useHubState(), { controller } = useServices()
  const live = state.connection.state === 'live'
  useEffect(() => { if (live) void controller.loadUsage() }, [controller, live])
  const reachable = state.workspaceOrder.filter(id => workspaceAvailable(state.workspaces[id])).length
  return (
    <section className="page" aria-labelledby="you-title">
      <header className="page-head"><h1 id="you-title" className="page-title">You</h1></header>
      <div className="card card-rows"><UsageRow /></div>
      {state.supervisor.phase === 'unsupported' ? null : (
        <section className="section" aria-label="Xerxes">
          <h2 className="section-title">Xerxes</h2>
          <XerxesSettingsRows />
        </section>
      )}
      <section className="section" aria-label="Phone and machines">
        <h2 className="section-title">Phone and machines</h2>
        <PushOptIn />
        <div className="card card-rows">
          <NavRow route={{ name: 'devices' }} glyph="phone" title="Machines and devices" note={`${reachable} of ${state.workspaceOrder.length} ${state.workspaceOrder.length === 1 ? 'workspace' : 'workspaces'} online`} />
        </div>
      </section>
    </section>
  )
}

export function ModelPage(): ReactElement {
  const { router } = useServices()
  return (
    <Page title="Xerxes model" back={YOU}>
      <div className="page-body"><p className="page-note">The model Xerxes itself uses. Your tasks keep their own.</p><ModelChooser onSaved={() => router.back(YOU)} /></div>
    </Page>
  )
}

export function AutopilotPage(): ReactElement {
  const { controller } = useServices()
  useEffect(() => { void controller.loadAutopilot() }, [controller])
  return <Page title="Autopilot" back={YOU}><div className="page-body"><AutopilotBody /></div></Page>
}

export function WatchPage(): ReactElement {
  const { controller } = useServices()
  useEffect(() => { void controller.loadWatches() }, [controller])
  return <Page title="Watch" back={YOU}><div className="page-body"><WatchBody /></div></Page>
}

export function SafetyPage(): ReactElement {
  const state = useHubState(), { controller } = useServices()
  return (
    <Page title="Safety and daily limits" back={YOU}>
      <div className="page-body">
        {isHubOwner(state) ? <SafetyPanel client={controller.superagentControl} online={state.connection.state === 'live'} /> : <p className="hint">Only the Hub owner can change these.</p>}
      </div>
    </Page>
  )
}
