// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { initialHubState, initialSupervisorConfig, type HubState } from '../src/client/hubStore.js'
import { SidebarViews } from '../src/desktop/renderer/App.js'
import { ActionConfirmationCard } from '../src/desktop/renderer/ActionConfirmationCard.js'
import {
  CONNECT_HUB_TITLE, ConnectHub, SUPERVISOR_OLD_HUB, SignInFailed, SupervisorView, modelChipText,
  type SupervisorViewProps,
} from '../src/desktop/renderer/SupervisorPage.js'
import { clearLegacyHubUrl } from '../src/desktop/renderer/hubPrefs.js'

const noop = (): void => {}
const live: HubState = { ...initialHubState(), connection: { state: 'live' } }

const configured: HubState['supervisorConfig'] = {
  ...initialSupervisorConfig(),
  phase: 'ready',
  status: 'configured',
  canEdit: true,
  config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'model-a', effort: 'high' },
}

function view(state: HubState, extra: Partial<SupervisorViewProps> = {}): string {
  return renderToStaticMarkup(createElement(SupervisorView, {
    state, hubLabel: 'hub.example.ts.net', now: Date.now(), onSend: async () => true, onRespond: noop, onReopen: noop,
    onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
    ...extra,
  }))
}

const ready = (patch: Partial<HubState> = {}): HubState => ({
  ...live,
  supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] },
  supervisorConfig: configured,
  ...patch,
})

test('the sidebar offers Tasks, Agents and XERXES, with the selected one pressed', () => {
  const html = renderToStaticMarkup(createElement(SidebarViews, { page: 'xerxes', open: noop }))
  expect(html).toContain('>Tasks<')
  expect(html).toContain('>Agents<')
  expect(html).toContain('>XERXES<')
  expect(html).toMatch(/aria-pressed="true" class="is-selected">XERXES</)
})

test('with no Hub saved the tab says Connect a Hub, points at Settings, and has no address form', () => {
  const html = renderToStaticMarkup(createElement(ConnectHub, { onOpenSettings: noop }))
  expect(html).toContain(CONNECT_HUB_TITLE)
  expect(html).toContain('Open Hub &amp; phone settings')
  expect(html).toContain('Connect a Hub in Settings')
  expect(html).not.toContain('continue with Local')
  expect(renderToStaticMarkup(createElement(ConnectHub, { onOpenSettings: noop, onUseLocal: noop }))).toContain('continue with Local')
  expect(html).not.toContain('<input')
  expect(html).not.toContain('Conversation')
})

test('outside the desktop app the tab says so instead of offering a setup', () => {
  const html = renderToStaticMarkup(createElement(ConnectHub, { unavailable: true, onOpenSettings: noop }))
  expect(html).toContain('>Open Xerxes Desktop</h2>')
  expect(html).not.toContain('Open Hub')
})

test('a failed sign-in offers Try again, or Pair again when the Hub refused this desktop', () => {
  const retry = renderToStaticMarkup(createElement(SignInFailed, { message: 'The Hub did not answer: timeout', denied: false, onRetry: noop, onSignInAgain: noop, onOpenSettings: noop }))
  expect(retry).toContain('role="alert"')
  expect(retry).toContain('The Hub did not answer: timeout')
  expect(retry).toContain('>Try again<')
  expect(retry).not.toContain('Pair this desktop again')
  const denied = renderToStaticMarkup(createElement(SignInFailed, { message: 'pairing expired', denied: true, onRetry: noop, onSignInAgain: noop, onOpenSettings: noop, onUseLocal: noop }))
  expect(denied).toContain('Pair this desktop again')
  expect(denied).not.toContain('>Try again<')
  expect(denied).toContain('>Use Local XERXES<')
  expect(retry).not.toContain('Use Local XERXES')
})

test('switching hosts does not advertise local dashboards on a Hub', () => {
  const html = view(ready(), { onSwitchHost: noop })
  expect(html).toContain('aria-label="Superagent host"')
  expect(html).toMatch(/aria-label="Connection"><div class="xseg xmode"/)
  expect(html).toMatch(/aria-label="Hub settings"[^>]*>.*?<\/button><\/div><\/header>/)
  expect(html).toContain('aria-pressed="true">Hub<')
  expect(html).not.toContain('>Satraps<')
  expect(html).not.toContain('>Inbox<')
  expect(html).not.toContain('>Watches<')
  expect(html).not.toContain('>Jobs<')
})

test('the old env-var instructions are gone; an old Hub gets a plain update notice', () => {
  const state: HubState = { ...live, supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } }
  const html = view(state)
  expect(html).toContain(SUPERVISOR_OLD_HUB)
  expect(html).not.toContain('XERXES_HUB_SUPERVISOR')
})

test('the header shows the model chip with model and effort, and a Model button', () => {
  const html = view(ready())
  expect(html).toContain('title="Model: model-a · high"')
  expect(html).toContain('<span class="xpill__value">model-a · high</span>')
  expect(html).toContain('>Model<')
  expect(html).toContain('aria-expanded="false"')
  expect(html).not.toContain('aria-label="XERXES model" aria-busy')
})

test('the model chip states: unconfigured, offline, loading, unavailable, no effort', () => {
  expect(modelChipText({ ...initialSupervisorConfig(), status: 'unconfigured' })).toBe('No model chosen')
  expect(modelChipText(initialSupervisorConfig())).toBe('Model…')
  expect(modelChipText({ ...initialSupervisorConfig(), phase: 'error' })).toBe('Model unavailable')
  expect(modelChipText({ ...configured, status: 'invalid' })).toBe('Model unavailable')
  expect(modelChipText({ ...configured, status: 'machine_offline' })).toBe('model-a · high · machine offline')
  expect(modelChipText({ ...configured, config: { ...configured.config!, effort: null } })).toBe('model-a')
})

test('an unconfigured XERXES keeps logs unobstructed, opens the chooser via modal, disables the composer and never mentions env vars', () => {
  const state = ready({ supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true } })
  const closedHtml = view(state)
  // Logs and empty state are never buried under a permanent inline form.
  expect(closedHtml).not.toContain('aria-label="XERXES model"')
  expect(closedHtml).not.toContain('class="supervisor__panel"')
  expect(closedHtml).toContain('XERXES has no model yet')
  expect(closedHtml).toContain('>Choose model<')
  expect(closedHtml).toContain('Choose a model first')
  expect(closedHtml).toMatch(/<button[^>]*aria-label="Send to XERXES"[^>]*disabled=""/)
  expect(closedHtml).not.toContain('XERXES_HUB_SUPERVISOR')
  // Opening the Model tab opens the controls dialog even while unconfigured.
  const openHtml = view(state, { chooserOpen: true })
  expect(openHtml).toContain('aria-label="XERXES model"')
  expect(openHtml).toContain('XERXES has no model yet')
  expect(openHtml).toContain('>Close<')
  // Raw health tokens are humanized and online machines sort ahead of offline ones.
  const machinesHtml = view(ready({
    machines: {
      phase: 'ready',
      list: [
        { id: 'off', label: 'Offline Box', health: 'offline', readOnly: false, modelsSupported: false, workspaceIds: [] },
        { id: 'attn', label: 'MacBook', health: 'needs_operator', readOnly: false, modelsSupported: true, workspaceIds: [] },
        { id: 'ok', label: 'Live TPU', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: [] },
      ],
    },
    supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true },
  }), { chooserOpen: true })
  expect(machinesHtml).not.toContain('needs_operator')
  expect(machinesHtml).toContain('Needs attention')
  expect(machinesHtml.indexOf('Live TPU')).toBeLessThan(machinesHtml.indexOf('MacBook'))
  expect(machinesHtml.indexOf('MacBook')).toBeLessThan(machinesHtml.indexOf('Offline Box'))
})

test('while XERXES works the page shows the task view\'s Thinking row with a clock', () => {
  const html = view(ready({ supervisor: { phase: 'ready', busy: true, messages: [], confirmations: [] } }))
  expect(html).toContain('class="streamstatus supervisor__thinking"')
  expect(html).toContain('Thinking…')
  expect(html).toContain('class="streamstatus__clock"')
  expect(view(ready())).not.toContain('Thinking…')
  // The submit request has returned but the Hub is still running the turn.
  const working = view(ready({ supervisor: { phase: 'ready', busy: false, working: true, messages: [], confirmations: [] } }))
  expect(working).toContain('Thinking…')
})

test('a XERXES reply is never a scroll box inside the conversation', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  expect(css).toContain('.supervisor__message--xerxes .md{max-height:none;overflow:visible;padding:0}')
})

test('the XERXES toolbar adapts to its content width with sidebars open', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  expect(css).toContain('.supervisor{display:flex;flex-direction:column;flex:1 1 auto;min-width:0;min-height:0;overflow:hidden;container-type:inline-size}')
  expect(css).toContain('@container (max-width:980px){.xpill__value{display:none}.supervisor__hub{max-width:28px}.supervisor__hubname{display:none}}')
})

test('XERXES replies render as Markdown and the page uses the task composer, not raw text in boxes', () => {
  const state = ready({
    supervisor: {
      phase: 'ready', busy: false, confirmations: [],
      messages: [
        { id: 'u1', role: 'user', text: 'hi what can u do?', at: new Date().toISOString(), source: 'text' },
        { id: 'x1', role: 'xerxes', text: '**Look**\n- List your tasks', at: new Date().toISOString(), source: 'text' },
      ],
    },
  })
  const html = view(state)
  expect(html).toContain('<strong>Look</strong>')
  expect(html).not.toContain('**Look**')
  expect(html).toContain('class="msg msg--user"')
  expect(html).toContain('class="composer__input"')
  expect(html).toContain('class="supervisor__stream"')
})

test('the chooser lists machine, profile, model and effort from the options, and saves only for the owner', () => {
  const options = {
    machineId: 'm1',
    profiles: [{ name: 'work', label: 'Work', provider: 'anthropic', defaultModel: 'model-a' }],
    profile: 'work',
    models: [{ id: 'model-a', label: 'Model A' }, { id: 'model-b', label: 'Model B' }],
    model: 'model-a',
    efforts: [{ effort: 'low' }, { effort: 'high', description: 'think harder' }],
    defaultEffort: 'low',
  }
  const state = ready({
    machines: { phase: 'ready', list: [{ id: 'm1', label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: ['w'] }] },
    supervisorConfig: { ...configured, options: { phase: 'ready', options } },
  })
  const html = view(state, { chooserOpen: true })
  expect(html).toContain('aria-expanded="true"')
  expect(html).toContain('>Close<')
  // Pickable lists and chips, never native dropdowns.
  expect(html).not.toContain('<select')
  expect(html).toContain('>Mac<')
  expect(html).toContain('<span class="xlist__label">Work</span><span class="xlist__hint">anthropic</span>')
  expect(html).toContain('>Model B<')
  expect(html).toMatch(/role="radio" aria-checked="true" class="xlist__row is-on"[^>]*>[\s\S]*?>Model A</)
  expect(html).toContain('title="think harder"')
  expect(html).toContain('>Default (low)<')
  expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*>Save</)
  // A non-owner sees the choice read-only.
  const readOnly = view({ ...state, supervisorConfig: { ...state.supervisorConfig, canEdit: false } }, { chooserOpen: true })
  expect(readOnly).toContain('Only the Hub owner can change')
  expect(readOnly).toMatch(/<button type="button" role="radio"[^>]*disabled=""/)
  expect(readOnly).toMatch(/<button[^>]*disabled=""[^>]*>Save</)
})

test('chooser errors and a missing machine are stated, not hidden', () => {
  const state = ready({
    machines: { phase: 'ready', list: [] },
    supervisorConfig: { ...configured, saveError: 'The Hub did not accept that choice.', options: { phase: 'error', error: 'machine offline' } },
  })
  const html = view(state, { chooserOpen: true })
  expect(html).toContain('No machine is linked to this Hub yet')
  expect(html).toContain('The Hub did not accept that choice.')
  expect(html).toContain('machine offline')
})

test('legacy typed Hub address cleanup is safe without localStorage', () => {
  expect(() => clearLegacyHubUrl()).not.toThrow()
})

test('a pending confirmation renders a card with Confirm and Cancel, who asked, and the truth about what runs', () => {
  const state: HubState = {
    ...ready(),
    supervisor: {
      phase: 'ready', busy: false,
      messages: [{ id: 'm1', role: 'xerxes', text: 'I proposed a steer.', at: new Date().toISOString(), source: 'text' }],
      confirmations: [{ id: 'act-1', tool: 'task.steer', summary: 'Steer the task: focus on tests', targets: ['One / First task'], requestedBy: 'ALICE', state: 'pending', expiresAt: new Date(Date.now() + 60_000).toISOString() }],
    },
  }
  const html = view(state)
  expect(html).toContain('I proposed a steer.')
  expect(html).toContain('XERXES proposes: task.steer')
  expect(html).toContain('Requested by ALICE')
  expect(html).toContain('Nothing runs until you confirm')
  expect(html).toContain('>Confirm<')
  expect(html).toContain('>Cancel<')
})

test('card states are honest: failed shows the error, expired offers no buttons, offline disables them', () => {
  const base = { id: 'a', tool: 'task.stop', summary: 'Stop it', targets: [] as string[] }
  const failed = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'failed', message: 'Could not confirm whether this was applied.' }, canAct: true, onRespond: noop }))
  expect(failed).toContain('role="alert"')
  expect(failed).toContain('Could not confirm whether this was applied.')
  expect(failed).not.toContain('>Confirm<')
  const expired = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'expired' }, canAct: true, onRespond: noop }))
  expect(expired).toContain('Expired')
  expect(expired).not.toContain('>Confirm<')
  const offline = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'pending' }, canAct: false, onRespond: noop }))
  expect(offline).toMatch(/<button[^>]*disabled=""[^>]*>Confirm</)
})
