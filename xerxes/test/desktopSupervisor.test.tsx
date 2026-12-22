// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { initialHubState, initialSupervisorConfig, type HubState } from '../src/client/hubStore.js'
import { ActionConfirmationCard } from '../src/desktop/renderer/ActionConfirmationCard.js'
import { SidebarViews } from '../src/desktop/renderer/App.js'
import { clearLegacyHubUrl } from '../src/desktop/renderer/hubPrefs.js'
import { CONNECT_HUB_TITLE, ConnectHub, ConnectionPanel, SUPERVISOR_OLD_HUB, SignInFailed, SupervisorView, modelChipText, type SupervisorViewProps } from '../src/desktop/renderer/SupervisorPage.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const live: HubState = { ...initialHubState(), connection: { state: 'live' } }
const configured: HubState['supervisorConfig'] = {
  ...initialSupervisorConfig(), phase: 'ready', status: 'configured', canEdit: true,
  config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'model-a', effort: 'high' },
}
const view = (state: HubState, extra: Partial<SupervisorViewProps> = {}): string => renderToStaticMarkup(createElement(SupervisorView, {
  state, hubLabel: 'hub.example.ts.net', now: Date.now(), onSend: async () => true, onRespond: noop, onReopen: noop,
  onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true, ...extra,
}))
const ready = (patch: Partial<HubState> = {}): HubState => ({ ...live, supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] }, supervisorConfig: configured, ...patch })
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }

test('the sidebar offers Tasks, Agents and XERXES, with the selected one pressed', () => {
  const html = renderToStaticMarkup(createElement(SidebarViews, { page: 'xerxes', open: noop }))
  expectMarkupContainsAll(html, ['>Tasks<', '>Agents<', '>XERXES<'])
  expect(html).toMatch(/aria-pressed="true" class="is-selected">XERXES</)
})

test('with no Hub saved the tab says Connect a Hub, points at Settings, and has no address form', () => {
  const html = renderToStaticMarkup(createElement(ConnectHub, { onOpenSettings: noop }))
  expectMarkupContainsAll(html, [CONNECT_HUB_TITLE, 'Open Hub &amp; phone settings', 'Connect a Hub in Settings'])
  notContainsAll(html, ['continue with Local', '<input', 'Conversation'])
  expect(renderToStaticMarkup(createElement(ConnectHub, { onOpenSettings: noop, onUseLocal: noop }))).toContain('continue with Local')
})

test('outside the desktop app the tab says so instead of offering a setup', () => {
  const html = renderToStaticMarkup(createElement(ConnectHub, { unavailable: true, onOpenSettings: noop }))
  expect(html).toContain('>Open Xerxes Desktop</h2>')
  expect(html).not.toContain('Open Hub')
})

test('a failed sign-in offers Try again, or Pair again when the Hub refused this desktop', () => {
  const retry = renderToStaticMarkup(createElement(SignInFailed, { message: 'The Hub did not answer: timeout', denied: false, onRetry: noop, onSignInAgain: noop, onOpenSettings: noop }))
  expectMarkupContainsAll(retry, ['role="alert"', 'The Hub did not answer: timeout', '>Try again<'])
  notContainsAll(retry, ['Pair this desktop again', 'Use Local Superagent'])
  const denied = renderToStaticMarkup(createElement(SignInFailed, { message: 'pairing expired', denied: true, onRetry: noop, onSignInAgain: noop, onOpenSettings: noop, onUseLocal: noop }))
  expectMarkupContainsAll(denied, ['Pair this desktop again', '>Use Local Superagent<'])
  expect(denied).not.toContain('>Try again<')
})

test('switching hosts does not advertise local dashboards on a Hub', () => {
  const panel = (isLocal: boolean, onSwitchHost?: () => void) => renderToStaticMarkup(createElement(ConnectionPanel, { isLocal, live: true, label: 'hub.example.ts.net', note: undefined, onSwitchHost, onOpenSettings: noop }))
  expectMarkupContainsAll(panel(false, noop), ['aria-label="Superagent host"', 'aria-pressed="true">Hub<', 'hub.example.ts.net', 'Connected', 'Hub &amp; phone settings'])
  expect(panel(true, noop)).toContain('aria-pressed="true">Local<')
  expect(panel(false)).not.toContain('aria-label="Superagent host"')
  notContainsAll(view(ready(), { onSwitchHost: noop }), ['>Home<', '>Satraps<', '>Inbox<', '>Watches<', '>Jobs<'])
})

test('the old env-var instructions are gone; an old Hub gets a plain update notice', () => {
  const html = view({ ...live, supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } })
  expect(html).toContain(SUPERVISOR_OLD_HUB)
  expect(html).not.toContain('XERXES_HUB_SUPERVISOR')
})

test('the model lives in the composer only, and the header has one Controls button', () => {
  const html = view(ready())
  expectMarkupContainsAll(html, ['title="Model: model-a · high"', '>Controls<', 'aria-expanded="false"'])
  expect(html.match(/<span>model-a · high<\/span>/g)).toHaveLength(1)
  const header = html.slice(html.indexOf('<header'), html.indexOf('</header>'))
  notContainsAll(header, ['model-a', '>Model<', '>Safety<'])
  expect(html).not.toContain('aria-label="Superagent model" aria-busy')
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
  notContainsAll(closedHtml, ['aria-label="Superagent model"', 'class="supervisor__panel"', 'XERXES_HUB_SUPERVISOR'])
  expectMarkupContainsAll(closedHtml, ['Superagent has no model yet', '>Choose model<', 'Choose a model first'])
  expect(closedHtml).toMatch(/<button[^>]*aria-label="Send to Superagent"[^>]*disabled=""/)
  expectMarkupContainsAll(view(state, { chooserOpen: true }), ['aria-label="Superagent model"', 'Superagent has no model yet', '>Close<'])
  const machinesHtml = view(ready({
    machines: { phase: 'ready', list: [
      { id: 'off', label: 'Offline Box', health: 'offline', readOnly: false, modelsSupported: false, workspaceIds: [] },
      { id: 'attn', label: 'MacBook', health: 'needs_operator', readOnly: false, modelsSupported: true, workspaceIds: [] },
      { id: 'ok', label: 'Live TPU', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: [] },
    ] },
    supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'unconfigured', canEdit: true },
  }), { chooserOpen: true })
  expect(machinesHtml).not.toContain('needs_operator')
  expect(machinesHtml).toContain('Needs attention')
  expect(machinesHtml.indexOf('Live TPU')).toBeLessThan(machinesHtml.indexOf('MacBook'))
  expect(machinesHtml.indexOf('MacBook')).toBeLessThan(machinesHtml.indexOf('Offline Box'))
})

test("while XERXES works the page shows the task view's Thinking row with a clock", () => {
  expectMarkupContainsAll(view(ready({ supervisor: { phase: 'ready', busy: true, messages: [], confirmations: [] } })), ['class="streamstatus supervisor__thinking"', 'Thinking…', 'class="streamstatus__clock"'])
  expect(view(ready())).not.toContain('Thinking…')
  expect(view(ready({ supervisor: { phase: 'ready', busy: false, working: true, messages: [], confirmations: [] } }))).toContain('Thinking…')
})

test('returning to Superagent restores elapsed time despite later actions and queued messages', () => {
  const now = Date.now(), at = (age: number) => new Date(now - age * 1000).toISOString()
  const supervisor: HubState['supervisor'] = { phase: 'ready', busy: false, working: true, confirmations: [], messages: [
    { role: 'user', text: 'old', at: at(900), id: 'old', source: 'text' },
    { role: 'xerxes', text: 'done', at: at(600), id: 'done', source: 'text' },
    { role: 'user', text: 'check', at: at(95), id: 'start', source: 'text' },
    { role: 'system', text: 'Done: script', at: at(35), id: 'notice', source: 'text' },
    { role: 'user', text: 'queued', at: at(5), id: 'later', source: 'text' },
  ] }
  expect(view(ready({ supervisor }))).toContain('>1m 35s</span>')
  expect(view(ready({ supervisor: { ...supervisor, workingSince: now - 85000 } }))).toContain('>1m 25s</span>')
  expect(view(ready({ supervisor: { ...supervisor, workingSince: now - 3000 } }))).toContain('>3s</span>')
})

test('Superagent shares message dictation, shortcuts and stop control, and respects an unconfigured model', () => {
  const chat = view(ready())
  expectMarkupContainsAll(chat, ['aria-label="Dictate"', 'aria-keyshortcuts=', 'aria-label="Send to Superagent"'])
  expect(view(ready({ supervisor: { ...ready().supervisor, working: true } }), { onCancel: async () => true })).toContain('aria-label="Stop Superagent"')
  expect(view(ready({ supervisorConfig: { ...configured, status: 'unconfigured' } }))).not.toContain('aria-label="Dictate"')
})

test('a XERXES reply is never a scroll box inside the conversation', async () => {
  expect(await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()).toContain('.supervisor__message--xerxes .md{max-height:none;overflow:visible;padding:0}')
})

test('the XERXES toolbar adapts to its content width with sidebars open', async () => {
  expectMarkupContainsAll(await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text(), [
    '.supervisor{display:flex;flex-direction:column;flex:1 1 auto;min-width:0;min-height:0;overflow:hidden;container-type:inline-size}',
    '@container (max-width:980px){.xpill__value{display:none}}',
  ])
})

test('XERXES replies render as Markdown and the page uses the task composer, not raw text in boxes', () => {
  const html = view(ready({ supervisor: { phase: 'ready', busy: false, confirmations: [], messages: [{ id: 'u1', role: 'user', text: 'hi what can u do?', at: new Date().toISOString(), source: 'text' }, { id: 'x1', role: 'xerxes', text: '**Look**\n- List your tasks', at: new Date().toISOString(), source: 'text' }] } }))
  expectMarkupContainsAll(html, ['<strong>Look</strong>', 'class="msg msg--user"', 'class="composer__input"', 'class="supervisor__stream"'])
  expect(html).not.toContain('**Look**')
})

test('the chooser lists machine, profile, model and effort from the options, and saves only for the owner', () => {
  const options = { machineId: 'm1', profiles: [{ name: 'work', label: 'Work', provider: 'anthropic', defaultModel: 'model-a' }], profile: 'work', models: [{ id: 'model-a', label: 'Model A' }, { id: 'model-b', label: 'Model B' }], model: 'model-a', efforts: [{ effort: 'low' }, { effort: 'high', description: 'think harder' }], defaultEffort: 'low' }
  const state = ready({ machines: { phase: 'ready', list: [{ id: 'm1', label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: ['w'] }] }, supervisorConfig: { ...configured, options: { phase: 'ready', options } } })
  const html = view(state, { chooserOpen: true })
  expectMarkupContainsAll(html, ['aria-expanded="true"', '>Close<', '>Mac<', '<span class="xlist__label">Work</span><span class="xlist__hint">anthropic</span>', '>Model B<', 'title="think harder"', '>Default (low)<'])
  expect(html).not.toContain('<select')
  expect(html).toMatch(/role="radio" aria-checked="true" class="xlist__row is-on"[^>]*>[\s\S]*?>Model A</)
  expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*>Save</)
  const readOnly = view({ ...state, supervisorConfig: { ...state.supervisorConfig, canEdit: false } }, { chooserOpen: true })
  expect(readOnly).toContain('Only the Hub owner can change')
  expect(readOnly).toMatch(/<button type="button" role="radio"[^>]*disabled=""/)
  expect(readOnly).toMatch(/<button[^>]*disabled=""[^>]*>Save</)
})

test('chooser errors and a missing machine are stated, not hidden', () => {
  const html = view(ready({ machines: { phase: 'ready', list: [] }, supervisorConfig: { ...configured, saveError: 'The Hub did not accept that choice.', options: { phase: 'error', error: 'machine offline' } } }), { chooserOpen: true })
  expectMarkupContainsAll(html, ['No machine is linked to this Hub yet', 'The Hub did not accept that choice.', 'machine offline'])
})

test('legacy typed Hub address cleanup is safe without localStorage', () => { expect(() => clearLegacyHubUrl()).not.toThrow() })

test('a pending confirmation renders a card with Confirm and Cancel, who asked, and the truth about what runs', () => {
  const html = view(ready({ supervisor: { phase: 'ready', busy: false, messages: [{ id: 'm1', role: 'xerxes', text: 'I proposed a steer.', at: new Date().toISOString(), source: 'text' }], confirmations: [{ id: 'act-1', tool: 'task.steer', summary: 'Steer the task: focus on tests', targets: ['One / First task'], requestedBy: 'ALICE', state: 'pending', expiresAt: new Date(Date.now() + 60_000).toISOString() }] } }))
  expectMarkupContainsAll(html, ['I proposed a steer.', 'Steer this task?', 'Requested by ALICE', 'Nothing runs until you confirm', '>Confirm<', '>Cancel<'])
})

test('workspace approvals show the complete local command, directory and one explicit action', () => {
  const script = 'echo "review"\n' + 'a'.repeat(250) + ' && echo end'
  const item = { id: 's', tool: 'workspace.run', state: 'pending' as const, targets: ['Xerxes-Agents'], summary: 'Run workspace script: echo…' }
  const html = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...item, runPreview: { text: script, kind: 'script', cwd: 'assets' } }, canAct: true, onRespond: noop }))
  expectMarkupContainsAll(html, ['Run workspace script?', 'assets', 'Xerxes-Agents', 'echo end', '>Run script<'])
  expect(html.indexOf('>Cancel<')).toBeLessThan(html.indexOf('>Run script<'))
  expect(html).not.toContain('shortened')
  expect(renderToStaticMarkup(createElement(ActionConfirmationCard, { item, canAct: true, onRespond: noop }))).toContain('shortened')
})

test('card states are honest: failed shows the error, expired offers no buttons, offline disables them', () => {
  const base = { id: 'a', tool: 'task.stop', summary: 'Stop it', targets: [] as string[] }
  const failed = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'failed', message: 'Could not confirm whether this was applied.' }, canAct: true, onRespond: noop }))
  expectMarkupContainsAll(failed, ['role="alert"', 'Could not confirm whether this was applied.'])
  expect(failed).not.toContain('>Confirm<')
  const expired = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'expired' }, canAct: true, onRespond: noop }))
  expect(expired).toContain('Expired')
  expect(expired).not.toContain('>Confirm<')
  expect(renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...base, state: 'pending' }, canAct: false, onRespond: noop }))).toMatch(/<button[^>]*disabled=""[^>]*>Confirm</)
})

test('only actionable Superagent confirmations get the response contour', () => {
  const card = (state: 'pending' | 'confirming' | 'confirmed' | 'cancelled' | 'failed' | 'expired', canAct = true) =>
    renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { id: 'confirm', tool: 'task.stop', summary: 'Stop it', targets: [], state }, canAct, onRespond: noop }))
  expect(card('pending')).toContain('decision-edge')
  expect(card('pending', false)).not.toContain('decision-edge')
  for (const state of ['confirming', 'confirmed', 'cancelled', 'failed', 'expired'] as const) expect(card(state)).not.toContain('decision-edge')
})
