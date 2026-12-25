// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** First launch, the Local/Hybrid/Cloud menu, the model-then-source steps and the setup strip above the message box. */

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { setShowsAgentChoices, showsAgentChoices } from '../src/desktop/renderer/agentChoices.js'
import { LocalSetupStrip } from '../src/desktop/renderer/LocalSetupStrip.js'
import { needsModel, sendsPicturesToCloud } from '../src/desktop/renderer/App.js'
import { belongsHere, readHeld, readUnfinished, writeHeld, writeUnfinished } from '../src/desktop/renderer/heldMessages.js'
import { chatModelMismatch, chatModelName, cloudModel, downloadProgress, localAvailability, modeTexts, ownLocalModel, runOnCloudModel, setupLine, setupProblem } from '../src/desktop/renderer/modeChoice.js'
import type { FeaturedMaker } from '../src/desktop/renderer/modelSources.js'
import { SettingsFold } from '../src/desktop/renderer/panelPrimitives.js'
import { PickModel, signInError, type ChooserStep } from '../src/desktop/renderer/PickModel.js'
import { localSetupJobView, localStatusView, runModeView } from '../src/desktop/renderer/runModeView.js'
import { SimpleModelMenu, usesSimpleMenu } from '../src/desktop/renderer/SimpleModelMenu.js'
import { store, Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { WelcomeSteps, welcomeStage } from '../src/desktop/renderer/Welcome.js'
import type { HeldMessage } from '../src/desktop/renderer/types.js'
import { FakeDesktopBridge, expectMarkupContainsAll, withDesktopWindow, type DesktopBridgeResponder } from './support/desktopHarness.js'
import { waitUntil } from './support/tempWorkspace.js'

const BONSAI = 'ternary-bonsai-2.5-27b'
const featured: readonly FeaturedMaker[] = [{ id: 'anthropic', name: 'Anthropic', models: [{ id: 'claude-opus-5-6', name: 'Claude Opus 5.6', family: 'opus', released: '2026-11-20' }] }]
const localWorker = { profile: 'bonsai-local', model: BONSAI, local: true }, cloudWorker = { profile: 'claude-code', model: 'claude-code/opus', local: false }
const providers = [
  { name: 'bonsai-local', provider: 'custom', model: BONSAI, active: false, local: true },
  { name: 'claude-code', label: 'Claude Code', provider: 'claude-code', model: 'claude-code/opus', active: true, local: false },
] as unknown as Snapshot['providers']
const status = (over: Record<string, unknown> = {}) => localStatusView({
  ready: false, engine: { label: 'llama.cpp', found: true, new_enough: true }, model: { id: BONSAI, label: 'Ternary Bonsai 2.5 27B', bytes: 8_270_000_000, downloaded: false },
  server: { running: false, port: null, context_length: null }, memory_bytes: 25_769_803_776, blocker: null, ...over,
})
const setup = (over: Partial<Snapshot['localSetup']> = {}): Snapshot['localSetup'] => ({ status: status(), job: null, then: null, last: null, error: '', loading: false, ...over })
const running = localSetupJobView({ id: 'j', state: 'running', step: 'Downloading', percent: 12 })
const snap = (over: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(), connection: 'online', runModeKnown: true, noWorkspace: false, cwd: '/work', model: BONSAI, providers, featuredModels: featured, localSetup: setup(), ...over,
})
const mode = (name: string, over: Record<string, unknown> = {}) => runModeView({ ok: true, mode: name, worker: name === 'private' ? localWorker : cloudWorker, restart_pending: false, locked_by: [], ...over })
const waitingMessage = (over: Partial<HeldMessage> = {}): HeldMessage => ({ id: 'h1', text: 'Summarize report.pdf', images: 0, mode: 'private', workspace: '/work', sessionId: 's1', started: false, ...over })
const html = (el: Parameters<typeof renderToStaticMarkup>[0]): string => renderToStaticMarkup(el)

const restores: Array<() => void> = []
afterEach(() => { while (restores.length) restores.pop()!() })
// The mode actions go through the app's one store, which starts once: later tests answer through the same bridge.
let answer: DesktopBridgeResponder = () => ({ ok: true }), shared: FakeDesktopBridge | null = null
function connect(respond: DesktopBridgeResponder): FakeDesktopBridge {
  answer = respond
  const bridge = shared ?? new FakeDesktopBridge((m, p) => m === 'initialize' ? { session_id: 's1', session: { id: 's1', title: '', cwd: '/work' }, model: BONSAI, cwd: '/work', daemon_protocol: 35 }
    : m === 'session.list' || m === 'session.active_list' ? { ok: true, sessions: [] } : answer(m, p))
  restores.push(withDesktopWindow(bridge))
  if (shared) bridge.resetCalls(); else store.start(bridge)
  shared = bridge
  return bridge
}

test('the first screen shows once: for a runtime that has modes and no choice yet, never over a set-up app', () => {
  expect(welcomeStage(snap({ connection: 'connecting', runModeKnown: false, runMode: null }), false, false)).toBe('starting')
  const fresh = snap({ runMode: runModeView({ ok: true, mode: null, worker: null, restart_pending: false, locked_by: [] }) })
  expect(welcomeStage(fresh, false, false)).toBe('choose')
  expect(welcomeStage(fresh, true, false)).toBeNull()
  expect(welcomeStage(fresh, true, true)).toBe('choose')
  expect(welcomeStage(snap({ runMode: mode('cloud') }), false, false)).toBeNull()
  expect(welcomeStage(snap({ runMode: null }), false, false)).toBeNull()
  // The local download already started here: the app is open with the first message waiting.
  expect(welcomeStage(snap({ runMode: fresh.runMode, localSetup: setup({ job: running, then: { mode: 'private', profile: null, model: null, lead: null } }) }), false, false)).toBeNull()
  expect(welcomeStage(snap({ ...fresh, storageScope: 'ssh:box' }), false, false)).toBeNull()
})

test('the first screen asks one question, says what each answer needs, and keeps Cloud open when this computer is too small', () => {
  const steps = (over: Partial<Snapshot>): string => html(createElement(WelcomeSteps, { snap: snap({ runMode: null, ...over }), finish: () => {}, closable: false }))
  const ready = steps({})
  expectMarkupContainsAll(ready, ['Where should Xerxes run?', 'data-mode="cloud"', 'data-mode="hybrid"', 'data-mode="private"', 'Ready in about a minute', 'Downloads Ternary Bonsai 2.5 27B', 'No account needed.'])
  expect(ready).not.toMatch(/harness|daemon|provider profile|endpoint/i)
  const small = steps({ localSetup: setup({ status: status({ blocker: 'The local model needs 24 GB of memory. This Mac has 8 GB.' }) }) })
  expect(small.match(/The local model needs 24 GB of memory/g)).toHaveLength(2)
  expect(small).toMatch(/class="hello__card" data-mode="cloud"/)
  expect(small).toMatch(/class="hello__card" disabled="" data-mode="private"/)
})

test('model first, then source: the list has real names, and a picked model shows only the ways to reach it', () => {
  const props = { featured, sources: [], loading: false, providers: [], providerTypes: [], onPick: () => {} }
  const models = html(createElement(PickModel, props))
  expectMarkupContainsAll(models, ['Choose a model', 'Claude Opus 5.6'])
  const sources = html(createElement(PickModel, { ...props, initialStep: { at: 'sources', wanted: { key: 'claude-opus-5.6', name: 'Claude Opus 5.6', maker: 'anthropic' } } }))
  expectMarkupContainsAll(sources, ['How do you want to connect to Claude Opus 5.6?', 'Claude account', 'Anthropic API key', 'OpenRouter API key', 'Custom endpoint'])
  expect(sources).not.toContain('ChatGPT')
  expect(sources).not.toContain('Codex')
})

test('sign-in failures say what to do next', () => {
  expect(signInError('Error: listen EADDRINUSE: address already in use 127.0.0.1:1455')).toStartWith('Another sign-in is still open.')
  expect(signInError('TypeError: fetch failed')).toContain('Check your internet connection')
  expect(signInError('access_denied')).toBe('Sign-in was not completed. Try again when you are ready.')
})

test('the simple menu gives way to the full one only for agent controls, VS Code, SSH or a chat another agent runs', () => {
  const base = snap({ runMode: mode('cloud') })
  expect(usesSimpleMenu(base, false, false)).toBe(true)
  expect(usesSimpleMenu(base, true, false)).toBe(false)
  expect(usesSimpleMenu(base, false, true)).toBe(false)
  expect(usesSimpleMenu({ ...base, storageScope: 'ssh:box' }, false, false)).toBe(false)
  expect(usesSimpleMenu({ ...base, runMode: null }, false, false)).toBe(false)
  const menu = html(createElement(SimpleModelMenu, { snap: snap({ runMode: mode('hybrid', { lead: 'cloud', worker: cloudWorker }) }), defaultOpen: true }))
  expectMarkupContainsAll(menu, ['>Local<', '>Hybrid<', '>Cloud<', 'Claude Opus 5.6', 'Ternary Bonsai 2.5 27B'])
  expect(menu).not.toMatch(/Antigravity|Codex|Harness/)
})

test('Local offers the servers already on this computer, even where the built-in model does not fit', () => {
  const ollama = { name: 'ollama', provider: 'ollama', model: 'qwen3-14b', active: true, local: true, baseUrl: 'http://127.0.0.1:11434/v1' } as unknown as Snapshot['providers'][number]
  const menu = (over: Partial<Snapshot>): string => html(createElement(SimpleModelMenu, { snap: snap({ providers: [...providers, ollama], ...over }), defaultOpen: true }))
  const builtIn = menu({ runMode: mode('private') })
  expectMarkupContainsAll(builtIn, ['Ternary Bonsai 2.5 27B', '>In use<', '>Use</button>', '<small>Ollama on ', 'Use your own local server, such as Ollama or LM Studio'])
  const small = setup({ status: status({ blocker: 'The local model needs 24 GB of memory. This Mac has 8 GB.' }) })
  const onOllama = menu({ localSetup: small, runMode: mode('private', { worker: { profile: 'ollama', model: 'qwen3-14b', local: true } }) })
  expectMarkupContainsAll(onOllama, ['The built-in model is not available here. The local model needs 24 GB of memory.', '>In use<'])
  // From Cloud on a small computer, Hybrid is off and Local is still open.
  const cloudOnSmall = menu({ localSetup: small, runMode: mode('cloud'), model: 'claude-code/opus' })
  expect(cloudOnSmall).toMatch(/<button[^>]*disabled=""[^>]*>Hybrid</)
  expect(cloudOnSmall).not.toMatch(/<button[^>]*disabled=""[^>]*>Local</)
})

test('agent controls stay off until turned on, and the choice is kept', () => {
  const kept = new Map<string, string>(), before = Object.getOwnPropertyDescriptor(globalThis, 'window')
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { xerxes: {}, dispatchEvent: () => true, localStorage: { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => { kept.set(k, v) }, removeItem: (k: string) => { kept.delete(k) } } } })
  try {
    expect(showsAgentChoices()).toBe(false)
    setShowsAgentChoices(true); expect(showsAgentChoices()).toBe(true)
    setShowsAgentChoices(false); expect(showsAgentChoices()).toBe(false)
  } finally { if (before) Object.defineProperty(globalThis, 'window', before); else delete (globalThis as { window?: unknown }).window }
})

test('the strip says what is downloading and what answers meanwhile, then keeps a waiting message in sight', () => {
  const strip = (over: Partial<Snapshot>, held: HeldMessage | null = null): string => html(createElement(LocalSetupStrip, { snap: snap(over), held }))
  expect(strip({ runMode: mode('private') })).toBe('')
  const hybrid = strip({ runMode: mode('cloud'), model: 'claude-code/opus', localSetup: setup({ job: running, then: { mode: 'hybrid', profile: 'claude-code', model: 'claude-code/opus', lead: 'cloud' } }) })
  expectMarkupContainsAll(hybrid, ['Getting Ternary Bonsai 2.5 27B ready for Hybrid (12%).', 'Until then Claude Opus 5.6 does everything in the cloud, including reading your files.', 'Stay on Cloud', 'aria-valuenow="12"'])
  const waiting = strip({ runMode: null, localSetup: setup({ job: running, then: { mode: 'private', profile: null, model: null, lead: null } }) }, waitingMessage())
  expectMarkupContainsAll(waiting, ['it is sent when the model is ready', 'Waiting to send: “Summarize report.pdf”', '>Edit</button>'])
  expect(waiting).not.toContain('Send now')
  // A change of mode that waits for other work says so, and names what happens to a message sent now.
  const switching = strip({ runMode: mode('hybrid', { restart_pending: true, running_mode: 'cloud' }), model: 'claude-code/opus' }, waitingMessage({ mode: 'hybrid' }))
  expectMarkupContainsAll(switching, ['Switching to Hybrid when the other work in Xerxes is finished. Your message is sent then.', 'Stop that work and switch now', 'Waiting to send'])
  expect(switching).not.toContain('Send now')
  // Pictures are not kept when the app closes, so such a message never goes out by itself.
  expectMarkupContainsAll(strip({ runMode: mode('private') }, waitingMessage({ images: 2 })), ['Its pictures were not kept', 'Send without them'])
  // A choice whose download was cut off is offered again, with its size on the button.
  const unfinished = strip({ runMode: mode('cloud'), model: 'claude-code/opus', unfinishedLocal: { mode: 'hybrid', profile: 'claude-code', model: 'claude-code/opus', lead: 'cloud' } })
  expectMarkupContainsAll(unfinished, ['You chose Hybrid, but Ternary Bonsai 2.5 27B is not ready', 'Continue the 8.3 GB download', 'Not now'])
})

test('a chat on this computer is never moved to the cloud, or downloaded for, by a button that does not say so', () => {
  const kept = html(createElement(LocalSetupStrip, { snap: snap({ runMode: mode('cloud') }), held: null }))
  expectMarkupContainsAll(kept, ['This chat stays on this Mac, with Ternary Bonsai 2.5 27B. New chats use Cloud.', 'Send this chat to Claude Opus 5.6', 'The whole chat goes to Claude account'])
  expect(kept).not.toContain('Download')
})

test('a waiting message belongs to its own chat and survives a restart of the app', () => {
  const kept = new Map<string, string>(), before = Object.getOwnPropertyDescriptor(globalThis, 'window')
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { xerxes: {}, localStorage: { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => { kept.set(k, v) } } } })
  try {
    const fresh = waitingMessage(), older = waitingMessage({ id: 'h2', sessionId: 's9', started: true, text: 'And the totals?' })
    writeHeld([fresh, older]); expect(readHeld()).toEqual([fresh, older])
    expect(new Store().getSnapshot().heldMessages).toEqual([fresh, older])
    // Written before its chat had a first message: the next empty chat in that folder is its place, and no other folder.
    expect(belongsHere(fresh, { workspace: '/work', sessionId: 'new', blank: true })).toBe(true)
    expect(belongsHere(fresh, { workspace: '/work', sessionId: 'other', blank: false })).toBe(false)
    expect(belongsHere(fresh, { workspace: '/elsewhere', sessionId: 'new', blank: true })).toBe(false)
    // Written in a running chat: that chat only.
    expect(belongsHere(older, { workspace: '/work', sessionId: 's9', blank: false })).toBe(true)
    expect(belongsHere(older, { workspace: '/work', sessionId: 'new', blank: true })).toBe(false)
    kept.set('xerxes.desktop.held.v1', '{"broken"'); expect(readHeld()).toEqual([])
    writeUnfinished({ mode: 'hybrid', profile: 'claude-code', model: 'claude-code/opus', lead: 'cloud' }); expect(readUnfinished()).toMatchObject({ mode: 'hybrid', lead: 'cloud' })
    writeUnfinished(null); expect(readUnfinished()).toBeNull()
  } finally { if (before) Object.defineProperty(globalThis, 'window', before); else delete (globalThis as { window?: unknown }).window }
})

test('a message sent before a change of mode is through waits for it, then goes out', async () => {
  let busy = true
  const changed = (): Record<string, unknown> => ({ ok: true, mode: 'hybrid', lead: 'cloud', worker: cloudWorker, restart_pending: busy, running_mode: busy ? 'cloud' : 'hybrid', locked_by: [] })
  const bridge = connect(m => m === 'run_mode.set' || m === 'run_mode.get' ? changed() : m === 'desktop.restartRuntime' ? busy ? { ok: false, busy: true, blockers: ['Report'] } : { ok: true } : { ok: true })
  await waitUntil(() => store.getSnapshot().connection === 'online' && store.getSnapshot().cwd === '/work')
  expect(await store.setRunMode('hybrid', { workerProfile: 'claude-code' })).toMatchObject({ ok: true })
  expect(await store.submit('Total the invoices', undefined, [], 'composer')).toBe(true)
  store.flush()
  expect(bridge.calls.some(c => c.method === 'turn.submit')).toBe(false)
  expect(store.heldHere()).toMatchObject({ text: 'Total the invoices', mode: 'hybrid' })
  busy = false
  await store.switchModeNow()
  await waitUntil(() => bridge.calls.some(c => c.method === 'turn.submit'))
  expect(bridge.calls.find(c => c.method === 'turn.submit')?.params).toMatchObject({ text: 'Total the invoices' })
  expect(bridge.calls.filter(c => c.method === 'desktop.restartRuntime').at(-1)?.params).toMatchObject({ force: true })
  store.flush(); expect(store.heldHere()).toBeNull()
})

test('nothing to answer yet asks for a model; Hybrid asks before a picture goes to the cloud', () => {
  const none = runModeView({ ok: true, mode: null, worker: null, restart_pending: false, locked_by: [] })
  expect(needsModel(snap({ runMode: none, model: '' }))).toBe(true)
  expect(needsModel(snap({ runMode: none, model: '', localSetup: setup({ job: running, then: { mode: 'private', profile: null, model: null, lead: null } }) }))).toBe(false)
  expect(needsModel(snap({ runMode: mode('cloud') }))).toBe(false)
  expect(needsModel(snap({ runMode: null }))).toBe(false)
  expect(sendsPicturesToCloud(snap({ runMode: mode('hybrid', { lead: 'cloud' }), model: 'claude-opus-5-6' }))).toBe(true)
  // A chat kept on the local model has no cloud lead to send it to.
  expect(sendsPicturesToCloud(snap({ runMode: mode('hybrid', { lead: 'cloud' }), model: BONSAI }))).toBe(false)
  expect(sendsPicturesToCloud(snap({ runMode: mode('hybrid', { lead: 'local' }) }))).toBe(false)
  expect(sendsPicturesToCloud(snap({ runMode: mode('cloud') }))).toBe(false)
})

test('a chat is only called local when its own source runs here, not when the model name matches', () => {
  const both = [
    { name: 'lmstudio', provider: 'custom', model: 'openai/gpt-oss-20b', active: false, local: true },
    { name: 'openrouter', provider: 'openrouter', model: 'openai/gpt-oss-20b', active: true, local: false },
  ] as unknown as Snapshot['providers']
  const worker = { profile: 'openrouter', model: 'openai/gpt-oss-20b', local: false }
  const at = (modelLocal: boolean | null, name = 'hybrid'): Snapshot => snap({ runMode: mode(name, { worker, lead: name === 'hybrid' ? 'cloud' : null }), model: 'openai/gpt-oss-20b', modelLocal, providers: both })
  expect(chatModelMismatch(at(false))).toBeNull(); expect(chatModelMismatch(at(false, 'cloud'))).toBeNull()
  expect(sendsPicturesToCloud(at(false))).toBe(true)
  expect(chatModelMismatch(at(true))).toBe('local-chat'); expect(sendsPicturesToCloud(at(true))).toBe(false)
  expect(html(createElement(LocalSetupStrip, { held: null, snap: at(false, 'cloud') }))).toBe('')
  expectMarkupContainsAll(html(createElement(LocalSetupStrip, { held: null, snap: at(true, 'cloud') })), ['This chat stays on', '(OpenRouter)</button>'])
})

test('Settings connects a source without using it', () => {
  const page = (step: ChooserStep): string => html(createElement(PickModel, { featured, sources: [], loading: false, providers: [], providerTypes: [], initialStep: step, onBack: () => undefined, onConnected: () => undefined, pickNote: 'Choosing a cloud model here switches Xerxes from Local to Cloud.', onPick: () => undefined }))
  const source = { name: 'openai', label: 'openai', provider: 'openai', active: false, models: [{ id: 'gpt-6', provider: 'openai' }] }
  expectMarkupContainsAll(page({ at: 'connected', source }), ['is connected. Nothing else has changed.', 'Use one of its models', '>Done</button>'])
  expectMarkupContainsAll(page({ at: 'offer', source }), ['switches Xerxes from Local to Cloud'])
})

test('the download line says how much is here and, once it can tell, how long the rest takes', () => {
  const at = (percent: number, id = 'dl'): Pick<Snapshot, 'localSetup'> => ({ localSetup: setup({ job: localSetupJobView({ id, state: 'running', step: `Downloading Ternary Bonsai: ${percent}% (x)`, percent }) }) })
  expect(downloadProgress(at(10), 0)).toBe('0.8 of 8.3 GB')
  expect(downloadProgress(at(20), 60_000)).toBe('1.7 of 8.3 GB, about 8 minutes left')
  expect(downloadProgress(at(97), 600_000)).toContain('about a minute left')
  expect(downloadProgress({ localSetup: setup({ job: localSetupJobView({ id: 'e', state: 'running', step: 'Downloading the local engine: 40% (1 / 2)', percent: 40 }) }) })).toBe('')
})

test('a failed setup gives a reason someone can act on and keeps the program output folded away', () => {
  const failed = localSetupJobView({ id: 'j', state: 'failed', step: 'x', error: { code: 'START_FAILED', message: 'ggml_metal_init: error: failed to allocate buffer' } })!
  expect(setupProblem(failed, 'this Mac')).toEqual({ text: 'It was downloaded, but it could not start on this Mac. Close other large apps and try again.', detail: 'ggml_metal_init: error: failed to allocate buffer' })
  expect(setupProblem({ code: 'NETWORK', error: 'socket hang up' }).text).toContain('continue where it left off')
  expect(setupProblem({ code: 'INSUFFICIENT_DISK', error: 'Free up 9 GB first.' })).toEqual({ text: 'Free up 9 GB first.', detail: '' })
  expect(setupProblem({ code: 'NEW_CODE', error: 'x' })).toEqual({ text: 'Something went wrong while setting it up.', detail: 'x' })
  const strip = html(createElement(LocalSetupStrip, { held: null, snap: snap({ runMode: mode('cloud'), model: 'claude-code/opus', localSetup: setup({ job: failed }) }) }))
  expect(strip).toMatch(/role="alert".*could not start.*Try again.*<details[^>]*><summary>Details<\/summary><pre>ggml_metal_init/)
})

test('a chat left on the other side of the mode is pointed out, not silently refused', () => {
  expect(chatModelMismatch(snap({ runMode: mode('private'), model: 'claude-code/opus' }))).toBe('cloud-chat')
  expect(chatModelMismatch(snap({ runMode: mode('cloud'), model: BONSAI }))).toBe('local-chat')
  expect(chatModelMismatch(snap({ runMode: mode('private') }))).toBeNull()
})

test('names in the menu are real models, including the one on a server of the person’s own', () => {
  expect(cloudModel(snap({ runMode: mode('cloud') }))).toMatchObject({ name: 'Claude Opus 5.6', source: 'Claude account' })
  expect(chatModelName(snap({ runMode: mode('private') }))).toBe('Ternary Bonsai 2.5 27B')
  const own = mode('private', { worker: { profile: 'ollama', model: 'qwen3-14b', local: true } })
  expect(ownLocalModel(own)).toEqual({ profile: 'ollama', model: 'qwen3-14b' })
  expect(ownLocalModel(mode('private'))).toBeNull()
  expect(chatModelName(snap({ runMode: own, model: own!.worker!.model }))).toMatch(/^Qwen ?3/i)
})

test('each mode states where typed text and files go', () => {
  const text = Object.fromEntries(modeTexts('this Mac').map(t => [t.mode, t.privacy]))
  expect(text.private).toBe('Nothing you type leaves this Mac.')
  expect(text.cloud).toContain('go to that model’s provider')
  expect(setupLine(snap({ runMode: null, localSetup: setup({ job: running }) }), { mode: 'private', profile: null, model: null, lead: null })).toContain('it is sent when the model is ready')
  expect(localAvailability({ localSetup: setup({ status: null }) })).toMatchObject({ checking: true, ready: false })
})

test('picking a cloud model for Hybrid before the local model is here runs it alone, and Hybrid follows the download', async () => {
  const bridge = connect((m, p) => m === 'run_mode.set' ? (p as { mode: string }).mode === 'hybrid' ? { ok: false, code: 'needs_local_setup', error: 'x' } : { ok: true, mode: 'cloud', worker: cloudWorker, restart_pending: false, locked_by: [] }
    : m === 'local.setup' ? { ok: true, job: { id: 'j', state: 'running', step: 'Starting', percent: 0 } } : { ok: true })
  await runOnCloudModel({ profile: 'claude-code', model: 'claude-code/opus' }, 'hybrid')
  expect(bridge.calls.filter(c => c.method === 'run_mode.set').map(c => c.params)).toEqual([
    { mode: 'hybrid', worker_profile: 'claude-code', worker_model: 'claude-code/opus', lead: 'cloud' }, { mode: 'cloud', worker_profile: 'claude-code', worker_model: 'claude-code/opus' },
  ])
  expect(bridge.calls.find(c => c.method === 'local.setup')?.params).toMatchObject({ then_mode: 'hybrid', then_worker_profile: 'claude-code', then_worker_model: 'claude-code/opus', then_lead: 'cloud' })
})

test('an address that turns out to be on this computer becomes Local instead of an error', async () => {
  const bridge = connect((m, p) => m === 'run_mode.set' ? (p as { mode: string }).mode === 'cloud' ? { ok: false, code: 'wrong_location', error: 'Ollama is not a cloud model. Choose Local to use it.' } : { ok: true, mode: 'private', worker: { profile: 'ollama', model: 'qwen3', local: true }, restart_pending: false, locked_by: [] } : { ok: true })
  expect(await runOnCloudModel({ profile: 'ollama', model: 'qwen3' }, 'cloud')).toMatchObject({ ok: true })
  expect(bridge.calls.filter(c => c.method === 'run_mode.set').at(-1)?.params).toEqual({ mode: 'private', worker_profile: 'ollama', worker_model: 'qwen3' })
  expect(store.getSnapshot().runModeError).toBe('')
})

test('rare settings are folded until asked for', () => {
  const fold = html(createElement(SettingsFold, { title: 'Chat details and limits', note: 'Rarely needed', children: 'inside' }))
  expect(fold).toContain('Chat details and limits')
  expect(fold).not.toContain('<details open')
})
