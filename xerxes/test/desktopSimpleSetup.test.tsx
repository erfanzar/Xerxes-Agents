// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** First launch, the Local/Hybrid/Cloud menu, the model-then-source steps and the setup strip above the message box. */

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { setShowsAgentChoices, showsAgentChoices } from '../src/desktop/renderer/agentChoices.js'
import { LocalSetupStrip } from '../src/desktop/renderer/LocalSetupStrip.js'
import { ApprovalCard, needsModel, sendsPicturesToCloud } from '../src/desktop/renderer/App.js'
import { belongsHere, readHeld, readUnfinished, writeHeld, writeUnfinished } from '../src/desktop/renderer/heldMessages.js'
import { chatModelMismatch, chatModelName, cloudModel, downloadProgress, localAvailability, modeTexts, ownLocalModel, runOnCloudModel, setupLine, setupProblem } from '../src/desktop/renderer/modeChoice.js'
import { sourceIdentity, wantedModel, type FeaturedMaker, type SourceModels } from '../src/desktop/renderer/modelSources.js'
import { SettingsFold } from '../src/desktop/renderer/panelPrimitives.js'
import { folderPrivacy, KeepPrivateSwitch, PrivateFoldersSettings } from '../src/desktop/renderer/PrivateFolders.js'
import { PickModel, signInError, type ChooserStep } from '../src/desktop/renderer/PickModel.js'
import { localSetupJobView, localStatusView, runModeView } from '../src/desktop/renderer/runModeView.js'
import { SensitiveBody, sensitiveOption, sensitiveTitle } from '../src/desktop/renderer/SensitiveFiles.js'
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

test('every way to connect is listed, with which account or key is connected and which one is in use', () => {
  const opus = [{ id: 'claude-opus-5-6', provider: 'anthropic' }], wanted = { key: 'claude-opus-5-6', name: 'Claude Opus 5.6', maker: 'anthropic' }
  const claude: SourceModels = { name: 'claude-code', label: 'Claude Code', provider: 'claude-code', active: true, models: opus, account: { email: 'ana@example.test', plan: 'Max', via: 'claude_code' } }
  const page = (over: Partial<Parameters<typeof PickModel>[0]>): string => html(createElement(PickModel, { featured, sources: [], loading: false, providers: [], providerTypes: [], initialStep: { at: 'sources', wanted }, onPick: () => undefined, ...over }))
  const one = page({ sources: [claude], inUse: wanted.key, inUseProfile: 'claude-code' })
  expectMarkupContainsAll(one, ['Connected', 'ana@example.test · Max plan · signed in through Claude Code', 'In use', 'Connect another way', 'Another Claude account', 'Sign in with a different one', 'Anthropic API key', 'OpenRouter API key', 'Custom endpoint'])
  const keyed: SourceModels = { name: 'anthropic', label: 'anthropic', provider: 'anthropic', active: false, models: opus, keyHint: 'wxyz' }
  const two = page({ sources: [claude, keyed], inUse: wanted.key, inUseProfile: 'claude-code' })
  expectMarkupContainsAll(two, ['Key ending in wxyz', 'Use this'])
  expect(two).not.toContain('Add key</span></button><button type="button" class="chooser__source"><span class="chooser__name">Anthropic API key')
  // An account without this model is still shown, with the reason, and one whose models did not load is not blamed for it.
  const other: SourceModels = { ...claude, models: [{ id: 'claude-haiku-5-5', provider: 'anthropic' }] }
  expectMarkupContainsAll(page({ sources: [other] }), ['ana@example.test · Signed in, but it does not offer Claude Opus 5.6', 'See its models', 'Another Claude account'])
  expect(page({ sources: [{ ...other, warning: 'HTTP 500' }] })).toContain('could not get its models just now')
  expect(page({ sources: [other], loading: true })).toContain('Checking its models…')
  // A sign-in that has ended is said, and is not offered as something to use.
  const ended = page({ signedOut: [{ name: 'claude-code', label: 'Claude Code', provider: 'claude-code' }] })
  expectMarkupContainsAll(ended, ['Use your Claude Pro, Max or Team plan. You are not signed in.', 'Sign in'])
  expect(ended).not.toMatch(/Use this|Another Claude account|>Connected</)
})

test('the connection of a model can be changed from the list, even with one source', () => {
  const sources: SourceModels[] = [{ name: 'claude-code', label: 'Claude Code', provider: 'claude-code', active: true, models: [{ id: 'claude-opus-5-6', provider: 'anthropic' }] }]
  expectMarkupContainsAll(html(createElement(PickModel, { featured, sources, loading: false, providers: [], providerTypes: [], onPick: () => undefined })), ['aria-label="Change how Claude Opus 5.6 connects"'])
})

test('an account or key is told apart by its address, plan or last characters', () => {
  const at = (account: SourceModels['account'], keyHint?: string): string => sourceIdentity({ provider: 'x', ...(account ? { account } : {}), ...(keyHint ? { keyHint } : {}) })
  expect(at({ via: 'codex', email: 'ana@example.test', plan: 'Business' })).toBe('ana@example.test · Business plan · signed in through Codex')
  expect(at({ via: 'xerxes' })).toBe('Signed in through Xerxes')
  expect(at(undefined, 'wxyz')).toBe('Key ending in wxyz')
  expect(at(undefined)).toBe('')
  // "Default" at an account stands for its newest model, so it can be connected another way.
  expect(wantedModel({ key: 'default', name: 'Claude (chosen by your account)', model: 'claude-code/default' }, 'claude-code', featured)).toEqual({ key: 'claude-opus-5-6', name: 'Claude Opus 5.6', maker: 'anthropic' })
})

test('sign-in failures say what to do next', () => {
  expect(signInError('Error: listen EADDRINUSE: address already in use 127.0.0.1:1455')).toStartWith('Another sign-in is still open.')
  expect(signInError('TypeError: fetch failed')).toContain('Check your internet connection')
  expect(signInError('Error: Anthropic sign-in was not completed: access_denied')).toBe('Sign-in was not completed. Try again when you are ready.')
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
  // Where the cloud model opens files anyway, a picture is nothing to ask about; in a private folder it is.
  const kept = (folders: string[]) => snap({ runMode: mode('hybrid', { lead: 'cloud', private_folders: folders, privacy: { all_files: false } }), model: 'claude-opus-5-6' })
  expect(sendsPicturesToCloud(kept([]))).toBe(false); expect(sendsPicturesToCloud(kept(['/work']))).toBe(true)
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

test('the folder of a chat is kept private from the model menu, which says what that means in each mode', () => {
  const at = (name: string, cwd: string, folders: string[], over: Record<string, unknown> = {}): string => html(createElement(KeepPrivateSwitch, { onManage: () => {}, snap: snap({ cwd, runMode: mode(name, { private_folders: folders, privacy: { all_files: false }, ...over }) }) }))
  const acme = '/Users/sam/Clients/Acme', open = at('hybrid', acme, [])
  expectMarkupContainsAll(open, ['Keep this folder private', 'The cloud model can open “Acme”.', '>Private folders</button>']); expect(open).not.toContain('checked')
  expectMarkupContainsAll(at('hybrid', acme, [acme]), ['checked=""', 'The cloud model cannot open “Acme”. Ternary Bonsai 2.5 27B on this Mac works in it, which takes longer.', 'All private folders'])
  expectMarkupContainsAll(at('cloud', acme, [acme]), ['in Cloud nothing works in it. In Hybrid, Ternary Bonsai 2.5 27B on this Mac does.'])
  // Kept by a folder above it: this switch cannot open it alone.
  expectMarkupContainsAll(at('hybrid', acme, ['/Users/sam/Clients']), ['disabled=""', 'checked=""', '“Acme” is in ~/Clients, which is private.'])
  expectMarkupContainsAll(at('cloud', '/Users/sam/Clients', [acme]), ['One folder in “Clients” is private. The cloud model can open the rest.'])
  expectMarkupContainsAll(at('hybrid', acme, [], { privacy: { all_files: true } }), ['Every file is private', 'does all the file work'])
  // Nothing goes out in Local, the home folder is where everything lives, and an older runtime has no private folders.
  for (const none of [at('private', acme, []), at('hybrid', '/Users/sam', []), at('hybrid', acme, [], { lead: 'local' }), html(createElement(KeepPrivateSwitch, { onManage: () => {}, snap: snap({ cwd: acme, runMode: mode('hybrid') }) }))]) expect(none).toBe('')
  expect(folderPrivacy('/Users/sam/Clients2', ['/Users/sam/Clients'])).toEqual({ keptBy: null, itself: false, inside: 0 })
})

test('Settings lists the private folders, adds one through the folder dialog, and sends each change at once', async () => {
  const page = (name: string, folders: string[] | undefined, over: Partial<Snapshot> = {}): string => html(createElement(PrivateFoldersSettings, { snap: snap({ runMode: mode(name, folders ? { private_folders: folders, privacy: { all_files: false } } : {}), ...over }) }))
  expectMarkupContainsAll(page('hybrid', ['/Users/sam/Clients/Acme']), ['Private folders', '>Acme<', '~/Clients/Acme', 'Stop keeping ~/Clients/Acme private', 'Add a folder', 'Keep every file private', 'What a chat has already read stays in that chat.'])
  expectMarkupContainsAll(page('cloud', []), ['None yet.', 'In Cloud nothing works in them']); expect(page('cloud', [])).not.toContain('Keep every file private')
  expect(page('hybrid', undefined)).toBe(''); expect(page('hybrid', [], { storageScope: 'ssh:box' })).toBe('')

  let folders: string[] = []
  const bridge = connect((m, p) => {
    if (m !== 'private_folders.set') return { ok: true }
    const { add = [], remove = [] } = p as { add?: string[]; remove?: string[] }
    if (add.includes('/gone')) return { ok: false, code: 'invalid_folder', error: 'There is no such folder.' }
    folders = [...folders.filter(f => !remove.includes(f)), ...add]
    return { ok: true, mode: 'hybrid', worker: cloudWorker, lead: 'cloud', private_folders: folders, privacy: { all_files: false }, restart_pending: false, locked_by: [] }
  })
  const picks: Array<string | null> = ['/Users/sam/Taxes', null]
  Object.assign(bridge, { chooseFolder: async () => picks.shift() ?? null })
  await store.addPrivateFolder(); await store.addPrivateFolder()
  expect(store.getSnapshot().runMode?.privateFolders).toEqual(['/Users/sam/Taxes'])
  await store.changePrivateFolders({ add: ['/gone'] })
  expect(store.getSnapshot()).toMatchObject({ runModeError: 'There is no such folder.', runModeSaving: false, runMode: { privateFolders: ['/Users/sam/Taxes'] } })
  await store.changePrivateFolders({ remove: ['/Users/sam/Taxes'] })
  expect(store.getSnapshot()).toMatchObject({ runModeError: '', runMode: { privateFolders: [] } })
  expect(bridge.calls.filter(c => c.method === 'private_folders.set').map(c => c.params)).toEqual([{ add: ['/Users/sam/Taxes'] }, { add: ['/gone'] }, { remove: ['/Users/sam/Taxes'] }])
})

test('the card for a sensitive file names both models, says why it asks, and sends the answer picked', async () => {
  const both = snap({ runMode: mode('hybrid', { private_folders: [], privacy: { all_files: false, ask_sensitive: true } }), localSetup: setup({ status: status({ ready: true, model: { id: BONSAI, label: 'Ternary Bonsai 2.5 27B', bytes: 8_270_000_000, downloaded: true } }) }) }), without = snap({ runMode: both.runMode }), unknown = snap({ runMode: both.runMode, localSetup: setup({ status: null }) })
  const one = { files: [{ name: 'Taxes/W-2 2025.pdf', says: 'looks like tax records' }], result: '' }, name = cloudModel(both)!.name
  expect(sensitiveTitle(one, both)).toBe(`Let ${name} read “Taxes/W-2 2025.pdf”?`); expect(sensitiveTitle({ ...one, files: [...one.files, ...one.files] }, both)).toBe(`Let ${name} read these 2 files?`)
  expect(sensitiveTitle({ files: [], result: 'has what look like 3 Social Security numbers' }, both)).toBe(`Send this result to ${name}?`)
  expect(sensitiveOption({ optionId: 'keep', name: 'Keep it on this computer', kind: 'reject_once' }, both)).toBe('Use Ternary Bonsai 2.5 27B on this Mac'); expect(sensitiveOption({ optionId: 'keep', name: 'Keep it on this computer', kind: 'reject_once' }, without)).toBe('Keep on this Mac'); expect(sensitiveOption({ optionId: 'keep', name: '', kind: 'reject_once' }, unknown)).toMatch(/^Use .+ on this Mac$/); expect(sensitiveOption({ optionId: 'read', name: 'Let it read', kind: 'allow_once' }, both)).toBe('Let it read')
  expectMarkupContainsAll(html(createElement(SensitiveBody, { sensitive: one, command: 'cat x', snap: both })), ['It looks like tax records.', 'private but slower', '<summary>Show the command</summary>'])
  expectMarkupContainsAll(html(createElement(SensitiveBody, { sensitive: one, command: '', snap: without })), ['If you say no, it stays on this Mac'])
  expectMarkupContainsAll(html(createElement(SensitiveBody, { sensitive: { files: [], result: 'has what look like 3 Social Security numbers' }, command: '', snap: both })), ['It has what look like 3 Social Security numbers.'])
  expectMarkupContainsAll(html(createElement(SensitiveBody, { sensitive: { files: [{ name: 'people.csv', says: '' }], result: 'has what look like 3 Social Security numbers' }, command: '', snap: both })), ['What was read from “people.csv” has what look like 3 Social Security numbers.', `${name} gets only a short answer`])
  const many = Array.from({ length: 7 }, (_, i) => ({ name: `Payslip ${i}.pdf`, says: 'looks like pay or staff records' }))
  expectMarkupContainsAll(html(createElement(SensitiveBody, { sensitive: { files: many, result: '' }, command: '', snap: both })), ['Payslip 4.pdf', 'and 2 more'])

  const bridge = connect(() => ({ ok: true }))
  bridge.push('approval_request', {
    id: 'p1', request_id: 'p1', tool_name: 'exec_command', inputs: { cmd: 'cat', args: ['payroll.csv'] }, cwd: '/work', allow_permanent: true, sensitive_files: { files: [{ name: 'payroll.csv', says: 'looks like pay or staff records' }] },
    options: [{ option_id: 'read', name: 'Let it read', kind: 'allow_once' }, { option_id: 'read_all', name: 'Any file in this chat', kind: 'allow_always' }, { option_id: 'keep', name: 'Keep it on this computer', kind: 'reject_once' }],
  })
  const approval = store.getSnapshot().approval!, card = html(createElement(ApprovalCard, { approval, policy: 'accept-all' }))
  expectMarkupContainsAll(card, ['read “payroll.csv”?', 'It looks like pay or staff records.', 'cat payroll.csv', 'Let it read', 'Any file in this chat', 'data-option-id="keep"']); expect(card).not.toContain('Policy:'); expect(card).not.toContain('--danger')
  store.approveWithOption('p1', 'keep'); await waitUntil(() => bridge.calls.some(c => c.method === 'permission_response'))
  expect(bridge.calls.find(c => c.method === 'permission_response')?.params).toEqual({ request_id: 'p1', response: 'reject', option_id: 'keep' })
})

test('asking about sensitive files is a switch in Settings, for Hybrid led by the cloud, and the menu says when it is on', async () => {
  const at = (ask: boolean, over: Record<string, unknown> = {}, name = 'hybrid'): Partial<Snapshot> => ({ cwd: '/Users/sam/Clients/Acme', runMode: mode(name, { private_folders: [], privacy: { all_files: false, ask_sensitive: ask }, ...over }) })
  const page = (over: Partial<Snapshot>): string => html(createElement(PrivateFoldersSettings, { snap: snap(over) })), menu = (over: Partial<Snapshot>): string => html(createElement(KeepPrivateSwitch, { onManage: () => {}, snap: snap(over) }))
  expectMarkupContainsAll(page(at(true)), ['Ask before opening sensitive files', 'checked=""']); expect(page(at(false))).toContain('Ask before opening sensitive files'); expect(page(at(false))).not.toContain('checked')
  for (const none of [at(true, {}, 'cloud'), at(true, { privacy: { all_files: true, ask_sensitive: true } })]) expect(page(none)).not.toContain('Ask before opening')
  expect(menu(at(true))).toContain('It asks first if a file looks sensitive.'); expect(menu(at(false))).not.toContain('sensitive'); expect(menu(at(true, {}, 'cloud'))).not.toContain('sensitive')
  const bridge = connect(m => m === 'run_mode.set' ? { ok: true, mode: 'hybrid', worker: cloudWorker, lead: 'cloud', private_folders: [], privacy: { all_files: false, ask_sensitive: false }, restart_pending: false, locked_by: [] } : { ok: true })
  await store.setRunMode('hybrid', { privacy: { askSensitive: false } })
  expect(bridge.calls.find(c => c.method === 'run_mode.set')?.params).toEqual({ mode: 'hybrid', privacy: { ask_sensitive: false } }); expect(store.getSnapshot().runMode?.privacy.askSensitive).toBe(false)
})

test('someone whose Hybrid keeps every file private is offered the faster one, and nothing changes until they say so', () => {
  const strip = (over: Record<string, unknown>, name = 'hybrid'): string => html(createElement(LocalSetupStrip, { held: null, snap: snap({ model: 'claude-code/opus', runMode: mode(name, { lead: name === 'hybrid' ? 'cloud' : null, private_folders: [], ...over }) }) }))
  expectMarkupContainsAll(strip({ privacy: { all_files: true } }), ['Hybrid can be much faster now', 'It asks before it opens a file that looks sensitive, and never opens folders you keep private.', 'Use the faster Hybrid', 'Keep every file private'])
  expect(strip({ privacy: { all_files: false } })).toBe(''); expect(strip({ privacy: { all_files: true } }, 'cloud')).toBe(''); expect(strip({ privacy: { all_files: true }, private_folders: undefined })).toBe('')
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
  expect(text.cloud).toContain('go to that model’s provider'); expect(text.hybrid).toContain('go to that model’s provider')
  const hybrid = (asks: boolean) => modeTexts('this Mac', false, asks).find(t => t.mode === 'hybrid')!.summary
  expect(hybrid(true)).toBe('A cloud model does the work. It asks before it opens a file that looks sensitive. A model on this Mac handles what you keep private.'); expect(hybrid(false)).not.toContain('sensitive')
  expect(modeTexts('this Mac', true).find(t => t.mode === 'hybrid')?.privacy).toContain('The files themselves stay on this Mac.')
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
