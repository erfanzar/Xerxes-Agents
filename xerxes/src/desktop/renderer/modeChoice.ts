// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelKey, modelName, realModelId, sourceName } from './modelSources.js'
import type { ModelPick } from './PickModel.js'
import { gigabytes, localMachineLabel, localMachineNoun } from './runModeView.js'
import { store, type Snapshot } from './store.js'
import type { LocalSetupThenView, RunModeName } from './types.js'

/** What the mode menu, first launch and Settings say and do about Local, Hybrid and Cloud. */

export const MODE_LABELS: Readonly<Record<RunModeName, string>> = { private: 'Local', hybrid: 'Hybrid', cloud: 'Cloud' }

type ModeSnapshot = Pick<Snapshot, 'runMode' | 'localSetup' | 'providers' | 'providerModels' | 'models' | 'featuredModels' | 'model' | 'modelLocal'>

export const MANAGED_LOCAL = 'bonsai-local'
/** The model of someone's own server on this computer, when Local runs on that instead of the one Xerxes set up. */
export const ownLocalModel = (view: Snapshot['runMode'] | undefined): { readonly profile: string; readonly model: string } | null =>
  view?.mode === 'private' && view.worker?.local && view.worker.profile !== MANAGED_LOCAL ? { profile: view.worker.profile, model: view.worker.model } : null
const UNNAMED_LOCAL = 'The local model'

/** The built-in local model's name: as set up here, else the one that fits this computer. */
export function localName(snap: Pick<Snapshot, 'localSetup' | 'providers'>): string {
  const label = snap.localSetup.status?.model.label
  if (label && !/^local-model$/i.test(label)) return label
  const profile = snap.providers.find(p => p.name === MANAGED_LOCAL)
  return profile?.model ? modelName(profile.model) : UNNAMED_LOCAL
}

export interface CloudModelView { readonly profile: string; readonly model: string; readonly name: string; readonly source: string; readonly key: string }

/** The cloud model in use: the lead, the advisor of a Hybrid led locally, or Cloud's own. */
export function cloudModel(snap: ModeSnapshot): CloudModelView | null {
  const view = snap.runMode, picked = view?.advisor ?? (view?.worker && !view.worker.local ? view.worker : null)
  if (!picked) return null
  const row = snap.providers.find(p => p.name === picked.profile), id = picked.model || row?.model || ''
  const choice = snap.models.find(m => m.id === id) ?? snap.providerModels[picked.profile]?.find(m => m.id === id)
  return {
    profile: picked.profile, model: id, name: id ? modelName(id, choice, snap.featuredModels) : /claude/i.test(row?.provider ?? picked.profile) ? 'Claude (chosen by your account)' : `The model your ${sourceName(row ?? { name: picked.profile, label: picked.profile, provider: picked.profile })} chooses`,
    source: sourceName(row ?? { name: picked.profile, label: picked.profile, provider: picked.profile }), key: modelKey(realModelId({ id, ...(choice && 'resolvedId' in choice && choice.resolvedId ? { resolvedId: choice.resolvedId } : {}) }, snap.featuredModels)),
  }
}

/** What the message box shows for the model answering this chat. */
export function chatModelName(snap: ModeSnapshot): string {
  if (!snap.model) return 'Choose a model'
  const source = chatLocalSource(snap), worker = snap.runMode?.worker, theirs = (model: string): boolean => modelKey(model) === modelKey(snap.model)
  const builtIn = source ? source.name === MANAGED_LOCAL && theirs(source.model) : snap.modelLocal !== false && worker?.profile === MANAGED_LOCAL && theirs(worker.model)
  const named = builtIn ? localName(snap) : UNNAMED_LOCAL
  if (named !== UNNAMED_LOCAL) return named
  return modelName(snap.model, snap.models.find(m => m.id === snap.model), snap.featuredModels)
}

/** The local source this chat runs on, the built-in one or a server of the person's own; null for a cloud chat. */
export function chatLocalSource(snap: Pick<Snapshot, 'providers' | 'model' | 'modelLocal'>): Snapshot['providers'][number] | null {
  // The same model can be connected here and in the cloud, so the name alone does not say which one answers.
  if (!snap.model || snap.modelLocal === false) return null
  const here = snap.providers.filter(p => p.local && p.model), named = here.find(p => modelKey(p.model) === modelKey(snap.model))
  return named ?? (snap.modelLocal === true ? here.find(p => p.active) ?? here[0] ?? null : null)
}

/** Whether this chat's own model sits on the other side of the mode in use, so it cannot answer. */
export function chatModelMismatch(snap: ModeSnapshot): 'cloud-chat' | 'local-chat' | null {
  const { runMode: view, model } = snap
  if (!view?.mode || !view.worker || !model || !snap.providers.some(p => p.local)) return null
  const chatIsLocal = snap.modelLocal ?? (chatLocalSource(snap) !== null || (view.worker.local && modelKey(view.worker.model) === modelKey(model)))
  if (chatIsLocal === view.worker.local) return null
  return chatIsLocal ? 'local-chat' : 'cloud-chat'
}

/** Local on a source that is already set up here. Never starts a download. */
export function useLocalSource(source: { readonly profile: string; readonly model: string }): Promise<{ readonly ok: boolean }> {
  return store.setRunMode('private', source.profile === MANAGED_LOCAL ? { workerProfile: MANAGED_LOCAL } : { workerProfile: source.profile, workerModel: source.model })
}

/** Why the local model is not ready, in a sentence someone can act on; the program's own words are kept as the detail. */
export function setupProblem(job: { readonly code: string; readonly error: string | null }, machine = localMachineLabel()): { readonly text: string; readonly detail: string } {
  const detail = job.error ?? '', plain = PLAIN_PROBLEMS[job.code]
  if (plain) return { text: plain(machine), detail }
  // Codes whose message is already written for people, such as the memory and disk ones.
  if (SAID_PLAINLY.has(job.code) && detail) return { text: detail, detail: '' }
  return { text: 'Something went wrong while setting it up.', detail }
}
const SAID_PLAINLY = new Set(['INSUFFICIENT_DISK', 'INSUFFICIENT_MEMORY', 'MODE_NOT_APPLIED'])
const DAMAGED = (): string => 'The downloaded file was damaged, so it was removed. Try again to download it once more.'
const REFUSED = (): string => 'The download site did not provide the file. Try again in a few minutes.'
const NOT_STARTED = (machine: string): string => `It was downloaded, but it could not start on ${machine}. Close other large apps and try again.`
const PLAIN_PROBLEMS: Readonly<Record<string, (machine: string) => string>> = {
  NETWORK: () => 'The download stopped because the connection was lost. Try again to continue where it left off.',
  HTTP_STATUS: REFUSED, BAD_SOURCE: REFUSED, INSECURE_URL: REFUSED,
  TOO_LARGE: DAMAGED, SIZE_MISMATCH: DAMAGED, HASH_MISMATCH: DAMAGED, NOT_GGUF: DAMAGED,
  START_FAILED: NOT_STARTED, START_TIMEOUT: NOT_STARTED, LOAD_FAILED: NOT_STARTED,
  BINARY_NOT_FOUND: machine => `The program that runs local models could not be installed on ${machine}.`,
  ENGINE_TOO_OLD: machine => `The program that runs local models on ${machine} is too old for this model. Update it, then try again.`,
}

export interface LocalAvailability { readonly ready: boolean; readonly checking: boolean; readonly blocked: string | null; readonly size: string }
export function localAvailability(snap: Pick<Snapshot, 'localSetup'>): LocalAvailability {
  const { status, error } = snap.localSetup, ready = status?.ready === true || (status?.model.downloaded === true && status.server.running)
  return {
    ready, checking: !status && !error, blocked: ready ? null : status?.blocker ?? (error || null),
    size: status?.model.bytes && !status.model.downloaded ? gigabytes(status.model.bytes) : '',
  }
}

export interface ModeText { readonly mode: RunModeName; readonly title: string; readonly summary: string; readonly privacy: string }
/** `allFiles`: Hybrid as someone set it who keeps every file, not only some folders, from the cloud model. `asks`: it asks before it opens a sensitive one. */
export const modeTexts = (machine = localMachineLabel(), allFiles = false, asks = true): readonly ModeText[] => [
  { mode: 'cloud', title: 'Cloud', summary: 'A cloud model, such as Claude or GPT, does the work.', privacy: 'What you type and the files it reads go to that model’s provider.' },
  allFiles
    ? { mode: 'hybrid', title: 'Hybrid', summary: `A cloud model leads. A model on ${machine} reads your files and does the file work.`, privacy: `What you type, file names and short extracts go to the cloud. The files themselves stay on ${machine}.` }
    : { mode: 'hybrid', title: 'Hybrid', summary: `A cloud model does the work.${asks ? ' It asks before it opens a file that looks sensitive.' : ''} A model on ${machine} handles what you keep private.`, privacy: 'What you type and the files it reads go to that model’s provider.' },
  { mode: 'private', title: 'Local', summary: `A model on ${machine} does all the work. No account needed.`, privacy: `Nothing you type leaves ${machine}.` },
]
export const thisMachine = (): string => `This ${localMachineNoun()}`

/**
 * Run on a picked cloud model. Hybrid also needs the local model: until its
 * download is done the picked model works alone in Cloud, and Hybrid starts by
 * itself when the download ends.
 */
export async function runOnCloudModel(pick: Pick<ModelPick, 'profile' | 'model'>, mode: 'cloud' | 'hybrid'): Promise<{ readonly ok: boolean }> {
  const chosen = { workerProfile: pick.profile, workerModel: pick.model }
  if (mode === 'cloud') {
    const result = await store.setRunMode('cloud', chosen)
    // An endpoint that turns out to be on this computer (Ollama, LM Studio) is Local under another name.
    return result.code === 'wrong_location' ? runOnOwnServer(pick) : result
  }
  const led = store.getSnapshot().runMode?.lead ?? 'cloud'
  const result = await store.setRunMode('hybrid', { ...chosen, lead: led })
  if (result.ok || result.code !== 'needs_local_setup') return result
  const interim = await store.setRunMode('cloud', chosen)
  if (!interim.ok) return interim
  await store.startLocalSetup('hybrid', pick.profile, 'cloud', pick.model)
  return { ok: !store.getSnapshot().localSetup.error }
}

/** Run on a server of the person's own on this computer. */
export const runOnOwnServer = (pick: Pick<ModelPick, 'profile' | 'model'>): Promise<{ readonly ok: boolean }> => store.setRunMode('private', { workerProfile: pick.profile, workerModel: pick.model })

/** Servers of the person's own on this computer that Local can run on, besides the built-in model. */
export const ownServers = (snap: Pick<Snapshot, 'providers'>): Snapshot['providers'] => snap.providers.filter(p => p.local && p.name !== MANAGED_LOCAL && p.model)

/** Run on the built-in local model alone, downloading it first when it is not here yet. Named outright, or a server of the person's own in use would stay. */
export async function runOnLocalModel(): Promise<{ readonly ok: boolean }> {
  const result = await store.setRunMode('private', { workerProfile: MANAGED_LOCAL })
  if (result.ok || result.code !== 'needs_local_setup') return result
  await store.startLocalSetup('private')
  return { ok: !store.getSnapshot().localSetup.error }
}

const seenProgress = new Map<string, { readonly percent: number; readonly at: number }>()
/** How much is here and how long the rest should take, once there is enough to judge by. */
export function downloadProgress(snap: Pick<Snapshot, 'localSetup'>, now = Date.now()): string {
  const { job, status } = snap.localSetup, bytes = status?.model.downloaded === false ? status.model.bytes : null
  if (job?.state !== 'running' || job.percent === null || !bytes || !/^Downloading /.test(job.step) || / engine/.test(job.step)) return ''
  const here = `${gigabytes(bytes * job.percent / 100).replace(' GB', '')} of ${gigabytes(bytes)}`, first = seenProgress.get(job.id)
  if (!first) { seenProgress.clear(); seenProgress.set(job.id, { percent: job.percent, at: now }); return here }
  const done = job.percent - first.percent
  if (done < 2 || now <= first.at) return here
  const minutes = Math.ceil((100 - job.percent) * (now - first.at) / done / 60_000)
  return `${here}, ${minutes <= 1 ? 'about a minute' : minutes < 90 ? `about ${minutes} minutes` : `about ${Math.round(minutes / 60)} hours`} left`
}

/** The line shown while the local model downloads: how far, what answers meanwhile, and what that means for files. */
export function setupLine(snap: ModeSnapshot, then: LocalSetupThenView | null, name = localName(snap)): string {
  const job = snap.localSetup.job, at = job?.percent == null ? '' : ` (${job.percent}%)`, cloud = cloudModel(snap)
  if (then?.mode === 'hybrid' && cloud) return `Getting ${name} ready for Hybrid${at}. Until then ${cloud.name} does everything in the cloud${snap.runMode?.privacy.allFiles ? ', including reading your files' : ', except what you keep private'}.`
  if (then?.mode === 'private' && cloud && snap.runMode?.mode !== null) return `Getting ${name} ready${at}. Until then ${cloud.name} answers in the cloud.`
  if (then?.mode === 'private') return `Getting ${name} ready${at}. You can write your first message now; it is sent when the model is ready.`
  return `Getting ${name} ready${at}.`
}

