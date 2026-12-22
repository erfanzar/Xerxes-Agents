// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createArtemisGuideHost } from './artemisGuideView.js'
import { isVscodeHost } from './host.js'
import { store } from './store.js'
import type { SettingsTab } from './types.js'

export type GuideTopic = 'model' | 'voice' | 'permissions' | 'new-thread' | 'settings' | 'models'
type GuideSettingsTab = Extract<SettingsTab, GuideTopic>
export type GuideBounds = Pick<DOMRectReadOnly, 'left' | 'top' | 'width' | 'height'>
export interface GuideTarget<T> { readonly control: T; readonly bounds: GuideBounds }
interface GuideMarker<T> { update(target: GuideTarget<T>): void; dismiss(): void }
export interface ArtemisGuideHost<T> {
  available(): boolean
  find(topic: GuideTopic): readonly GuideTarget<T>[]
  canOpenSettings(): boolean
  openSettings(tab: GuideSettingsTab): void
  draw(target: GuideTarget<T>, message: string): GuideMarker<T>
  onDismiss(callback: () => void): () => void
  frame(callback: () => void): () => void
  timeout(ms: number, callback: () => void): () => void
}

const ALIASES: ReadonlyArray<readonly [GuideTopic, readonly string[]]> = [
  ['model', ['model', 'change model', 'change the model', 'choose model', 'choose a model', 'switch model', 'switch models', 'switch the model', 'select a model', 'model picker']],
  ['voice', ['voice', 'voice settings']],
  ['permissions', ['permissions', 'permission settings', 'permissions settings', 'approval settings', 'approval policy']],
  ['new-thread', ['new thread', 'start new thread', 'start a new thread', 'open a new thread', 'create a new thread', 'new chat', 'start a new chat', 'new task', 'start a new task']],
  ['settings', ['settings', 'open settings', 'find settings', 'desktop settings']],
  ['models', ['models', 'models & providers', 'models and providers', 'model settings', 'provider settings']],
]
const TOPICS = new Map<string, GuideTopic>(ALIASES.flatMap(([topic, aliases]) => aliases.map(alias => [alias, topic])))
const GUIDE_COPY: Readonly<Record<GuideTopic, { label: string; message: string; tab?: GuideSettingsTab }>> = {
  model: { label: 'model picker', message: 'The model picker is in the composer.' },
  voice: { label: 'Voice section', message: 'Voice is a section in Settings.', tab: 'voice' },
  permissions: { label: 'Permissions section', message: 'Permissions is a section in Settings.', tab: 'permissions' },
  'new-thread': { label: 'new thread button', message: 'The highlighted button in the sidebar starts a new thread.' },
  settings: { label: 'Settings button', message: 'The Settings button is in the sidebar.' },
  models: { label: 'Models & providers section', message: 'Models & providers is a section in Settings.', tab: 'models' },
}
const UNSUPPORTED = 'I can only guide you to the model picker, Voice, Permissions, New thread, Settings, or Models & providers.'
const UNAVAILABLE = 'Guidance is available in the visible Xerxes Desktop window.'
const DISMISSED = 'Guide dismissed.'
const NAVIGATION_TIMEOUT_MS = 750
const GUIDE_TIMEOUT_MS = 8_000

function guideTopic(target: string): GuideTopic | undefined {
  if (target.length > 100) return undefined
  const query = target.trim().toLowerCase().replace(/[.?!]+$/, '').trim().replace(/\s+/g, ' ').replace(/^(?:i can |to )/, '')
  // The key comes from the fixed alias table, never from a selector or user label lookup.
  return TOPICS.get(query)
}

/** One guide at a time; requests never act on the target or recover by picking a different control. */
export function createArtemisGuide<T>(host: ArtemisGuideHost<T>) {
  let stop: (() => void) | undefined
  const dismiss = (): void => { stop?.() }
  const show = async (target: string): Promise<string> => {
    dismiss()
    const topic = guideTopic(target)
    if (!topic) return UNSUPPORTED
    if (!host.available()) return UNAVAILABLE
    const { label, message, tab } = GUIDE_COPY[topic]
    const hint = tab ? ' If Settings is open, check the section filter.' : topic === 'model' ? ' Return to the conversation and try again.' : ''
    const missing = `The ${label} is not visible right now.${hint}`
    const ambiguous = `I found more than one visible match for the ${label}, so I didn’t highlight one.`
    const candidates = host.find(topic), initial = candidates[0]
    if (candidates.length > 1) return ambiguous
    if (!initial && (!tab || !host.canOpenSettings())) return missing

    return new Promise(resolve => {
      let marker: GuideMarker<T> | undefined, cancelFrame: (() => void) | undefined, cancelTimer: (() => void) | undefined
      const finish = (result: string): void => {
        stop = undefined
        cancelFrame?.(); cancelTimer?.(); unlisten(); marker?.dismiss()
        resolve(result)
      }
      const unlisten = host.onDismiss(() => finish(DISMISSED))
      stop = () => finish(DISMISSED)

      const highlight = (initial: GuideTarget<T>): void => {
        cancelTimer?.()
        const guide = marker = host.draw(initial, message)
        const follow = (): void => {
          if (!host.available()) { finish(DISMISSED); return }
          const matches = host.find(topic)
          const next = matches[0]
          if (matches.length !== 1 || !next || next.control !== initial.control) { finish(DISMISSED); return }
          guide.update(next)
          cancelFrame = host.frame(follow)
        }
        cancelFrame = host.frame(follow)
        cancelTimer = host.timeout(GUIDE_TIMEOUT_MS, () => finish(DISMISSED))
        resolve(message)
      }
      if (initial) { highlight(initial); return }
      if (!tab) { finish(missing); return }
      const waitForRender = (): void => {
        if (!host.available()) { finish(DISMISSED); return }
        const matches = host.find(topic)
        if (matches.length > 1) finish(ambiguous)
        else if (matches[0]) highlight(matches[0])
        else cancelFrame = host.frame(waitForRender)
      }
      host.openSettings(tab)
      cancelFrame = host.frame(waitForRender)
      cancelTimer = host.timeout(NAVIGATION_TIMEOUT_MS, () => finish(missing))
    })
  }
  return { show, dismiss }
}

let desktopGuide: ReturnType<typeof createArtemisGuide<HTMLButtonElement>> | undefined

/** Locate and explain a vetted Xerxes control without activating it. */
export async function showArtemisGuide(target: string): Promise<string> {
  if (typeof window === 'undefined' || isVscodeHost()) return UNAVAILABLE
  desktopGuide ??= createArtemisGuide(createArtemisGuideHost(window, store))
  return desktopGuide.show(target)
}

export function dismissArtemisGuide(): void { desktopGuide?.dismiss() }

/** A successful guide already includes both a visual caption and a live region. */
export const guideNeedsNotice = (message: string): boolean => message !== DISMISSED && !Object.values(GUIDE_COPY).some(copy => copy.message === message)
