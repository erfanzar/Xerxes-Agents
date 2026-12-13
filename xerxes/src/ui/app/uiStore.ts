// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'

import { MOUSE_TRACKING } from '../config/env.js'
import { sectionMode } from '../domain/details.js'
import { ZERO } from '../domain/usage.js'
import { DEFAULT_THEME, themeForAppearance, themeForMode } from '../theme.js'

import { $appearance } from './appearance.js'
import { DEFAULT_INDICATOR_STYLE, type UiState } from './interfaces.js'

const buildUiState = (): UiState => ({
  acpBinding: null, bgTasks: new Set(), busy: false, busyInputMode: 'steer', compact: false,
  detailsMode: 'collapsed', detailsModeCommandOverride: false, disconnected: false,
  indicatorStyle: DEFAULT_INDICATOR_STYLE, info: null, inlineDiffs: true, learningWorkspace: null,
  liveSessionCount: 0, mouseTracking: MOUSE_TRACKING, notice: null, pasteCollapseChars: 2000,
  pasteCollapseLines: 5, pendingLessons: 0, pendingProposals: 0, sections: {}, sessionTabs: [],
  sessionTitle: '', showCost: false, showReasoning: false, sid: null, status: 'ready',
  statusBar: 'top', streaming: true, switching: false, theme: DEFAULT_THEME, usage: ZERO
})

export const $uiState = atom<UiState>(buildUiState())

let cachedThemeBase = DEFAULT_THEME
let cachedThemeMode: string | undefined
let cachedAppearance = $appearance.get()
let cachedTheme = themeForAppearance(themeForMode(cachedThemeBase, cachedThemeMode), cachedAppearance)

export const $uiTheme = computed([$uiState, $appearance], (state, appearance) => {
  const mode = state.info?.mode
  if (state.theme === cachedThemeBase && mode === cachedThemeMode && appearance === cachedAppearance) return cachedTheme
  cachedThemeBase = state.theme; cachedThemeMode = mode; cachedAppearance = appearance
  cachedTheme = themeForAppearance(themeForMode(cachedThemeBase, cachedThemeMode), appearance)
  return cachedTheme
})

export const $uiSessionId = computed($uiState, state => state.sid)
export const $uiReviewCount = computed($uiState, state => state.pendingProposals + state.pendingLessons)
export const $uiDetailVisibility = computed($uiState, state =>
  (['thinking', 'tools', 'subagents'] as const)
    .map(name => name !== 'subagents' && sectionMode(name, state.detailsMode, state.sections, state.detailsModeCommandOverride) !== 'hidden')
    .join(':')
)

export const getUiState = () => $uiState.get()

const shallowChanged = (left: UiState, right: Partial<UiState>) =>
  (Object.keys(right) as (keyof UiState)[]).some(key => !Object.is(left[key], right[key]))

export const patchUiState = (next: Partial<UiState> | ((state: UiState) => UiState)) => {
  const current = $uiState.get()
  if (typeof next === 'function') {
    const updated = next(current)
    if (updated !== current && shallowChanged(current, updated)) $uiState.set(updated)
    return
  }
  if (shallowChanged(current, next)) $uiState.set({ ...current, ...next })
}

export const resetUiState = () => $uiState.set(buildUiState())
