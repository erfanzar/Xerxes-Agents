// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'

import { MOUSE_TRACKING } from '../config/env.js'
import { sectionMode } from '../domain/details.js'
import { ZERO } from '../domain/usage.js'
import { DEFAULT_THEME, themeForAppearance, themeForMode } from '../theme.js'

import { $appearance } from "./appearance.js"

import { DEFAULT_INDICATOR_STYLE, type UiState } from './interfaces.js'

const buildUiState = (): UiState => ({
  acpBinding: null,
  bgTasks: new Set(),
  busy: false,
  disconnected: false,
  busyInputMode: 'steer',
  compact: false,
  detailsMode: 'collapsed',
  detailsModeCommandOverride: false,
  indicatorStyle: DEFAULT_INDICATOR_STYLE,
  info: null,
  liveSessionCount: 0,
  learningWorkspace: null,
  pendingProposals: 0,
  pendingLessons: 0,
  inlineDiffs: true,
  mouseTracking: MOUSE_TRACKING,
  notice: null,
  pasteCollapseLines: 5,
  pasteCollapseChars: 2000,
  sections: {},
  sessionTabs: [],
  sessionTitle: '',
  showCost: false,
  showReasoning: false,
  sid: null,
  status: 'ready',
  statusBar: 'top',
  streaming: true,
  switching: false,
  theme: DEFAULT_THEME,
  usage: ZERO
})

export const $uiState = atom<UiState>(buildUiState())

let cachedThemeBase = DEFAULT_THEME
let cachedThemeMode: string | undefined
let cachedAppearance = $appearance.get()
let cachedTheme = themeForAppearance(themeForMode(cachedThemeBase, cachedThemeMode), cachedAppearance)
export const $uiTheme = computed([$uiState, $appearance], (state, appearance) => {
  const mode = state.info?.mode

  if (state.theme === cachedThemeBase && mode === cachedThemeMode && appearance === cachedAppearance) {
    return cachedTheme
  }

  cachedThemeBase = state.theme
  cachedThemeMode = mode
  cachedAppearance = appearance
  cachedTheme = themeForAppearance(themeForMode(cachedThemeBase, cachedThemeMode), appearance)

  return cachedTheme
})
export const $uiSessionId = computed($uiState, state => state.sid)
export const $uiReviewCount = computed($uiState, state => state.pendingProposals + state.pendingLessons)
// A primitive snapshot prevents transcript rows from re-rendering on every
// unrelated status/usage tick while still making /details changes immediate.
export const $uiDetailVisibility = computed($uiState, state =>
  (['thinking', 'tools', 'subagents'] as const)
    .map(name =>
      name === 'subagents'
        ? false
        : sectionMode(name, state.detailsMode, state.sections, state.detailsModeCommandOverride) !== 'hidden'
    )
    .map(Boolean)
    .join(':')
)

export const getUiState = () => $uiState.get()

const shallowEqualState = (left: UiState, right: UiState) =>
  left === right ||
  (Object.keys(left) as (keyof UiState)[]).every(key => Object.is(left[key], right[key]))

export const patchUiState = (next: Partial<UiState> | ((state: UiState) => UiState)) => {
  const current = $uiState.get()
  const updated = typeof next === 'function' ? next(current) : { ...current, ...next }

  if (!shallowEqualState(current, updated)) {
    $uiState.set(updated)
  }
}

export const resetUiState = () => $uiState.set(buildUiState())
