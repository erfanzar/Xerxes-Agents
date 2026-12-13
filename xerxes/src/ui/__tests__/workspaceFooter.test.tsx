// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { describe, it } from 'vitest'
import { WorkspaceFooter } from '../opentui/appChrome.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, frameText, withScreen } from './support/overlayRenderHarness.js'

const renderFooter = (props: { cwdLabel?: string; providerModel?: string; rightLabel?: string } = {}) =>
  withScreen(
    <WorkspaceFooter cwdLabel={'cwdLabel' in props ? props.cwdLabel! : '~/Projects/Xerxes-Agents (main)'} {...(props.providerModel === undefined ? {} : { providerModel: props.providerModel })} {...(props.rightLabel === undefined ? {} : { rightLabel: props.rightLabel })} t={DEFAULT_THEME} />,
    async ({ screen }) => frameText(screen),
    { height: 6, width: 100 },
  )

describe('WorkspaceFooter provider health', () => {
  it('names the configured model without promising provider readiness', async () => {
    expectFrame(await renderFooter({ providerModel: 'anthropic/claude-opus-4-6', rightLabel: 'F6 agents · F7 diff · F8 terminals' }), ['claude-opus-4-6', 'F6 agents'], ['anthropic/', 'provider ready', 'no model'])
  })
  it('flags a configured-but-empty model with the warn no-model hint', async () => {
    expectFrame(await renderFooter({ providerModel: '', rightLabel: 'F6 agents' }), ['no model · /provider'])
  })
  it('renders the segment on the home screen without hotkey hints', async () => {
    expectFrame(await renderFooter({ providerModel: 'claude-opus-4-6' }), ['claude-opus-4-6'])
  })
  it('stays hidden while the daemon info payload has not loaded', async () => {
    expectFrame(await renderFooter(), [], ['claude-opus', 'no model'])
  })
  it('keeps rendering nothing when there is nothing to say', async () => {
    expectFrame(await renderFooter({ cwdLabel: '' }), [], ['✦'])
  })
})
