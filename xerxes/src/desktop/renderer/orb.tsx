// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'
import { VoiceOrb } from '../../client/VoiceOrb.js'
import { voiceViewOf } from '../voiceView.js'

declare function observeOrb(paint: (frame: unknown) => void): void

const container = document.getElementById('orb')!
const root = createRoot(container)
observeOrb(frame => {
  const view = voiceViewOf(frame)
  container.toggleAttribute('data-visible', !!view)
  if (view) root.render(<VoiceOrb contained {...view} />)
})
