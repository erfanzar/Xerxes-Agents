// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'
import { isPlainObject } from '../../client/wireSchema.js'
import { voiceCaptionOf, voiceViewOf } from '../voiceView.js'
import { OrbPanel } from './orbPanel.js'

declare function observeOrb(paint: (frame: unknown) => void): void

const container = document.getElementById('orb')!
const root = createRoot(container)
observeOrb(frame => {
  const view = voiceViewOf(frame), caption = isPlainObject(frame) ? voiceCaptionOf(frame.caption) : null
  container.toggleAttribute('data-visible', !!view)
  container.toggleAttribute('data-captions', !!caption)
  if (view) root.render(<OrbPanel view={view} caption={caption} />)
})
