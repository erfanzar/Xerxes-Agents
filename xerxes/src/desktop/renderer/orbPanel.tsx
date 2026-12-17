// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { VoiceOrb } from '../../client/VoiceOrb.js'
import type { VoiceCaption, VoiceView } from '../voiceView.js'

const resting: Record<VoiceView['state'], string> = {
  idle: 'Listening', hearing: 'Listening', working: 'Thinking', speaking: 'Speaking', error: 'Something went wrong',
}

/** The floating hands-free panel: the orb alone, or the orb beside live captions. Text renders as text only. */
export function OrbPanel({ view, caption }: { view: VoiceView; caption: VoiceCaption | null }): ReactElement {
  const orb = <div className="orb__lens"><VoiceOrb contained {...view} /></div>
  if (!caption) return orb
  const reply = caption.reply || (caption.heard ? '' : `${resting[view.state]}…`)
  return <>
    {orb}
    <div className="orb__text" data-state={view.state}>
      {caption.heard && <p className="orb__heard">{caption.heard}</p>}
      {reply && <p className="orb__reply">{reply}</p>}
      {caption.activity && <p className="orb__activity"><span aria-hidden="true" />{caption.activity}</p>}
    </div>
  </>
}
