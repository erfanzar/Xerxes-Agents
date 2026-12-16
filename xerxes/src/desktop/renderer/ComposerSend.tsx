// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import type { VoicePhase } from './Dictation.js'
import { Icon } from './Icon.js'
import { T3Icon } from './T3Icons.js'

export function ComposerAttachment({ name, src, remove }: { name: string; src?: string; remove(): void }): ReactElement {
  return <div className={src ? 'composer__image' : 'composer__image supervisor__file'} title={name}>
    {src ? <img src={src} alt={name} /> : <><Icon name="file" size={16} /><span>{name}</span></>}
    <button type="button" aria-label={`Remove ${name}`} title="Remove" onClick={remove}><Icon name="close" size={11} /></button>
  </div>
}

interface ComposerSendProps {
  readonly vibes: boolean
  readonly active: boolean
  readonly ready: boolean
  readonly hasContent: boolean
  readonly voice: VoicePhase
  readonly onSend: () => void
  readonly onStop?: () => void
  readonly sendLabel?: string
  readonly stopLabel?: string
  readonly stopHint?: string
}

export function ComposerSend({ vibes, active, ready, hasContent, voice, onSend, onStop, sendLabel = 'Send message', stopLabel = 'Stop', stopHint = 'Stop (Esc Esc)' }: ComposerSendProps): ReactElement {
  if (active && !hasContent && voice === 'idle' && onStop) {
    return <button type="button" className="composer__send composer__send--stop" title={stopHint} aria-label={stopLabel} onClick={onStop}>
      {vibes ? <T3Icon name="stopSquare" size={14} /> : <Icon name="stop" size={18} />}
    </button>
  }
  const recording = voice === 'recording' || voice === 'live'
  const title = recording ? 'Finish dictation and send (⏎)' : active ? 'Queue for next step (⏎ · ⌘⏎ to steer now)' : 'Send (⏎ · ⇧⏎ newline)'
  return <button type="button" className="composer__send" title={title} aria-label={active ? 'Queue message' : sendLabel} disabled={!ready || (!recording && (voice !== 'idle' || !hasContent))} onClick={onSend}>
    {vibes ? <T3Icon name="arrowUp" size={16} /> : <Icon name="arrowUp" size={16} />}
  </button>
}
