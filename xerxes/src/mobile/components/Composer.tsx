// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ChangeEvent, type ReactElement } from 'react'

import { IMAGE_LIMITS, browserImageEngine, checkImageFile, fitsWireBudget, prepareImage, type PreparedImage } from '../../client/imagePrep.js'
import type { ComposerMode } from '../../client/taskView.js'
import { useServices } from '../context.js'
import { ComposerVoiceButton } from './CallControls.js'
import { Glyph } from './Glyph.js'
import { Icon, onCtrlEnter, useAutoGrow, useDismissDetails } from './Sheet.js'
import { TalkButton } from './TalkButton.js'

interface Preparing { readonly id: string; readonly name: string; readonly progress: number }
export interface ComposerProps {
  readonly draftKey: string; readonly mode: ComposerMode; readonly running: boolean; readonly canSend: boolean
  readonly sendMessage?: string | undefined; readonly onEdited?: (() => void) | undefined
}

export const remainingAfterSend = (current: string, sent: string): string =>
  current === sent ? '' : current.startsWith(sent) ? current.slice(sent.length).replace(/^\s+/, '') : current

export const withTranscript = (current: string, spoken: string): string => (current === '' ? spoken : `${current} ${spoken}`)

export function Composer({ draftKey, mode, running, canSend, sendMessage, onEdited }: ComposerProps): ReactElement {
  const services = useServices()
  const { controller, drafts } = services
  const [text, setText] = useState(() => drafts.get(draftKey))
  const [images, setImages] = useState<readonly PreparedImage[]>([])
  const [preparing, setPreparing] = useState<readonly Preparing[]>([])
  const [problem, setProblem] = useState<string | undefined>(undefined)
  const [busy, setBusy] = useState(false)
  const errorId = useId()
  const count = useRef(0), attached = useRef<readonly PreparedImage[]>([]), typing = useRef(false)
  const latest = useRef(text), sending = useRef(false)
  const attachRef = useRef<HTMLDetailsElement>(null), inputRef = useRef<HTMLTextAreaElement>(null)

  useDismissDetails(attachRef)
  useAutoGrow(inputRef, text)

  const update = (value: string): void => {
    latest.current = value; setText(value); drafts.set(draftKey, value); onEdited?.()
    if (!typing.current && value !== '') { typing.current = true; controller.setPresence('typing') }
  }
  const stoppedTyping = (): void => { if (typing.current) { typing.current = false; controller.setPresence('viewing') } }

  const addFiles = async (e: ChangeEvent<HTMLInputElement>): Promise<void> => {
    if (attachRef.current) attachRef.current.open = false
    const files = [...(e.target.files ?? [])]
    e.target.value = ''; setProblem(undefined)
    const engine = services.imageEngine ?? browserImageEngine()
    for (const file of files) {
      const check = checkImageFile(file, attached.current.length + count.current)
      if (!check.ok) { setProblem(check.message); break }
      const id = `img${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
      count.current += 1; setPreparing(list => [...list, { id, name: file.name || 'Photo', progress: 0 }])
      try {
        const prepared = await prepareImage(file, engine, { id, onProgress: progress => setPreparing(l => l.map(i => (i.id === id ? { ...i, progress } : i))) })
        if (!fitsWireBudget([...attached.current, prepared])) setProblem('Those images are too large to send together. Remove one or choose smaller images.')
        else { attached.current = [...attached.current, prepared]; setImages(attached.current) }
      } catch (err) { setProblem(err instanceof Error ? err.message : 'That image could not be prepared.') }
      finally { count.current -= 1; setPreparing(list => list.filter(i => i.id !== id)) }
    }
  }

  const send = async (): Promise<void> => {
    if (sending.current || busy || !canSend) return
    const sent = latest.current, sentImages = attached.current
    if (sent.trim() === '' && sentImages.length === 0) return
    sending.current = true; setBusy(true)
    try {
      const ok = mode === 'steer' ? await controller.steer(sent.trim(), sentImages) : await controller.submit(sent.trim(), sentImages)
      if (ok) {
        const rest = remainingAfterSend(latest.current, sent)
        latest.current = rest; setText(rest)
        if (rest === '') drafts.clear(draftKey); else drafts.set(draftKey, rest)
        const sentIds = new Set(sentImages.map(i => i.id))
        attached.current = attached.current.filter(i => !sentIds.has(i.id))
        setImages(attached.current)
        if (rest === '') stoppedTyping()
      }
    } finally { sending.current = false; setBusy(false) }
  }
  const stop = async (): Promise<void> => { if (!busy && canSend) { setBusy(true); try { await controller.stopTurn() } finally { setBusy(false) } } }

  const empty = text.trim() === '' && images.length === 0
  const hasError = problem !== undefined || sendMessage !== undefined
  const attachLimit = !canSend || images.length + preparing.length >= IMAGE_LIMITS.maxImages
  return (
    <form className="composer" data-mode={mode} aria-label="Message" onSubmit={e => { e.preventDefault(); void send() }}>
      {images.length === 0 && preparing.length === 0 ? null : (
        <ul className="attachments" aria-label="Attached images">
          {images.map((img, i) => (
            <li key={img.id} className="attachment">
              <img src={img.previewUrl} alt={`Attached image ${img.width} by ${img.height}`} width={52} height={52} />
              <button type="button" className="attachment-remove" aria-label={`Remove attached image ${i + 1}`} onClick={() => { attached.current = attached.current.filter(x => x.id !== img.id); setImages(attached.current) }}><span aria-hidden="true">×</span></button>
            </li>
          ))}
          {preparing.map(i => <li key={i.id} className="attachment"><progress max={1} value={i.progress} aria-label={`Preparing ${i.name}`} /></li>)}
        </ul>
      )}
      {images.length > 0 && !controller.imagesSupported ? <p className="notice">This Hub does not accept images yet. Remove them to send your message.</p> : null}
      {problem === undefined ? null : <p id={errorId} role="alert" className="field-error">{problem}</p>}
      {sendMessage === undefined ? null : <p id={problem === undefined ? errorId : undefined} role="alert" className="field-error">{sendMessage}</p>}
      <div className="composer-bar">
        <details ref={attachRef} className="composer-attach">
          <summary className="composer-plus" aria-label="Attach photo"><Icon d="M8 3v10M3 8h10" strokeWidth={1.9} /></summary>
          <div className="composer-attach-menu">
            <label className="composer-attach-item">
              <Icon d="M2.5 5.5a1.5 1.5 0 0 1 1.5-1.5h1.3l1-1.3h3.4l1 1.3H12a1.5 1.5 0 0 1 1.5 1.5v6a1.5 1.5 0 0 1-1.5 1.5H4a1.5 1.5 0 0 1-1.5-1.5v-6Z" size={15} roundJoin><circle cx="8" cy="8.5" r="2.2" /></Icon>
              <span>Camera</span><input type="file" accept="image/*" capture="environment" className="visually-hidden" disabled={attachLimit} onChange={e => { void addFiles(e) }} />
            </label>
            <label className="composer-attach-item">
              <Icon d="M2.6 11.2l3.1-2.8 2.4 2.1 2-1.8 3.3 2.8" size={15} roundJoin><rect x="2.2" y="3" width="11.6" height="10" rx="1.8" /><circle cx="5.8" cy="6.4" r="1" /></Icon>
              <span>Photos</span><input type="file" accept="image/jpeg,image/png,image/webp,image/gif" multiple className="visually-hidden" disabled={attachLimit} onChange={e => { void addFiles(e) }} />
            </label>
          </div>
        </details>
        <label className="field composer-field">
          <span className="visually-hidden">{mode === 'steer' ? 'Steer the task' : 'Message to the task'}</span>
          <textarea ref={inputRef} rows={1} value={text} aria-invalid={hasError ? true : undefined} aria-describedby={hasError ? errorId : undefined} placeholder={mode === 'steer' ? 'Steer this task…' : 'Message Xerxes…'} onChange={e => update(e.target.value)} onKeyDown={e => onCtrlEnter(e, () => { void send() })} onBlur={stoppedTyping} />
        </label>
        <div className="composer-submit">
          {/* Stop keeps its own place, so a second tap on Send can never stop the task. */}
          {running ? <button type="button" className="btn composer-disc composer-stop" disabled={!canSend || busy} onClick={() => { void stop() }}><Glyph name="stop" /><span className="visually-hidden">Stop</span></button> : null}
          <TalkButton voice={services.voice} onTranscript={s => update(withTranscript(latest.current, s))} />
          {empty && preparing.length === 0 ? <ComposerVoiceButton /> : (
            <button type="submit" className="btn btn-primary composer-disc" disabled={!canSend || busy || empty || preparing.length > 0}>
              <Glyph name="up" /><span className="visually-hidden">{busy ? 'Sending…' : mode === 'steer' ? 'Steer' : 'Send'}</span>
            </button>
          )}
        </div>
      </div>
    </form>
  )
}
