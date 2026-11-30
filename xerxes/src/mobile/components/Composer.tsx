// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ChangeEvent, type ReactElement } from 'react'

import { IMAGE_LIMITS, browserImageEngine, checkImageFile, fitsWireBudget, prepareImage, type PreparedImage } from '../../client/imagePrep.js'
import type { ComposerMode } from '../../client/taskView.js'
import { useServices } from '../context.js'
import { TalkButton } from './TalkButton.js'

interface Preparing {
  readonly id: string
  readonly name: string
  readonly progress: number
}

export interface ComposerProps {
  readonly draftKey: string
  readonly mode: ComposerMode
  readonly running: boolean
  readonly canSend: boolean
  readonly sendMessage?: string | undefined
  /** The person changed the draft: a stale send error no longer applies. */
  readonly onEdited?: (() => void) | undefined
}

/**
 * What stays in the box after a send of `sent` was accepted: only what the
 * person typed while it was in flight. If they rewrote the sent text, keep it all.
 */
export function remainingAfterSend(current: string, sent: string): string {
  if (current === sent) return ''
  if (current.startsWith(sent)) return current.slice(sent.length).replace(/^\s+/, '')
  return current
}

/** Append a spoken transcript to whatever is in the box now. */
export function withTranscript(current: string, spoken: string): string {
  return current === '' ? spoken : `${current} ${spoken}`
}

/** Message box above the keyboard: Send or Steer (by task state), Stop, and image attachments. */
export function Composer({ draftKey, mode, running, canSend, sendMessage, onEdited }: ComposerProps): ReactElement {
  const services = useServices()
  const { controller, drafts } = services
  const [text, setText] = useState(() => drafts.get(draftKey))
  const [images, setImages] = useState<readonly PreparedImage[]>([])
  const [preparing, setPreparing] = useState<readonly Preparing[]>([])
  const [problem, setProblem] = useState<string | undefined>(undefined)
  const [busy, setBusy] = useState(false)
  const errorId = useId()
  const count = useRef(0)
  const attached = useRef<readonly PreparedImage[]>([])
  const typing = useRef(false)
  const latest = useRef(text)
  const sending = useRef(false)
  const attachRef = useRef<HTMLDetailsElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const closeAttach = (event: Event): void => {
      const menu = attachRef.current
      if (!menu?.open) return
      if (event instanceof KeyboardEvent && event.key === 'Escape') {
        menu.open = false
        return
      }
      if (event.target instanceof Node && !menu.contains(event.target)) {
        menu.open = false
      }
    }
    document.addEventListener('pointerdown', closeAttach)
    document.addEventListener('keydown', closeAttach)
    return () => {
      document.removeEventListener('pointerdown', closeAttach)
      document.removeEventListener('keydown', closeAttach)
    }
  }, [])

  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`
  }, [text])

  const update = (value: string): void => {
    latest.current = value
    setText(value)
    drafts.set(draftKey, value)
    onEdited?.()
    if (!typing.current && value !== '') {
      typing.current = true
      controller.setPresence('typing')
    }
  }
  const stoppedTyping = (): void => {
    if (typing.current) {
      typing.current = false
      controller.setPresence('viewing')
    }
  }

  const addFiles = async (event: ChangeEvent<HTMLInputElement>): Promise<void> => {
    if (attachRef.current) attachRef.current.open = false
    const files = [...(event.target.files ?? [])]
    event.target.value = ''
    setProblem(undefined)
    const engine = services.imageEngine ?? browserImageEngine()
    for (const file of files) {
      const check = checkImageFile(file, attached.current.length + count.current)
      if (!check.ok) {
        setProblem(check.message)
        break
      }
      const id = `img${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
      count.current += 1
      setPreparing(list => [...list, { id, name: file.name || 'Photo', progress: 0 }])
      try {
        const prepared = await prepareImage(file, engine, {
          id,
          onProgress: progress => setPreparing(list => list.map(item => (item.id === id ? { ...item, progress } : item))),
        })
        if (!fitsWireBudget([...attached.current, prepared])) {
          setProblem('Those images are too large to send together. Remove one or choose smaller images.')
        } else {
          attached.current = [...attached.current, prepared]
          setImages(attached.current)
        }
      } catch (error) {
        setProblem(error instanceof Error ? error.message : 'That image could not be prepared.')
      } finally {
        count.current -= 1
        setPreparing(list => list.filter(item => item.id !== id))
      }
    }
  }

  const removeImage = (id: string): void => {
    attached.current = attached.current.filter(image => image.id !== id)
    setImages(attached.current)
  }

  const send = async (): Promise<void> => {
    // The ref closes the gap between two taps before React re-renders `busy`.
    if (sending.current || busy || !canSend) return
    const sent = latest.current
    const sentImages = attached.current
    if (sent.trim() === '' && sentImages.length === 0) return
    sending.current = true
    setBusy(true)
    try {
      const ok = mode === 'steer' ? await controller.steer(sent.trim(), sentImages) : await controller.submit(sent.trim(), sentImages)
      // The draft is cleared only once the Hub accepted it, and only what was sent:
      // text typed and photos added while the send was in flight stay.
      if (ok) {
        const rest = remainingAfterSend(latest.current, sent)
        latest.current = rest
        setText(rest)
        if (rest === '') drafts.clear(draftKey)
        else drafts.set(draftKey, rest)
        const sentIds = new Set(sentImages.map(image => image.id))
        attached.current = attached.current.filter(image => !sentIds.has(image.id))
        setImages(attached.current)
        if (rest === '') stoppedTyping()
      }
    } finally {
      sending.current = false
      setBusy(false)
    }
  }

  const stop = async (): Promise<void> => {
    if (busy || !canSend) return
    setBusy(true)
    try {
      await controller.stopTurn()
    } finally {
      setBusy(false)
    }
  }

  const empty = text.trim() === '' && images.length === 0
  const verb = mode === 'steer' ? 'Steer' : 'Send'
  const hasError = problem !== undefined || sendMessage !== undefined
  return (
    <form className="composer" data-mode={mode} aria-label="Message" onSubmit={event => { event.preventDefault(); void send() }}>
      {images.length === 0 && preparing.length === 0 ? null : (
        <ul className="attachments" aria-label="Attached images">
          {images.map((image, index) => (
            <li key={image.id} className="attachment">
              <img src={image.previewUrl} alt={`Attached image ${image.width} by ${image.height}`} width={52} height={52} />
              <button type="button" className="attachment-remove" aria-label={`Remove attached image ${index + 1}`} onClick={() => removeImage(image.id)}>
                <span aria-hidden="true">×</span>
              </button>
            </li>
          ))}
          {preparing.map(item => (
            <li key={item.id} className="attachment">
              <progress max={1} value={item.progress} aria-label={`Preparing ${item.name}`} />
            </li>
          ))}
        </ul>
      )}
      {images.length > 0 && !controller.imagesSupported ? <p className="notice">This Hub does not accept images yet. Remove them to send your message.</p> : null}
      {problem === undefined ? null : <p id={errorId} role="alert" className="field-error">{problem}</p>}
      {sendMessage === undefined ? null : <p id={problem === undefined ? errorId : undefined} role="alert" className="field-error">{sendMessage}</p>}
      <div className="composer-bar">
        <details ref={attachRef} className="composer-attach">
          <summary className="composer-plus" aria-label="Attach photo">
            <svg className="btn-icon" viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" aria-hidden="true">
              <path d="M8 3v10M3 8h10" />
            </svg>
          </summary>
          <div className="composer-attach-menu">
            <label className="composer-attach-item">
              <svg className="btn-icon" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M2.5 5.5a1.5 1.5 0 0 1 1.5-1.5h1.3l1-1.3h3.4l1 1.3H12a1.5 1.5 0 0 1 1.5 1.5v6a1.5 1.5 0 0 1-1.5 1.5H4a1.5 1.5 0 0 1-1.5-1.5v-6Z" />
                <circle cx="8" cy="8.5" r="2.2" />
              </svg>
              <span>Camera</span>
              <input type="file" accept="image/*" capture="environment" className="visually-hidden" disabled={!canSend || images.length + preparing.length >= IMAGE_LIMITS.maxImages} onChange={event => { void addFiles(event) }} />
            </label>
            <label className="composer-attach-item">
              <svg className="btn-icon" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="2.2" y="3" width="11.6" height="10" rx="1.8" />
                <circle cx="5.8" cy="6.4" r="1" />
                <path d="M2.6 11.2l3.1-2.8 2.4 2.1 2-1.8 3.3 2.8" />
              </svg>
              <span>Photos</span>
              <input type="file" accept="image/jpeg,image/png,image/webp,image/gif" multiple className="visually-hidden" disabled={!canSend || images.length + preparing.length >= IMAGE_LIMITS.maxImages} onChange={event => { void addFiles(event) }} />
            </label>
          </div>
        </details>
        <label className="field composer-field">
          <span className="visually-hidden">{mode === 'steer' ? 'Steer the task' : 'Message to the task'}</span>
          <textarea
            ref={inputRef}
            rows={1}
            value={text}
            aria-invalid={hasError ? true : undefined}
            aria-describedby={hasError ? errorId : undefined}
            placeholder={mode === 'steer' ? 'Steer this task…' : 'Message Xerxes…'}
            onChange={event => update(event.target.value)}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing) return
              if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault()
                void send()
              }
            }}
            onBlur={stoppedTyping}
          />
        </label>
        <div className="composer-submit">
          <TalkButton voice={services.voice} onTranscript={spoken => update(withTranscript(latest.current, spoken))} />
          {running ? (
            <button type="button" className="btn btn-danger composer-stop" disabled={!canSend || busy} onClick={() => { void stop() }}>
              <span className="stop-glyph" aria-hidden="true" />
              <span>Stop</span>
            </button>
          ) : null}
          <button type="submit" className="btn btn-primary" disabled={!canSend || busy || empty || preparing.length > 0}>
            <svg className="composer-arrow" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M8 12.5V3.5M4.2 7.2L8 3.4l3.8 3.8" />
            </svg>
            <span className={mode === 'steer' ? 'composer-verb' : 'visually-hidden'}>{busy ? 'Sending…' : verb}</span>
          </button>
        </div>
      </div>
    </form>
  )
}
