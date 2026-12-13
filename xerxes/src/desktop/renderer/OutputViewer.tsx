// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useRef, useState, type ReactElement } from 'react'
import { createPortal } from 'react-dom'
import { copyToClipboard } from './CopyButton.js'
import { Icon } from './Icon.js'

const PREVIEW_LINES = 14

export function plainTerminalText(raw: string): string {
  if (!/[\x1b\r\x07\x08]/.test(raw)) return raw
  const stripped = raw.replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, '').replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, '').replace(/\x1b[PX^_][^\x1b]*\x1b\\/g, '').replace(/\x1b[@-Z\\-_]/g, '').replace(/\x1b/g, '')
  return stripped.replace(/\r\n/g, '\n').split('\n').map(line => {
    let text = line
    while (text.includes('\x08')) text = text.replace(/[^\x08]\x08/, '').replace(/^\x08+/, '')
    return text.split('\r').reduce((screen, seg) => seg + screen.slice(seg.length), '')
  }).join('\n').replace(/[\x00-\x08\x0b-\x1f\x7f]/g, '')
}

export function readableOutput(raw: string): string {
  try {
    const value: unknown = JSON.parse(raw)
    if (typeof value === 'string') return plainTerminalText(value)
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const obj = value as Record<string, unknown>
      for (const key of ['stdout', 'output']) if (typeof obj[key] === 'string') return plainTerminalText(obj[key] as string)
    }
  } catch {}
  return plainTerminalText(raw)
}

export function OutputViewer({ text, label = 'Output', empty = 'No output recorded yet.', compact = false }: { text: string; label?: string; empty?: string; compact?: boolean }): ReactElement {
  const [wrap, setWrap] = useState(true), [expanded, setExpanded] = useState(false), [full, setFull] = useState(false), [copied, setCopied] = useState('')
  const dialog = useRef<HTMLDialogElement>(null), expandButton = useRef<HTMLButtonElement>(null), copyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined), mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; clearTimeout(copyTimer.current) } }, [])
  useEffect(() => { if (!expanded) return; dialog.current?.showModal(); return () => { queueMicrotask(() => expandButton.current?.focus()) } }, [expanded])
  const copy = (): void => {
    if (!text) return
    clearTimeout(copyTimer.current)
    void copyToClipboard(text).catch(() => false).then(ok => {
      if (!mounted.current) return
      setCopied(ok ? 'Copied' : 'Copy failed')
      copyTimer.current = setTimeout(() => { if (mounted.current) setCopied('') }, 1800)
    })
  }
  const controls = <><button type="button" aria-pressed={wrap} onClick={() => setWrap(v => !v)}>Wrap lines</button><button type="button" disabled={!text} onClick={copy}>{copied || 'Copy output'}</button></>
  const pre = (c: string) => <pre className="output-viewer__text" data-wrap={wrap} aria-label={label === 'Output' ? 'Command output' : label} tabIndex={0}>{c || empty}</pre>
  const displayText = compact ? text.replace(/(?:\r?\n[ \t]*)+$/, '') : text, body = pre(displayText)
  const fullscreen = expanded && createPortal(<dialog ref={dialog} className="output-dialog" aria-label={`${label} expanded`} onCancel={() => setExpanded(false)} onClose={() => setExpanded(false)}><header><h2>{label}</h2>{controls}<button type="button" autoFocus onClick={() => setExpanded(false)} aria-label="Close expanded output"><Icon name="close" size={16} /></button></header>{compact ? pre(text) : body}</dialog>, document.body)
  const lineCount = displayText ? displayText.split('\n').length : 0
  if (compact) return <section className="output-viewer output-viewer--compact" aria-label={`${label} viewer`} data-full={full || undefined}>
    {body}
    {lineCount > PREVIEW_LINES && <button type="button" className="output-viewer__more" aria-expanded={full} onClick={() => setFull(v => !v)}>{full ? 'Show less' : `Show all ${lineCount.toLocaleString()} lines`}</button>}
    <div className="output-viewer__actions"><button type="button" disabled={!text} onClick={copy} aria-label={copied || 'Copy output'} title={copied || 'Copy output'}><Icon name={copied === 'Copied' ? 'check' : 'copy'} size={13} /></button><button type="button" ref={expandButton} aria-label={`Expand ${label.toLowerCase()}`} title={`Expand ${label.toLowerCase()}`} onClick={() => setExpanded(true)}><Icon name="expand" size={13} /></button></div>
    {fullscreen}
  </section>
  return <section className="output-viewer" aria-label={`${label} viewer`}>
    <header><strong>{label}</strong><span className="output-viewer__count">{text ? `${text.split('\n').length.toLocaleString()} lines` : ''}</span><div className="output-viewer__actions">{controls}<button type="button" ref={expandButton} aria-label={`Expand ${label.toLowerCase()}`} onClick={() => setExpanded(true)}><Icon name="expand" size={14} /></button></div></header>
    {body}{fullscreen}
  </section>
}
