// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useDeferredValue, useEffect, useMemo, useRef, useState, type ReactElement } from 'react'
import { completionEdit, completionKindTag, completionPrefix, cursorPosition, filterCompletions, newlineIndent, shouldComplete, type Completer, type CompletionItemView } from './codeCompletion.js'
import { highlightLines, type LineSpan } from './codeHighlight.js'
import { grammarFor, syntaxFor, tokenize } from './syntax.js'

const Line = memo(function Line({ number, text, path, spans }: { number: number; text: string; path: string; spans: readonly LineSpan[] | undefined }): ReactElement {
  const tokens = useMemo(() => (spans ? [] : tokenize(text, syntaxFor(path))), [spans, text, path])
  const body = spans ? spans.map((s, i) => (s.className ? <span key={i} className={s.className}>{s.text}</span> : s.text))
    : tokens.map((t, i) => (t.kind === 'plain' ? t.text : <span key={i} className={`tok-${t.kind}`}>{t.text}</span>))
  return <div className="code-editor__row"><span className="code-editor__num" aria-hidden="true">{number}</span><code>{body.length ? body : ' '}</code></div>
})

export function indentUnit(text: string, path: string): string {
  if (/^\t/m.test(text)) return '\t'
  const steps = [...text.matchAll(/^( +)\S/gm)].map(m => m[1]!.length), smallest = steps.length ? Math.min(...steps) : 0
  return ' '.repeat(smallest === 2 || smallest === 4 ? smallest : /\.py$/.test(path) ? 4 : 2)
}

interface Popup { readonly items: readonly CompletionItemView[]; readonly top: number; readonly left: number; readonly width: number }

function caretPoint(el: HTMLTextAreaElement, offset: number): { top: number; left: number; width: number } {
  const style = getComputedStyle(el), lineHeight = Number.parseFloat(style.lineHeight) || 20
  let width = 7.5
  try { const ctx = document.createElement('canvas').getContext('2d'); if (ctx) { ctx.font = style.font || `${style.fontSize} ${style.fontFamily}`; width = ctx.measureText('M').width || width } } catch {}
  const { line, character } = cursorPosition(el.value, offset)
  let left = (Number.parseFloat(style.paddingLeft) || 0) + character * width, popupWidth = 420, top = el.offsetTop + (line + 1) * lineHeight + 2
  const scroller = el.closest('.file-browser__preview')
  if (scroller instanceof HTMLElement && scroller.clientWidth > 0) {
    popupWidth = Math.max(200, Math.min(420, scroller.clientWidth - 16))
    left = Math.max(scroller.scrollLeft + 8, Math.min(left, scroller.scrollLeft + scroller.clientWidth - popupWidth - 8))
    const aboveTop = el.offsetTop + line * lineHeight - 224
    if (top + 220 > scroller.scrollTop + scroller.clientHeight && aboveTop >= scroller.scrollTop + 4) top = aboveTop
  }
  return { top, left, width: popupWidth }
}

export function CodeEditor({ path, value, onChange, onSave, readOnly = false, complete, onFormat }: {
  onFormat?: () => void; path: string; value: string; onChange: (value: string) => void; onSave: () => void; readOnly?: boolean; complete?: Completer
}): ReactElement {
  const painted = useDeferredValue(value), lines = useMemo(() => painted.split('\n'), [painted])
  const highlighted = useMemo(() => highlightLines(painted, grammarFor(path)), [painted, path]), indent = useMemo(() => indentUnit(value, path), [value, path])
  const input = useRef<HTMLTextAreaElement>(null), request = useRef(0), timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined), inserting = useRef(false)
  const [popup, setPopup] = useState<Popup | null>(null), [caret, setCaret] = useState(0), [active, setActive] = useState(0)
  useEffect(() => () => clearTimeout(timer.current), [])
  useEffect(() => { request.current++; setPopup(null) }, [path])
  const shown = useMemo(() => (popup ? filterCompletions(popup.items, completionPrefix(value, caret)).slice(0, 50) : []), [popup, value, caret])
  const open = shown.length > 0, chosen = shown[Math.min(active, shown.length - 1)]
  const close = (): void => { request.current++; clearTimeout(timer.current); setPopup(null) }
  const fetchItems = (text: string, offset: number, id: number, clearOnErr: boolean): void => {
    if (!complete) return
    const { line, character } = cursorPosition(text, offset)
    complete(text, line, character).then(items => { if (request.current === id && input.current) { setActive(0); setPopup(items.length ? { items, ...caretPoint(input.current, offset) } : null) } }, () => { if (clearOnErr && request.current === id) setPopup(null) })
  }
  const schedule = (text: string, offset: number): void => {
    clearTimeout(timer.current)
    if (!complete || readOnly || !shouldComplete(text, offset)) { if (popup) close(); return }
    const id = ++request.current; timer.current = setTimeout(() => fetchItems(text, offset, id, true), 120)
  }
  const accept = (item: CompletionItemView): void => {
    const el = input.current; if (!el) return
    const edit = completionEdit(el.value, el.selectionStart, item)
    close(); el.setSelectionRange(edit.start, edit.end); inserting.current = true
    try { document.execCommand('insertText', false, edit.insert) } finally { inserting.current = false }
  }
  return <div className="code-editor"><div className="code-editor__body">
    <div className="code-editor__paint" aria-hidden="true">{lines.map((line, i) => <Line key={i} number={i + 1} text={line} path={path} spans={highlighted?.[i]} />)}</div>
    <textarea ref={input} className="code-editor__input" aria-label={`Contents of ${path}`} aria-autocomplete={complete ? 'list' : undefined}
      aria-expanded={complete ? open : undefined} value={value} readOnly={readOnly} spellCheck={false} autoCapitalize="off" autoCorrect="off"
      onChange={e => { const text = e.target.value, off = e.target.selectionStart; onChange(text); setCaret(off); if (!inserting.current) schedule(text, off) }}
      onSelect={e => { const off = e.currentTarget.selectionStart; setCaret(off); if (popup && (e.currentTarget.selectionEnd !== off || !completionPrefix(e.currentTarget.value, off) && e.currentTarget.value[off - 1] !== '.' && e.currentTarget.value[off - 1] !== ' ')) close() }}
      onBlur={close}
      onKeyDown={event => {
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') { event.preventDefault(); if (!readOnly) onSave(); return }
        if (open && chosen) {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); setActive(i => (Math.min(i, shown.length - 1) + (event.key === 'ArrowDown' ? 1 : shown.length - 1)) % shown.length); return }
          if ((event.key === 'Enter' || event.key === 'Tab') && !event.shiftKey) { event.preventDefault(); accept(chosen); return }
          if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); return }
        }
        if (event.key === 'Escape') {
          // Never let Escape inside the code editor bubble up to GlobalKeys turn-stop.
          event.preventDefault(); event.stopPropagation(); if (popup) close(); else event.currentTarget.blur(); return
        }
        if (onFormat && !readOnly && event.altKey && event.shiftKey && event.code === 'KeyF') { event.preventDefault(); onFormat(); return }
        if (event.key === 'Enter' && !event.shiftKey && !event.metaKey && !event.ctrlKey && !event.altKey && !readOnly) { event.preventDefault(); document.execCommand('insertText', false, '\n' + newlineIndent(event.currentTarget.value, event.currentTarget.selectionStart, indent)); return }
        if (complete && !readOnly && event.code === 'Space' && (event.ctrlKey || event.altKey)) { event.preventDefault(); fetchItems(event.currentTarget.value, event.currentTarget.selectionStart, ++request.current, false); return }
        if (event.key === 'Tab' && !event.shiftKey && !readOnly) { event.preventDefault(); document.execCommand('insertText', false, indent) }
      }} />
    {open && popup && <div className="code-completion" role="listbox" aria-label="Completions" style={{ top: popup.top, left: popup.left, width: popup.width, maxWidth: popup.width }}>
      <ul>{shown.map((item, i) => <li key={item.label + i} role="option" aria-selected={item === chosen} className={item === chosen ? 'is-active' : undefined} onMouseDown={e => { e.preventDefault(); accept(item) }} onMouseEnter={() => setActive(i)}>
        <span className="code-completion__kind" aria-hidden="true">{completionKindTag(item.kind)}</span><span className="code-completion__label">{item.label}</span>{item.detail && <span className="code-completion__detail">{item.detail}</span>}
      </li>)}</ul>
      {chosen?.documentation && <p className="code-completion__doc">{chosen.documentation}</p>}
    </div>}
  </div></div>
}
