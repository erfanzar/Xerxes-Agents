// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { applyRewrite, refineDraft, type DraftTarget, type Rewrite } from './speechText.js'

export function RefineDraft({ input, target, write }: {
  input: RefObject<HTMLTextAreaElement | null>; target: DraftTarget; write(text: string): void
}) {
  const [busy, setBusy] = useState(false), [undo, setUndo] = useState<Rewrite>(), [error, setError] = useState('')
  const epoch = useRef(0)
  useLayoutEffect(() => {
    const field = input.current
    const invalidate = () => { epoch.current++; setUndo(undefined); setError(''); setBusy(false) }
    field?.addEventListener('input', invalidate)
    return () => { epoch.current++; field?.removeEventListener('input', invalidate) }
  }, [input])
  const run = async () => {
    const field = input.current
    if (!field || busy) return
    const request = ++epoch.current
    setBusy(true); setError('')
    try {
      const change = undo ?? await refineDraft(field.value, target, (method, args) => window.xerxes.call(method, args))
      if (epoch.current !== request || field !== input.current) return
      const text = applyRewrite(change, field.value, !!undo)
      if (text === undefined) { setUndo(undefined); return }
      field.value = text; write(text); field.focus(); setUndo(undo ? undefined : change)
    } catch (e) {
      if (epoch.current === request) setError(e instanceof Error ? e.message : 'Could not refine this draft.')
    } finally { if (epoch.current === request) setBusy(false) }
  }
  return <><button type="button" className="cchip composer__text" onClick={() => void run()} disabled={busy}
    title={undo ? 'Restore your original draft' : `Rewrite the draft with ${target.model} without sending it to the chat`}>
    {busy ? 'Refining…' : undo ? 'Undo' : 'Refine'}
  </button>{error && <span role="alert" title={error}>Refine failed · draft unchanged</span>}</>
}
