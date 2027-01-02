// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react'

import { checkPairLink } from '../repairLink.js'
import { cameraErrorMessage, startQrScanner, type RunningScanner } from '../repairScanner.js'

function openInPlace(href: string): void {
  const before = window.location.pathname
  window.location.assign(href)
  if (before === '/pair') window.location.reload()
}

/** Scan a pairing code, or paste its link. */
export function PairScanner({ openLink = openInPlace, children }: { openLink?: ((href: string) => void) | undefined; children?: ReactNode }): ReactElement {
  const [scanning, setScanning] = useState(false)
  const [message, setMessage] = useState<string | undefined>(undefined)
  const [pasted, setPasted] = useState('')
  const errorId = useId(), video = useRef<HTMLVideoElement>(null)

  const open = (raw: string): boolean => {
    const check = checkPairLink(raw, window.location.origin)
    if (!check.ok) { setMessage(check.message); return false }
    setMessage(undefined); openLink(check.href); return true
  }

  useEffect(() => {
    const el = video.current
    if (!scanning || !el) return undefined
    let cancelled = false, running: RunningScanner | undefined, last = ''
    startQrScanner(el, text => {
      if (cancelled || text === last) return
      last = text
      if (open(text)) { cancelled = true; running?.stop() }
    }).then(s => { if (cancelled) s.stop(); else running = s })
      .catch((error: unknown) => { if (!cancelled) { setMessage(cameraErrorMessage(error)); setScanning(false) } })
    return () => { cancelled = true; running?.stop() }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- open() only reads stable setters and props
  }, [scanning])

  return (
    <>
      {scanning ? (
        <div className="repair-scanner">
          <video ref={video} className="repair-video" muted playsInline aria-label="Camera view for the pairing QR code" />
          <p role="status">Point the camera at the QR code on the desktop.</p>
          <button type="button" className="btn" onClick={() => setScanning(false)}>Cancel</button>
        </div>
      ) : <button type="button" className="btn btn-primary repair-scan" onClick={() => { setMessage(undefined); setScanning(true) }}>Scan pairing QR code</button>}
      {children}
      <details className="repair-paste">
        <summary>Paste the pairing link instead</summary>
        <form onSubmit={e => { e.preventDefault(); open(pasted) }}>
          <label className="field"><span>Pairing link</span><input type="text" inputMode="url" autoComplete="off" autoCapitalize="off" autoCorrect="off" spellCheck={false} placeholder="https://…/pair#…" aria-invalid={message !== undefined ? true : undefined} aria-describedby={message !== undefined ? errorId : undefined} value={pasted} onChange={e => setPasted(e.target.value)} /></label>
          <button type="submit" className="btn">Open link</button>
        </form>
      </details>
      {message === undefined ? null : <p id={errorId} role="alert" className="field-error">{message}</p>}
    </>
  )
}

export function SignedOut({ reason, openLink }: { reason: string; openLink?: (href: string) => void }): ReactElement {
  return (
    <section aria-labelledby="revoked-title" className="repair">
      <h1 id="revoked-title" className="page-title">Signed out</h1>
      <p>{reason}</p>
      <ol className="repair-steps">
        <li>On the desktop, open the Hub and choose <strong>Pair a phone</strong>.</li>
        <li>Tap <strong>Scan pairing QR code</strong> below and point this phone at the code.</li>
        <li>If the desktop asks, check that both screens show the same code and confirm it.</li>
      </ol>
      <PairScanner openLink={openLink}>
        <p className="repair-note">Scan here rather than with the iPhone Camera app: the Camera app opens Safari, which signs in Safari instead of this app.</p>
      </PairScanner>
      <p className="repair-note">This page will not reconnect on its own.</p>
    </section>
  )
}
