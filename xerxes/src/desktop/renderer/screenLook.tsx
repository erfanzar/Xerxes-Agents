// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useState, type PointerEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { regionFromDrag, validRegion, type LookBridge, type LookModel, type LookPreview, type LookRegion } from '../screenLookShared.js'

declare global { interface Window { screenLook: LookBridge } }

const empty = { x: 0, y: 0, width: 0, height: 0 }
const fields = [['x', 'Left'], ['y', 'Top'], ['width', 'Width'], ['height', 'Height']] as const

export function ScreenLook({ model, bridge }: { model: LookModel; bridge: LookBridge }) {
  const [token, setToken] = useState('')
  const [image, setImage] = useState<LookPreview>()
  const [region, setRegion] = useState<LookRegion>(empty)
  const [loaded, setLoaded] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(false)
  const drag = useRef<{ id: number; x: number; y: number } | null>(null)
  const source = model.scope === 'window' ? 'window' : 'display'
  const editing = image?.ticket === null
  const valid = image && validRegion(region, image)
  const label = model.sources.find(s => s.token === token)?.label

  async function preview(next: string, crop?: LookRegion) {
    if (busy) return
    drag.current = null
    setToken(next); setImage(undefined); setLoaded(false); setError(false); setBusy(true)
    if (next !== token) setRegion(empty)
    try { setImage(await bridge.preview(next, crop)) }
    catch { setError(true) }
    finally { setBusy(false) }
  }
  function select(e: PointerEvent<HTMLDivElement>) {
    if (!editing || !image || !loaded || !e.isPrimary || busy) return
    const bounds = e.currentTarget.getBoundingClientRect()
    const point = { x: (e.clientX - bounds.left) * image.width / bounds.width, y: (e.clientY - bounds.top) * image.height / bounds.height }
    if (e.type === 'pointerdown' && e.button === 0) {
      e.currentTarget.setPointerCapture(e.pointerId)
      drag.current = { ...point, id: e.pointerId }
    }
    if (drag.current?.id !== e.pointerId) return
    setRegion(regionFromDrag(drag.current, point, image))
    if (e.type === 'pointerup') drag.current = null
  }
  function share() {
    if (!busy && loaded && image?.ticket) { setBusy(true); bridge.confirm(image.ticket) }
  }

  return <main>
    <header>
      <h1>Review a {model.scope} screenshot</h1>
      <p>Send one image to <bdi>{model.destination}</bdi></p>
      <p>After sharing, a preview is available in local chat history for up to 7 days</p>
    </header>
    <label className="source">{source === 'window' ? 'Window' : 'Display'}
      <select value={token} disabled={busy} onChange={e => void preview(e.target.value)}>
        <option value="" disabled>Choose a {source}</option>
        {model.sources.map(s => <option key={s.token} value={s.token}>{s.label}</option>)}
      </select>
    </label>
    <section className="stage" aria-label="Screenshot preview">
      {error ? <p role="alert">Preview unavailable. Choose another {source} or cancel and try again</p>
        : !image ? <p role="status">{busy ? 'Preparing preview…' : `Choose a ${source} to preview it here`}</p>
        : <div className={editing ? 'image editing' : 'image'} onPointerDown={select} onPointerMove={select} onPointerUp={select}
          onLostPointerCapture={() => { drag.current = null }} onPointerCancel={() => { drag.current = null; setRegion(empty) }}>
          <img alt={`${model.scope} preview: ${label}`} src={image.png} draggable={false}
            onLoad={e => {
              if (e.currentTarget.naturalWidth === image.width && e.currentTarget.naturalHeight === image.height) setLoaded(true)
              else setError(true)
            }} onError={() => setError(true)} />
          {editing && valid && <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="none" aria-hidden="true">
            <path fillRule="evenodd" d={`M0 0H${image.width}V${image.height}H0Z M${region.x} ${region.y}h${region.width}v${region.height}h-${region.width}Z`} />
            <rect {...region} vectorEffect="non-scaling-stroke" />
          </svg>}
        </div>}
    </section>
    {editing && image && !error && <fieldset>
      <legend>Drag on the preview or enter a smaller rectangle in pixels</legend>
      {fields.map(([field, text]) => <label key={field}>{text}
        <input type="number" step="1" min={field === 'width' || field === 'height' ? 1 : 0}
          max={field === 'x' || field === 'width' ? image.width : image.height} value={Number.isFinite(region[field]) ? region[field] : ''}
          onChange={e => setRegion({ ...region, [field]: e.target.valueAsNumber })} />
      </label>)}
    </fieldset>}
    <footer>
      <p role="status">{image && loaded ? `${image.width} × ${image.height} px` : 'Local preview only'}</p>
      <button onClick={() => bridge.cancel()}>Cancel</button>
      {image && !error && (editing ? <button className="primary" disabled={!valid || !loaded || busy}
        onClick={() => void preview(token, region)}>Review region</button> : <>
        {model.scope === 'region' && <button disabled={busy} onClick={() => void preview(token)}>Edit region</button>}
        <button className="primary" disabled={!loaded || busy} onClick={share}>Share {model.scope}</button>
      </>)}
    </footer>
  </main>
}

if (typeof window !== 'undefined') {
  const root = document.getElementById('root')
  if (root) {
    const bridge = window.screenLook
    void bridge.model().then(model => createRoot(root).render(<ScreenLook model={model} bridge={bridge} />))
      .catch(() => { root.textContent = 'Could not load the screenshot picker. Press Escape to cancel.' })
  }
}
