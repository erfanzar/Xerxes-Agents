// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChatImageRequestWire, ChatImageResult } from '../chatMediaShared.js'

// File previews have an opaque origin. Give them only the declared raster
// assets, never a file: base URL, a filesystem API or an RPC bridge.
const MAX_IMAGES = 256
const MAX_ENCODED = 40 * 1024 * 1024

export function previewImageRequests(path: string, html: string, cwd: string): Map<string, ChatImageRequestWire> {
  const requests = new Map<string, ChatImageRequestWire>()
  const file = path.replaceAll('\\', '/')
  const dir = file.slice(0, file.lastIndexOf('/') + 1)
  const absolute = /^(?:\/|[a-z]:\/)/i.test(file)
  if (file.startsWith('//') || dir.split('/').includes('..')) return requests
  for (const match of html.matchAll(/(["'])([^"'<>\\:?#\x00-\x1f]{1,512}\.(?:png|jpe?g|gif|webp))\1/gi)) {
    const name = match[2]!
    if (requests.has(name) || name.startsWith('/')) continue
    let decoded: string
    try { decoded = decodeURIComponent(name) } catch { continue }
    if (/[:\\\x00-\x1f]/.test(decoded) || decoded.startsWith('/')) continue
    // Resolve workspace files under the workspace. A generated temporary
    // report can reference a sibling asset directory under the temp root.
    const temp = absolute && /^(?:\/private)?\/tmp\/[^/]+\/$/.test(dir)
    const root = absolute ? temp ? dir.slice(0, dir.lastIndexOf('/', dir.length - 2) + 1) : dir : cwd
    const parts = (absolute ? dir.slice(root.length) : dir).split('/').filter(s => s && s !== '.')
    let valid = Boolean(root)
    for (const segment of decoded.split('/')) {
      if (!segment || segment === '.') continue
      if (segment === '..') {
        if (!parts.pop()) { valid = false; break }
      } else if (segment.startsWith('.')) { valid = false; break }
      else parts.push(segment)
    }
    if (!valid || temp && parts.length < 2) continue
    requests.set(name, { cwd: root, path: parts.join('/') })
    if (requests.size === MAX_IMAGES) break
  }
  return requests
}

export async function readPreviewImages(requests: ReadonlyMap<string, ChatImageRequestWire>, read: (request: ChatImageRequestWire) => Promise<ChatImageResult>, signal: AbortSignal): Promise<Map<string, Blob>> {
  const images = new Map<string, Blob>(), entries = requests.entries()
  let size = 0
  async function worker(): Promise<void> {
    while (!signal.aborted && size < MAX_ENCODED) {
      const row = entries.next()
      if (row.done) return
      const [name, request] = row.value
      const result = await read(request).catch(() => null)
      if (signal.aborted || !result?.ok) continue
      const match = /^data:(image\/(?:png|jpeg|gif|webp));base64,/i.exec(result.url)
      if (!match || size + result.url.length > MAX_ENCODED) continue
      // Blobs are shared across the frame boundary without copying a whole
      // gallery of base64 strings into the message and accessibility tree.
      let bin: string
      try { bin = atob(result.url.slice(match[0].length)) } catch { continue }
      const bytes = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
      size += result.url.length
      images.set(name, new Blob([bytes], { type: match[1]! }))
    }
  }
  await Promise.all(Array.from({ length: Math.min(requests.size, 4) }, worker))
  return images
}

// Runs inside the sandbox. The parent sends a fixed table once, and never
// accepts a path from page code. Reapply it to dynamically created thumbnails.
export const PREVIEW_IMAGE_SCRIPT = `
window.addEventListener('message', function receive(event) {
  if (event.source !== parent || event.data?.type !== 'xerxes-file-images' || !(event.data.images instanceof Map)) return
  window.removeEventListener('message', receive)
  const images = new Map()
  // The frame owns these URLs. They expire with the document.
  for (const [name, blob] of event.data.images) images.set(name, URL.createObjectURL(blob))
  // A gallery can copy anchor.href (resolved by the browser) into img.src.
  // Match only URLs for assets already provided by the parent.
  const resolved = new Map()
  for (const [name, image] of images) {
    try { resolved.set(new URL(name, document.baseURI).href, image) } catch { /* use literal paths */ }
  }
  function bind(node) {
    if (node.tagName !== 'IMG') return
    const src = node.getAttribute('src')
    if (!src || src.startsWith('data:') || src.startsWith('blob:')) return
    const image = images.get(src) || resolved.get(src)
    if (image) node.src = image
  }
  function scan(node) {
    if (node.nodeType !== 1) return
    bind(node)
    node.querySelectorAll('img').forEach(bind)
  }
  scan(document.documentElement)
  new MutationObserver(records => records.forEach(r => {
    if (r.type === 'attributes') bind(r.target)
    else r.addedNodes.forEach(scan)
  })).observe(document.documentElement, {subtree:true, childList:true, attributes:true, attributeFilter:['src']})
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href]')
    const src = link && (images.get(link.getAttribute('href')) || resolved.get(link.href))
    if (!src) return
    event.preventDefault()
    const dialog = document.createElement('dialog'), img = new Image(), close = document.createElement('button')
    dialog.style.cssText = 'padding:0;border:0;max-width:96vw;max-height:96vh;overflow:auto;background:Canvas;color:CanvasText'
    img.src = src
    img.alt = link.querySelector('img')?.alt || link.textContent
    img.style.cssText = 'display:block;width:auto;max-width:none;height:auto;cursor:zoom-out'
    close.textContent = 'Close'
    close.style.cssText = 'position:sticky;left:8px;top:8px;cursor:pointer'
    dialog.append(close, img)
    document.body.append(dialog)
    dialog.addEventListener('click', () => dialog.close())
    dialog.addEventListener('close', () => dialog.remove(), {once:true})
    dialog.showModal()
  }, true)
  parent.postMessage({type:'xerxes-file-ready'}, '*')
})
`
