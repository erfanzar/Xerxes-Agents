// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { pathToFileURL } from 'node:url'
import type { DesktopCapturerSource, Display, IpcMainEvent, IpcMainInvokeEvent, NativeImage, SourcesOptions } from 'electron'
import { validRegion, type LookModel, type LookPreview, type LookRegion, type LookScope } from '../screenLookShared.js'

interface Request { readonly scope: LookScope; readonly signal: AbortSignal; readonly destination: string }
type Source = Pick<DesktopCapturerSource, 'id' | 'display_id' | 'name'> & {
  thumbnail: Pick<NativeImage, 'isEmpty' | 'getSize' | 'toPNG'>
}
type Monitor = Pick<Display, 'id' | 'bounds' | 'scaleFactor' | 'rotation' | 'label'>
export interface ScreenLookPicker {
  readonly model: LookModel
  preview(token: unknown, region?: unknown): LookPreview
  confirm(ticket: unknown): void
  cancel(error?: Error): void
}
export interface ScreenLookPort {
  displays(): Monitor[]
  sources(options: SourcesOptions): Promise<Source[]>
  crop(bytes: Buffer, rect: LookRegion): Buffer
  open(picker: ScreenLookPicker): () => void
}

const changed = () => new Error('The screenshot source changed or disappeared. Choose it again.')
const cancelled = () => new Error('Screenshot cancelled.')
const MAX_EDGE = 4096, MAX_BYTES = 8 * 1024 * 1024

// NativeImage may choose a different representation than requested. Trust neither
// DIP bounds nor thumbnailSize for cropping; use the actual encoder's IHDR.
function imageSize(bytes: Buffer) {
  if (bytes.length < 24 || bytes.length > MAX_BYTES || bytes.toString('hex', 0, 16) !== '89504e470d0a1a0a0000000d49484452') {
    throw new Error('The screenshot is empty, invalid or larger than 8 MiB.')
  }
  const width = bytes.readUInt32BE(16), height = bytes.readUInt32BE(20)
  if (!width || !height || width > MAX_EDGE || height > MAX_EDGE) throw new Error('Unsupported screenshot dimensions.')
  return { width, height }
}

function monitors(displays: Monitor[]) {
  return JSON.stringify(displays.map(({ id, scaleFactor, rotation, label, bounds: { x, y, width, height } }) =>
    [id, scaleFactor, rotation, label, x, y, width, height]).sort((a, b) => Number(a[0]) - Number(b[0])))
}

function choices(list: Source[], displays: Monitor[], scope: LookScope) {
  const entries = new Map<string, { source: Source; label: string }>()
  const pattern = scope === 'window' ? /^window:\d+:[01]$/ : /^screen:\d+:0$/
  let pixels = 0
  for (const source of list) {
    if (!pattern.test(source.id) || list.filter(s => s.id === source.id).length !== 1 || source.thumbnail.isEmpty()) continue
    let name = source.name
    if (scope !== 'window') {
      const matches = displays.filter(d => d.id >= 0 && String(d.id) === source.display_id)
      const d = matches[0]
      if (!d || matches.length !== 1 || !Number.isFinite(d.scaleFactor) || d.scaleFactor <= 0 ||
        list.filter(s => s.display_id === source.display_id && pattern.test(s.id)).length !== 1) continue
      name = `${d.label || name} · ${d.bounds.width} × ${d.bounds.height}`
    }
    const { width, height } = source.thumbnail.getSize(1)
    if (!width || !height || width > MAX_EDGE || height > MAX_EDGE) continue
    pixels += width * height
    if (pixels > 48_000_000 || entries.size >= 96) throw new Error('Too many screenshot sources. Close some windows and try again.')
    const title = name.replace(/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g, ' ').trim().slice(0, 180)
    entries.set(randomUUID(), { source, label: `${entries.size + 1}. ${title || 'Untitled window'}` })
  }
  if (!entries.size) throw new Error(`No ${scope === 'window' ? 'windows' : 'displays'} available for a screenshot.`)
  return entries
}

/** A single local snapshot before the picker appears. Electron enumerates all
 * thumbnails of the requested kind; only the selected preview goes to this
 * isolated picker. Confirmation re-enumerates metadata, never pixels. Native
 * IDs/titles cannot detect all window reuse or changes inside a window; even
 * then the only bytes that can leave are those already reviewed. Platforms
 * without stable display IDs or a metadata-only listing fail closed. */
export function runScreenLook({ scope, destination, signal }: Request, port: ScreenLookPort): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(cancelled())
    if (!['window', 'display', 'region'].includes(scope) || !destination.trim()) return reject(new Error('Missing screenshot scope or destination.'))
    const initial = port.displays(), topology = monitors(initial)
    const list = (size: number) => port.sources({ types: [scope === 'window' ? 'window' : 'screen'],
      thumbnailSize: { width: size, height: size }, fetchWindowIcons: false })
    let done = false, checking = false, close: (() => void) | undefined
    let approval: { ticket: string; source: Source; bytes: Buffer } | undefined
    const abort = () => finish(cancelled())
    const timer = setTimeout(() => finish(new Error('Screenshot review timed out. Try again.')), 120_000)
    timer.unref?.()
    function finish(result: Error | Uint8Array) {
      if (done) return
      done = true; approval = undefined; clearTimeout(timer); signal.removeEventListener('abort', abort)
      const cleanup = close; close = undefined
      try { cleanup?.() } catch (error) { reject(error); return }
      if (result instanceof Error) reject(result)
      else resolve(result)
    }
    const fail = (error: unknown) => finish(error instanceof Error ? error : new Error('Screenshot failed. Try again.'))
    signal.addEventListener('abort', abort, { once: true })
    async function confirm(ticket: unknown) {
      if (done || checking) return
      if (!approval || approval.ticket !== ticket) throw changed()
      checking = true
      const { id, display_id, name } = approval.source
      const current = await list(0)
      if (done || !approval) return
      const matches = current.filter(s => s.id === id), match = matches[0]
      if (matches.length !== 1 || !match || match.name !== name || match.display_id !== display_id ||
        (scope !== 'window' && current.filter(s => s.display_id === display_id).length !== 1) ||
        monitors(port.displays()) !== topology) throw changed()
      finish(new Uint8Array(approval.bytes))
    }
    async function start() {
      const all = await list(1600)
      if (done) return
      if (topology !== monitors(port.displays())) throw changed()
      const entries = choices(all, initial, scope)
      let editing: { token: string; bytes: Buffer } | undefined
      const destroy = port.open({
        model: { destination, scope, sources: Array.from(entries, ([token, { label }]) => ({ token, label })) },
        preview(token, region) {
          if (done || checking) throw changed()
          approval = undefined
          const entry = typeof token === 'string' ? entries.get(token) : undefined
          if (!entry || typeof token !== 'string') throw changed()
          const { source } = entry
          let bytes: Buffer
          if (region !== undefined) {
            if (scope !== 'region' || editing?.token !== token || !validRegion(region, imageSize(editing.bytes))) throw changed()
            const { x, y, width, height } = region
            bytes = port.crop(editing.bytes, { x, y, width, height })
            const actual = imageSize(bytes)
            if (actual.width !== width || actual.height !== height) throw changed()
          } else {
            bytes = source.thumbnail.toPNG({ scaleFactor: 1 })
          }
          const size = imageSize(bytes)
          const ticket = scope === 'region' && region === undefined ? null : randomUUID()
          if (ticket) approval = { ticket, source, bytes }
          else editing = { token, bytes }
          return { ...size, ticket, png: 'data:image/png;base64,' + bytes.toString('base64') }
        },
        confirm: ticket => { void confirm(ticket).catch(fail) },
        cancel: (error = cancelled()) => finish(error),
      })
      close = () => { entries.clear(); editing = undefined; destroy() }
      if (done) close()
    }
    void start().catch(fail)
  })
}

export async function chooseScreenLook(options: Request & { readonly preload: string; readonly html: string }): Promise<Uint8Array> {
  if (options.signal.aborted) throw cancelled()
  const { BrowserWindow, desktopCapturer, nativeImage, screen } = await import('electron')
  return runScreenLook(options, {
    displays: () => screen.getAllDisplays(),
    sources: request => desktopCapturer.getSources(request),
    crop(bytes, rect) {
      // Decode the very PNG shown to the user into a single 1x representation.
      const image = nativeImage.createFromBuffer(bytes, { scaleFactor: 1 })
      const size = image.getSize(), expected = imageSize(bytes)
      if (size.width !== expected.width || size.height !== expected.height) throw changed()
      return image.crop(rect).toPNG({ scaleFactor: 1 })
    },
    open(picker) {
      const url = pathToFileURL(options.html).href
      const win = new BrowserWindow({ show: false, width: 820, height: 680, minWidth: 540, minHeight: 500,
        autoHideMenuBar: true, webPreferences: { preload: options.preload, contextIsolation: true, sandbox: true,
          nodeIntegration: false, devTools: false, partition: 'xerxes-screen-look', webSecurity: true },
      })
      const contents = win.webContents, ipc = contents.ipc
      const destroy = () => { if (!win.isDestroyed()) win.destroy() }
      const lost = () => picker.cancel(new Error('Could not open the screenshot preview. Try again.'))
      function trusted(event: IpcMainEvent | IpcMainInvokeEvent) {
        return !contents.isDestroyed() && event.sender === contents && event.senderFrame === contents.mainFrame && event.senderFrame.url === url
      }
      try {
        win.setContentProtection(true)
        contents.setWindowOpenHandler(() => ({ action: 'deny' }))
        contents.on('will-navigate', event => event.preventDefault())
        contents.on('will-attach-webview', event => event.preventDefault())
        contents.on('before-input-event', (event, input) => {
          if (input.type === 'keyDown' && input.key === 'Escape') { event.preventDefault(); picker.cancel() }
        })
        contents.once('render-process-gone', lost)
        contents.once('preload-error', lost)
        win.once('closed', () => picker.cancel())
        ipc.handle('look:model', event => { if (!trusted(event)) throw changed(); return picker.model })
        ipc.handle('look:preview', (event, token: unknown, region: unknown) => {
          if (!trusted(event)) throw changed()
          return picker.preview(token, region)
        })
        ipc.on('look:confirm', (event, ticket: unknown) => { if (trusted(event)) picker.confirm(ticket) })
        ipc.on('look:cancel', event => { if (trusted(event)) picker.cancel() })
        void win.loadFile(options.html).then(() => {
          if (win.isDestroyed()) return
          if (contents.getURL() !== url) return lost()
          contents.once('did-start-navigation', lost)
          win.show()
        }).catch(lost)
        return destroy
      } catch (error) { destroy(); throw error }
    },
  })
}
