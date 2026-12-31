// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import type { Terminal as XTerm, ITheme } from '@xterm/xterm'
import type { FitAddon } from '@xterm/addon-fit'
import { externalUrlOf } from '../chatMediaShared.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopCall, desktopError, text, type RpcRecord } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { userShells, type ShellRow } from './terminalShells.js'
import { openTerminalLink } from './terminalLinks.js'
import { drawOnGpu } from './terminalRenderer.js'
import { store, type Snapshot } from './store.js'

const DARK_ANSI = { black: '#1b1f27', red: '#f28b82', green: '#81c995', yellow: '#fdd663', blue: '#6ea8fe', magenta: '#c58af9', cyan: '#78d9ec', white: '#d6dce8', brightBlack: '#5c6373', brightRed: '#f6aea9', brightGreen: '#a8dab5', brightYellow: '#fde293', brightBlue: '#9ec5fe', brightMagenta: '#d7aefb', brightCyan: '#a1e4f2', brightWhite: '#ffffff' }
const LIGHT_ANSI = { black: '#1c1f26', red: '#c5221f', green: '#137333', yellow: '#946200', blue: '#1a56c4', magenta: '#8430ce', cyan: '#007b83', white: '#5c6373', brightBlack: '#80868b', brightRed: '#d93025', brightGreen: '#188038', brightYellow: '#b06000', brightBlue: '#2c6ecb', brightMagenta: '#9334e6', brightCyan: '#12848e', brightWhite: '#1c1f26' }

function terminalFont(host: HTMLElement): string {
  const s = getComputedStyle(host), mono = s.getPropertyValue('--mono').trim() || 'ui-monospace, SFMono-Regular, Menlo, monospace', chosen = s.getPropertyValue('--x-terminal-font').trim()
  return chosen ? `${chosen}, ${mono}` : mono
}

function terminalTheme(host: HTMLElement): ITheme {
  const s = getComputedStyle(host), tok = (n: string, fb: string) => s.getPropertyValue(n).trim() || fb, light = document.documentElement.getAttribute('data-theme') === 'light'
  return {
    ...(light ? LIGHT_ANSI : DARK_ANSI), background: tok('--x-screen', light ? '#ffffff' : '#11141a'), foreground: tok('--x-prose', light ? '#333843' : '#d6dce8'),
    cursor: tok('--x-accent', '#6ea8fe'), cursorAccent: tok('--x-screen', '#11141a'), selectionBackground: light ? 'rgba(26,86,196,0.22)' : 'rgba(110,168,254,0.28)',
  }
}

/** Programs pick colours for a dark terminal. On paper their pale text is darkened until it can be read; in the dark it is left alone. */
const readableContrast = (): number => document.documentElement.getAttribute('data-theme') === 'light' ? 4.5 : 1

const terminalAttachCounts = new Map<string, number>()
interface XtermModules {
  readonly Terminal: typeof import('@xterm/xterm').Terminal; readonly FitAddon: typeof import('@xterm/addon-fit').FitAddon
  readonly WebglAddon: typeof import('@xterm/addon-webgl').WebglAddon; readonly Unicode11Addon: typeof import('@xterm/addon-unicode11').Unicode11Addon
}
let xtermModulesPromise: Promise<XtermModules> | null = null
const loadXtermModules = (): Promise<XtermModules> => xtermModulesPromise ??= Promise.all([import('@xterm/xterm'), import('@xterm/addon-fit'), import('@xterm/addon-webgl'), import('@xterm/addon-unicode11')])
  .then(([x, f, g, u]) => ({ Terminal: x.Terminal, FitAddon: f.FitAddon, WebglAddon: g.WebglAddon, Unicode11Addon: u.Unicode11Addon })).catch(err => { xtermModulesPromise = null; throw err })
const shellsOf = (r: RpcRecord): ShellRow[] => userShells(Array.isArray(r.terminals) ? r.terminals as RpcRecord[] : [])

export function TerminalPanel({ snap }: { snap: Snapshot }): ReactElement {
  const [shells, setShells] = useState<ShellRow[] | null>(null), [active, setActive] = useState(''), [error, setError] = useState(''), [opening, setOpening] = useState(false)
  const [split, setSplit] = useState<{ readonly dir: 'row' | 'column'; readonly second: string } | null>(null), [attempt, setAttempt] = useState(0)
  const [closing, setClosing] = useState<ReadonlySet<string>>(new Set()), [closeErrors, setCloseErrors] = useState<Readonly<Record<string, string>>>({}), [focusedPane, setFocusedPane] = useState(''), [clears, setClears] = useState(0)
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, params), [snap.sessionKey])
  const started = useRef(false), pendingCloses = useRef(new Set<string>()), closeContext = useRef({ call })
  if (closeContext.current.call !== call) closeContext.current = { call }
  useEffect(() => () => { closeContext.current = { ...closeContext.current } }, [])

  const open = useCallback(async (splitDir?: 'row' | 'column'): Promise<void> => {
    setOpening(true); setError('')
    try {
      const id = text((await call('terminal.open', { cols: 100, rows: 30 })).terminal_id)
      if (!id) throw new Error('The runtime did not return a terminal')
      setShells(cur => [...(cur ?? []), { id, running: true }])
      if (splitDir) setSplit({ dir: splitDir, second: id }); else setActive(id)
    } catch (failure) {
      const msg = failure instanceof Error ? failure.message : String(failure)
      setError(/Unknown method: terminal\.open/.test(msg) ? 'The running workspace runtime is older than this app. Update it from the runtime status in the sidebar to use terminals here.' : msg)
    } finally { setOpening(false) }
  }, [call])

  const online = snap.connection === 'online', focus = snap.terminalFocus
  useEffect(() => { setShells(null); setActive(''); setSplit(null); setError(''); started.current = false }, [snap.sessionKey, snap.cwd])
  useEffect(() => {
    if (!online) { setShells(null); return }
    let current = true; setError('')
    void call('terminal.list').then(res => {
      if (!current) return
      const rows = shellsOf(res); setShells(rows)
      if (rows.length) setActive(id => rows.some(r => r.id === id) ? id : rows[0]!.id)
      else if (!started.current) { started.current = true; void open().finally(() => { started.current = false }) }
    }).catch(f => { if (current) { setShells([]); setError(f instanceof Error ? f.message : String(f)) } })
    return () => { current = false }
  }, [call, open, online, attempt])
  useEffect(() => {
    if (!focus) return
    let current = true
    void call('terminal.list').then(res => { if (!current) return; const rows = shellsOf(res); setShells(rows); if (rows.some(r => r.id === focus.id)) setActive(focus.id) }).catch(() => {})
    return () => { current = false }
  }, [call, focus?.id, focus?.revision])
  useEffect(() => { if (shells?.length && !shells.some(r => r.id === active)) setActive(shells.at(-1)!.id) }, [shells, active])

  const close = (id: string): void => {
    if (pendingCloses.current.has(id)) return
    const ctx = closeContext.current, forget = () => { setShells(cur => (cur ?? []).filter(r => r.id !== id)); setActive(cur => cur === id ? '' : cur) }
    if (shells?.find(r => r.id === id)?.running === false) { forget(); return }
    pendingCloses.current.add(id); setClosing(new Set(pendingCloses.current)); setCloseErrors(cur => ({ ...cur, [id]: '' }))
    void call('terminal.control', { terminal_id: id, action: 'kill' }).then(() => { if (closeContext.current === ctx) forget() }).catch(f => {
      if (closeContext.current !== ctx) return
      const msg = desktopError(f)
      if (msg === 'this terminal has already exited') forget()
      else setCloseErrors(cur => ({ ...cur, [id]: msg }))
    }).finally(() => { pendingCloses.current.delete(id); if (closeContext.current === ctx) setClosing(new Set(pendingCloses.current)) })
  }

  const paneSplit = split && split.second !== active && (shells ?? []).some(r => r.id === split.second) ? split : null
  useEffect(() => { if (!paneSplit || (focusedPane !== active && focusedPane !== paneSplit.second)) setFocusedPane(active) }, [active, paneSplit?.second])
  const markExited = useCallback((id: string) => { setShells(cur => (cur ?? []).map(r => r.id === id ? { ...r, running: false } : r)) }, [])

  return <div className="term">
    <div className="term__bar" role="tablist" aria-label="Terminals" onKeyDown={e => {
      const list = shells ?? []
      if (list.length < 2 || !['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(e.key) || (e.target as HTMLElement | null)?.getAttribute('role') !== 'tab') return
      e.preventDefault()
      const cur = list.findIndex(r => r.id === active)
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? list.length - 1 : e.key === 'ArrowRight' ? (cur < 0 ? 0 : (cur + 1) % list.length) : (cur <= 0 ? list.length - 1 : cur - 1)
      const picked = list[next]
      if (picked) { setActive(picked.id); e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus() }
    }}>
      {(shells ?? []).map((row, i) => <span key={row.id} className={`term-tab${row.id === active ? ' is-active' : ''}${row.running ? '' : ' is-exited'}`}>
        <button type="button" role="tab" aria-selected={row.id === active} tabIndex={row.id === active ? 0 : -1} onClick={() => setActive(row.id)} title={row.running ? 'Terminal' : 'Exited'}><Icon name="terminal" size={12} /><span>{`Terminal ${i + 1}`}</span></button>
        <button type="button" className="term-tab__close" aria-label={closing.has(row.id) ? `Closing terminal ${i + 1}` : `Close terminal ${i + 1}`} title="Close terminal" disabled={closing.has(row.id)} onClick={() => close(row.id)}>{closing.has(row.id) ? 'Closing…' : <Icon name="close" size={10} />}</button>
      </span>)}
      <button type="button" className="term__new" aria-label="New terminal" title="New terminal" disabled={opening} onClick={() => void open()}><Icon name="plus" size={13} /></button>
      <span className="term__spacer" />
      {split ? <button type="button" className="term__tool" aria-label="Unsplit" title="Unsplit" onClick={() => setSplit(null)}><Icon name="close" size={12} /><span>Unsplit</span></button> : <>
        <button type="button" className="term__tool" aria-label="Split side by side" title="Split side by side" disabled={opening || !active} onClick={() => void open('row')}><Icon name="half" size={13} /></button>
        <button type="button" className="term__tool term__tool--stack" aria-label="Split top and bottom" title="Split top and bottom" disabled={opening || !active} onClick={() => void open('column')}><Icon name="half" size={13} /></button>
      </>}
      <button type="button" className="term__tool" aria-label="Clear terminal" title="Clear terminal" disabled={!active} onClick={() => setClears(v => v + 1)}><Icon name="trash" size={13} /></button>
    </div>
    {(shells ?? []).map((row, i) => closeErrors[row.id] && <div key={row.id} className="term__error" role="alert"><span>Could not close terminal {i + 1}: {closeErrors[row.id]}</span><button type="button" className="btn" disabled={closing.has(row.id)} onClick={() => close(row.id)}>Retry close</button></div>)}
    {error && <div className="term__error" role="alert"><span>{error}</span><button type="button" className="btn" onClick={() => { started.current = false; setAttempt(v => v + 1) }}>Try again</button></div>}
    {shells !== null && shells.length === 0 && !opening && !error && <div className="term__empty"><Icon name="terminal" size={22} /><p>No terminal open.</p><button type="button" className="btn" onClick={() => void open()}>Open terminal</button></div>}
    <div className="term__panes" data-split={paneSplit?.dir}>
      {(shells ?? []).map(row => <XtermView key={row.id} snap={snap} terminalId={row.id} visible={row.id === active || row.id === paneSplit?.second} onExit={markExited} clears={row.id === focusedPane ? clears : 0} onFocusPane={() => setFocusedPane(row.id)} order={row.id === paneSplit?.second ? 2 : 1} />)}
    </div>
  </div>
}

function XtermView({ snap, terminalId, visible, onExit, clears = 0, onFocusPane, order = 1 }: { snap: Snapshot; terminalId: string; visible: boolean; onExit: (id: string) => void; clears?: number; onFocusPane?: () => void; order?: number }): ReactElement {
  const host = useRef<HTMLDivElement>(null), term = useRef<XTerm | null>(null), fit = useRef<FitAddon | null>(null)
  const shown = useRef(visible), draw = useRef<((on: boolean) => void) | null>(null)
  shown.current = visible
  const [linkError, setLinkError] = useState<string | null>(null), [pendingLink, setPendingLink] = useState<string | null>(null), [openingLink, setOpeningLink] = useState(false)
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, { terminal_id: terminalId, ...params }), [snap.sessionKey, terminalId])

  useEffect(() => {
    const el = host.current
    if (!el) return
    const attachKey = `${snap.sessionKey}:${terminalId}`
    terminalAttachCounts.set(attachKey, (terminalAttachCounts.get(attachKey) ?? 0) + 1)
    let alive = true, disposeMounted: (() => void) | null = null
    setLinkError(null); setPendingLink(null)

    void loadXtermModules().then(({ Terminal, FitAddon: FitAddonCtor, WebglAddon, Unicode11Addon }) => {
      if (!alive) return
      const xterm = new Terminal({
        // The width table below is still a proposed API in xterm 6.
        allowProposedApi: true, convertEol: false, cursorBlink: true, fontFamily: terminalFont(el), fontSize: 13, minimumContrastRatio: readableContrast(),
        lineHeight: 1, letterSpacing: 0, scrollback: 5000, macOptionIsMeta: true, theme: terminalTheme(el),
        linkHandler: { allowNonHttpProtocols: false, activate: (_ev, uri) => {
          setLinkError(null); const url = externalUrlOf(uri)
          if (!url || !/^https?:/i.test(url)) { if (alive) setLinkError('Only valid HTTP and HTTPS terminal links can be opened.'); return }
          if (alive) setPendingLink(url)
        } },
      })
      const fitter = new FitAddonCtor(); xterm.loadAddon(fitter)
      // Current emoji take two cells. The built-in table predates them and shifts everything after one.
      xterm.loadAddon(new Unicode11Addon()); xterm.unicode.activeVersion = '11'
      xterm.open(el); term.current = xterm; fit.current = fitter
      let release: (() => void) | null = null
      draw.current = on => { if (!on) { release?.(); release = null } else release ??= drawOnGpu(xterm, () => new WebglAddon()) }
      draw.current(shown.current)
      let exited = false, attached = false, branchTimer: ReturnType<typeof setTimeout> | undefined, resizeTimer: ReturnType<typeof setTimeout> | undefined
      const pending: string[] = [], notifyExit = () => { exited = true; xterm.write('\r\n\x1b[2m[process exited]\x1b[0m\r\n'); onExit(terminalId) }
      const unsubscribe = window.xerxes.onEvent(ev => {
        if (ev.type !== 'terminal_output' || ev.payload.terminal_id !== terminalId) return
        const data = text(ev.payload.data)
        if (!attached) { if (data) pending.push(data); return }
        if (data) xterm.write(data)
        if (ev.payload.closed === true && !exited) notifyExit()
      })
      const fitNow = (): boolean => { if (!el.offsetWidth || !el.offsetHeight) return false; try { fitter.fit(); return xterm.cols > 2 } catch { return false } }
      void (async () => {
        await document.fonts?.ready
        for (let t = 0; t < 20 && alive && !fitNow(); t += 1) await new Promise(r => requestAnimationFrame(r))
        if (!alive) return
        void call('terminal.resize', { cols: xterm.cols, rows: xterm.rows }).catch(() => {})
        const res = await call('terminal.attach')
        if (!alive) return
        xterm.write(text(res.data)); attached = true
        for (const chunk of pending.splice(0)) xterm.write(chunk)
        if (res.running === false) notifyExit()
      })().catch(f => { if (alive) xterm.write(`\r\n\x1b[31m${f instanceof Error ? f.message : String(f)}\x1b[0m\r\n`) })
      const input = xterm.onData(data => {
        if (exited) return
        void call('terminal.control', { action: 'write', chars: data }).catch(() => {})
        if (data.includes('\r') || data.includes('\n')) { clearTimeout(branchTimer); branchTimer = setTimeout(() => { if (alive) void store.refreshBranch() }, 500) }
      })
      const syncSize = (): void => {
        if (!el.offsetWidth || !el.offsetHeight) return
        try { fitter.fit() } catch { return }
        clearTimeout(resizeTimer)
        resizeTimer = setTimeout(() => { if (!exited) void call('terminal.resize', { cols: xterm.cols, rows: xterm.rows }).catch(() => {}) }, 120)
      }
      const observer = new ResizeObserver(syncSize); observer.observe(el); requestAnimationFrame(syncSize)
      const themeWatch = new MutationObserver(() => {
        xterm.options.theme = terminalTheme(el); xterm.options.minimumContrastRatio = readableContrast(); const font = terminalFont(el)
        if (xterm.options.fontFamily !== font) { xterm.options.fontFamily = font; fitter.fit() }
      })
      themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'data-palette', 'data-style', 'data-terminal-font'] })
      disposeMounted = () => { draw.current?.(false); draw.current = null; clearTimeout(resizeTimer); clearTimeout(branchTimer); observer.disconnect(); themeWatch.disconnect(); input.dispose(); unsubscribe(); xterm.dispose(); term.current = null; fit.current = null }
    }).catch(f => { if (alive) setLinkError(f instanceof Error ? f.message : String(f)) })

    return () => {
      alive = false; disposeMounted?.(); disposeMounted = null
      const rem = Math.max(0, (terminalAttachCounts.get(attachKey) ?? 1) - 1)
      if (rem === 0) { terminalAttachCounts.delete(attachKey); void call('terminal.detach').catch(() => {}) } else terminalAttachCounts.set(attachKey, rem)
    }
  }, [call, terminalId, onExit])

  useEffect(() => { draw.current?.(visible); if (visible) requestAnimationFrame(() => { try { fit.current?.fit() } catch {} term.current?.focus() }) }, [visible])
  useEffect(() => { if (clears > 0) term.current?.clear() }, [clears])

  return <div className="term__view" hidden={!visible} style={{ order }} onClick={() => { onFocusPane?.(); term.current?.focus() }}>
    {linkError && <div className="term__error" role="alert"><span>{linkError}</span><button type="button" className="btn" onClick={e => { e.stopPropagation(); setLinkError(null) }}>Dismiss</button></div>}
    {pendingLink && <ActionDialog title="Open terminal link" confirmLabel="Open in browser" busyLabel="Opening…" busy={openingLink}
      onCancel={() => { if (!openingLink) setPendingLink(null) }}
      onConfirm={() => { const t = pendingLink; setOpeningLink(true); void openTerminalLink(t, () => true, window.xerxes).then(err => { setPendingLink(null); if (err) setLinkError(err) }).finally(() => setOpeningLink(false)) }}>
      <p>Open this link in your default browser?</p><p className="studio-muted"><code>{pendingLink}</code></p><p className="studio-muted">Only continue if you trust this destination.</p>
    </ActionDialog>}
    <div className="term__host" ref={host} />
  </div>
}
