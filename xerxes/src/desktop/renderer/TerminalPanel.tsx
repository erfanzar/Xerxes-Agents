// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Interactive terminal in the task rail.
 *
 * The shell is a real PTY owned by the workspace runtime (`terminal.open`),
 * so it outlives this view: switching rail tabs, closing the rail or
 * reloading the window re-attaches and replays the retained output. Output is
 * pushed as `terminal_output` events after `terminal.attach` — no polling —
 * and keystrokes go back through `terminal.control` in order.
 *
 * Only shells you open here are listed as tabs. The agent's own PTYs stay in
 * the Terminals list, where they are shown read-mostly with their command.
 */

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import type { Terminal as XTerm, ITheme } from '@xterm/xterm'
import type { FitAddon } from '@xterm/addon-fit'


import { externalUrlOf } from '../chatMediaShared.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopCall, desktopError, text, type RpcRecord } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { userShells, type ShellRow } from './terminalShells.js'
import { openTerminalLink } from './terminalLinks.js'
import { store, type Snapshot } from './store.js'

const DARK_ANSI = {
  black: '#1b1f27', red: '#f28b82', green: '#81c995', yellow: '#fdd663', blue: '#6ea8fe', magenta: '#c58af9', cyan: '#78d9ec', white: '#d6dce8',
  brightBlack: '#5c6373', brightRed: '#f6aea9', brightGreen: '#a8dab5', brightYellow: '#fde293', brightBlue: '#9ec5fe', brightMagenta: '#d7aefb', brightCyan: '#a1e4f2', brightWhite: '#ffffff',
}
const LIGHT_ANSI = {
  black: '#1c1f26', red: '#c5221f', green: '#137333', yellow: '#946200', blue: '#1a56c4', magenta: '#8430ce', cyan: '#007b83', white: '#5c6373',
  brightBlack: '#80868b', brightRed: '#d93025', brightGreen: '#188038', brightYellow: '#b06000', brightBlue: '#2c6ecb', brightMagenta: '#9334e6', brightCyan: '#12848e', brightWhite: '#1c1f26',
}

/** The terminal follows the app's own tokens, so it never looks bolted on. */
/** The chosen terminal font (Settings), else the app's monospace stack. */
function terminalFont(host: HTMLElement): string {
  const style = getComputedStyle(host)
  const mono = style.getPropertyValue('--mono').trim() || 'ui-monospace, SFMono-Regular, Menlo, monospace'
  const chosen = style.getPropertyValue('--x-terminal-font').trim()
  return chosen ? `${chosen}, ${mono}` : mono
}

function terminalTheme(host: HTMLElement): ITheme {
  const style = getComputedStyle(host)
  const token = (name: string, fallback: string): string => style.getPropertyValue(name).trim() || fallback
  const light = document.documentElement.getAttribute('data-theme') === 'light'
  return {
    ...(light ? LIGHT_ANSI : DARK_ANSI),
    background: token('--x-screen', light ? '#ffffff' : '#11141a'),
    foreground: token('--x-prose', light ? '#333843' : '#d6dce8'),
    cursor: token('--x-accent', '#6ea8fe'),
    cursorAccent: token('--x-screen', '#11141a'),
    selectionBackground: light ? 'rgba(26,86,196,0.22)' : 'rgba(110,168,254,0.28)',
  }
}

const terminalAttachCounts = new Map<string, number>()

interface XtermModules {
  readonly Terminal: typeof import('@xterm/xterm').Terminal
  readonly FitAddon: typeof import('@xterm/addon-fit').FitAddon
}

let xtermModulesPromise: Promise<XtermModules> | null = null

/** Load @xterm/xterm and its FitAddon on demand when a terminal pane mounts. */
function loadXtermModules(): Promise<XtermModules> {
  if (!xtermModulesPromise) {
    xtermModulesPromise = Promise.all([
      import('@xterm/xterm'),
      import('@xterm/addon-fit'),
    ]).then(([xtermMod, fitMod]) => ({
      Terminal: xtermMod.Terminal,
      FitAddon: fitMod.FitAddon,
    })).catch(error => {
      xtermModulesPromise = null
      throw error
    })
  }
  return xtermModulesPromise
}

export function TerminalPanel({ snap }: { snap: Snapshot }): ReactElement {
  const [shells, setShells] = useState<ShellRow[] | null>(null)
  const [active, setActive] = useState('')
  const [error, setError] = useState('')
  const [opening, setOpening] = useState(false)
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, params), [snap.sessionKey])
  // Guards against two automatic opens racing (e.g. a reconnect during the first open).
  const started = useRef(false)

  /** Two shells side by side (row) or stacked (column): the active one plus `second`. */
  const [split, setSplit] = useState<{ readonly dir: 'row' | 'column'; readonly second: string } | null>(null)
  const open = useCallback(async (splitDir?: 'row' | 'column'): Promise<void> => {
    setOpening(true); setError('')
    try {
      const size = { cols: 100, rows: 30 }
      const result = await call('terminal.open', size)
      const id = text(result.terminal_id)
      if (!id) throw new Error('The runtime did not return a terminal')
      setShells(current => [...(current ?? []), { id, running: true }])
      if (splitDir) setSplit({ dir: splitDir, second: id })
      else setActive(id)
    } catch (failure) {
      const message = failure instanceof Error ? failure.message : String(failure)
      setError(/Unknown method: terminal\.open/.test(message) ? 'The running workspace runtime is older than this app. Update it from the runtime status in the sidebar to use terminals here.' : message)
    } finally { setOpening(false) }
  }, [call])

  // Pick up shells that already exist (they outlive this view); open one if
  // none. Runs again whenever the runtime connection comes back — a restarted
  // runtime (an app update) must not leave an old error on screen.
  const [attempt, setAttempt] = useState(0)
  const online = snap.connection === 'online'
  useEffect(() => {
    setShells(null)
    setActive('')
    setSplit(null)
    setError('')
    started.current = false
  }, [snap.sessionKey, snap.cwd])

  useEffect(() => {
    if (!online) {
      setShells(null)
      return
    }
    let current = true
    setError('')
    void call('terminal.list').then(result => {
      if (!current) return
      const rows = userShells(Array.isArray(result.terminals) ? result.terminals as RpcRecord[] : [])
      setShells(rows)
      if (rows.length) setActive(id => rows.some(row => row.id === id) ? id : rows[0]!.id)
      // No shell (first visit, or the runtime restarted and its shells died): open one.
      else if (!started.current) { started.current = true; void open().finally(() => { started.current = false }) }
    }).catch(failure => { if (current) { setShells([]); setError(failure instanceof Error ? failure.message : String(failure)) } })
    return () => { current = false }
  }, [call, open, online, attempt])

  // A code block's Run used (or opened) a shell: list it and show it.
  const focus = snap.terminalFocus
  useEffect(() => {
    if (!focus) return
    let current = true
    void call('terminal.list').then(result => {
      if (!current) return
      const rows = userShells(Array.isArray(result.terminals) ? result.terminals as RpcRecord[] : [])
      setShells(rows)
      if (rows.some(row => row.id === focus.id)) setActive(focus.id)
    }).catch(() => { /* the regular list effect reports failures */ })
    return () => { current = false }
  }, [call, focus?.id, focus?.revision])

  const pendingCloses = useRef(new Set<string>())
  const [closing, setClosing] = useState<ReadonlySet<string>>(new Set())
  const [closeErrors, setCloseErrors] = useState<Readonly<Record<string, string>>>({})
  const closeContext = useRef({ call })
  if (closeContext.current.call !== call) closeContext.current = { call }
  useEffect(() => () => { closeContext.current = { ...closeContext.current } }, [])
  useEffect(() => {
    if (shells?.length && !shells.some(row => row.id === active)) setActive(shells.at(-1)!.id)
  }, [shells, active])

  // Keep the shell attached until the runtime acknowledges closing it. A
  // failed kill is not success and must leave the tab recoverable.
  const close = (id: string): void => {
    if (pendingCloses.current.has(id)) return
    const context = closeContext.current
    const forget = () => {
      setShells(current => (current ?? []).filter(row => row.id !== id))
      setActive(current => current === id ? '' : current)
    }
    if (shells?.find(row => row.id === id)?.running === false) { forget(); return }
    pendingCloses.current.add(id)
    setClosing(new Set(pendingCloses.current))
    setCloseErrors(current => ({ ...current, [id]: '' }))
    void call('terminal.control', { terminal_id: id, action: 'kill' }).then(() => {
      if (closeContext.current === context) forget()
    }).catch(failure => {
      if (closeContext.current !== context) return
      const message = desktopError(failure)
      if (message === 'this terminal has already exited') forget()
      else setCloseErrors(current => ({ ...current, [id]: message }))
    }).finally(() => {
      pendingCloses.current.delete(id)
      if (closeContext.current === context) setClosing(new Set(pendingCloses.current))
    })
  }

  // A split only holds while both of its shells are still open and distinct.
  const paneSplit = split && split.second !== active && (shells ?? []).some(row => row.id === split.second) ? split : null
  /** Which pane Clear applies to: the last one clicked, else the active tab. */
  const [focusedPane, setFocusedPane] = useState('')
  const [clears, setClears] = useState(0)
  useEffect(() => { if (!paneSplit || (focusedPane !== active && focusedPane !== paneSplit.second)) setFocusedPane(active) }, [active, paneSplit?.second])

  const markExited = useCallback((id: string) => {
    setShells(current => (current ?? []).map(row => row.id === id ? { ...row, running: false } : row))
  }, [])

  return (
    <div className="term">
      <div
        className="term__bar"
        role="tablist"
        aria-label="Terminals"
        onKeyDown={event => {
          const list = shells ?? []
          if (list.length < 2) return
          if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') return
          const target = event.target as HTMLElement | null
          if (target?.getAttribute('role') !== 'tab') return
          event.preventDefault()
          const cur = list.findIndex(row => row.id === active)
          const next =
            event.key === 'Home' ? 0
            : event.key === 'End' ? list.length - 1
            : event.key === 'ArrowRight' ? (cur < 0 ? 0 : (cur + 1) % list.length)
            : (cur <= 0 ? list.length - 1 : cur - 1)
          const picked = list[next]
          if (picked) {
            setActive(picked.id)
            const tabs = event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')
            tabs[next]?.focus()
          }
        }}
      >
        {(shells ?? []).map((row, index) => (
          <span key={row.id} className={`term-tab${row.id === active ? ' is-active' : ''}${row.running ? '' : ' is-exited'}`}>
            <button type="button" role="tab" aria-selected={row.id === active} tabIndex={row.id === active ? 0 : -1} onClick={() => setActive(row.id)} title={row.running ? 'Terminal' : 'Exited'}>
              <Icon name="terminal" size={12} /><span>{`Terminal ${index + 1}`}</span>
            </button>
            <button type="button" className="term-tab__close" aria-label={closing.has(row.id) ? `Closing terminal ${index + 1}` : `Close terminal ${index + 1}`} title="Close terminal" disabled={closing.has(row.id)} onClick={() => close(row.id)}>{closing.has(row.id) ? 'Closing…' : <Icon name="close" size={10} />}</button>
          </span>
        ))}
        <button type="button" className="term__new" aria-label="New terminal" title="New terminal" disabled={opening} onClick={() => void open()}><Icon name="plus" size={13} /></button>
        <span className="term__spacer" />
        {split
          ? <button type="button" className="term__tool" aria-label="Close split" title="Close split" onClick={() => setSplit(null)}><Icon name="close" size={12} /><span>Unsplit</span></button>
          : <>
            <button type="button" className="term__tool" aria-label="Split side by side" title="Split side by side" disabled={opening || !active} onClick={() => void open('row')}><Icon name="half" size={13} /></button>
            <button type="button" className="term__tool term__tool--stack" aria-label="Split top and bottom" title="Split top and bottom" disabled={opening || !active} onClick={() => void open('column')}><Icon name="half" size={13} /></button>
          </>}
        <button type="button" className="term__tool" aria-label="Clear terminal" title="Clear terminal" disabled={!active} onClick={() => setClears(value => value + 1)}><Icon name="trash" size={13} /></button>
      </div>
      {(shells ?? []).map((row, index) => closeErrors[row.id] && <div key={row.id} className="term__error" role="alert"><span>Could not close terminal {index + 1}: {closeErrors[row.id]}</span><button type="button" className="btn" disabled={closing.has(row.id)} onClick={() => close(row.id)}>Retry close</button></div>)}
      {error && <div className="term__error" role="alert"><span>{error}</span><button type="button" className="btn" onClick={() => { started.current = false; setAttempt(value => value + 1) }}>Try again</button></div>}
      {shells !== null && shells.length === 0 && !opening && !error && (
        <div className="term__empty"><Icon name="terminal" size={22} /><p>No terminal open.</p><button type="button" className="btn" onClick={() => void open()}>Open terminal</button></div>
      )}
      <div className="term__panes" data-split={paneSplit?.dir}>
        {(shells ?? []).map(row => (
          <XtermView key={row.id} snap={snap} terminalId={row.id} visible={row.id === active || row.id === paneSplit?.second} onExit={markExited}
            clears={row.id === focusedPane ? clears : 0} onFocusPane={() => setFocusedPane(row.id)} order={row.id === paneSplit?.second ? 2 : 1} />
        ))}
      </div>
    </div>
  )
}

function XtermView({ snap, terminalId, visible, onExit, clears = 0, onFocusPane, order = 1 }: { snap: Snapshot; terminalId: string; visible: boolean; onExit: (id: string) => void; clears?: number; onFocusPane?: () => void; order?: number }): ReactElement {
  const host = useRef<HTMLDivElement>(null)
  const term = useRef<XTerm | null>(null)
  const fit = useRef<FitAddon | null>(null)
  const [linkError, setLinkError] = useState<string | null>(null)
  const [pendingLink, setPendingLink] = useState<string | null>(null)
  const [openingLink, setOpeningLink] = useState(false)
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, { terminal_id: terminalId, ...params }), [snap.sessionKey, terminalId])

  useEffect(() => {
    const element = host.current
    if (!element) return
    const attachKey = `${snap.sessionKey}:${terminalId}`
    terminalAttachCounts.set(attachKey, (terminalAttachCounts.get(attachKey) ?? 0) + 1)
    let alive = true
    let disposeMounted: (() => void) | null = null
    setLinkError(null)
    setPendingLink(null)

    void loadXtermModules().then(({ Terminal, FitAddon: FitAddonCtor }) => {
      if (!alive) return
      const xterm = new Terminal({
        allowProposedApi: false,
        convertEol: false,
        cursorBlink: true,
        fontFamily: terminalFont(element),
        fontSize: 12.5,
        // Exactly 1: box-drawing and block glyphs (Claude Code's frame, vim
        // splits, htop bars) must touch the next row, or every border dashes.
        lineHeight: 1,
        letterSpacing: 0,
        scrollback: 5000,
        macOptionIsMeta: true,
        theme: terminalTheme(element),
        linkHandler: {
          allowNonHttpProtocols: false,
          activate: (_event, uri) => {
            setLinkError(null)
            const url = externalUrlOf(uri)
            if (!url || !/^https?:/i.test(url)) {
              if (alive) setLinkError('Only valid HTTP and HTTPS terminal links can be opened.')
              return
            }
            if (alive) setPendingLink(url)
          },
        },
      })
      const fitter = new FitAddonCtor()
      xterm.loadAddon(fitter)
      xterm.open(element)
      term.current = xterm
      fit.current = fitter
      let exited = false

      // Subscribe before attaching: an event that races the attach reply is
      // buffered and flushed after the replay, never lost and never duplicated
      // (the daemon subscribes and snapshots in one synchronous step).
      const pending: string[] = []
      let attached = false
      const unsubscribe = window.xerxes.onEvent(event => {
        if (event.type !== 'terminal_output' || event.payload.terminal_id !== terminalId) return
        const data = text(event.payload.data)
        if (!attached) { if (data) pending.push(data); return }
        if (data) xterm.write(data)
        if (event.payload.closed === true && !exited) {
          exited = true
          xterm.write('\r\n\x1b[2m[process exited]\x1b[0m\r\n')
          onExit(terminalId)
        }
      })
      // Fit before replaying: xterm starts at a 2-column minimum until its font
      // is measured, and history written at that width never re-wraps.
      const fitNow = (): boolean => {
        if (!element.offsetWidth || !element.offsetHeight) return false
        try { fitter.fit(); return xterm.cols > 2 } catch { return false }
      }
      const attach = async (): Promise<void> => {
        await document.fonts?.ready
        for (let tries = 0; tries < 20 && alive && !fitNow(); tries += 1) await new Promise(resolve => requestAnimationFrame(resolve))
        if (!alive) return
        void call('terminal.resize', { cols: xterm.cols, rows: xterm.rows }).catch(() => {})
        const result = await call('terminal.attach')
        if (!alive) return
        xterm.write(text(result.data))
        attached = true
        for (const chunk of pending.splice(0)) xterm.write(chunk)
        if (result.running === false) { exited = true; xterm.write('\r\n\x1b[2m[process exited]\x1b[0m\r\n'); onExit(terminalId) }
      }
      void attach().catch(failure => { if (alive) xterm.write(`\r\n\x1b[31m${failure instanceof Error ? failure.message : String(failure)}\x1b[0m\r\n`) })

      let branchTimer: ReturnType<typeof setTimeout> | undefined
      const input = xterm.onData(data => {
        if (exited) return
        void call('terminal.control', { action: 'write', chars: data }).catch(() => {})
        if (data.includes('\r') || data.includes('\n')) {
          clearTimeout(branchTimer)
          branchTimer = setTimeout(() => { if (alive) void store.refreshBranch() }, 500)
        }
      })

      let resizeTimer: ReturnType<typeof setTimeout> | undefined
      const syncSize = (): void => {
        if (!element.offsetWidth || !element.offsetHeight) return
        try { fitter.fit() } catch { return }
        clearTimeout(resizeTimer)
        resizeTimer = setTimeout(() => { if (!exited) void call('terminal.resize', { cols: xterm.cols, rows: xterm.rows }).catch(() => {}) }, 120)
      }
      const observer = new ResizeObserver(syncSize)
      observer.observe(element)
      requestAnimationFrame(syncSize)

      // Follow the app's light/dark switch.
      const themeWatch = new MutationObserver(() => {
        xterm.options.theme = terminalTheme(element)
        const font = terminalFont(element)
        if (xterm.options.fontFamily !== font) { xterm.options.fontFamily = font; fitter.fit() }
      })
      themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'data-palette', 'data-style', 'data-terminal-font'] })

      disposeMounted = () => {
        clearTimeout(resizeTimer)
        clearTimeout(branchTimer)
        observer.disconnect()
        themeWatch.disconnect()
        input.dispose()
        unsubscribe()
        xterm.dispose()
        term.current = null
        fit.current = null
      }
    }).catch(failure => {
      if (alive) setLinkError(failure instanceof Error ? failure.message : String(failure))
    })

    return () => {
      alive = false
      disposeMounted?.()
      disposeMounted = null
      const remainingMounts = Math.max(0, (terminalAttachCounts.get(attachKey) ?? 1) - 1)
      if (remainingMounts === 0) {
        terminalAttachCounts.delete(attachKey)
        void call('terminal.detach').catch(() => {})
      } else {
        terminalAttachCounts.set(attachKey, remainingMounts)
      }
    }
  }, [call, terminalId, onExit])

  // A hidden tab has no size; refit and focus when it becomes visible.
  useEffect(() => {
    if (!visible) return
    requestAnimationFrame(() => {
      try { fit.current?.fit() } catch { /* not laid out yet */ }
      term.current?.focus()
    })
  }, [visible])

  // Clear wipes this pane's scrollback (the shell's own state is untouched).
  useEffect(() => { if (clears > 0) term.current?.clear() }, [clears])

  // xterm opens in an unpadded host: the fit addon sizes rows from its
  // parent's box, and padding there made it propose a row that got clipped.
  return (
    <div className="term__view" hidden={!visible} style={{ order }} onClick={() => { onFocusPane?.(); term.current?.focus() }}>
      {linkError && <div className="term__error" role="alert"><span>{linkError}</span><button type="button" className="btn" onClick={event => { event.stopPropagation(); setLinkError(null) }}>Dismiss</button></div>}
      {pendingLink && (
        <ActionDialog
          title="Open terminal link"
          confirmLabel="Open in browser"
          busyLabel="Opening…"
          busy={openingLink}
          onCancel={() => { if (!openingLink) setPendingLink(null) }}
          onConfirm={() => {
            const target = pendingLink
            setOpeningLink(true)
            void openTerminalLink(target, () => true, window.xerxes)
              .then(error => {
                setPendingLink(null)
                if (error) setLinkError(error)
              })
              .finally(() => setOpeningLink(false))
          }}
        >
          <p>Open this link in your default browser?</p>
          <p className="studio-muted"><code>{pendingLink}</code></p>
          <p className="studio-muted">Only continue if you trust this destination.</p>
        </ActionDialog>
      )}
      <div className="term__host" ref={host} />
    </div>
  )
}
