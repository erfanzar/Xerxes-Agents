// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import '../lib/forceTruecolor.js'
import { writeSync } from 'node:fs'
import { INLINE_MODE, MOUSE_TRACKING, TERMUX_TUI_MODE } from '../config/env.js'
import { $uiSessionId, $uiTheme, getUiState, patchUiState } from '../app/uiStore.js'
import { GatewayClient } from '../gatewayClient.js'
import { setEarlyInputText, startEarlyInputCapture } from '../lib/earlyInput.js'
import { formatExitHint } from '../lib/exitHint.js'
import { setupGracefulExit } from '../lib/gracefulExit.js'
import { formatBytes, type HeapDumpResult, performHeapDump } from '../lib/memory.js'
import { type MemorySnapshot, startMemoryMonitor } from '../lib/memoryMonitor.js'
import { recordParentLifecycle } from '../lib/parentLog.js'
import { resetTerminalModes } from '../lib/terminalModes.js'
import { $appearance, loadAppearance } from '../app/appearance.js'
import { clearActiveRenderer, destroyActiveRenderer, getActiveRenderer, installRendererRecovery, setActiveRenderer } from './rendererSingleton.js'

if (!process.stdin.isTTY) { console.log('xerxes-tui: no TTY'); process.exit(0) }

const earlyInput = startEarlyInputCapture({
  onInterrupt: () => {
    try { process.stdin.setRawMode?.(false) } catch { /* watchdog restores termios */ }
    resetTerminalModes()
    process.exit(130)
  }
})
resetTerminalModes()

let exitHintWritten = false
let lastKnownSessionId: null | string = null
$uiSessionId.subscribe(sid => { if (sid) lastKnownSessionId = sid })

process.on('exit', () => {
  destroyActiveRenderer()
  if (exitHintWritten || !process.stdout.isTTY) return
  exitHintWritten = true
  try { writeSync(1, `\n${formatExitHint({ sessionId: getUiState().sid ?? lastKnownSessionId })}\n`) } catch { /* tty gone */ }
})

process.stdout.write(TERMUX_TUI_MODE ? '\n' : '\x1b[2J\x1b[H\x1b[3J')

const env = process.env
const gw = new GatewayClient({
  externalSocketPath: env.XERXES_REMOTE_SOCKET,
  externalStatusPath: env.XERXES_REMOTE_STATUS_FILE,
  ...(env.XERXES_REMOTE_SOCKET && env.XERXES_TUI_RESUME && env.XERXES_TUI_PREPARED_SESSION_KEY
    ? { preparedSession: { id: env.XERXES_TUI_RESUME, key: env.XERXES_TUI_PREPARED_SESSION_KEY } }
    : {}),
  projectDir: env.XERXES_PROJECT_DIR || env.XERXES_CWD
})

const dumpNotice = (snap: MemorySnapshot, dump: HeapDumpResult | null) =>
  `xerxes-tui: ${snap.level} memory (${formatBytes(snap.heapUsed)}) — auto heap dump → ${dump?.heapPath ?? dump?.diagPath ?? '(failed)'}\n`
const notifyMemoryDiagnostic = (message: string) => {
  try { getActiveRenderer()?.triggerNotification(message.trim(), 'Xerxes memory') } catch { /* persisted in log */ }
}

setupGracefulExit({
  cleanups: [() => { destroyActiveRenderer(); return gw.kill('graceful-exit-cleanup') }],
  onError: (scope, err) => {
    const message = err instanceof Error ? `${err.name}: ${err.message}\n${err.stack ?? ''}` : String(err)
    recordParentLifecycle(`${scope}: ${message.split('\n')[0]?.slice(0, 400) ?? ''}`)
    process.stderr.write(`xerxes-tui lifecycle ${scope}: ${message.slice(0, 2000)}\n`)
    destroyActiveRenderer()
  },
  onSignal: signal => {
    recordParentLifecycle(`graceful-exit received signal=${signal} → killing gateway`)
    destroyActiveRenderer()
    process.stderr.write(`xerxes-tui lifecycle: received ${signal}\n`)
  }
})

const stopMemoryMonitor = startMemoryMonitor({
  onCritical: (snap, dump) => {
    const stats = `heap=${formatBytes(snap.heapUsed)} rss=${formatBytes(snap.rss)}`
    recordParentLifecycle(`memory-critical process.exit(137) ${stats} dump=${dump?.heapPath ?? 'failed'}`)
    destroyActiveRenderer()
    process.stderr.write(`xerxes-tui lifecycle: memory critical exit ${stats}\n${dumpNotice(snap, dump)}xerxes-tui: exiting to avoid OOM; restart to recover\n`)
    process.exit(137)
  },
  onHigh: (snap, dump) => { const msg = dumpNotice(snap, dump); recordParentLifecycle(msg.trim()); notifyMemoryDiagnostic(msg) },
  onWarn: snap => {
    recordParentLifecycle(`memory-warning fast heap growth heap=${formatBytes(snap.heapUsed)} rss=${formatBytes(snap.rss)}`)
    notifyMemoryDiagnostic(`Xerxes heap is climbing fast (${formatBytes(snap.heapUsed)}); a large tool output or long session may be straining memory.`)
  }
})

if (env.XERXES_HEAPDUMP_ON_START === '1') void performHeapDump('manual')
process.on('beforeExit', () => { stopMemoryMonitor(); destroyActiveRenderer() })

setEarlyInputText(earlyInput.stop())

// Sequential: @opentui/react module-init depends on @opentui/core evaluation order.
const { createCliRenderer } = await import('@opentui/core')
const { createRoot } = await import('@opentui/react')
const { AppOpenTui } = await import('./app.js')

process.removeAllListeners('warning')
process.on('warning', warning => recordParentLifecycle(`warning ${warning.name}: ${warning.message}`))

try { $appearance.set(await loadAppearance()) } catch {
  patchUiState({ notice: { level: 'warn', text: 'Could not read local appearance preference. Using Transparent; check permissions on your Xerxes home.' } })
}

const renderer = await createCliRenderer({
  backgroundColor: $uiTheme.get().color.statusBg,
  exitOnCtrlC: false,
  exitSignals: [],
  useMouse: MOUSE_TRACKING !== 'off',
  screenMode: INLINE_MODE ? 'main-screen' : 'alternate-screen',
  useKittyKeyboard: { alternateKeys: true, disambiguate: true }
})

renderer.root.overflow = 'hidden'
for (const target of [renderer, renderer.keyInput, renderer._internalKeyInput]) target.setMaxListeners(64)

setActiveRenderer(renderer)
const stopAppearance = $uiTheme.listen(theme => renderer.setBackgroundColor(theme.color.statusBg))
const stopRendererRecovery = installRendererRecovery(renderer)
renderer.once('destroy', () => { stopAppearance(); stopRendererRecovery(); clearActiveRenderer(renderer) })

createRoot(renderer).render(<AppOpenTui gw={gw} />)
