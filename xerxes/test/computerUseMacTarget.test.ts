// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { MacOSComputerUsePort } from '../src/tools/computerUse/macosPort.js'
import { ComputerUseSession } from '../src/tools/computerUse/backend.js'

interface Node { pid: number; AXRole: string; AXTitle?: string; AXChildren?: Node[]; AXWindows?: Node[] }
const button: Node = { pid: 7, AXRole: 'AXButton', AXTitle: 'Save' }
const windowNode: Node = { pid: 7, AXRole: 'AXWindow', AXTitle: 'private', AXChildren: [button] }
const app = { activationPolicy: 0, localizedName: 'Notes', bundleIdentifier: 'com.example.notes', processIdentifier: 7 }
const array = (rows: readonly unknown[]) => ({ count: rows.length, objectAtIndex: (i: number) => rows[i] })

// Exercise the actual static script with an in-memory ObjC bridge, never osascript.
function fake(apps = [app], windows = [windowNode]) {
  const calls: string[][] = [], reads: string[] = []
  const bridge = Object.assign((s: string) => s, {
    NSWorkspace: { sharedWorkspace: { runningApplications: array(apps) } },
    AXIsProcessTrusted: () => true,
    AXUIElementCreateApplication: (pid: number) => ({ pid, AXWindows: windows }),
    AXUIElementGetPid(node: Node, out: number[]) { out[0] = node.pid; return 0 },
    AXUIElementCopyAttributeValue(node: Node, key: keyof Node, out: unknown[]) {
      reads.push(`${node.pid}:${node.AXRole}:${key}`); out[0] = node[key]; return out[0] === undefined ? -1 : 0
    },
    AXUIElementCopyAttributeValues(node: Node, key: 'AXWindows' | 'AXChildren', start: number, count: number, out: unknown[]) {
      out[0] = array((node[key] ?? []).slice(start, start + count)); return 0
    },
  })
  const port = new MacOSComputerUsePort({ platform: 'darwin', fileExists: () => true, runner: async argv => {
    calls.push([...argv])
    const run = new Function('$', 'ObjC', 'Ref', 'argv', `${argv[4]}\nreturn run(argv)`)
    const stdout: string = run(bridge, { import() {}, unwrap: (s: string) => s }, () => [], argv.slice(5))
    return { code: 0, stderr: '', stdout }
  } })
  return { port, calls, reads }
}

test('named AX through the shared session accepts a verified bundle and reports the real app name', async () => {
  const session = new ComputerUseSession({ port: fake().port })
  expect((await session.capture({ mode: 'ax', app: 'COM.EXAMPLE.NOTES' })).app).toBe('Notes')
})

test('named AX reads only control labels in one process/window; no focus, pixels or subsequent global input', async () => {
  const { port, calls, reads } = fake([app], [{ ...windowNode, AXChildren: [button, { ...button, pid: 9 },
    { ...button, AXRole: 'AXSecureTextField', AXChildren: [button] }, { ...button, AXRole: 'AXStaticText' }] }])
  const result = await port.capture({ app: 'COM.EXAMPLE.NOTES', mode: 'ax' })
  expect(result.elements).toEqual([{ index: 1, role: 'AXButton', label: 'Save' }])
  expect(result.pngB64).toBeUndefined(); expect(result.warning).toContain('read-only')
  expect(reads.filter(r => r.endsWith('AXTitle'))).toEqual(['7:AXButton:AXTitle'])
  expect(reads.some(r => r.startsWith('9:') || r.endsWith('AXValue'))).toBe(false)
  expect((await port.key({ key: 'Enter', captureAfter: true })).ok).toBe(false)
  expect(calls).toHaveLength(1); expect(calls[0]?.[0]).toBe('/usr/bin/osascript')
  expect(calls[0]?.[4]).not.toMatch(/activateWithOptions|CGEventPost|COM.EXAMPLE.NOTES/)
})

test('Discord bundle alias reports the actual localized name for blocked-app checks', async () => {
  const discord = { ...app, localizedName: 'Discord', bundleIdentifier: 'com.hnc.Discord' }
  const { port } = fake([discord])
  for (const name of ['Discord', 'com.hnc.Discord']) {
    expect((await port.capture({ app: name, mode: 'ax' })).app).toBe('Discord')
  }
  await expect(fake([]).port.capture({ app: 'Discord', mode: 'ax' })).rejects.toThrow(/Requested Discord, found no matching running app.*no input sent/)
})

test('missing or ambiguous exact process/window never falls back to another target', async () => {
  for (const [fixture, reason] of [[fake([]), /running app/i], [fake([app, app]), /ambiguous/i],
    [fake([app], []), /window/i], [fake([app], [windowNode, windowNode]), /ambiguous/i]] as const) {
    await expect(fixture.port.capture({ app: 'Notes', mode: 'ax' })).rejects.toThrow(reason)
    expect(fixture.calls).toHaveLength(1)
  }
  await expect(fake().port.capture({ app: 'Not', mode: 'ax' })).rejects.toThrow(/running app/i)
})

test('bounded traversal and output, no raw runner errors', async () => {
  const long = { ...button, AXTitle: 'Save\n' + 'word '.repeat(100) }
  const { port } = fake([app], [{ ...windowNode, AXChildren: Array(2000).fill(long) }])
  const rows = (await port.capture({ app: 'Notes', mode: 'ax' })).elements ?? []
  expect(rows.length).toBeGreaterThan(0); expect(rows.length).toBeLessThanOrEqual(100)
  expect(rows[0]?.label?.length).toBeLessThanOrEqual(100); expect(rows[0]?.label).not.toContain('\n')
  const broken = new MacOSComputerUsePort({ runner: async () => ({ code: 1, stdout: '', stderr: 'private document' }) })
  await expect(broken.capture({ app: 'Notes', mode: 'ax' })).rejects.toThrow(/Accessibility/)
})

test('sensitive control titles are omitted and cancelled observations never spawn', async () => {
  const { port, calls } = fake([app], [{ ...windowNode, AXChildren: [button, { ...button, AXTitle: 'Password 123456' }] }])
  const request = { app: 'Notes', mode: 'ax' } as const
  expect((await port.capture(request)).elements).toEqual([{ index: 1, role: 'AXButton', label: 'Save' }])
  await expect(port.capture(request, AbortSignal.abort())).rejects.toThrow()
  expect(calls).toHaveLength(1)
})
