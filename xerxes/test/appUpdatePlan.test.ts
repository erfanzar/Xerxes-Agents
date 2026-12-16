// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { bundleOfExecutable, compareVersions, planUpdate, plistString } from '../src/update/appUpdate.js'
import { CANDIDATE, INSTALLED, STAGING, fakeProbe, locations, pair } from './support/appUpdateFakes.js'

const codes = (p: { blockers: readonly { code: string }[] }) => p.blockers.map(b => b.code).sort()

describe('planUpdate', () => {
  test('ready plan binds both digests into one revision and describes impact, trust and rollback', async () => {
    const plan = await planUpdate(locations(), fakeProbe(pair()), () => 1)
    expect(plan.status).toBe('ready')
    expect(plan.blockers).toEqual([])
    expect(plan.revision).toMatch(/^appupd:[a-f0-9]{40}$/)
    expect(plan.installed?.path).toBe(INSTALLED)
    expect(plan.candidate?.path).toBe(CANDIDATE)
    expect(plan.trust).toMatchObject({ sameIdentity: true, signatureValid: true, gatekeeper: 'accepted', quarantined: false })
    expect(plan.impact[0]).toContain('0.10.5')
    expect(plan.rollback).toContain('rollback')
    // Any byte change in either bundle changes the revision.
    const drift = await planUpdate(locations(), fakeProbe(pair({}, { cli: 'new-cli-tampered' })))
    expect(drift.revision).toBeDefined()
    expect(drift.revision).not.toBe(plan.revision)
    const drift2 = await planUpdate(locations(), fakeProbe(pair({ helper: 'other' })))
    expect(drift2.revision).not.toBe(plan.revision)
  })

  test('Gatekeeper-untrusted local signer is surfaced honestly and blocks without a revision', async () => {
    const plan = await planUpdate(locations(), fakeProbe(pair({ gatekeeper: false }, { gatekeeper: false })))
    expect(plan.status).toBe('blocked')
    expect(plan.revision).toBeUndefined()
    expect(codes(plan)).toEqual(['gatekeeper_untrusted'])
    expect(plan.blockers[0]!.message).toContain('will not bypass Gatekeeper')
    expect(plan.trust).toMatchObject({ gatekeeper: 'rejected', installedGatekeeper: 'rejected', signer: 'Xerxes Agents Local Signing' })
  })

  test('quarantine, identity, signature, downgrade, same build and missing helper all fail closed', async () => {
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { quarantined: true }))))).toEqual(['quarantined'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { designated: 'identifier "dev.xerxes.agents" and anchor apple' }))))).toEqual(['identity_mismatch'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { valid: false }))))).toEqual(['signature_invalid'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { version: '0.10.3' }))))).toEqual(['downgrade'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { buildId: '561c7d4612e23e8d' }))))).toEqual(['same_build'])
    const noHelper = pair(); delete noHelper.get(CANDIDATE)!.helper
    expect(codes(await planUpdate(locations(), fakeProbe(noHelper)))).toEqual(['helper_missing'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair({}, { identifier: 'com.evil.app' }))))).toEqual(['not_xerxes'])
  })

  test('location, capacity and writability checks fail closed', async () => {
    expect(codes(await planUpdate(locations({ platform: 'linux' }), fakeProbe(pair())))).toEqual(['not_macos'])
    expect(codes(await planUpdate(locations({ runningApp: undefined }), fakeProbe(pair())))).toEqual(['not_packaged'])
    expect(codes(await planUpdate(locations({ runningApp: '/tmp/Xerxes Agents.app' }), fakeProbe(pair())))).toEqual(['unapproved_location'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair(), { free: 100 * 1024 * 1024 })))).toEqual(['insufficient_space'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair(), { writable: false })))).toEqual(['not_writable'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair(), { symlinks: new Set([CANDIDATE]) })))).toEqual(['unapproved_location'])
    expect(codes(await planUpdate(locations(), fakeProbe(pair(), { extraStaged: ['build-2'] })))).toEqual(['multiple_candidates'])
    expect(codes(await planUpdate(locations({ stagingRoot: STAGING + '/../x' }), fakeProbe(pair())))).toEqual(['unapproved_location'])
    expect(codes(await planUpdate(locations(), fakeProbe(new Map([[INSTALLED, pair().get(INSTALLED)!]]))))).toEqual(['no_candidate'])
  })

  test('helpers', () => {
    expect(bundleOfExecutable('/Applications/Xerxes Agents.app/Contents/Resources/bun')).toBe(INSTALLED)
    expect(bundleOfExecutable('/usr/local/bin/bun')).toBeUndefined()
    expect(compareVersions('0.10.5', '0.10.4')).toBe(1)
    expect(compareVersions('0.9.9', '0.10.0')).toBe(-1)
    expect(plistString('<?xml version="1.0"?><key>A.B</key><string>x</string>', 'A.B')).toBe('x')
    expect(plistString('bplist00...', 'A')).toBeUndefined()
  })
})
