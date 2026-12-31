// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { bundleMainPids } from '../scripts/desktopProcesses.js'

const DEV = '/repo/xerxes/dist/Xerxes Agents.app', INSTALLED = '/Applications/Xerxes Agents.app'
const helper = (bundle: string): string => `${bundle}/Contents/Frameworks/Xerxes Agents Helper.app/Contents/MacOS/Xerxes Agents Helper --type=gpu-process`

test('the launcher finds a running app that renamed its own process', () => {
  expect(bundleMainPids([' 100     1 Xerxes Agents', ` 101   100 ${helper(DEV)}`, ` 102   100 ${helper(DEV)}`].join('\n'), DEV)).toEqual([100])
})

test('the launcher finds an app that has not set its title yet', () => {
  expect(bundleMainPids(` 100     1 ${DEV}/Contents/MacOS/Xerxes Agents`, DEV)).toEqual([100])
})

test('the launcher leaves the installed app, orphaned helpers and unrelated parents alone', () => {
  const listing = ['   1     0 /sbin/launchd', ' 200     1 Xerxes Agents', ` 201   200 ${helper(INSTALLED)}`, ` 300     1 ${helper(DEV)}`, ' 400     1 zsh', ` 401   400 ${helper(DEV)}`].join('\n')
  expect(bundleMainPids(listing, DEV)).toEqual([])
})
