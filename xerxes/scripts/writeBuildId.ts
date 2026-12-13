// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Stamps the compiled runtime with the source-tree fingerprint for daemon compatibility checks. */

import { join } from 'node:path'

import { DIST_DIR, PACKAGE_DIR, requireDaemonBuildId } from './buildCommon.js'

const buildId = await requireDaemonBuildId(PACKAGE_DIR, { label: 'runtime build' })
await Bun.write(join(DIST_DIR, 'build-id'), `${buildId}\n`)
console.log(`runtime build id ${buildId}`)
