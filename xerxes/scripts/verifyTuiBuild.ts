// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PACKAGE_DIR, resolveTuiOutput } from './buildCommon.js'

const output = resolveTuiOutput(PACKAGE_DIR)
const bundle = Bun.file(output)
if (!(await bundle.exists())) throw new Error(`missing ${output}; run bun run build first`)

const body = await bundle.text()
const checks: ReadonlyArray<readonly [boolean, string]> = [
  [body.length > 0, 'dist/ui/entry.js is empty'],
  [!body.startsWith('#!'), 'dist/ui/entry.js must not retain the source shebang'],
  [body.includes('createRequire as __cr'), 'dist/ui/entry.js is missing the CommonJS require bridge'],
  [body.includes('@opentui/core'), 'dist/ui/entry.js is not the OpenTUI build'],
  [body.includes('Many agents, one terminal.'), 'dist/ui/entry.js is not the current Xerxes UI build'],
  [body.includes('Ask anything, or / for commands'), 'dist/ui/entry.js is missing the OpenTUI composer'],
]
for (const [ok, message] of checks) if (!ok) throw new Error(message)
console.log(`verified ${bundle.name} (${body.length} bytes)`)
