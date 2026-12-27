// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Which app a file on this Mac opens in, shared by the card that names the app and the button that opens it. */

import { extname } from 'node:path'

export const OPENS_WITH_JXA = `ObjC.import('AppKit')
function run(argv) { var app = $.NSWorkspace.sharedWorkspace.URLForApplicationToOpenURL($.NSURL.fileURLWithPath(argv[0])); return app.isNil() ? '' : ObjC.unwrap(app.lastPathComponent) }`

const NOTES = new Set(['.md', '.markdown', '.txt']), PROGRAMMING = /^(?:Xcode|Script Editor|Terminal)/i
export const isNote = (path: string): boolean => NOTES.has(extname(path).toLowerCase())
export const appName = (printed: string): string => printed.trim().replace(/\.app$/i, '').replace(/^Microsoft /, '').slice(0, 40)
/** Xcode claims plain text on every Mac it is installed on. Nobody wants it for their notes. */
export const readerOf = (path: string, app: string): string => (isNote(path) && PROGRAMMING.test(app) ? 'TextEdit' : app)
