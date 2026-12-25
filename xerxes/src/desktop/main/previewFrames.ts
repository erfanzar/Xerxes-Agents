// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Chromium's built-in PDF viewer, the extension it always ships under this id. */
const PDF_VIEWER = 'chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/'

/** Where a frame inside the window may go: the app's own offline previews, and the PDF viewer that draws one of them. */
export const isPreviewFrameUrl = (url: string): boolean => /^(?:blob:|about:(?:blank|srcdoc)$)/i.test(url) || url.startsWith(PDF_VIEWER)
