// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface DaemonTransportConnection { activeSessionKey: string; send(frame: object): void }
