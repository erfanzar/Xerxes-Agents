// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'
import { ApprovalStore } from '../security/approvals.js'
import { DaemonInteractionBoard } from './interactions.js'
import { xerxesHome } from './paths.js'

export interface ProductionInteractionBoardOptions {
  readonly environment?: NodeJS.ProcessEnv
  readonly onApprovalStoreError?: (error: unknown) => void
}

export const daemonApprovalsPath = (environment: NodeJS.ProcessEnv = process.env): string =>
  join(xerxesHome(environment), 'approvals.json')

export const createProductionInteractionBoard = (options: ProductionInteractionBoardOptions = {}): DaemonInteractionBoard =>
  new DaemonInteractionBoard({
    approvalStore: new ApprovalStore({ persistencePath: daemonApprovalsPath(options.environment ?? process.env) }),
    ...(options.onApprovalStoreError === undefined ? {} : { onApprovalStoreError: options.onApprovalStoreError }),
  })
