// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ConnectorStage = 'preparing' | 'consent' | 'exchange' | 'discovery' | 'saving'

/** A provider's hosted Streamable HTTP service. Only the ID comes from the caller. */
export interface McpConnector {
  readonly id: string
  readonly name: string
  readonly provider: string
  readonly description: string
  readonly category: string
  readonly url: string
  readonly docs: string
  readonly auth: 'oauth' | 'key' | 'none'
  readonly aliases?: readonly string[]
  /** Additional trusted OAuth origins, never inferred from discovery or from the docs link. */
  readonly authOrigins?: readonly string[]
  readonly readonlyUrl?: string
  /** Keys default to the Authorization header with a trailing space after Bearer. */
  readonly keyHeader?: string
  readonly keyPrefix?: string
  readonly keyUrl?: string
  /** For OAuth services that cannot register Xerxes automatically: the user creates an app once and gives us its
   *  public client ID. The endpoints are fixed here, and the app must allow `http://localhost:<port>/callback`. */
  readonly app?: { readonly authorizeUrl: string; readonly tokenUrl: string; readonly port: number; readonly createUrl: string }
  readonly scopes?: readonly string[]
  readonly example?: string
}

// Slack's server has no automatic client registration and accepts only Marketplace or internal apps, so each
// user signs in through an app of their own. It is a public client (PKCE, no secret) and asks only to read and search.
const SLACK_PORT = 41_183
const SLACK_SCOPES = [
  'search:read.public', 'search:read.private', 'search:read.im', 'search:read.mpim', 'search:read.files', 'search:read.users',
  'channels:history', 'groups:history', 'im:history', 'mpim:history', 'channels:read', 'groups:read', 'im:read', 'mpim:read',
  'users:read', 'files:read', 'canvases:read',
]
const SLACK_APP = {
  display_information: { name: 'Xerxes', description: 'Lets Xerxes search and read Slack as you' },
  oauth_config: { redirect_urls: [`http://localhost:${SLACK_PORT}/callback`], scopes: { user: SLACK_SCOPES }, pkce_enabled: true },
  settings: { is_mcp_enabled: true, org_deploy_enabled: false, socket_mode_enabled: false, token_rotation_enabled: false },
}

// Featured first. Check each provider's setup guide and, for OAuth, the protected resource
// and issuer metadata (public client registration and S256) before adding a service.
export const MCP_CONNECTORS: readonly McpConnector[] = [
  {
    id: 'linear', name: 'Linear', provider: 'Linear', category: 'Productivity',
    description: 'Track issues, review cycles and spot blockers across projects',
    aliases: ['tickets', 'sprints', 'roadmap'], example: 'Which issues are blocking my current cycle?',
    auth: 'oauth', url: 'https://mcp.linear.app/mcp', readonlyUrl: 'https://mcp.linear.app/mcp/readonly', scopes: ['read', 'write'],
    docs: 'https://linear.app/docs/mcp',
  },
  {
    id: 'notion', name: 'Notion', provider: 'Notion', category: 'Productivity',
    description: 'Search your workspace, edit pages and organize databases',
    aliases: ['wiki', 'notes'], example: 'Find the latest launch plan and summarize the open questions.',
    auth: 'oauth', url: 'https://mcp.notion.com/mcp', scopes: ['default'],
    docs: 'https://developers.notion.com/guides/mcp/get-started-with-mcp',
  },
  {
    id: 'slack', name: 'Slack', provider: 'Slack', category: 'Communication',
    description: 'Search messages, catch up on channels and read shared files',
    aliases: ['chat', 'messages', 'DMs'], example: 'What did the team decide about the launch this week?',
    auth: 'oauth', url: 'https://mcp.slack.com/mcp', authOrigins: ['https://slack.com'], scopes: SLACK_SCOPES,
    app: {
      authorizeUrl: 'https://slack.com/oauth/v2_user/authorize', tokenUrl: 'https://slack.com/api/oauth.v2.user.access', port: SLACK_PORT,
      createUrl: `https://api.slack.com/apps?new_app=1&manifest_json=${encodeURIComponent(JSON.stringify(SLACK_APP))}`,
    },
    docs: 'https://docs.slack.dev/ai/slack-mcp-server/',
  },
  {
    id: 'github', name: 'GitHub', provider: 'GitHub', category: 'Development',
    description: 'Explore repositories, review pull requests and triage issues',
    aliases: ['git', 'PRs', 'Actions'], example: 'Which open pull requests are waiting for my review?',
    auth: 'key', url: 'https://api.githubcopilot.com/mcp/', readonlyUrl: 'https://api.githubcopilot.com/mcp/readonly',
    keyUrl: 'https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens',
    docs: 'https://github.com/github/github-mcp-server',
  },
  {
    id: 'atlassian', name: 'Atlassian', provider: 'Atlassian', category: 'Productivity',
    description: 'Find Jira issues and the Confluence pages behind them',
    aliases: ['Jira', 'Confluence', 'Rovo'], example: 'Match the release checklist in Confluence to open Jira tickets.',
    auth: 'oauth', url: 'https://mcp.atlassian.com/v2/mcp', authOrigins: ['https://auth.atlassian.com'],
    scopes: ['read:me', 'read:account', 'offline_access', 'read:jira:agent-interface', 'search:jira:agent-interface',
      'read:confluence:agent-interface', 'search:confluence:agent-interface'],
    docs: 'https://support.atlassian.com/atlassian-ai-gateway/docs/get-started-with-the-atlassian-remote-mcp-server/',
  },
  {
    id: 'sentry', name: 'Sentry', provider: 'Sentry', category: 'Development',
    description: 'Investigate errors, trace regressions and see who was affected',
    aliases: ['crashes', 'monitoring'], example: 'Which errors first appeared in the latest release?',
    auth: 'oauth', url: 'https://mcp.sentry.dev/mcp', docs: 'https://mcp.sentry.dev/',
  },
  {
    id: 'deepwiki', name: 'DeepWiki', provider: 'Cognition', category: 'Development',
    description: 'Ask how a public GitHub repository works, from architecture to code',
    aliases: ['open source', 'Devin'], example: 'How does the React repository organize its rendering code?',
    auth: 'none', url: 'https://mcp.deepwiki.com/mcp', docs: 'https://docs.devin.ai/work-with-devin/deepwiki-mcp',
  },
  {
    id: 'context7', name: 'Context7', provider: 'Upstash', category: 'Documentation',
    description: 'Look up current library APIs and version-specific code examples',
    aliases: ['SDKs', 'packages'], example: 'Show me how to stream a response with the latest Hono API.',
    auth: 'oauth', url: 'https://mcp.context7.com/mcp', authOrigins: ['https://clerk.context7.com'],
    docs: 'https://context7.com/docs/installation',
  },
  {
    id: 'stripe', name: 'Stripe', provider: 'Stripe', category: 'Business',
    description: 'Look up payments, reconcile invoices and check subscriptions',
    aliases: ['billing', 'checkout'], example: 'Summarize unpaid invoices by currency.',
    auth: 'oauth', url: 'https://mcp.stripe.com', authOrigins: ['https://access.stripe.com'], scopes: ['mcp'],
    docs: 'https://docs.stripe.com/mcp',
  },
  {
    id: 'supabase', name: 'Supabase', provider: 'Supabase', category: 'Data',
    description: 'Inspect Postgres tables, query logs and review migrations',
    aliases: ['SQL', 'database', 'Edge Functions'], example: 'Which tables are missing row-level security policies?',
    // The issuer advertises secret-based token exchange only. Use a personal access token.
    auth: 'key', url: 'https://mcp.supabase.com/mcp', readonlyUrl: 'https://mcp.supabase.com/mcp?read_only=true',
    docs: 'https://supabase.com/docs/guides/ai-tools/mcp',
  },
  {
    id: 'cloudflare', name: 'Cloudflare', provider: 'Cloudflare', category: 'Infrastructure',
    description: 'Explore your accounts and look up Cloudflare API operations',
    aliases: ['Workers', 'DNS', 'R2', 'CDN'], example: 'What API calls would I need to list my Workers?',
    auth: 'oauth', url: 'https://mcp.cloudflare.com/mcp', scopes: ['user:read', 'account:read'],
    docs: 'https://developers.cloudflare.com/agents/model-context-protocol/cloudflare/servers-for-cloudflare/',
  },
  {
    id: 'neon', name: 'Neon', provider: 'Neon', category: 'Data',
    description: 'Explore Postgres branches, inspect schemas and explain SQL queries',
    aliases: ['database', 'PostgreSQL'], example: 'Compare the schemas of my development and main branches.',
    auth: 'oauth', url: 'https://mcp.neon.tech/mcp', scopes: ['read'], docs: 'https://neon.com/docs/ai/neon-mcp-server',
  },
  {
    id: 'clickup', name: 'ClickUp', provider: 'ClickUp', category: 'Productivity',
    description: 'Organize tasks, search docs and catch up on team conversations',
    example: 'Group overdue tasks by assignee and priority.',
    auth: 'oauth', url: 'https://mcp.clickup.com/mcp',
    docs: 'https://developer.clickup.com/docs/connect-an-ai-assistant-to-clickups-mcp-server',
  },
  {
    id: 'monday', name: 'monday.com', provider: 'monday.com', category: 'Productivity',
    description: 'Review boards, update items and track project milestones',
    example: 'Which milestones on the launch board are at risk?',
    auth: 'oauth', url: 'https://mcp.monday.com/mcp', authOrigins: ['https://auth.monday.com'],
    docs: 'https://developer.monday.com/api-reference/docs/mondaycom-mcp',
  },
  {
    id: 'shortcut', name: 'Shortcut', provider: 'Shortcut', category: 'Productivity',
    description: 'Review stories and follow progress across epics and iterations',
    aliases: ['Clubhouse'], example: 'Summarize the unfinished stories in this iteration.',
    auth: 'oauth', url: 'https://mcp.shortcut.com/mcp', authOrigins: ['https://api.app.shortcut.com'], scopes: ['read'],
    docs: 'https://mcp.shortcut.com/',
  },
  {
    id: 'intercom', name: 'Intercom', provider: 'Intercom', category: 'Communication',
    description: 'Search support conversations, contacts and help center articles',
    aliases: ['customer support', 'Fin'], example: 'What are the most common questions about refunds this week?',
    auth: 'oauth', url: 'https://mcp.intercom.com/mcp', scopes: ['mcp'],
    docs: 'https://developers.intercom.com/docs/guides/mcp',
  },
  {
    id: 'webflow', name: 'Webflow', provider: 'Webflow', category: 'Design',
    description: 'Build pages, adjust styles and maintain CMS collections',
    example: 'Find pages with missing meta descriptions.',
    auth: 'oauth', url: 'https://mcp.webflow.com/mcp', docs: 'https://developers.webflow.com/mcp/reference/overview',
  },
  {
    id: 'sanity', name: 'Sanity', provider: 'Sanity', category: 'Design',
    description: 'Query structured content and edit documents in your CMS',
    aliases: ['GROQ'], example: 'List draft articles that are missing a cover image.',
    auth: 'oauth', url: 'https://mcp.sanity.io', docs: 'https://www.sanity.io/docs/ai/mcp-server',
  },
  {
    id: 'exa', name: 'Exa', provider: 'Exa', category: 'Research',
    description: 'Search the web and read relevant pages within free usage limits',
    example: 'Find three recent case studies on reducing page load time.',
    auth: 'none', url: 'https://mcp.exa.ai/mcp', docs: 'https://exa.ai/docs/get-started/exa-mcp',
  },
  {
    id: 'firecrawl', name: 'Firecrawl', provider: 'Firecrawl', category: 'Research',
    description: 'Search and turn web pages into clean text within daily limits',
    aliases: ['scrape', 'parse', 'Markdown'], example: 'Extract the main headings from the Bun homepage.',
    auth: 'none', url: 'https://mcp.firecrawl.dev/v2/mcp', docs: 'https://docs.firecrawl.dev/mcp-server/keyless',
  },
  {
    id: 'tavily', name: 'Tavily', provider: 'Tavily', category: 'Research',
    description: 'Research a topic, map a site and extract sources from the web',
    aliases: ['search', 'crawl'], example: 'Compare recent browser performance benchmarks and cite the sources.',
    auth: 'oauth', url: 'https://mcp.tavily.com/mcp', docs: 'https://docs.tavily.com/documentation/mcp',
  },
  {
    id: 'apify', name: 'Apify', provider: 'Apify', category: 'Research',
    description: 'Find web automation tools and collect data with Apify Actors',
    aliases: ['scraping'], example: 'Find Actors that extract product details from public pages.',
    auth: 'oauth', url: 'https://mcp.apify.com', authOrigins: ['https://console-backend.apify.com', 'https://console.apify.com'],
    docs: 'https://docs.apify.com/mcp',
  },
  {
    id: 'huggingface', name: 'Hugging Face', provider: 'Hugging Face', category: 'Research',
    description: 'Discover public models, datasets and papers on the Hub',
    aliases: ['HF', 'machine learning', 'Spaces'], example: 'Compare small language models with permissive licenses.',
    auth: 'none', url: 'https://huggingface.co/mcp', docs: 'https://github.com/huggingface/hf-mcp-server',
  },
  {
    id: 'posthog', name: 'PostHog', provider: 'PostHog', category: 'Analytics',
    description: 'Explore product usage, review experiments and inspect feature flags',
    aliases: ['HogQL', 'funnels'], example: 'How did activation change after the latest rollout?',
    auth: 'oauth', url: 'https://mcp.posthog.com/mcp', authOrigins: ['https://oauth.posthog.com'],
    scopes: ['group.product_analytics:read', 'group.feature_flags:read'], docs: 'https://posthog.com/docs/model-context-protocol',
  },
  {
    id: 'amplitude', name: 'Amplitude', provider: 'Amplitude', category: 'Analytics',
    description: 'Read charts and compare how different groups use your product',
    aliases: ['retention', 'events'], example: 'Compare weekly retention for new and returning customers.',
    auth: 'oauth', url: 'https://mcp.amplitude.com/mcp', scopes: ['all:read'],
    docs: 'https://amplitude.com/docs/amplitude-ai/amplitude-mcp',
  },
  {
    id: 'mixpanel', name: 'Mixpanel', provider: 'Mixpanel', category: 'Analytics',
    description: 'Analyze funnels, retention and customer journeys',
    aliases: ['events', 'cohorts'], example: 'Where do new users drop out of onboarding?',
    auth: 'oauth', url: 'https://mcp.mixpanel.com/mcp', authOrigins: ['https://auth.mixpanel.com', 'https://mixpanel.com'],
    docs: 'https://docs.mixpanel.com/docs/mcp',
  },
  {
    id: 'prisma', name: 'Prisma', provider: 'Prisma', category: 'Data',
    description: 'Manage Prisma Postgres databases, deployments and object storage',
    example: 'Which databases belong to each of my projects?',
    auth: 'oauth', url: 'https://mcp.prisma.io/mcp', authOrigins: ['https://auth.prisma.io'],
    docs: 'https://www.prisma.io/docs/ai/tools/mcp-server',
  },
  {
    id: 'expo', name: 'Expo', provider: 'Expo', category: 'Development',
    description: 'Look up React Native guides and check EAS builds',
    aliases: ['mobile', 'iOS', 'Android'], example: 'Compare the last two Android builds for my app.',
    auth: 'oauth', url: 'https://mcp.expo.dev/mcp', scopes: ['mcp:access'], docs: 'https://docs.expo.dev/mcp/',
  },
  {
    id: 'buildkite', name: 'Buildkite', provider: 'Buildkite', category: 'Development',
    description: 'Check pipelines and trace failed builds back to their logs',
    aliases: ['CI', 'CD'], example: 'Which jobs failed in the latest build and why?',
    auth: 'oauth', url: 'https://mcp.buildkite.com/mcp', readonlyUrl: 'https://mcp.buildkite.com/mcp/readonly',
    scopes: ['read'], docs: 'https://buildkite.com/docs/apis/mcp-server',
  },
  {
    id: 'datadog', name: 'Datadog', provider: 'Datadog', category: 'Infrastructure',
    description: 'Correlate service metrics, logs and traces on Datadog US1',
    aliases: ['APM', 'observability'], example: 'What changed when request latency spiked?',
    auth: 'oauth', url: 'https://mcp.datadoghq.com/v1/mcp', authOrigins: ['https://app.datadoghq.com'], scopes: ['mcp_all'],
    docs: 'https://docs.datadoghq.com/mcp_server/',
  },
  {
    id: 'betterstack', name: 'Better Stack', provider: 'Better Stack', category: 'Infrastructure',
    description: 'Check uptime, review incidents and search service logs',
    aliases: ['on-call', 'monitoring'], example: 'Which monitors reported downtime in the last day?',
    auth: 'oauth', url: 'https://mcp.betterstack.com', authOrigins: ['https://betterstack.com'], scopes: ['read'],
    docs: 'https://betterstack.com/docs/mcp/',
  },
  {
    id: 'netlify', name: 'Netlify', provider: 'Netlify', category: 'Infrastructure',
    description: 'Inspect sites and check the status of recent deploys',
    example: 'Summarize the most recent failed deploy for each site.',
    auth: 'oauth', url: 'https://mcp.netlify.com/mcp', scopes: ['read', 'offline_access'],
    docs: 'https://docs.netlify.com/build/build-with-ai/agent-setup-guides/agent-setup-overview/#mcp-server-support',
  },
  {
    id: 'railway', name: 'Railway', provider: 'Railway', category: 'Infrastructure',
    description: 'Explore services, check deployments and diagnose build errors',
    example: 'Which services failed to deploy this week?',
    auth: 'oauth', url: 'https://mcp.railway.com', authOrigins: ['https://backboard.railway.com'], scopes: ['workspace:member'],
    docs: 'https://docs.railway.com/ai/mcp-server',
  },
  {
    id: 'render', name: 'Render', provider: 'Render', category: 'Infrastructure',
    description: 'Review cloud services, inspect deploys and search logs',
    example: 'List my web services and their latest deployments.',
    auth: 'key', url: 'https://mcp.render.com/mcp', keyUrl: 'https://render.com/docs/api', docs: 'https://render.com/docs/mcp-server',
  },
  {
    id: 'openai-docs', name: 'OpenAI Docs', provider: 'OpenAI', category: 'Documentation',
    description: 'Search official API guides, SDK examples and Codex references',
    aliases: ['ChatGPT', 'Responses API'], example: 'Show me how to stream tool calls with the Responses API.',
    auth: 'none', url: 'https://developers.openai.com/mcp', docs: 'https://developers.openai.com/learn/docs-mcp',
  },
  {
    id: 'microsoft-learn', name: 'Microsoft Learn', provider: 'Microsoft', category: 'Documentation',
    description: 'Find Microsoft product guides, API references and code samples',
    aliases: ['Azure', '.NET', 'PowerShell'], example: 'Find an Azure Functions example with a queue trigger.',
    auth: 'none', url: 'https://learn.microsoft.com/api/mcp', docs: 'https://learn.microsoft.com/en-us/training/support/mcp',
  },
  {
    id: 'aws-knowledge', name: 'AWS Knowledge', provider: 'Amazon Web Services', category: 'Documentation',
    description: 'Find AWS service guides and compare regional availability',
    aliases: ['Lambda', 'S3', 'EC2'], example: 'How does S3 lifecycle expiration work with versioning enabled?',
    auth: 'none', url: 'https://knowledge-mcp.global.api.aws', docs: 'https://awslabs.github.io/mcp/servers/aws-knowledge-mcp-server',
  },
  {
    id: 'ref', name: 'Ref', provider: 'Ref', category: 'Documentation',
    description: 'Search technical documentation and pull in relevant excerpts',
    example: 'Look up the options for retrying a failed request in TanStack Query.',
    auth: 'key', url: 'https://api.ref.tools/mcp', keyHeader: 'x-ref-api-key', keyPrefix: '',
    keyUrl: 'https://ref.tools/keys', docs: 'https://docs.ref.tools/context/install/index',
  },
  {
    id: 'langchain', name: 'LangChain Docs', provider: 'LangChain', category: 'Documentation',
    description: 'Find guides for building agents and workflows with LangGraph',
    aliases: ['LangSmith'], example: 'How do I resume a LangGraph workflow after a human review?',
    auth: 'none', url: 'https://docs.langchain.com/mcp', docs: 'https://docs.langchain.com/use-these-docs',
  },
  {
    id: 'astro', name: 'Astro Docs', provider: 'Astro', category: 'Documentation',
    description: 'Look up content collections, islands and rendering options',
    example: 'When should I use a server island instead of a client island?',
    auth: 'none', url: 'https://mcp.docs.astro.build/mcp', docs: 'https://docs.astro.build/en/guides/build-with-ai/',
  },
  {
    id: 'svelte', name: 'Svelte', provider: 'Svelte', category: 'Documentation',
    description: 'Find Svelte and SvelteKit patterns and check component code',
    aliases: ['runes'], example: 'Show me how to migrate a reactive declaration to Svelte 5.',
    auth: 'none', url: 'https://mcp.svelte.dev/mcp', docs: 'https://svelte.dev/docs/ai/remote-setup',
  },
  {
    id: 'nuxt', name: 'Nuxt', provider: 'Nuxt', category: 'Documentation',
    description: 'Browse modules, diagnose errors and plan framework upgrades',
    aliases: ['Vue'], example: 'What changed in data fetching between Nuxt 3 and Nuxt 4?',
    auth: 'none', url: 'https://nuxt.com/mcp', docs: 'https://nuxt.com/docs/4.x/guide/ai/mcp',
  },
]

/** A public identifier, not a secret. Slack's are two numbers, e.g. 1234567890.1234567890123. */
export const CLIENT_ID = /^\d{5,24}\.\d{5,24}$/

export function mcpConnector(id: string): McpConnector | undefined {
  return MCP_CONNECTORS.find(connector => connector.id === id)
}
