# Integrations

Nimbus talks to the other tools on your desk. This document covers the first-party integrations and the REST API.

## Slack

The Slack integration lets you:

- Send any message or thread to a Nimbus workspace with the `/nimbus` slash command, which opens a capture modal so you can pick the destination workspace and add tags.
- Receive a notification in a Slack channel when a note tagged `#standup` is created or updated, configurable per workspace.
- Search your Nimbus workspace from inside Slack with `/nimbus search <query>`. Results link back into the Nimbus web app.

Install it from the workspace Settings > Integrations page. You will be asked to grant the standard `chat:write`, `commands`, and `users:read` scopes in Slack. The integration is available on all paid plans (Pro, Team, Enterprise).

## Notion import

The Notion import is the most-used migration path. It pulls the full page tree, preserving databases as Nimbus collections, toggle blocks as collapsible sections, and inline mentions as note links. Images and file attachments are downloaded and re-uploaded to Nimbus so you are not dependent on Notion continuing to host them.

To start an import: Settings > Import > Notion. You will be redirected to Notion to grant access to the pages you want to bring over. Typical import time is about 1 minute per 100 pages, plus extra time for attachment transfer.

Databases with formulas are imported with the computed values, not the formula itself. Linked databases are flattened.

## Google Drive

The Google Drive integration is read-only and two-way in a limited sense:

- You can **embed** a Google Doc, Sheet, or Slide in a Nimbus note. The embed renders live inside Nimbus and updates when the underlying Google file changes.
- You can **link** a Google Drive folder to a Nimbus workspace so that new files dropped in the folder show up in the Nimbus inbox as links (not copies).
- Nimbus does **not** write back to Google Drive.

The integration uses OAuth with the `drive.readonly` scope.

## Zapier

Nimbus is available as a Zapier app with triggers and actions:

- **Triggers:** new note, note tagged, note moved to workspace.
- **Actions:** create note, append to note, create task inside a note.

The Zapier integration goes through the public REST API under the hood, so its rate limits are the same as the API (see below).

## REST API

The REST API is documented at https://nimbus.app/docs/api. Authentication is by bearer token — create an API key from Settings > Developers > API Keys. Keys are scoped per workspace; a key cannot read or write notes in a workspace it was not minted for.

### Rate limits

- **Pro plan:** 100 requests per minute per API key.
- **Team plan:** 300 requests per minute per API key.
- **Enterprise plan:** 1,000 requests per minute per API key, with burst allowance of 2x for 10 seconds.

When you exceed the rate limit, the API returns HTTP 429 with a `Retry-After` header in seconds. The recommended behavior is to back off by at least 60 seconds and then retry with exponential backoff on subsequent failures.

### Pagination

All list endpoints are cursor-paginated. The response includes a `next_cursor` field; pass it as the `cursor` query parameter on the next request. Page size defaults to 50 and maxes out at 200.

### Webhooks

Workspace admins can register up to 5 webhook endpoints per workspace. Supported events: `note.created`, `note.updated`, `note.deleted`, `note.tagged`. Webhooks are signed with HMAC-SHA256; the signature is in the `X-Nimbus-Signature` header and you should verify it before trusting the payload.

Webhook delivery retries with exponential backoff for up to 24 hours if your endpoint returns a non-2xx status.

## Zapier vs REST API vs native — which should I use?

- Use a **native integration** (Slack, Notion, Drive) when one exists. It is always more reliable than gluing two systems together.
- Use **Zapier** for one-off, user-facing workflows. It is the fastest path for non-engineers.
- Use the **REST API** when you need control, reliability, or a custom data path. Everything the app can do, the API can do.
