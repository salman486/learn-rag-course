# Loomstack — Frequently Asked Questions

Welcome to Loomstack support. This document is the canonical answer source for
common product, billing, and account questions. If you can't find an answer
here, contact us at support@loomstack.example (response times listed at the
bottom of this page).

Last updated: April 2026.

---

## Accounts

### How do I create a Loomstack account?

Visit app.loomstack.example/signup and enter your work email. We'll send a
six-digit verification code that expires in fifteen minutes. After verifying,
you'll be prompted to choose a workspace name and invite teammates. Personal
Gmail and Outlook addresses are accepted, but workspaces created with a
domain-matched work email automatically join your company's workspace if one
already exists. See also: "How do I join an existing workspace?".

### How do I join an existing workspace?

If your company already uses Loomstack, your domain is recognized at signup
and you're offered a "Join existing workspace" button. If your admin has
turned off auto-join, ask them to send you an invite from
Settings -> Members -> Invite. Invites are valid for 14 days.

### How do I log in if I forgot my password?

Click "Forgot password" on the login screen. We'll email a reset link to the
address on file. The link is valid for one hour. If you don't see the email,
check spam, then your "Promotions" tab if you use Gmail. If it still hasn't
arrived after ten minutes, your account may be using SSO (see below) and a
password reset doesn't apply.

### How do I reset my password?

Same as above — request a reset link from the login screen. If you're already
signed in and want to rotate your password, go to Settings -> Security ->
Change password. New passwords must be at least 12 characters and cannot
match any of your previous five passwords.

### Can I use single sign-on (SSO)?

Yes, on the Team and Enterprise plans. We support SAML 2.0 (Okta, Azure AD,
Google Workspace) and OIDC. SSO is configured by your workspace admin in
Settings -> Authentication. Once SSO is enforced, password login is disabled
for all members of the workspace and password reset emails will not be sent.

### How do I change my email address?

Go to Settings -> Profile -> Email. Enter the new address and we'll send a
confirmation link to it; the change takes effect when you click the link. Your
old address remains valid for login until the new one is confirmed. If your
workspace uses SSO, the email is managed by your identity provider and cannot
be changed inside Loomstack.

---

## Billing and plans

### What plans do you offer?

Three tiers:

- **Free** — up to 3 members, 500 documents, community support.
- **Team** — $14/user/month billed annually, unlimited documents, SSO,
  priority email support, API access at 60 requests/minute.
- **Enterprise** — custom pricing, includes SCIM, audit log export, regional
  data residency, dedicated CSM, 99.9% uptime SLA, API at 600 requests/minute.

A full feature comparison lives at loomstack.example/pricing.

### How do I upgrade my plan?

Workspace admins can upgrade from Settings -> Billing -> Change plan. Upgrades
take effect immediately and you're charged a prorated amount for the remainder
of the current billing cycle. Card payments and ACH are supported on Team;
Enterprise can also pay by invoice with NET-30 terms.

### How do I downgrade my plan?

Settings -> Billing -> Change plan -> Downgrade. Downgrades take effect at the
end of the current billing cycle so you don't lose paid time. If your usage
exceeds the lower tier's limits at that point, the workspace switches to
read-only until you remove members or documents to come back under the limit.

### What is the refund policy?

Annual subscriptions are refundable on a prorated basis within the first 30
days of the initial purchase. After 30 days, annual subscriptions are
non-refundable, but unused time can be applied as a credit toward a future
plan change. Monthly subscriptions are non-refundable but can be cancelled
at any time and you'll keep access through the end of the paid month.

### Can I get a refund after 30 days?

Generally no — see the refund policy above — but if there was a service
outage that materially affected your use, contact support@loomstack.example
with the date range and we'll review on a case-by-case basis. SLA credits
for Enterprise customers are issued automatically per the terms in your
contract.

### How do I cancel my subscription?

Settings -> Billing -> Cancel subscription. Your subscription stays active
until the end of the paid period; after that, the workspace drops to the Free
tier and any usage above Free limits goes read-only. Cancelling a subscription
does **not** delete your account or your data — see "How do I cancel my
account?" for the deletion path.

### How do I cancel my account?

This is different from cancelling your paid subscription. Account cancellation
permanently deletes your user, removes you from all workspaces, and erases
your personal data per the data retention policy. To cancel your account, go
to Settings -> Profile -> Delete account. You'll be asked to confirm by
re-entering your password and typing the word DELETE. Workspace admins cannot
delete their account while they are the sole admin — promote another admin
first or delete the workspace entirely.

### Why was my card declined?

Most declines are issuer-side and resolve when you contact your bank. Common
reasons: international transactions blocked, monthly limit reached, expired
card, or fraud filters flagging a new SaaS charge. We retry failed charges
three times over five days; if all retries fail, the workspace is moved to a
grace-period state for seven additional days before downgrading.

### Do you offer non-profit or education discounts?

Yes — 50% off Team and Enterprise for verified non-profits and accredited
educational institutions. Apply at loomstack.example/discounts with proof of
status. Approval takes 3-5 business days.

### Where do I find my invoices?

Settings -> Billing -> Invoices. Past invoices are available as PDF for the
trailing 24 months. For older invoices, contact billing@loomstack.example and
include your workspace ID.

---

## Features

### What is Loomstack?

Loomstack is a structured-knowledge workspace for engineering teams: a hybrid
of a wiki, a code-aware search index, and a lightweight ticket tracker.
Documents are written in markdown, automatically linked to referenced code
symbols, and surfaced via semantic search.

### Can I search inside my documents?

Yes — full-text and semantic search both run by default. Hit Cmd+K (Ctrl+K
on Windows / Linux) anywhere in the app to open the search palette. Filters
let you narrow by author, tag, date range, or workspace. Search results
highlight matched terms and show a 200-character snippet around the match.

### How do exports work?

You can export individual documents, folders, or your entire workspace.
Document and folder exports happen instantly as a zip of markdown files;
workspace exports are queued and emailed to you when ready (typically under
ten minutes for workspaces under 10,000 documents). Exports include attached
files and preserve the original folder structure.

### Do you have an API?

Yes. The REST API is documented at api.loomstack.example/docs and covers
documents, folders, members, search, and webhooks. Authentication is via
personal access tokens (Settings -> Developers -> Tokens) or workspace
service accounts on Enterprise. Rate limits depend on plan: Team is 60
requests/minute, Enterprise is 600 requests/minute. There is also a
Python SDK and a TypeScript SDK published to PyPI and npm respectively.

### What integrations do you support?

First-party integrations for Slack, Linear, GitHub, GitLab, Jira, Notion
(import only), Google Drive, Confluence (import only), Zapier, and a generic
webhook endpoint. Slack integration includes preview unfurling and search
from inside Slack via the `/loom` slash command. GitHub integration links
documents to repositories and surfaces them in PR descriptions when relevant
files change.

### Can I embed Loomstack documents elsewhere?

Public documents (workspace setting) can be embedded via iframe with a
shareable URL. For internal-only documents, the recommended pattern is the
public read-only API plus a thin proxy in your own service.

---

## Troubleshooting

### My documents aren't syncing

First, check the sync indicator in the bottom-right corner of the editor.
A green dot means synced, yellow means in-flight, red means an error. If
you see red, hover for the error message. The most common causes are:

- Network interruption — Loomstack will retry automatically; you don't need
  to do anything unless the error persists for more than two minutes.
- Conflicting edits from another tab — the sync engine resolves these
  client-side. If you see "conflict" in the indicator, refresh the tab to
  pick up the merged version.
- Unsupported character encoding in a pasted block — strip and re-paste.

If sync is still failing after a refresh, sign out and sign back in. If that
doesn't help, contact support with a screenshot of the indicator and the
document URL.

### Why is my data missing?

Loomstack maintains thirty days of soft-delete history for documents and
folders. Go to Settings -> Trash to restore. If a document was hard-deleted
(workspace owners can do this) or it's been more than thirty days, the data
is unrecoverable from the user-facing UI but may exist in encrypted backups
for an additional sixty days; contact support and we will check.

### The app is timing out on large documents

Documents larger than 1MB of markdown source can be slow on the web client.
Workarounds:

- Split the document into smaller pages and link them.
- Disable "rich preview" in editor settings to skip in-line image rendering.
- Use the desktop client (faster local rendering) — download from
  loomstack.example/download.

If timeouts happen on documents under 1MB, that's a bug; please report with
the document URL and your browser/version.

### Search isn't returning recent edits

Semantic search updates in near-real time but can lag by up to five minutes
on workspaces over 50,000 documents. Full-text search updates immediately.
If you need a freshly-edited document and it's not appearing, switch to the
"Recently edited" view (Cmd+K then `>recent`) which queries the live
document store directly.

### I'm getting "rate limit exceeded" from the API

Each API token has a per-minute budget tied to your plan (60 on Team, 600 on
Enterprise). Token usage is reported in the `X-RateLimit-*` response headers.
If you regularly hit the ceiling, batch list endpoints with `page_size=100`
(the max) and use webhooks instead of polling where possible.

---

## Privacy and data

### Where is my data stored?

By default, all customer data is stored in our US-East region (AWS us-east-1).
Enterprise customers can choose EU (Frankfurt) or APAC (Sydney) at workspace
creation; data residency cannot be migrated across regions after the fact
without a paid migration engagement. Backups are stored in the same region.

### Are you GDPR compliant?

Yes. Our DPA is published at loomstack.example/legal/dpa and is countersigned
by default for all paying customers. EU-region workspaces process all data
within the EU and use Standard Contractual Clauses for any sub-processor
transfer outside the EEA.

### How do I export all of my personal data?

Settings -> Privacy -> Export my data. We generate a JSON export of every
document you authored, every comment you posted, and your account metadata.
The export is emailed to your address on file within 24 hours (usually under
an hour). This satisfies the GDPR portability requirement.

### How do I delete all of my personal data?

Use Settings -> Profile -> Delete account (see "How do I cancel my account?"
above). Account deletion removes your user, your authored content if you are
the sole author, and your personal metadata. Documents you co-authored remain
but are reattributed to "Former member". Deletion completes within 72 hours
and is irreversible after that window.

### Do you train AI models on my data?

No. Customer content is never used to train shared models. Our embedding and
LLM features run inference only — model weights are never updated from your
data. We use third-party model providers (Anthropic, OpenAI, Jina) under
zero-retention agreements; their terms with us prohibit using your inputs
or outputs for training.

### Who can see my documents?

Document visibility is controlled by folder permissions, which inherit by
default. Workspace owners and admins can view all documents in the workspace
for billing, audit, and recovery reasons; this is logged and visible in the
Enterprise audit log. External shares require explicit per-document toggles
and respect link expiration when set.

---

## Support and SLAs

### How do I contact support?

Email support@loomstack.example, or use the in-app chat (bottom-right corner)
on Team and Enterprise plans. For account or billing issues, you can also
email billing@loomstack.example directly. Please include your workspace ID
and the URL of the affected document or page when relevant — it cuts our
response time roughly in half.

### What are your support hours?

Free plan: community support via the forum at community.loomstack.example,
no guaranteed response time. Team plan: email support, weekdays 09:00-18:00
US Eastern, typical first response within four business hours. Enterprise
plan: 24x7 email and chat support with a contractual response time defined
in your SLA (typically one hour for Sev-1 incidents).

### Do you have a status page?

Yes — status.loomstack.example. Subscribe to incident updates by email, SMS,
or RSS. We post acknowledgements for any incident affecting more than 1% of
users within fifteen minutes of detection and follow up with a public
post-mortem for any Sev-1 outage within five business days.

### What's your uptime SLA?

99.9% monthly uptime for Enterprise (per-region), measured against the
public status page. Service credits are issued automatically for any month
that falls below the SLA threshold; they appear on the next invoice. Team
and Free plans do not carry an SLA but historically run at the same uptime.

### How do I report a security issue?

Email security@loomstack.example or use our HackerOne program at
hackerone.com/loomstack. We acknowledge reports within one business day and
follow standard 90-day coordinated disclosure timelines. Please do not test
against another customer's workspace; we'll set up a sandbox for you.

### Can I escalate a stuck ticket?

If a Team or Enterprise support ticket has been open for more than two
business days without a substantive response, reply to the existing thread
with the word ESCALATE in the first line. This routes the ticket to a duty
manager and re-prioritizes it within the queue. Repeated escalation without
new information will not move the ticket faster; please add detail (logs,
screenshots, repro steps) when you escalate.

### Do you offer phone support?

Phone support is available on Enterprise plans only and is reserved for
Sev-1 incidents (production down, data loss, or security). The phone number
is provisioned during onboarding and printed in your contract. For Team
plans, in-app chat during business hours is the fastest synchronous channel.

### What languages does support speak?

Our support team operates in English 24x7 on Enterprise and 09:00-18:00 US
Eastern on Team. Best-effort coverage in French, German, Spanish, and
Japanese is available during the relevant local business hours; ask in your
opening message and we'll route to a language-matched agent if one is on
shift.

---

## Migration and onboarding

### Can I import from Notion or Confluence?

Yes — both are supported as one-time imports. Go to
Settings -> Import -> Notion (or Confluence). Notion imports require a
read-only integration token and preserve page hierarchy, inline databases
(as markdown tables), and most rich blocks. Confluence imports use the
Confluence Cloud REST API and an API token from your Atlassian account.
Imports of more than 5,000 pages run as a background job and email you on
completion.

### How long does an Enterprise migration typically take?

For workspaces under 50,000 documents and standard integrations, two to
four weeks from kickoff to cutover. The bulk of that time is content
review, permissions mapping, and integration setup; the actual data
transfer is usually under a day. Larger or more customized migrations are
scoped during the sales conversation and have a dedicated migration
engineer attached.

### Do you offer onboarding training?

Yes. Team plans get access to a self-serve onboarding course at
learn.loomstack.example. Enterprise plans additionally get two live
sessions with a customer success manager — one for admins, one for end
users — and ongoing quarterly check-ins.

---

If something here is wrong, out of date, or unclear, please tell us — that
itself counts as a support request and we'd rather hear from you than have
you guess. Thanks for using Loomstack.
