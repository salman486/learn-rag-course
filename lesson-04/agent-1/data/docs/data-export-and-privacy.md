# Data Export & Privacy

Your notes are yours. This document covers how to export them, where they live, and how deletion works.

## Exporting your data

You can export a full copy of a workspace at any time from Settings > Export. Two formats are supported:

- **Markdown + attachments (zip).** One folder per workspace, one `.md` file per note. Attachments land in an `_attachments/` subfolder inside the zip. Note links are rewritten as relative file paths so the export is portable to any tool that reads markdown.
- **JSON.** A single `.json` file per workspace containing the full note graph, including block-level structure, timestamps, author IDs, and metadata. Useful if you are migrating to a custom tool or want to re-import into Nimbus later.

Both formats include all versions within your plan's version-history window. Free plan exports contain only the current version of each note.

The export is assembled in the background and emailed to you as a signed download link valid for 7 days. Typical export time is under 10 minutes for workspaces with fewer than 10,000 notes; larger workspaces may take up to an hour.

## Data residency

Where your notes are stored depends on your plan:

- **Free, Pro, Team:** data is stored in the United States (AWS us-east-1 and us-west-2).
- **Enterprise:** choose between United States or European Union at signup. EU data lives in AWS eu-west-1 (Ireland) and never leaves the region except when you explicitly share a note with a user whose account is in the other region.

Backups are stored in the same region as the primary data. Cross-region replication is only used for disaster recovery within the chosen region (for example, us-east-1 primary replicated to us-west-2 warm standby).

## GDPR

Nimbus acts as a data processor under GDPR, with the customer acting as the data controller. A signed Data Processing Agreement (DPA) is available on Team and Enterprise plans — contact privacy@nimbus.app to request one.

You have the following rights under GDPR regardless of plan:

- **Right of access:** request a copy of all personal data we hold about you.
- **Right to rectification:** correct inaccurate personal data.
- **Right to erasure:** delete your account and all associated personal data.
- **Right to data portability:** export your data in a machine-readable format (see above).
- **Right to object:** object to processing for specific purposes.

Requests can be filed at https://nimbus.app/privacy-requests and are acknowledged within 72 hours.

## Account deletion and the 30-day SLA

Deleting an account has three stages:

1. **Soft delete (immediate).** The account is disabled, the user is signed out everywhere, and all notes become inaccessible through the app and API.
2. **Purge queued (within 24 hours).** The account and its notes are scheduled for permanent deletion. During this window a deletion can be reversed by contacting support.
3. **Hard delete (within 30 days).** All primary data is permanently removed from our production database and object storage. Backup snapshots older than 30 days are naturally aged out and the deleted data disappears with them.

Our contractual deletion service-level agreement is 30 days from the day you file the deletion request. Enterprise customers can negotiate a shorter SLA in their contract — most choose 7 days.

## Sub-processors

Nimbus uses a short list of sub-processors:

- AWS (hosting, object storage, backups).
- Stripe (billing).
- A third-party LLM provider with zero-retention agreement, used only for Ask Nimbus requests.
- A transactional email provider for password reset and export-ready notifications.

The current list is published at https://nimbus.app/sub-processors and customers are notified by email at least 30 days before a new sub-processor is added.

## Encryption

Data is encrypted in transit with TLS 1.2+ and at rest with AES-256. Customer-managed keys (CMK / BYOK) are available on the Enterprise plan through AWS KMS.
