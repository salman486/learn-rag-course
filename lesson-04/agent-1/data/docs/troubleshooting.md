# Troubleshooting

This document covers the errors our support team sees most often. Each entry includes the symptom, the likely cause, and the fix you can try before filing a ticket.

## Sync Failed — error NMB-4012

**Symptom:** a red banner at the top of the app that reads "Sync Failed (NMB-4012)" and a yellow dot next to notes that have not uploaded.

**Cause:** NMB-4012 is raised when the local sync client has an authentication token that the server considers stale. It usually happens after a password change, a long period offline (more than 14 days), or a revoked session from the Security settings page.

**Fix:**

1. Open Settings > Account.
2. Click "Sign out of all devices."
3. Sign back in.

The sync client refreshes the token on sign-in and the banner clears within 30 seconds. If NMB-4012 persists after sign-in, open a support ticket from the help menu; we will need your account email and the timestamp from the banner.

## Workspace not loading — error NMB-2301

**Symptom:** the workspace sidebar shows the workspace name but clicking it produces a spinner that never resolves, eventually turning into "Workspace not loading (NMB-2301)."

**Cause:** NMB-2301 is a client-side cache corruption error. It is almost always caused by an interrupted sync (closing the laptop lid mid-download is a common trigger) that left the local IndexedDB in an inconsistent state.

**Fix on the web app:**

1. Open the browser developer tools (F12 or Cmd+Option+I).
2. Go to Application > Storage > IndexedDB.
3. Delete the `nimbus-workspace-<id>` database for the affected workspace.
4. Reload the page.

**Fix on the desktop app:**

1. Quit the app entirely.
2. Delete the file `~/Library/Application Support/Nimbus/cache/<workspace-id>.db` (macOS) or the equivalent AppData path on Windows.
3. Relaunch.

The workspace re-downloads from the server on next launch.

## Rate limit hit — HTTP 429

**Symptom:** API calls start returning HTTP 429 with a body like `{"error": "rate_limit_exceeded", "retry_after_seconds": 58}`.

**Cause:** your API key has exceeded the per-minute rate limit for its plan. Pro: 100 req/min. Team: 300 req/min. Enterprise: 1,000 req/min with a 2x burst.

**Fix:** back off for at least 60 seconds, then retry with exponential backoff (e.g., 60s, then 120s, then 240s) up to a reasonable ceiling. If you are consistently hitting the limit, consider batching requests or upgrading the plan. The 429 response always includes a `Retry-After` header — honor it.

## Export stuck in "Preparing"

**Symptom:** you triggered an export from Settings > Export and the UI shows "Preparing your export" for more than an hour.

**Cause:** workspace exports larger than 10,000 notes, or workspaces with many large attachments, can take a long time to package. Occasionally a background job is killed and silently retried, which resets the progress indicator.

**Fix:** if the UI has been stuck for more than 90 minutes, refresh the page. If the "Preparing" state returns and persists for another hour, retrigger the export. Each retrigger supersedes the previous attempt. Support can force-start a fresh job if three consecutive retriggers fail.

## Ask Nimbus returns "I don't know"

**Symptom:** you asked a question and Ask Nimbus responded with "I don't know" or a similar refusal, even though you are sure the answer is in your notes.

**Cause:** the retrieval step did not find a relevant passage. The most common reasons are:

1. **Your notes do not actually contain the exact fact you are asking about.** Check by running a keyword search first (`Cmd+K`).
2. **Your question is too broad or too vague.** Try adding a proper noun, a date, or a project name.
3. **The relevant note was created in the last 60 seconds.** The index refreshes roughly every 30 seconds; wait a minute and try again.

## Desktop app won't open — crashes on launch

**Symptom:** the app icon bounces or flashes and then quits without showing a window.

**Cause:** almost always a corrupt preferences file after an interrupted update.

**Fix (macOS):** run `rm ~/Library/Preferences/com.nimbus.desktop.plist` in Terminal, then relaunch. You will be asked to sign in again.

**Fix (Windows):** delete `%APPDATA%\Nimbus\preferences.json` and relaunch.

## Still stuck?

Open a ticket from the Help menu. Include the timestamp of the error, the error code if you saw one (NMB-XXXX), and whether the issue is on web, desktop, or mobile. Response times are listed in Pricing & Plans.
