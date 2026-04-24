# AI Search (Ask Nimbus)

Ask Nimbus is the feature that lets you ask natural-language questions across your own notes and get back an answer with citations. Press `Cmd+J` (or `Ctrl+J` on Windows/Linux) anywhere in the app to open it.

## How it works, in one paragraph

When you ask a question, Nimbus finds the most relevant passages from your notes using a combination of semantic vector search and keyword matching. The top passages are passed to a language model along with your question. The model writes an answer that stays grounded in those passages and marks each claim with a citation like `[1]` or `[2]`. Clicking a citation jumps you directly to the source note.

## What makes Ask Nimbus different from regular search

Regular search (`Cmd+K`) is a keyword lookup — it finds notes that literally contain the words you typed. Ask Nimbus is a question-answering layer on top: it reads the relevant notes for you and returns a synthesized answer.

You should use `Cmd+K` when you remember a specific phrase and just want to re-open that note. Use `Cmd+J` when you want an answer to a question and you do not care which note it comes from.

## Citations

Every sentence in an Ask Nimbus answer is backed by at least one citation. Citations appear as small numbered badges inside the answer, and a Sources panel on the right lists the corresponding note titles, with the passage that was used highlighted. You can click any citation to open the note at that exact location.

If the answer spans multiple notes, you will see multiple citation numbers in the same sentence, for example: "The quarterly goal was raised from 12k to 15k MRR [1][3]."

## What it does not do

- **It does not search across workspaces.** Each workspace has its own index. To ask across workspaces, you would need to run the question in each one separately.
- **It does not read attachments.** PDFs, images, and audio files are indexed for filename search only. OCR on PDFs is on the roadmap for 2026.
- **It does not write to your notes.** Ask Nimbus is a read-only feature. It will never modify, create, or delete a note based on your question.
- **It does not have memory of previous questions.** Each question is independent. There is no follow-up conversation yet — that feature is planned.
- **It does not answer from general world knowledge.** If the answer is not in your notes, it will tell you so rather than making something up. This is intentional.

## Supported languages

Ask Nimbus works in English, Spanish, French, German, Portuguese, Italian, Dutch, Japanese, Korean, and simplified Chinese. Other languages will often work but are not officially supported. You can ask a question in one language about notes written in another — for example, ask in Spanish about notes written in English — and the model will translate as needed.

## Daily limits

- Free plan: 30 questions per day per workspace.
- Pro, Team, Enterprise: no daily cap, but fair-use guardrails apply (see Integrations doc for REST-API rate limits if you are calling Ask Nimbus programmatically).

## Privacy

Your notes are never used to train external models. Ask Nimbus runs on a third-party inference provider with a zero-retention agreement: your question and the retrieved passages are sent over TLS, the model generates a response, and the provider is contractually required to discard the payload after the response is returned. No logging of note content. See Data Export & Privacy for the full policy.

## Tips for better answers

- **Be specific about the scope.** "What did I decide about pricing last quarter?" works better than "What about pricing?"
- **Use proper nouns.** Names, projects, and dates anchor the retrieval step.
- **If an answer is wrong, open the cited note.** Ninety percent of the time, the wrong answer traces to a wrong source chunk, not the model — and you can fix it by editing the note.
