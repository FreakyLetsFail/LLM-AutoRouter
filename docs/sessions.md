# Conversation memory

Omit the session ID for stateless calls. To ask a follow-up, reuse the same random, opaque ID and send only the next user message. Use a new ID for a new conversation. Keep IDs private and do not embed personal data. A shared client credential does not distinguish individual users.

The store remembers the last selected tier and a bounded text history. A successful chat turn can include both the question and its answer. A routing-only turn has no generated answer. Use different IDs for routing experiments and live chats.

- A single user message extends the stored conversation. Repeating a question intentionally creates another turn.
- Leading system or developer instructions replace the previous leading instructions when supplied. Send required instructions on every request.
- A supplied multi-turn transcript takes precedence, so clients can manage or edit history without duplicating it. Prior tier information is reused only when the previous user question matches.
- The newest complete exchanges that fit are kept. Older turns drop out first. If even the latest exchange exceeds the limit, its text is discarded and the tier can still inform a follow-up. The store never truncates the caller's current input. Separate API and model limits still apply.
- Only a successful commit followed by a clean exit updates the session. A second turn or deletion for an active session raises `SessionBusy`. Wait for the first response to finish before sending the next turn. Unrelated sessions can run concurrently.

## Configuration

| Environment variable | Default | Behavior |
| --- | ---: | --- |
| `SESSION_TTL_SECONDS` | 1800 | Lifetime since the last successful commit. |
| `SESSION_MAX_COUNT` | 1024 | Maximum saved sessions and concurrent session slots. The oldest inactive session is evicted first. |
| `SESSION_MAX_MESSAGES` | 32 | Number of retained messages including system instructions and answers. |
| `SESSION_MAX_CHARS` | 32768 | Total Unicode characters in retained message content. This is independent of model tokenization. |
| `SESSION_DB` | unset | In-memory SQLite by default. Set an absolute local file path to retain conversations across restarts. |

Use positive integer limits. Expired records are removed on startup and during the next session operation. No periodic background cleanup runs while idle.

## Server deployment

Run one router worker per store. Memory mode is process-local and clears on restart. For persistence, mount a private writable directory and set `SESSION_DB=/data/sessions.sqlite`. A second process opening the same database fails at startup. Use a local disk with SQLite file locking. Durable commits are synchronous and can add disk latency. For multiple independent replicas, use sticky routing with separate stores or have clients supply their own complete transcripts without session IDs.

Session identifiers are hashed for storage. Message bodies, including system instructions, are stored in plaintext. Restrict directory and backup access, use encrypted storage when necessary, and run in memory if retention is undesirable. TTL and deletion do not erase external copies such as backups.

## Python example

```python
from autorouter.sessions import SessionStore

store = SessionStore.from_env()
try:
    with store.context("demo", [{"role": "user", "content": "Explain DNS."}]) as turn:
        turn.commit("chatgpt5.6", "DNS maps domain names to records.")
    with store.context("demo", [{"role": "user", "content": "Auf Deutsch?"}]) as turn:
        assert len(turn.messages) == 3
        assert turn.previous_tier == "chatgpt5.6"
    store.delete("demo")
finally:
    store.close()
```
