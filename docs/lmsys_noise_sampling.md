# LMSYS Short Noise Sampling

We construct real-world short conversational noise from LMSYS-Chat-1M using objective filters only:

- `language == "English"`;
- exclude redacted conversations by default;
- message-level OpenAI moderation is not flagged;
- role is `assistant` or `user`;
- 3 to 12 whitespace-delimited words;
- remove empty strings, URLs, code-like snippets, mostly non-ASCII text, and punctuation-only artifacts;
- case-insensitive deduplication within each category;
- fixed-seed reservoir sampling with `seed=42`;
- sample 1,000 strings per category.

Output categories:

- `lmsys_assistant_short_random`
- `lmsys_user_short_random`

Regenerate:

```bash
LMSYS_DATA_DIR=/path/to/LMSYS-CHAT-1M/data bash scripts/build_lmsys_short_noise.sh
```
