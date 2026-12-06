# Chat data

Realistic Romanised-Nepali chat words and messages with standard Devanagari, generated with
Google Gemini and used to train v3/v4 (see [FINDINGS.md](../FINDINGS.md)).

- `words_*.txt`: one word or phrase per line, `देवनागरी | spelling1, spelling2, ...`
  (particles, verbs, pronouns, slang, questions, feelings, English loanwords, daily life, youth phrases).
- `sents_*.txt`: one message per line, `roman as typed ||| देवनागरी`, grouped by theme
  (friends, family, romance, comments, ambiguity, code-mixing, gaming, work abroad, ...).

`generate_dataset.py` uses this folder automatically (or your own `data/gemini/` if it exists).
A stable hash of the Devanagari keeps 1 in 10 messages out of training; the held-out messages in
`sents_05` and later are the test set that `eval.py` scores.

**Filtered.** The 57 lines containing rough sexual or abusive slurs (मुजी, माचिक्ने, रण्डी,
चुतिया, हरामी and similar) were removed from the original 4,876. Mild insults and informal
language (गधा, पागल, साला, तँ forms) are kept because people really type them.

The text was written by an LLM: it is realistic but not real user data, and its spelling and
spacing follow Gemini's habits.
