# file-diff

A graph build whose file nodes read more of each diff: every file's own diff is embedded again with a longer CodeBERT
window. CodeBERT reads at most 512 tokens.

```toml
[[representations]]
name = "graphs-512"
builder = "file-diff"
params = { source = "@graphs-128", max_length = 512 }
```

- **The text** is the one the source graphs hold: the full diff of the file in the PR's real change, cleaned by the
  seniors' `clean_code_patch`. Their cleaning takes off the `+` and `-` at the start of each line, so the embedding
  does not say which lines were added and which were removed.
- **What changes:** only the file nodes' 768 embedding numbers. The other numbers, the PR's title and description and
  the commit messages (128 tokens) stay as they are.
- **The check:** before writing, it embeds 60 of the source's diffs with the source's window and compares them with
  the stored vectors. They must agree to 0.00001, or it stops. So only the window can differ.
- **The record:** each graph's build record says `code_max_length = 512`, so the trainer, its cache and `score_pr.py`
  never mix these graphs with the 128-token ones.

On Kafka, 128 tokens cover 11% of the file-diff text and 512 cover 33% ([decisions](../../docs/decisions.md)).

It needs PR_Risk_Main's environment and `microsoft/codebert-base` in the Hugging Face cache. The embedding code is in
[mskit/embed.py](../../kit/mskit/embed.py).
