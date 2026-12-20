# pr-extras

The last step of a graph build: the stored features a feature spec adds (`[add] pr`), appended to the PR node
after its 13 numbers.

```toml
[[representations]]
name = "graphs"
builder = "pr-extras"
params = { source = "@files512" }       # the experiment's feature_spec is filled in
```

- Values come from the corpus export, as numbers (booleans 0 or 1, missing 0.0). The trainer normalises them with
  the rest.
- Only numbers known at review may be added. The export's column tags decide, so a leak such as the time to merge
  is refused with its reason.
- A spec that adds nothing passes the source through without a copy. Removing inputs never needs new graphs: the
  trainer masks them.

Keep it last in the chain, so trying other features never redoes an embedding.
