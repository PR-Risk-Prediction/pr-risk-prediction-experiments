# Code representations report

[Code_Representations_Report.pdf](Code_Representations_Report.pdf) (20 pages, 24 December 2026) is written for the
team. It explains how each graph version of Phases 4 to 6 is built, what its nodes and edges hold, and how the models
trained on it scored, with every builder, column and command in the appendices.

## Sources

`src/` is a report folder for the report kit in [tools/report_kit](../../../tools/report_kit/), whose `SKILL.md` holds the
writing and style guide:

| File | Role |
|---|---|
| `report.json` | title, footer and output path (`../Code_Representations_Report.pdf`) |
| `content.html` | the text |
| `figures.py` | the figures, drawn with the kit's `svglib` |

The charts read their numbers from `model-study/results/*/summary.json`. Figure 4 is computed by
`representations/code-lines/lines.py` from the Joern export the tests use (`tests/fixtures/code-lines/`). The other
numbers in the text come from [decisions.md](../decisions.md), the builders' READMEs and the graph viewer's README.
When one of them changes, change it there first, then here.

Rebuild it from the repository root, with an environment that has Pillow and PyMuPDF (PR_Risk_Main's `.venv` has both)
and with Chrome or Edge installed:

```bash
python tools/report_kit/build.py model-study/docs/representations-report/src --pages
```

Check `src/build/pages/contact.png` and the page images before sharing.
