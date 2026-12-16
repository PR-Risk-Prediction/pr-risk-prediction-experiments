# Counterfactual results report

[CF_Results_Report.pdf](CF_Results_Report.pdf) (11 pages, 14 December 2026) presents the first results of
eight explanation methods on the Kafka development model (PR_Risk_Main config E_kafka): what each method
tries, how often it flips a flagged PR, what its explanations change, whether they point at what a later
fix changed, and how the methods compare on the same PRs. It was written for the team and the supervisors,
before the second round of measures (minimality, necessity and sufficiency, stability).

The numbers come from `python -m cfstudy score scoring/kafka-dev.toml` (see [scoring](../../scoring/)),
and the figures copy them, so the report builds without the run folder. After a new scoring run, update
`src/figures.py` and the text together.

## Sources

`src/` is a report folder for the report kit in [tools/report_kit](../../../tools/report_kit/), a copy of
PR_Risk_Main's kit whose `SKILL.md` holds the writing and style guide:

| File | Role |
|---|---|
| `report.json` | title, footer and output path (`../CF_Results_Report.pdf`) |
| `content.html` | the text |
| `figures.py` | the five figures, drawn with the kit's `svglib` |

Rebuild it from the repository root, with an environment that has Pillow and PyMuPDF (PR_Risk_Main's
`.venv` has both):

```bash
python tools/report_kit/build.py cf-study/docs/results-report/src --pages
```
