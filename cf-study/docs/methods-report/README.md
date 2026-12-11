# Counterfactual methods report

[CF_Methods_Report.pdf](CF_Methods_Report.pdf) (22 pages, 6 December 2026) describes every candidate
method for the comparison: what it changes, how it searches, what it needs, how it is scored (section
7) and the real fix as the answer key (section 8). It was written for the team before the plan, and
moved here from PR_Risk_Main on 11 December 2026.

## Sources

`src/` is a report folder for the report kit in [tools/report_kit](../../../tools/report_kit/), a copy of
PR_Risk_Main's kit whose `SKILL.md` holds the writing and style guide:

| File | Role |
|---|---|
| `report.json` | title, footer and output path (`../CF_Methods_Report.pdf`) |
| `content.html` | the text |
| `figures.py` | our own figures, drawn with the kit's `svglib` |
| `paper_figs.py`, `paper_figs/` | the diagrams reproduced from the papers, cropped from the PDFs and credited in their captions |

Rebuild it from the repository root, with an environment that has Pillow and PyMuPDF (PR_Risk_Main's
`.venv` has both) and with Chrome or Edge installed:

```bash
python tools/report_kit/build.py cf-study/docs/methods-report/src --pages
```

Check `src/build/pages/contact.png` and the page images before sharing. A copy of the PDF is in the
team's Google Drive, so upload the new one after a rebuild.

The reproduced diagrams are for the team's own reading. Check each paper's licence before the PDF goes
outside the team.
