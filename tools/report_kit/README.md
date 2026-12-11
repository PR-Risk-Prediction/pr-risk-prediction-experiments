# Report kit

Builds A4 PDF reports in the project's house style, with diagrams drawn as vector graphics in the same
font and colours as the text. [SKILL.md](SKILL.md) is the full guide: workflow, writing rules,
components, colours, diagrams and pagination.

This is a copy of PR_Risk_Main's `docs/report_kit`, taken on 11 December 2026, so that reports in this
repository build without the main repository. The guide's examples (`docs/studies/...`) are reports in
PR_Risk_Main. When the house style changes, change both copies.

Claude Code loads the guide as the `pdf-report` skill, through
[.claude/skills/pdf-report/SKILL.md](../../.claude/skills/pdf-report/SKILL.md). Asking Claude for a
report or a PDF for the supervisors is enough for it to follow the guide.

## Quick start

From the repository root:

```bash
cp -r tools/report_kit/template cf-study/docs/my-report/src
# edit report.json, content.html and figures.py
python tools/report_kit/build.py cf-study/docs/my-report/src --pages
```

The PDF goes where `report.json` says. `build/pages/contact.png` shows every page at once for
checking.

| Command | Does |
|---|---|
| `python tools/report_kit/build.py <folder>` | builds the PDF |
| `python tools/report_kit/build.py <folder> --pages` | also renders each page and a contact sheet |
| `python tools/report_kit/build.py <folder> --figures` | renders each figure alone |

Needs Python with Pillow, and Google Chrome or Microsoft Edge. PyMuPDF adds bookmarks, metadata and
the page previews that `--pages` needs. The tooling environment has Pillow only, so either run
`python -m pip install pymupdf` in it or build with PR_Risk_Main's `.venv`, which has both. The Inter
font is downloaded into `fonts/` on the first build.

## Reports built with it

- [CF_Methods_Report.pdf](../../cf-study/docs/methods-report/CF_Methods_Report.pdf), sources in
  [cf-study/docs/methods-report/src/](../../cf-study/docs/methods-report/src/)
