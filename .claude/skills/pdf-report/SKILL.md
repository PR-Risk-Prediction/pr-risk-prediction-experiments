---
name: pdf-report
description: "Build a polished A4 PDF report in the PR risk project's house style (Inter type, blue accent, coloured callouts, rounded tables, native vector diagrams) with tools/report_kit. Use this skill whenever a document from this experiments repository has to reach supervisors, examiners or the team as a PDF: a study plan, a comparison of methods or models, a results or progress report, or a PDF edition of any markdown in an area's docs. Also use it when the user wants the CF methods report or another report here revised, restyled or rebuilt, even if they only say make a pdf or write this up for my supervisors. Prefer it over generic PDF tooling for any report in this repository. Do not use it for slide decks, Word documents, or reading and extracting text from existing PDFs."
---

# PDF reports in the house style

The full guide lives next to the kit it drives, in `tools/report_kit/SKILL.md`, so the two cannot
drift apart. Paths here are relative to the root of this repository.

**Read `tools/report_kit/SKILL.md` in full before planning or writing anything, then follow it.** It
covers when to use the kit, the workflow, turning a markdown into a report, the writing rules, every
component, what each colour means, the diagram library with recipes and known mistakes, how to fix
page breaks, and the checklist before delivering.

The workflow in short:

1. Copy `tools/report_kit/template/` next to the area's docs, for example
   `cf-study/docs/<name>/src/`, and fill in its `report.json`.
2. Write `content.html` from the source markdown, and draw the figures in `figures.py`.
3. Build, then look at every page:
   `python tools/report_kit/build.py <report_folder> --pages`, then open
   `<report_folder>/build/pages/contact.png` and each page image.
4. Fix the layout and rebuild until every page is clean, then deliver the PDF next to its sources.

The worked example here is `cf-study/docs/methods-report/src/`, which builds
`cf-study/docs/methods-report/CF_Methods_Report.pdf`.
