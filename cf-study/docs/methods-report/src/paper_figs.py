"""Crop the diagrams this report reproduces from the papers in the team's papers folder.

Run with an environment that has PyMuPDF:  python paper_figs.py
The papers folder is CF_PAPERS if set, else C:/Projects/FYP/CF-Papers.
Each crop is saved to paper_figs/<name>.png at 200 dpi. Every figure is credited in its caption in
content.html. The crops are for the team's own reading; check the papers' licences before sharing the
PDF outside the team.

A crop is found from the figure's caption: the drawings, images and short text blocks between the
caption and the paragraph above it, in the caption's column. A manual clip (in PDF points) overrides
the search where the layout fools it.
"""
import glob
import os
import sys

import pymupdf

PAPERS = os.environ.get("CF_PAPERS", "C:/Projects/FYP/CF-Papers").rstrip("/\\") + "/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figs")

# name: (file pattern, page number from 1, caption prefix, manual clip (x0, y0, x1, y1) or None)
FIGS = {
    "chu_fig1": ("Chu et al.*", 2, "Figure 1:", (58, 80, 552, 302)),
    "chu_fig2": ("Chu et al.*", 5, "Figure 2:", (50, 80, 562, 244)),
    "cito_fig1": ("Cito*", 6, "Figure 1:", (75, 84, 270, 176)),
    "cito_listing2": ("Cito*", 3, "Listing 2:", (51, 86, 298, 147)),
    "garcia_fig1": ("Garc*", 2, "Fig. 1", None),
    "villia_fig1": ("A Comparative Study*", 3, "Figure 1:", (51, 82, 309, 184)),
    "vision_fig3": ("VISION*", 5, "Figure 3:", None),
    "race_fig1": ("RACE*", 5, "Figure 1:", (140, 79, 472, 266)),
    "cfhg_fig2": ("Counterfactual Learning on Heterogeneous*", 4, "Figure 2:", (100, 81, 510, 271)),
}


def words(text):
    return len(text.split())


def auto_clip(page, prefix):
    blocks = page.get_text("blocks")
    caption = next(b for b in blocks if " ".join(b[4].split()).startswith(prefix))
    cx0, cy0, cx1, _ = caption[:4]
    width = page.rect.width
    if cx1 - cx0 > 0.55 * width:
        x0, x1 = 25, width - 25
    elif cx0 < width / 2:
        x0, x1 = 25, width / 2 + 3
    else:
        x0, x1 = width / 2 - 3, width - 25
    top = 25
    for b in blocks:
        bx0, by0, bx1, by1, text = b[:5]
        inside = bx0 >= x0 - 5 and bx1 <= x1 + 5
        if inside and by1 <= cy0 - 1 and words(text) > 25:
            top = max(top, by1)
    rects = [d["rect"] for d in page.get_drawings()]
    for img in page.get_images(full=True):
        rects += list(page.get_image_rects(img[0]))
    rects += [pymupdf.Rect(b[:4]) for b in blocks
              if words(b[4]) <= 25 and b is not caption]
    picked = [r for r in rects if r.y0 >= top - 1 and r.y1 <= cy0 + 1
              and r.x1 > x0 and r.x0 < x1 and (r.width > 2 or r.height > 2)]
    if not picked:
        raise SystemExit(f"no figure content found above '{prefix}'")
    clip = pymupdf.Rect(picked[0])
    for r in picked[1:]:
        clip |= r
    return clip + (-3, -3, 3, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    only = set(sys.argv[1:])
    for name, (pattern, page_no, prefix, manual) in FIGS.items():
        if only and name not in only:
            continue
        path = glob.glob(PAPERS + pattern + ".pdf")[0]
        page = pymupdf.open(path)[page_no - 1]
        try:
            clip = pymupdf.Rect(manual) if manual else auto_clip(page, prefix)
        except SystemExit as err:
            print(f"{name}: FAILED, {err}. Set a manual clip.")
            continue
        page.get_pixmap(dpi=200, clip=clip).save(os.path.join(OUT, name + ".png"))
        print(f"{name}: page {page_no}, clip {[round(v) for v in clip]}")


if __name__ == "__main__":
    main()
