# Editable sources for the two last-minute PDFs

These Markdown files are the source for the matching PDFs in `../../pdfs/quick-revision/` and `../../pdfs/crash-course/`.

## Files

- `LLM_Two_Page_Final_Revision.md` — source for the two-page final revision PDF.
- `LLM_One_Day_Crash_Course.md` — source for the three-page one-day crash course PDF.
- `build.sh`, `frame.lua`, `pdf-header.tex` — PDF build files.
- `verify_numbers.py` — checks the worked examples, practice-drill calculations, page counts and selected wording constraints.

## Rebuild (optional maintainer task)

Requires Pandoc 3.1+, XeLaTeX, `pdfinfo`, Python 3 and the Inter font. The build script is intended for Linux/WSL. From this folder run:

```bash
bash ./build.sh
python3 verify_numbers.py
```

The PDFs will be generated in this folder. Review their rendered pages before copying them into the public PDF folders. The technical verification report is retained by the maintainer outside the public repository; the source register in the repository records the public verification status of references.
