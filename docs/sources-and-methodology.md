# Sources and methodology

## How the content was produced
- **Scope and week mapping** follow the current public NPTEL course page (linked in the coverage matrix). Lecture videos/slides were not independently audited.
- **Explanations** are written independently. **Examples and practice questions** use invented numbers.
- **Numerical checks**: every worked calculation and every numeric practice answer was recomputed in Python. The attention/multi-head implementation logic was cross-checked with a NumPy re-implementation against a naive per-head loop.
- **Code**: PyTorch and Hugging Face snippets were *not executed* by the author's tooling (libraries not installed, no internet). Test them in your own environment.

## Source verification
`../SOURCES.md` lists every citation with an exact URL, the claim it supports, a status and, where verified, the date. Statuses:
- **VERIFIED**: the source's actual text (abstract page, paper text or documentation) was opened and the listed claim was found.
- **UNRESOLVED**: partly checked; the note says what is missing.
- **VERIFY**: not yet checked; identifiers were recalled from memory. Treat as unchecked.
A working link alone is never counted as verification. The helper `docs/check_links.py` only tests that URLs respond.

## Known limitations
- Most sources remain unverified; contributions that open a source and confirm or correct a claim are welcome (see CONTRIBUTING).
- Model overviews in note 10 change quickly and need checking against current model cards.
- Depth relative to the lectures is unknown.

## Reporting a problem
Open an issue naming the note, the section, and the evidence (a primary source) for the correction.
