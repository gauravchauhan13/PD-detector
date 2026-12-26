# NeuroTrace · NT-04 manuscript kit

Faculty review draft, 26 December 2026. No submission, publication or conference affiliation. The author name, UPES affiliation and public email follow the [portfolio of Gaurav Chauhan](https://gaurav-portfolio-vert-eight.vercel.app/). The main manuscript follows the [IEEEtran conference class](https://ctan.org/pkg/ieeetran) with the supplied IEEEtran BibTeX style. The supplement uses its one-column option.

## Build

The paper sources are main.tex, results.tex and references.bib. The additional document is supplement.tex. The generated vector figures and table fragments are included so typesetting alone needs no dataset or Python. From this directory, with Tectonic 0.17 on PATH, run

```sh
tectonic --untrusted --keep-intermediates --keep-logs main.tex
tectonic --untrusted --keep-intermediates --keep-logs supplement.tex
```

First use fetches missing TeX packages. Once cached, add --only-cached for offline builds. Conventional pdflatex with IEEEtran, BibTeX and two reruns may require Unicode handling for names. Tectonic was the tested engine. Do not change class margins to meet a venue limit.

For full regeneration use Python 3.12, NumPy 2.4.4, pandas 2.3.3, Matplotlib 3.10.1, ReportLab 4.5.1 and PyMuPDF (import pymupdf). Install in a separate environment using requirements.txt. The optional export also requires scikit-learn 1.5.2. Use the TECTONIC environment variable for an absolute executable path when necessary.

```sh
python scripts/build.py --regenerate
```

This writes the two named paper PDFs and one-page summary. It verifies the input checksums, reconstructs eleven PDF/SVG/PNG figures and ten table fragments, runs BibTeX via Tectonic and checks the PDFs. Omit --regenerate to reuse figures, tables and the included summary. Add --cached for a prewarmed TeX installation. The Makefile provides equivalent targets. Font versions, metadata and line breaks may vary. Regenerate the summary when replacing author details.

## Scope

The aggregate CSV files and threshold-free curve coordinates are sufficient to rebuild the evidence in the documents. They contain no identifiers, individual scores or model files. Do not run scripts/export.py in this standalone package. It is an optional authorized-workspace step that reads private NT-01 and NT-02 artifacts in their original relative locations and writes the aggregate inputs. Regeneration of fitted models needs a separate controlled environment, data access, parent code and instructions. Source for the application does not include this entire study. No blanket reuse license for the paper, code or third-party material is asserted.

Start with PRIOR_ART_AND_NOVELTY.md for the positioning and search limitations. Read Claims.md, Citations.md, Verification.md and NeuroTrace-Reviewer-Report.md before making scientific claims. NT-03-Access.md records compatibility decisions. Email drafts are separate from this archive. No private files, compilers, raw citation API responses, model binaries or logs are required for a reader build.
