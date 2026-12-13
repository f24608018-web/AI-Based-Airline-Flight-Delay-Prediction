# AI Tool Usage Log

- **University:** National University of Technology (NUTECH), Islamabad — Computer Science Department (BS Software Engineering, Batch 2024)
- **Course:** Data Science (Theory) — Fall 2026
- **Project:** AI-Based Airline Flight Delay Prediction and Management System
- **Team Members:** Ammad Hassan Khan Baloch (`F24608018`) & Dua Wahab Khan (`F24608017`)
- **Repository:** https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction

---

## Scope of Student Ownership & AI Assistance

**Ammad Hassan Khan Baloch (`F24608018`)** and **Dua Wahab Khan (`F24608017`)** led the core analytical and engineering direction of this project—including problem formulation, full-year 2025 BTS dataset acquisition and schema resolution, leakage and data quality rule definitions, local execution across all **7,001,619** flight records, statistical verification, and visual inspection of every chart and exported report page. **Google Gemini** and **Google Antigravity** were used strictly as productivity tools for boilerplate code, syntax suggestions, debugging support, and document formatting.

Each log entry below classifies work into four transparent categories:
1. **AI-Assisted Scaffolding, Syntax & Formatting (Boilerplate):** Standard configuration templates, layout CSS, and document-export formatting scaffolding reviewed and adapted by the students.
2. **Student-Led Analysis with AI-Assisted Coding & Formatting:** Analytical notebooks, CLI scripts, and written reports designed, directed, executed, and verified by the students using AI for coding syntax, refactoring, and formatting assistance.
3. **Student-Led Workflow with AI Debugging & Suggestions:** Core repository management, 12-month BTS data acquisition, environment setup, branch/PR integration, and quality verification led by the students with AI troubleshooting suggestions.
4. **External Sources / Datasets:** Official federal datasets, regulatory standards, and technical documentation cited directly (no unattributed external code adapted).

---

## Week 1 — Assignment 3 (Problem Definition, Data Understanding, Quality Audit & EDA)

| Date / Period | Attribution Category | Component / Activity | AI Tool Used | Specific Assistance Received | Actual Student Contribution | Verification / Testing Performed |
|---|---|---|---|---|---|---|
| 13 Dec 2026 | (1) AI-Assisted Scaffolding, Syntax & Formatting | `.gitignore`, DOCX/PDF report export script (`build_final_report.py`), and Markdown table formatting | Google Antigravity / Google Gemini | Provided initial `.gitignore` pattern templates and `python-docx` / HTML-to-PDF formatting and layout scaffolding. | Defined repository ignore boundaries protecting 3 GB raw BTS files and `.venv/`, selected the 1:1 NUTECH cover template and Forest Green academic color palette, and reviewed every exported page. | Verified ignore rules with `git check-ignore -v` and `git status`; visually inspected rendered PDF pages via PNG exports to eliminate overflow and margin clipping. |
| 13 Dec 2026 | (2) Student-Led Analysis with AI-Assisted Coding & Formatting | `notebooks/assignment_3_data_inspection.ipynb`, `notebooks/assignment_3_eda.ipynb`, and `reports/data_quality_report.md` | Google Antigravity / Google Gemini | Assisted with `pandas` memory-optimization syntax (`usecols`, compact dtypes), matplotlib/seaborn plot styling syntax, and Markdown table formatting. | Ammad defined all data quality checks, 24 target/audit columns, structural missingness & leakage rules, dual VS Code/Colab paths, 4 visualization designs, and Assignment 4 hypotheses, and executed all notebooks locally across all 12 months (`7,001,619` rows). | Executed all 25 inspection cells and 20 EDA cells end-to-end on the `.venv` (`flight-delay-ds`) kernel; cross-checked all exact statistics and visually inspected all 4 300 DPI PNG figures. |
| 13 Dec 2026 | (2) Student-Led Analysis with AI-Assisted Coding & Formatting | `src/data_profile.py`, `src/delay_analysis.py`, `reports/problem_formulation.md`, `stakeholder_analysis.md`, `data_sources.md`, `additional_analysis.md`, and `README.md` | Google Gemini / Google Antigravity | Assisted with Python CLI argument-parsing syntax, CamelCase/uppercase column alias mapping, and Markdown formatting/harmonization edits. | Dua authored the problem formulation, stakeholder/ethics conflict analysis, BTS/NOAA data documentation, and CLI analytics pipelines; both students cross-reviewed and harmonized full-year 2025 metrics (`6,879,484` completed flights) alongside the January 2025 benchmark (`539,747` rows). | Executed both CLIs via `.venv/bin/python` against `bts_2025_01.csv` and the full 12-month `data/raw/` directory; verified 100% numeric agreement with notebooks and visually inspected regenerated charts. |
| 13 Dec 2026 | (3) Student-Led Workflow with AI Debugging & Suggestions | Full-year 2025 BTS dataset acquisition, Python `.venv` setup, PR #1 integration, and final report audit | Google Antigravity / Google Gemini | Provided debugging suggestions when inspecting the initial 14 BTS `.zip` files (identifying 6 default airport-ID columns), Git conflict checks, and PDF layout troubleshooting. | Ammad and Dua set up the GitHub repository and branch workflow (`main`, `dev`, `person2-analysis-docs`), re-downloaded all 12 Prezipped 2025 BTS archives from TranStats, resolved schema alignment, reviewed/merged PR #1, and approved all final report revisions. | Verified all 12 monthly CSVs (`110` identical columns, `2025-01-01` to `2025-12-31`, `0` label mismatches on `ArrDel15`) and confirmed clean `git status` across all branches. |
| 13 Dec 2026 | (4) External Sources / Datasets | Primary flight dataset, federal delay standard, and planned weather reference | N/A (Official Public Sources) | None — official federal data and documentation retrieved directly from primary publishers. | Selected full-year 2025 U.S. DOT/BTS Reporting Carrier On-Time Performance data, enforced 14 CFR Part 234 (`ArrDelay >= 15`), and scoped planned NOAA LCD/ISD weather augmentation. | Verified provenance URLs (`transtats.bts.gov`, `ncei.noaa.gov`), exact row counts (`7,001,619`), and audited `src/` and `notebooks/` to confirm zero unattributed external code. |

---

## Week 2 — Preprocessing, Feature Engineering & Baseline Modeling *(Pending)*

| Date / Period | Attribution Category | Component / Activity | AI Tool Used | Specific Assistance Received | Actual Student Contribution | Verification / Testing Performed |
|---|---|---|---|---|---|---|
| *TBD (Week 2)* | *To be recorded during Assignment 4* | — | — | — | — | — |

---

## Week 3 — Model Evaluation, Final Integration & Submission *(Pending)*

| Date / Period | Attribution Category | Component / Activity | AI Tool Used | Specific Assistance Received | Actual Student Contribution | Verification / Testing Performed |
|---|---|---|---|---|---|---|
| *TBD (Week 3)* | *To be recorded during final week* | — | — | — | — | — |
