
# CareerIntel — Dataset Datasheet

## 1. Overview

CareerIntel is a hybrid natural language processing and
knowledge graph framework for skill-aware job recommendation,
personalized skill gap analysis, learning recommendations,
and labour market exploration.

The project integrates job posting data with structured
occupational and skill information.

## 2. Job Posting Dataset

| Property | Description |
|---|---|
| Dataset | NextGig-Rocks/global-job-postings-multi-ats |
| Publisher | NextGig Rocks |
| Platform | Hugging Face |
| Split | Train |
| Acquisition | Streaming |
| Sampling | First 10,000 records |
| Selected attributes | 28 |
| Raw records | 10,000 |
| Processed records | 9,764 |
| Retention rate | 97.64% |
| Declared licence | CC BY 4.0 |

Source:

https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats

Licence:

https://creativecommons.org/licenses/by/4.0/

### Acquisition

The dataset is acquired using:

`src/ingestion/download_jobs.py`

The ingestion script uses the Hugging Face datasets library
with streaming enabled and selects the first 10,000 records
from the training split.

Raw data location:

`data/raw/jobs/jobs_sample_10000.csv`

The exact historical dataset revision was not recorded.

### Selected Attributes

The selected attributes include:

- Job titles and normalized titles
- Company names and applicant tracking systems
- Industry and occupational classifications
- Employment types and work models
- Experience and education requirements
- Required skills and qualifications
- Responsibilities and job descriptions
- Certifications and language requirements
- Salary information
- Geographic information
- Remote eligibility
- Posting dates

## 3. Data Processing

CareerIntel processes the original records through cleaning,
text preparation, skill extraction and skill normalization.

| Stage | Records |
|---|---:|
| Raw development sample | 10,000 |
| Processed production dataset | 9,764 |
| Records excluded during processing | 236 |
| Deduplicated evaluation source | 8,533 |

The deduplicated evaluation source is used for candidate
benchmark construction. The production recommendation
dataset retains 9,764 records.

Primary processed dataset:

`data/processed/jobs_with_normalized_skills.csv`

## 4. Metadata Completeness

The processed dataset contains missing metadata.

| Attribute | Available records | Coverage |
|---|---:|---:|
| Industry | 266 | 2.72% |
| City | 8,981 | 91.98% |
| Country | 8,763 | 89.75% |
| Work model | 8,828 | 90.41% |
| Employment type | 9,565 | 97.96% |
| Experience level | 4,665 | 47.78% |

These figures describe field availability rather than
independently verified metadata accuracy.

Missing values and incomplete metadata are important
limitations of the market insights and recommendation modules.

## 5. Occupational Knowledge Dataset

| Property | Description |
|---|---|
| Dataset | O*NET 31.0 Database |
| Release | August 2026 |
| Provider | U.S. Department of Labor, Employment and Training Administration |
| Format | CSV |
| Licence | CC BY 4.0, subject to applicable conditions |

Source:

https://www.onetcenter.org/db_releases.html

Licence information:

https://www.onetcenter.org/license_db.html

Local directory:

`data/external/onet/db_31_0_csv/`

### Occupational Data Used

The knowledge graph incorporates information from:

- Occupation data
- Essential skills
- Transferable skills
- Software skills
- Related occupations

CareerIntel performs occupation mapping, mapping validation,
skill normalization and graph construction.

### Final Knowledge Graph

| Property | Count |
|---|---:|
| Graph-enabled jobs | 1,117 |
| Occupation nodes | 1,016 |
| Skill nodes | 169 |
| Total nodes | 2,302 |
| Job-occupation edges | 1,117 |
| Occupation-skill edges | 44,534 |
| Occupation-occupation edges | 18,460 |
| Total edges | 64,111 |

Graph coverage across the production dataset is 11.44%.

Jobs without validated occupational mappings remain eligible
for recommendation through adaptive non-graph ranking.

## 6. Evaluation Benchmark

The December evaluation benchmark contains three candidate
profiles representing different technical career objectives.

| Profile ID | Career objective | Candidate jobs |
|---|---|---:|
| DA001 | Data Analyst | 60 |
| DS001 | Data Scientist | 60 |
| ML001 | Machine Learning Engineer | 60 |
| Total | Three profiles | 180 |

Each profile contains:

- 20 high-match candidate jobs
- 20 moderate-match candidate jobs
- 20 low-match distractor jobs

These groups are heuristic sampling strata and are not
independent relevance labels.

Candidate sampling uses a fixed random seed of 42.

The benchmark contains 180 profile-job pairs representing
160 distinct jobs.

Four ranking models are evaluated over identical candidate
pools, producing 720 frozen ranking records.

## 7. Relevance Annotation

The relevance evaluation uses AI-generated judgments.

Two AI reviewers independently assess all 180 profile-job
pairs. A third AI reviewer adjudicates the 19 disagreements.

| Annotation property | Result |
|---|---:|
| First reviewer relevant labels | 66 |
| Second reviewer relevant labels | 71 |
| Initial reviewer agreements | 161 |
| Initial reviewer disagreements | 19 |
| Observed agreement | 89.44% |
| Cohen's kappa | 0.7763 |
| Third-reviewer adjudications | 19 |
| Final consensus relevant pairs | 71 |
| Final consensus non-relevant pairs | 109 |

### Consensus Label Distribution

| Profile | Relevant | Non-relevant |
|---|---:|---:|
| DA001 | 21 | 39 |
| DS001 | 23 | 37 |
| ML001 | 27 | 33 |
| Total | 71 | 109 |

Agreed judgments are retained. Disputed judgments are
resolved through majority voting.

The third reviewer evaluates disagreements only and uses
more explicit relevance criteria.

Reviewer identities are self-reported.

No relevance judgments have been independently verified
by human domain experts.

## 8. Intended Uses

The datasets support:

- Academic job recommendation research
- Skill-aware information retrieval
- Semantic similarity experiments
- Knowledge graph integration
- Personalized skill gap analysis
- Learning priority recommendations
- Exploratory labour market analysis
- Comparative ranking evaluation

## 9. Inappropriate Uses

The datasets and experimental results should not be treated
as sufficient evidence for:

- Automated hiring or candidate rejection
- Guaranteed employment outcomes
- Comprehensive labour market forecasts
- Professional certification decisions
- Human-validated recommendation accuracy
- Universal superiority of any ranking model

## 10. Biases and Limitations

- The first 10,000 records are a sequential development
  sample rather than a representative random sample.
- Geographic and occupational distributions may be uneven.
- Job postings may become outdated.
- Several metadata fields have substantial missing values.
- Skill extraction and normalization may introduce errors.
- Occupational mapping is incomplete.
- The O*NET occupational taxonomy is primarily oriented
  toward the United States labour market.
- The evaluation contains only three candidate profiles.
- Relevance judgments are AI-generated.
- Reviewer agreement does not establish human correctness.
- Recall is restricted to the sampled candidate pools.
- No statistical significance claim is made.
- Exact historical job dataset revision is unavailable.

## 11. Data Distribution and Privacy

Raw and processed datasets, detailed job-level rankings,
review records, databases and generated embeddings are
retained locally and excluded from the proposed public
repository distribution.

The public research package includes source code,
aggregate metrics, research figures and experiment metadata.

Historical detailed records have been removed from current
Git tracking but may remain in earlier repository commits.

The upstream job dataset declares CC BY 4.0. Underlying
third-party rights have not been independently verified.

## 12. Reproducibility

The permanent consensus reproduction script is:

`src/evaluation/consensus_evaluation_december.py`

The local reproduction experiment successfully validated:

- 180 of 180 consensus relevance labels
- 720 frozen ranking records
- 12 of 12 internal validation checks
- Three of three original metric tables

Original input integrity is checked using SHA-256 hashes.

Reproduction requires the original local datasets,
review files and frozen rankings.

Complete fresh-clone reproducibility has not been verified.

## 13. Attribution

### Job Posting Data

CareerIntel uses and adapts the
NextGig-Rocks/global-job-postings-multi-ats dataset,
published by NextGig Rocks on Hugging Face.

The upstream dataset declares the Creative Commons
Attribution 4.0 International licence.

CareerIntel performs data selection, cleaning,
normalization, skill processing and evaluation sampling.

Dataset:
https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats

Licence:
https://creativecommons.org/licenses/by/4.0/

### Occupational Data

Occupational information is derived from the O*NET 31.0
Database, provided by the U.S. Department of Labor,
Employment and Training Administration (USDOL/ETA),
under CC BY 4.0.

O*NET® is a trademark of USDOL/ETA.

CareerIntel transforms selected occupational information
through skill normalization, occupation mapping,
mapping validation and knowledge graph construction.

These modifications have not been tested, approved or
endorsed by USDOL/ETA.

Database:
https://www.onetcenter.org/db_releases.html

Licence:
https://www.onetcenter.org/license_db.html

## 14. Maintenance

Project: CareerIntel

Repository:
https://github.com/Harsha767/CareerIntel

Documentation updated: December 2026
