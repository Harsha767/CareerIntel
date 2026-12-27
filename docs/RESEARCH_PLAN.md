
# CareerIntel — Research Plan and Completed Experiments

## 1. Research Title

CareerIntel: A Hybrid NLP and Knowledge Graph Framework
for Skill-Aware Job Recommendation

## 2. Research Aim

To develop and evaluate a skill-aware career intelligence
framework integrating lexical retrieval, semantic
representations, explicit skill matching and occupational
knowledge graph information.

## 3. Research Objectives

1. Construct a normalized job posting dataset.
2. Develop a TF-IDF recommendation baseline.
3. Implement semantic job recommendation.
4. Integrate occupational knowledge graph information.
5. Develop adaptive hybrid recommendation scoring.
6. Provide personalized skill gap analysis.
7. Generate learning priority recommendations.
8. Evaluate ranking effectiveness through controlled
   model comparisons.
9. Investigate the contribution of graph information.
10. Assess sensitivity to AI-generated relevance judgments.
11. Develop an integrated web application.
12. Preserve reproducible research outputs.

## 4. Research Questions

### RQ1

How does semantic retrieval compare with lexical retrieval
for skill-aware job recommendation?

### RQ2

Does combining lexical, semantic and explicit skill
information improve ranking effectiveness?

### RQ3

What measurable contribution does occupational knowledge
graph information provide?

### RQ4

How sensitive are comparative model results to changes
in AI-generated relevance judgments?

### RQ5

Can recommendation results support personalized skill gap
analysis and learning priorities?

## 5. Dataset

The production dataset contains 9,764 processed job
postings obtained from an initial development sample
of 10,000 records.

Occupational knowledge is derived from the O*NET 31.0
Database.

The constructed knowledge graph contains 2,302 nodes
and 64,111 edges.

Validated occupational mappings are available for
1,117 production jobs.

## 6. Recommendation Models

### Model A — TF-IDF Baseline

Lexical similarity using TF-IDF representations.

### Model B — Semantic Retrieval

Semantic similarity using:

`sentence-transformers/all-MiniLM-L6-v2`

### Model C — Hybrid Without Graph

Combines semantic similarity, direct skill coverage
and TF-IDF similarity.

Score:

C = (0.45S + 0.25K + 0.15T) / 0.85

Where:

- S = Semantic similarity
- K = Direct candidate skill coverage
- T = TF-IDF similarity

### Model D — Adaptive Graph Hybrid

For jobs with validated graph information:

D = 0.45S + 0.25K + 0.15T + 0.15G

Where G represents graph-based skill coverage.

For jobs without available graph information:

D = C

The fallback avoids penalizing jobs solely because
occupational graph information is unavailable.

## 7. Experimental Design

The final December benchmark contains:

- Three candidate profiles
- 60 candidate jobs per profile
- 180 profile-job pairs
- Four ranking models
- 720 frozen ranking records

Candidate sampling uses a fixed seed of 42.

All four models rank identical candidate pools.

The controlled ranking experiment excludes production
filtering and deduplication operations that could change
the candidate pools.

## 8. Evaluation Metrics

The following metrics are calculated:

- Precision@5
- Precision@10
- Recall@5
- Recall@10
- NDCG@5
- NDCG@10
- Mean Reciprocal Rank

Results are macro-averaged across the three profiles.

Recall is measured within the evaluation candidate pools,
not across the entire production dataset.

## 9. Original AI-Provisional Evaluation

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.9333 | 0.9000 | 0.2252 | 0.4265 | 0.9435 | 0.9181 | 1.0000 |
| B | 0.9333 | 0.9000 | 0.2252 | 0.4389 | 0.9563 | 0.9223 | 1.0000 |
| C | 1.0000 | 0.8667 | 0.2490 | 0.4150 | 1.0000 | 0.9082 | 1.0000 |
| D | 1.0000 | 0.9000 | 0.2490 | 0.4389 | 1.0000 | 0.9273 | 1.0000 |

Under the original AI-provisional benchmark, Model D
achieves the highest NDCG@10.

## 10. Cross-AI Robustness Evaluation

Two AI reviewers independently evaluate the same
180 profile-job pairs.

| Profile | Agreement | Cohen's kappa |
|---|---:|---:|
| DA001 | 96.67% | 0.9283 |
| DS001 | 75.00% | 0.4289 |
| ML001 | 96.67% | 0.9331 |
| Overall | 89.44% | 0.7763 |

The reviewers disagree on 19 cases.

The Data Scientist profile accounts for 15 of these
19 disagreements.

The second reviewer produces different comparative
ranking results despite the same frozen model rankings.

This demonstrates sensitivity to relevance judgments.

## 11. Multi-AI Consensus Evaluation

The 161 agreed judgments are retained.

A third AI reviewer assesses the 19 disputed cases.
Final labels are determined through majority voting.

The consensus benchmark contains:

- 71 relevant profile-job pairs
- 109 non-relevant profile-job pairs

### Final Consensus Results

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1.0000 | 1.0000 | 0.2136 | 0.4271 | 1.0000 | 1.0000 | 1.0000 |
| B | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9739 | 1.0000 |
| C | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9779 | 1.0000 |
| D | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9779 | 1.0000 |

All models achieve perfect Precision@5 and MRR on
this benchmark.

The TF-IDF baseline achieves the strongest top-ten
ranking performance under consensus relevance labels.

The proposed adaptive graph hybrid achieves 96.67%
Precision@10, corresponding to 29 relevant results
among the 30 top-ten recommendations across profiles.

These values are ranking metrics, not classification
accuracy or guaranteed recommendation correctness.

## 12. Knowledge Graph Ablation

Graph contribution is measured by comparing Model D
with Model C.

| Metric | Original AI | Second AI | Consensus |
|---|---:|---:|---:|
| Delta P@5 | 0.0000 | 0.0000 | 0.0000 |
| Delta P@10 | +0.0333 | 0.0000 | 0.0000 |
| Delta R@5 | 0.0000 | 0.0000 | 0.0000 |
| Delta R@10 | +0.0238 | 0.0000 | 0.0000 |
| Delta NDCG@5 | 0.0000 | 0.0000 | 0.0000 |
| Delta NDCG@10 | +0.0191 | 0.0000 | 0.0000 |
| Delta MRR | 0.0000 | 0.0000 | 0.0000 |

The graph-enabled model improves selected metrics
under the original AI-provisional benchmark.

No measurable graph contribution is observed under
the second reviewer or final consensus benchmark.

Graph information is available for 20 of the 180
evaluation pairs, corresponding to 11.11% coverage.

Limited graph coverage and potential differences in
component score calibration constrain interpretation
of the ablation results.

## 13. Application Implementation

The research framework is integrated into a web
application using:

- React and Vite
- FastAPI
- SQLite
- Python NLP and machine learning libraries
- NetworkX knowledge graph processing

Implemented capabilities include:

- Personalized job recommendation
- Adaptive hybrid ranking
- Experience-aware filtering
- Direct and graph-based skill matching
- Personalized skill gap analysis
- Learning priority recommendations
- Market insights
- Candidate profile management

## 14. Software Validation

| Validation | Result |
|---|---|
| Official unit tests | 12/12 passed |
| Declared Python dependencies | 21/21 available |
| Dependency consistency | No broken requirements |
| Frontend production build | Successful |
| Production browser checklist | 11/11 passed |
| Consensus validation checks | 12/12 passed |
| Consensus labels reproduced | 180/180 |
| Frozen ranking records validated | 720/720 |
| Consensus metric tables reproduced | 3/3 |

Software validation results are distinct from
scientific ranking effectiveness.

## 15. Research Visualizations

The completed research package contains 14 figures,
each exported as PNG and PDF.

The figures cover:

- Precision comparisons
- Recall comparisons
- NDCG comparisons
- Reciprocal rank
- Knowledge graph ablation
- Graph coverage
- Rank movement
- Cross-reviewer metric comparisons
- Reviewer agreement
- Consensus relevance distributions

## 16. Reproducibility

The following permanent evaluation scripts are
included in the research implementation:

- `src/evaluation/four_model_comparison_december.py`
- `src/evaluation/cross_ai_robustness_evaluation.py`
- `src/evaluation/consensus_evaluation_december.py`
- `src/evaluation/visualize_december_results.py`
- `src/evaluation/visualize_consensus_results.py`

The consensus reproduction script validates the
original relevance labels and metric tables using
frozen ranking records.

SHA-256 fingerprints are used to check input integrity.

Original experiment outputs are preserved.

Full reproduction requires the locally retained
datasets, review files and ranking records.

## 17. Research Findings

The project demonstrates the technical feasibility
of integrating lexical retrieval, semantic retrieval,
explicit skill matching and occupational knowledge
graph information into a career intelligence system.

The experiments show that comparative ranking
effectiveness depends on the relevance benchmark.

The original AI-provisional evaluation favours the
proposed model on selected metrics.

The final consensus evaluation favours the TF-IDF
baseline on top-ten ranking metrics.

The knowledge graph is operational, but its incremental
ranking benefit is not consistently established.

The results do not support a claim of universal
superiority for the proposed model.

## 18. Limitations

- Sequential job dataset sampling
- Incomplete job metadata
- Limited graph coverage
- Potential occupation mapping errors
- Skill normalization limitations
- Potential component score calibration differences
- Only three evaluation profiles
- AI-generated relevance judgments
- Self-reported AI reviewer identities
- No independent human relevance validation
- Third reviewer assessed disagreements only
- Different levels of reviewer guidance
- Candidate-pool-restricted recall
- No statistical significance claim
- Unverified fresh-clone reproducibility

## 19. Future Research

- Expand the number and diversity of candidate profiles.
- Obtain independent human relevance annotations.
- Improve occupational mapping coverage and quality.
- Investigate component score calibration.
- Evaluate alternative graph scoring methods.
- Conduct larger controlled ranking experiments.
- Evaluate statistical significance and uncertainty.
- Investigate fairness and geographic bias.
- Conduct user studies and usability evaluation.
- Improve environment and dataset version reproducibility.

## 20. Research Status

Core implementation: Completed

Comparative ranking evaluation: Completed

Graph ablation evaluation: Completed

Cross-AI robustness evaluation: Completed

Multi-AI consensus evaluation: Completed

Local consensus reproduction: Completed

Research visualizations: Completed

Independent human validation: Not performed

Final documentation and repository publication:
In progress

## 21. Dataset References

Job posting dataset:

https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats

O*NET 31.0 Database:

https://www.onetcenter.org/db_releases.html

O*NET database licence:

https://www.onetcenter.org/license_db.html

Dataset attribution and distribution limitations are
documented in `docs/DATASHEET_TEMPLATE.md`.

Last updated: December 2026
