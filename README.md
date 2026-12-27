
# CareerIntel

### A Hybrid Language-Model and Knowledge-Graph Framework for Skill-Aware Job Recommendation and Labour-Market Analytics

CareerIntel is a full-stack, AI-enhanced career intelligence platform that combines semantic similarity, TF-IDF retrieval, technical skill matching, and occupation-based knowledge graph relationships to deliver personalized job recommendations, skill gap analysis, learning recommendations, and labour-market insights.

Developed as a final-year Computer Science and Engineering project and research extension of the capstone **AI-Enhanced Personalized Job Recommendation Platform**.

---

## Project Overview

Traditional job recommendation systems often rely on keyword matching and fail to capture semantic relationships between candidate profiles, job requirements, and occupational skills.

CareerIntel addresses these limitations through an adaptive hybrid recommendation architecture that combines multiple ranking signals and supports personalized career development.

### Key Features

- Semantic job matching using sentence embeddings.
- TF-IDF-based textual similarity.
- Normalized technical skill matching.
- Occupation-based knowledge graph integration.
- Adaptive ranking when graph information is unavailable.
- Experience-aware job filtering.
- Personalized skill gap analysis.
- Learning recommendations based on missing skills.
- Interactive labour-market analytics.
- Candidate profile management.
- React-based interactive dashboard.
- FastAPI REST API.
- Multi-model scientific evaluation.
- Multi-AI relevance assessment and robustness analysis.

---

## System Architecture

```mermaid
flowchart TD
    A[Candidate Profile] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[Recommendation Engine]
    E[Processed Job Dataset] --> D
    D --> F[Semantic Similarity]
    D --> G[TF-IDF Similarity]
    D --> H[Direct Skill Matching]
    D --> I[Knowledge Graph Matching]
    J[Occupation and Skill Graph] --> I
    F --> K[Adaptive Hybrid Ranking]
    G --> K
    H --> K
    I --> K
    K --> L[Ranked Job Recommendations]
    L --> M[Personalized Skill Gap Analysis]
    M --> N[Learning Recommendations]
    E --> O[Market Insights]
    C --> P[SQLite Profile Storage]
    L --> B
    M --> B
    N --> B
    O --> B
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI, Uvicorn |
| Database | SQLite |
| Semantic NLP | Sentence Transformers, MiniLM |
| Information Retrieval | TF-IDF, cosine similarity |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Knowledge Graph | NetworkX, O*NET occupation and skill relationships |
| Visualization | Matplotlib, Recharts |
| Version Control | Git, GitHub |

---

## Dataset and Knowledge Graph

The December research snapshot contains:

| Component | Count |
|---|---:|
| Processed job records | 9,764 |
| Jobs with validated graph mappings | 1,117 |
| Graph mapping coverage | 11.44% |
| Knowledge graph nodes | 2,302 |
| Knowledge graph edges | 64,111 |
| Job nodes | 1,117 |
| Occupation nodes | 1,016 |
| Skill nodes | 169 |

The graph connects jobs, occupations, and occupational skills.

Occupation mappings are subjected to automated validation and filtering before inclusion in the graph. These mappings have not been independently human-verified.

Jobs without available graph information remain eligible for recommendation through adaptive fallback scoring.

---

## Recommendation Methodology

CareerIntel combines four complementary ranking components:

1. Semantic similarity between candidate profiles and job information.
2. Direct technical skill coverage.
3. TF-IDF textual similarity.
4. Occupation-based graph skill coverage.

### Full Hybrid Ranking

When candidate skills and graph information are available:

```text
Final Score =
    0.45 × Semantic Similarity
  + 0.25 × Direct Skill Coverage
  + 0.15 × TF-IDF Similarity
  + 0.15 × Graph Skill Coverage
```

### Adaptive Graph Fallback

When candidate skills are available but graph information is unavailable:

```text
Final Score =
    (0.45 × Semantic Similarity
   + 0.25 × Direct Skill Coverage
   + 0.15 × TF-IDF Similarity) / 0.85
```

When candidate skills are not supplied, the engine uses the available semantic and TF-IDF signals with normalized weights.

These mechanisms allow recommendations to be generated even when graph coverage is incomplete.

---

## Application Modules

### Job Recommendations

Generates personalized ranked job recommendations using candidate profiles, technical skills, target roles, and experience preferences.

The interface presents individual ranking components and distinguishes graph-enabled recommendations from adaptive fallback recommendations.

### Personalized Skill Gap Analysis

Compares candidate skills against the skills associated with a selected job and identifies matched and missing skills.

### Learning Recommendations

Aggregates missing skills across recommended jobs and prioritizes learning opportunities according to their frequency within the selected recommendations.

### Market Insights

Provides descriptive analytics for the processed job dataset, including:

- Frequently requested skills.
- Job titles.
- Industries.
- Geographic locations.
- Employment types.
- Work arrangements.
- Experience levels.
- Metadata coverage.

These insights describe the available dataset and should not be interpreted as representative statistics for the entire labour market.

### Candidate Profile

Supports storing and retrieving candidate profile information using the backend API and SQLite.

---

## Scientific Evaluation

### Research Questions

- How does semantic similarity compare with traditional TF-IDF retrieval?
- Does combining semantic and direct skill signals improve recommendation quality?
- What measurable contribution does occupation-based graph matching provide?
- How sensitive are ranking results to different AI relevance assessors?

See `docs/RESEARCH_PLAN.md` for the original research plan.

### Evaluation Models

| Model | Description |
|---|---|
| A | TF-IDF baseline |
| B | Semantic similarity baseline |
| C | Hybrid ranking without knowledge graph |
| D | Proposed adaptive graph hybrid ranking |

All four models rank the same candidate pools using consistent relevance judgments.

### Evaluation Dataset

| Property | Value |
|---|---:|
| Candidate profiles | 3 |
| Candidate-job pairs | 180 |
| Jobs per profile | 60 |
| Unique jobs | 160 |
| Model ranking records | 720 |
| Graph-enabled evaluation pairs | 20 |
| Evaluation graph coverage | 11.11% |

The candidate profiles represent:

- Data Analyst.
- Data Scientist.
- Machine Learning Engineer.

### Evaluation Metrics

- Precision@5 and Precision@10.
- Recall@5 and Recall@10.
- Normalized Discounted Cumulative Gain (NDCG@5 and NDCG@10).
- Mean Reciprocal Rank (MRR).

Results are macro-averaged across the three candidate profiles.

Recall is calculated relative to the controlled evaluation candidate pools rather than the entire job dataset.

---

## Multi-AI Relevance Assessment

Two AI reviewers independently assessed the career relevance of all 180 candidate-job pairs.

A third AI reviewer assessed the 19 cases where the first two reviewers disagreed.

The final consensus benchmark retains the 161 agreed judgments and resolves the remaining 19 using the third reviewer's judgment.

### Reviewer Agreement

| Candidate Profile | Agreement | Cohen's Kappa |
|---|---:|---:|
| Data Analyst | 96.67% | 0.9283 |
| Data Scientist | 75.00% | 0.4289 |
| Machine Learning Engineer | 96.67% | 0.9331 |
| Overall | 89.44% | 0.7763 |

### Final Consensus Distribution

| Candidate Profile | Relevant | Not Relevant |
|---|---:|---:|
| Data Analyst | 21 | 39 |
| Data Scientist | 23 | 37 |
| Machine Learning Engineer | 27 | 33 |
| Total | 71 | 109 |

The benchmark uses AI-generated relevance judgments and is not human-verified ground truth.

---

## Experimental Results

### Original AI-Provisional Benchmark

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.9333 | 0.9000 | 0.2252 | 0.4265 | 0.9435 | 0.9181 | 1.0000 |
| Semantic | 0.9333 | 0.9000 | 0.2252 | 0.4389 | 0.9563 | 0.9223 | 1.0000 |
| Hybrid | 1.0000 | 0.8667 | 0.2490 | 0.4150 | 1.0000 | 0.9082 | 1.0000 |
| Graph Hybrid | 1.0000 | 0.9000 | 0.2490 | 0.4389 | 1.0000 | 0.9273 | 1.0000 |

### Final Multi-AI Consensus Benchmark

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 1.0000 | 1.0000 | 0.2136 | 0.4271 | 1.0000 | 1.0000 | 1.0000 |
| Semantic | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9739 | 1.0000 |
| Hybrid | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9779 | 1.0000 |
| Graph Hybrid | 1.0000 | 0.9667 | 0.2136 | 0.4148 | 1.0000 | 0.9779 | 1.0000 |

The proposed adaptive graph hybrid model achieves:

- Precision@5: 100%.
- Precision@10: 96.67%.
- NDCG@10: 0.9779.
- MRR: 1.0000.

These values describe performance on the controlled consensus benchmark and do not represent overall system accuracy.

TF-IDF achieves the strongest top-ten ranking results on the consensus benchmark.

### Knowledge Graph Ablation

The graph contribution is measured by comparing Model D against Model C.

| Benchmark | Delta P@10 | Delta R@10 | Delta NDCG@10 |
|---|---:|---:|---:|
| Original AI-Provisional | +0.0333 | +0.0238 | +0.0191 |
| Second AI | 0.0000 | 0.0000 | 0.0000 |
| Multi-AI Consensus | 0.0000 | 0.0000 | 0.0000 |

The graph component improves measured ranking quality under the original relevance assessor but produces no measurable improvement under the second AI and consensus benchmarks.

The results demonstrate sensitivity to relevance judgments. Consistent ranking superiority over the baseline models has not been established.

---

## Research Visualizations

### Precision Comparison

![Cross-reviewer precision](results/consensus_evaluation_december/figures/01_cross_reviewer_precision.png)

### Recall Comparison

![Cross-reviewer recall](results/consensus_evaluation_december/figures/02_cross_reviewer_recall.png)

### NDCG Comparison

![Cross-reviewer NDCG](results/consensus_evaluation_december/figures/03_cross_reviewer_ndcg.png)

### Reviewer Agreement Matrix

![Reviewer agreement matrix](results/consensus_evaluation_december/figures/04_reviewer_agreement_matrix.png)

### Profile-wise Agreement

![Profile agreement](results/consensus_evaluation_december/figures/05_profile_agreement.png)

### Knowledge Graph Ablation

![Graph ablation](results/consensus_evaluation_december/figures/06_graph_ablation_across_benchmarks.png)

### Consensus Relevance Distribution

![Consensus distribution](results/consensus_evaluation_december/figures/07_consensus_relevance_distribution.png)

All research figures are available in PNG and vector PDF formats.

---

## Repository Structure

```text
CareerIntel/
├── backend/
│   ├── main.py
│   └── routers/
├── frontend/
│   ├── src/
│   └── package.json
├── src/
│   ├── careerintel/
│   ├── recommendation/
│   ├── knowledge_graph/
│   └── evaluation/
├── data/
│   ├── raw/
│   └── processed/
├── results/
│   ├── four_model_comparison_december/
│   ├── cross_ai_robustness_december/
│   └── consensus_evaluation_december/
├── notebooks/
├── configs/
├── docs/
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.
- Node.js and npm compatible with the frontend dependencies.
- Git.
- Processed job data and knowledge graph artifacts.
- Internet access for the initial sentence-transformer model download, unless already cached.

### Clone the Repository

```bash
git clone https://github.com/Harsha767/CareerIntel.git
cd CareerIntel
```

### Python Environment

Use the existing project environment setup:

```bash
make setup
source .venv/bin/activate
```

Required processed datasets, graph artifacts, and embedding caches must be available at their expected paths.

Some data artifacts may be excluded from version control because of size, licensing, or reproducibility considerations.

### Frontend Setup

```bash
cd frontend
npm install
cd ..
```

### Start the Backend

From the project root:

```bash
source .venv/bin/activate

uvicorn backend.main:app --reload \
  --host 127.0.0.1 \
  --port 8000
```

Backend API:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the Frontend

In a separate terminal:

```bash
cd frontend
npm run dev
```

Open:

```text
http://localhost:5173
```

### Production Frontend Build

```bash
cd frontend
npm run build
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/recommendations` | Personalized job recommendations |
| POST | `/api/skill-gap` | Selected-job skill gap analysis |
| POST | `/api/learning-recommendations` | Personalized learning priorities |

Additional profile and market-insight endpoints are documented through the FastAPI Swagger interface.

---

## Reproducing the Research

The December experiments use fixed candidate pools, preserved relevance judgments, and consistent ranking metrics.

### Four-Model Comparison

```bash
python -m src.evaluation.four_model_comparison_december
```

### Cross-AI Robustness Evaluation

```bash
python -m src.evaluation.cross_ai_robustness_evaluation
```

### Original Research Visualizations

```bash
python -m src.evaluation.visualize_december_results
```

### Consensus Research Visualizations

```bash
python -m src.evaluation.visualize_consensus_results
```

These commands require the corresponding processed datasets, reviewer judgments, and experiment inputs.


### Multi-AI Consensus Evaluation

```bash
python -m src.evaluation.consensus_evaluation_december
```

The consensus benchmark is reconstructed using majority voting over the original reviewer judgments.

The permanent reproduction script validates all 180 consensus labels, reuses the 720 frozen ranking records, reproduces the three original metric tables within numerical tolerance, and verifies input integrity using SHA-256 fingerprints.

Reproduced outputs are saved separately in `results/consensus_evaluation_december_reproduced/` without overwriting the original experimental results.

The reproduction run completed successfully with 12/12 validation checks, 180/180 consensus labels reproduced, and 3/3 metric tables reproduced.

Experiment scripts protect existing results from accidental overwriting. Preserve or archive previous output directories before attempting a new run.

---

## Testing and Validation

The project has undergone:

- Dataset integrity validation.
- Occupation mapping validation.
- Knowledge graph integrity checks.
- Embedding alignment validation.
- Adaptive ranking formula verification.
- API response validation.
- Skill gap and learning recommendation checks.
- Frontend integration testing.
- Production frontend build verification.
- Ranking metric correctness tests.
- Experimental reproducibility checks.
- Cross-AI agreement validation.
- Research figure generation and visual inspection.

Technical validation checks establish implementation consistency and do not measure recommendation accuracy.

---

## Limitations

- Relevance judgments are AI-generated rather than independently human-verified.
- The evaluation includes only three candidate profiles.
- The evaluation candidate pools are controlled and may introduce selection bias.
- The third AI reviewer assessed only disputed cases using more explicit relevance criteria.
- Knowledge graph coverage is limited.
- Direct skill coverage and graph skill coverage may have different score distributions.
- Missing job metadata can affect filtering and market analytics.
- Experience suitability is distinct from career relevance.
- Dataset-level market insights are not representative of the entire labour market.
- Consistent superiority over TF-IDF has not been established.
- Statistical significance and real-world user satisfaction have not been established.

---

## Future Work

- Independent human relevance annotation.
- Larger and more diverse evaluation datasets.
- Expanded occupation and skill graph coverage.
- Improved graph score calibration.
- Evaluation using real user interactions.
- Temporal labour-market analysis.
- Improved metadata normalization.
- PostgreSQL migration for larger-scale deployment.
- Deployment and scalability evaluation.

---

## Conclusion

CareerIntel demonstrates an integrated architecture for semantic job recommendation, technical skill matching, occupation-based knowledge graph integration, personalized skill gap analysis, learning recommendations, and labour-market analytics.

The experimental results show strong ranking performance within the controlled evaluation benchmark while revealing sensitivity to relevance judgments and limited measurable graph contribution under the final consensus benchmark.

The project provides a functional foundation for further research into explainable, skill-aware career recommendation systems.

---

## Author

**Harsha**

Final-Year Computer Science and Engineering Project

GitHub: [Harsha767](https://github.com/Harsha767)

---

## Acknowledgements

- O*NET occupational and skill information.
- Sentence Transformers.
- FastAPI.
- React and Vite.
- Scikit-learn.
- NetworkX.
- Pandas, NumPy, and Matplotlib.
