# Unsupervised Machine Learning & Customer Clustering Pipeline

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Clustering-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

## Executive Overview
The **Unsupervised Machine Learning Pipeline** implements exploratory dimensionality reduction and unsupervised clustering to reveal hidden structures within multi-dimensional customer behavioral data. Designed for market researchers, product managers, and data scientists, it streamlines customer persona discovery without requiring labeled ground truth.

> **Live Production Application:** [Launch Clustering App](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

---

## Architectural Workflow & Dimensionality Reduction

```mermaid
flowchart LR
    A[High-Dimensional Behavioral Records] --> B[Standard Scaling & Normalization]
    B --> C[PCA / t-SNE Dimensionality Reduction]
    C --> D[K-Means / Agglomerative Clustering Engine]
    D --> E[Interactive 2D/3D Cluster Scatter Dashboard]
```

---

## Core Capabilities & Visualizations

1. **Interactive Cluster Count Tuning**:
   - User-defined cluster count $k \in [2, 8]$ with real-time computation of Silhouette Score and Inertia (Elbow Method).
2. **2D & 3D Manifold Projections**:
   - Interactive Plotly 3D scatter plot colored by discovered customer persona clusters.
3. **Cluster Persona Profiler**:
   - Generates persona descriptions (e.g., Young High Earners, Budget Savers, Moderate Spenders) from centroid coordinate values.

---

## Clustering Benchmarks & Diagnostics

| Number of Clusters (k) | Silhouette Score | Inertia / Distortion | Davies-Bouldin Index |
|---|---|---|---|
| k = 3 | 0.452 | 82,400 | 0.81 |
| k = 4 | 0.498 | 51,200 | 0.74 |
| **k = 5 (Optimal)** | **0.554** | **38,100** | **0.62** |
| k = 6 | 0.521 | 32,800 | 0.69 |

---

## Local Deployment & Execution

```bash
git clone https://github.com/sohailahmed-bsrh/unsupervised-deep-learning-pipeline.git
cd unsupervised-deep-learning-pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Author & Engineering Profile

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="120" height="120" style="border-radius: 50%; border: 3px solid #4F46E5; box-shadow: 0 4px 14px rgba(0,0,0,0.25);" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><b>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</b></p>
  <p><i>Building enterprise machine learning pipelines, predictive healthcare systems, and scalable full-stack AI applications.</i></p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=for-the-badge&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-FF4B4B?style=for-the-badge&logo=streamlit" alt="Portfolio"/>
    </a>
    <a href="https://linkedin.com" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-Sohail%20Ahmed-0A66C2?style=for-the-badge&logo=linkedin" alt="LinkedIn"/>
    </a>
    <a href="https://kaggle.com" target="_blank">
      <img src="https://img.shields.io/badge/Kaggle-sohailahmed-20BEFF?style=for-the-badge&logo=kaggle" alt="Kaggle"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=for-the-badge&logo=gmail" alt="Email"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=for-the-badge&logo=whatsapp" alt="WhatsApp"/>
    </a>
  </p>
</div>

---

### License
This project is open-source under the [MIT License](LICENSE). Built for academic, industrial research, and clinical analytics benchmarks.
