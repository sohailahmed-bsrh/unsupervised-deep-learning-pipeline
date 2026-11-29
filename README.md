# Unsupervised Machine Learning & Customer Persona Clustering Pipeline

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Clustering%20Engine-F7931E.svg)](https://scikit-learn.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly%20Interactive-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

<div align="center">
  <img src="https://raw.githubusercontent.com/sohailahmed-bsrh/myportfolio/main/assets/images/thumbnail/unsupervised-ml-deep-learning.jpeg" width="850" alt="Unsupervised Clustering Preview" style="border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);"/>
</div>

## Executive Overview
The **Unsupervised Machine Learning Pipeline** implements exploratory dimensionality reduction and unsupervised clustering to reveal hidden structures within multi-dimensional customer behavioral data. Designed for market researchers, product managers, and data scientists, it streamlines customer persona discovery without requiring labeled ground truth.

> **Live Production Dashboard:** [Launch Clustering App](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

---

## Dimensionality Reduction & Clustering Workflow

```mermaid
flowchart LR
    A[Multi-Dimensional Behavioral Records] --> B[Standard Scaling & Normalization]
    B --> C[PCA / t-SNE Dimensionality Reduction]
    C --> D[K-Means / Agglomerative Clustering]
    D --> E[Interactive 2D/3D Cluster Scatter Visualization]
```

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
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="115" height="115" style="border-radius: 50%; border: 3px solid #7C3AED;" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><strong>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</strong></p>
  <p>Specialized in computer vision pipelines, deep neural architectures, and scalable machine learning systems.</p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=flat-square&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-0284C7?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=flat-square&logo=whatsapp" alt="WhatsApp"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=flat-square&logo=gmail" alt="Email"/>
    </a>
  </p>
</div>

---

### License
This repository is licensed under the [MIT License](LICENSE) - free for educational, commercial, and research benchmarking.
