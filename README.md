# Customer Segmentation & Unsupervised Pattern Discovery

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

## Executive Overview
An unsupervised machine learning architecture utilizing dimensional reduction and clustering to uncover latent behavioral patterns in customer cohorts.

🔗 **Live Public Application:** [https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

---

## Key Features & Analytics Capabilities
- **Behavioral**: Behavioral Cluster Visualizer rendering 2D and 3D customer segmentation spaces.
- **Live**: Live Customer Segment Classifier assigning new profiles to optimal clusters.
- **Elbow**: Elbow Curve & Silhouette Optimization validating the mathematical number of clusters.
- **Cross-Dataset**: Cross-Dataset support for both retail purchasing and banking demographic data.
- **Methodology**: Methodology documentation outlining feature scaling, variance explained, and cluster traits.

---

## Dataset & Model Specifications

- **Dataset Description:** Mall Customer Segmentation dataset (200 records) and Bank Marketing cohort data (11,162 records).
- **Model Architecture & Methodology:** K-Means Clustering, Principal Component Analysis (PCA), and Hierarchical Agglomerative Clustering with Elbow and Silhouette optimization.
- **Interface & Framework:** Built with Python, Streamlit, Plotly Express, and Scikit-Learn / Ultralytics.

---

## Local Setup & Installation

To run this application locally on your workstation:

```bash
# 1. Clone repository
git clone https://github.com/sohailahmed-bsrh/unsupervised-deep-learning-pipeline.git
cd unsupervised-deep-learning-pipeline

# 2. Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit application
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## Cloud Deployment

This repository is optimized for deployment on **Streamlit Community Cloud**:
- **Main file path:** `app.py`
- **Branch:** `main`
- **Python version:** 3.10+
- **Live Deployment URL:** [https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/](https://sohailahmed-bsrh-unsupervised-deep-learning-pipeline-app-butzaj.streamlit.app/)

---

## Author & Engineering Attribution

**Sohail Ahmed**  
AI & Data Science Engineer  
- **GitHub:** [@sohailahmed-bsrh](https://github.com/sohailahmed-bsrh)  
- **Portfolio:** [sohailahmed.devsil.com](https://sohailahmed.devsil.com)  
- **LinkedIn:** [sohail-ahmed-bsrh](https://linkedin.com/in/sohail-ahmed-bsrh)
