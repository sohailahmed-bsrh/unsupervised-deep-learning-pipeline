# 🧩 Unsupervised Machine Learning & Customer Segmentation Pipeline

An unsupervised machine learning and algorithmic customer segmentation web application built with Python and Streamlit. This project implements K-Means clustering, Elbow Curve optimization, Silhouette analysis, and demographic profiling to identify behavioral cohorts without manual labeling.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🌟 Key Features

- **Behavioral Cluster Visualizer:** Interactive 2D scatter plots mapping Annual Income against Spending Scores with dynamic $K$-means centroids and age scaling.
- **Hyperparameter Tuning:** On-the-fly adjustment of cluster count ($K=2$ to $8$) with instant recalculation of Silhouette Coefficients.
- **Live Customer Segment Classifier:** Real-time form predicting cluster assignment for new customer profiles with tailored persona marketing playbooks.
- **Clustering Validation Suite:** Elbow Curve (Within-Cluster Sum of Squares) and Silhouette optimization diagnostics validating $K=5$ as the natural market partition.

---

## 💻 Local Setup & Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sohailahmed-bsrh/unsupervised-deep-learning-pipeline.git
   cd unsupervised-deep-learning-pipeline
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🚀 Deployment on Streamlit Community Cloud

1. Fork or push this repository to your GitHub account (`https://github.com/sohailahmed-bsrh/unsupervised-deep-learning-pipeline`).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **New app**.
4. Select repository: `sohailahmed-bsrh/unsupervised-deep-learning-pipeline`
5. Branch: `main`
6. Main file path: `app.py`
7. Click **Deploy!**

---

## 👤 Author

**Sohail Ahmed**
- **GitHub:** [@sohailahmed-bsrh](https://github.com/sohailahmed-bsrh)
- **Portfolio:** [https://sohail.devsil.com](https://sohail.devsil.com)
