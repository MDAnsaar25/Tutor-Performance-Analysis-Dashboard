# Tutor Performance Analysis Dashboard

A data-driven analytics dashboard for the **EdTech sector** that evaluates tutor performance, computes a **mental stress risk score**, and predicts **student churn** using machine learning. The project combines exploratory data analysis, rich visualizations, and predictive modeling to help platforms retain students and support tutor well-being.

## Overview

This project analyzes tutor and student interaction data to surface actionable insights:

- **Mental Stress Risk Score** — quantifies the likelihood of tutor burnout/stress based on workload, performance, and engagement signals.
- **Student Churn Prediction** — flags students at risk of leaving the platform so timely interventions can be made.
- **Data Visualization** — interactive and static charts that make trends, correlations, and risk segments easy to interpret.

## Features

- Tutor performance scoring and benchmarking
- Mental stress risk assessment for tutors
- Student churn prediction with machine learning classifiers
- Exploratory data analysis (EDA) with statistical summaries
- Correlation, distribution, and trend visualizations
- Clean, reusable data preprocessing pipeline

## Tech Stack

- **Python**
- **NumPy** — numerical computation
- **pandas** — data loading, cleaning, and manipulation
- **Matplotlib** — plotting and charts
- **Seaborn** — statistical data visualization
- **Scikit-learn** (Machine Learning algorithms) — classification, regression, and risk scoring models

## Project Structure

```
Tutor-Performance-Analysis-Dashboard/
├── data/                # Raw and processed datasets
├── notebooks/           # Jupyter notebooks for EDA and modeling
├── src/                 # Source code (preprocessing, models, utils)
├── visuals/             # Generated charts and figures
├── requirements.txt     # Project dependencies
└── README.md
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Tutor-Performance-Analysis-Dashboard.git
   cd Tutor-Performance-Analysis-Dashboard
   ```

2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```

## Usage

1. Place your dataset in the `data/` directory.
2. Run the analysis notebook or script:
   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```
3. Review the generated risk scores, churn predictions, and visualizations.

## Machine Learning Workflow

1. **Data Preprocessing** — handle missing values, encode categorical features, and scale numeric data.
2. **Feature Engineering** — derive workload, engagement, and performance indicators.
3. **Model Training** — train classification models for churn prediction and scoring models for stress risk.
4. **Evaluation** — assess models using accuracy, precision, recall, F1-score, and ROC-AUC.
5. **Visualization** — present results through dashboards and plots.

## Use Cases

- **EdTech platforms** monitoring tutor health and student retention
- Identifying high-risk students for proactive engagement
- Supporting tutor well-being and reducing burnout
- Data-backed decision-making for academic operations teams

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.