# vignette-tabular-nn

Vignette on building and tuning a neural network for yes/no prediction from a table of data; created as a class project for PSTAT 197A in Fall 2026.

## Contributors 

1. Emma Nguyen
2. Praveen Arunshankar
3. Varun Sardana
4. Iris Li

## Vignette abstract

This vignette teaches how a small neural network works, and how to build, train, and tune one to make a yes/no prediction from a table of data. The example predicts whether a job's openings will increase or decrease, using the Kaggle dataset "AI Impact on Job Market: Increasing vs Decreasing Jobs (2024–2030)" (30,000 rows, 13 columns). The dataset is synthetic, and the vignette says so.

Readers prepare the data, fit a logistic regression baseline, train a neural network, compare the two, spot overfitting, and avoid common mistakes such as data leakage. In particular, "Job Openings (2024)" and "Projected Openings (2030)" can reveal the answer, so the vignette shows why those columns should not be used as predictors.

## Repository contents

```text
root directory
|-- data
|   |-- raw
|   |   |-- jobs-data.csv
|   |-- processed
|   |   |-- train.csv              # 70% of data used for model fitting
|   |   |-- val.csv                # 15% of data used to compare tuning runs
|   |   |-- test.csv               # 15% of data used for test runs
|   |   |-- preprocessor.joblib    # one-hot encoder and scaler fit on training rows
|   |-- results
|   |   |-- test_results.csv
|   |   |-- tuning_results.csv
|-- img
|   |-- fig-dropout-comparison.png    # comparison of two fixes of overfitting
|   |-- fig-early-stopping-fix.png    # effect of early stopping on validation performance
|   |-- fig-overfitting-demo-v1.png   # training vs. validation performance
|   |-- fig-workflow.png              # neural network workflow visualization
|-- scripts
|   |-- drafts                     # early scratch work from team members
|   |-- model.py
|   |-- evaluation.py
|   |-- test_run.py
|   |-- tune.py
|-- vignette.ipynb
|-- vignette.html
|-- requirements.txt
|-- README.md
```

## Reference list
Borisov, V., Leemann, T., Seßler, K., Haug, J., Pawelczyk, M., & Kasneci, G. (2021). Deep neural networks and tabular data: A survey. arXiv. https://arxiv.org/abs/2110.01889

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? Advances in Neural Information Processing Systems, 35, 507–520. https://doi.org/10.52202/068431-0037

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Rosenblatt, M., Tejavibulya, L., Jiang, R., Noble, S., & Scheinost, D. (2024). Data leakage inflates prediction performance in connectome-based machine learning models. Nature Communications, 15(1). https://doi.org/10.1038/s41467-024-46150-w
