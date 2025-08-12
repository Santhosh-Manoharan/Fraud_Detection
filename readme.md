# Fraud Detection Capstone Project

This project focuses on detecting fraudulent mobile financial transactions using Machine Learning techniques. The primary goal is to build a robust model that can identify potentially fraudulent activities to enhance transaction security and minimize financial losses for financial institutions.

## Project Overview

Financial fraud is a significant concern in the digital banking sector. This project utilizes a dataset of simulated mobile transactions to develop and evaluate machine learning models capable of distinguishing between legitimate and fraudulent transactions. The approach involves extensive data exploration, feature engineering, handling class imbalance, training multiple classification models, and performing a detailed cost-benefit analysis to determine the most effective solution from both a technical and business perspective.

## Features

*   **Comprehensive EDA:** In-depth exploratory data analysis to understand data distributions, relationships, and key fraud patterns.
*   **Feature Engineering:** Creation of new temporal features (e.g., `hour`) to improve model performance.
*   **Class Imbalance Handling:** Implementation of SMOTE (Synthetic Minority Oversampling Technique) to address the inherent imbalance in fraud detection datasets.
*   **Multi-Model Comparison:** Training and evaluation of Logistic Regression, Random Forest, and XGBoost classifiers.
*   **Robust Evaluation:** Assessment using multiple metrics including Accuracy, Precision, Recall, F1-Score, and AUC-ROC.
*   **Financial Impact Analysis:** Quantifying the real-world business value and return on investment (ROI) of each model based on costs of false positives/negatives and average fraud amounts.
*   **Visual Insights:** Clear visualizations for data understanding, model performance (ROC curves), and financial impact (cost-benefit, ROI, Net Benefit).

## Repository Structure
```
.
├── Fraud_detection.ipynb              # Main Jupyter Notebook containing all code, analysis, visualizations, and model training
├── Fraud_Analysis_Dataset.csv         # The raw dataset file (Note: This needs to be added separately if large or restricted)
├── xgboost_best_model.joblib          # The trained and saved best-performing model (XGBoost)
├── Santhosh Capstone Project_Fraud_Detection.zip # (Optional) Archive containing project files
└── README.md                          # This file
```

## Technologies Used

*   **Data Manipulation & Analysis:** `pandas`, `numpy`
*   **Visualization:** `matplotlib`, `seaborn`
*   **Machine Learning:** `scikit-learn`, `xgboost`
*   **Class Imbalance Handling:** `imbalanced-learn` (for SMOTE)
*   **Model Evaluation Metrics:** `scikit-learn.metrics` (`precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `roc_curve`, `auc`)
*   **Model Persistence:** `joblib`

## Getting Started

### Prerequisites

*   Python 3.7+
*   Jupyter Notebook or JupyterLab
*   pip (Python package installer)

### Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/Santhosh-Manoharan/Capstone-Project-on-Fraud-Detection.git
    cd Capstone-Project-on-Fraud-Detection
    ```
2.  **(Recommended) Create a Virtual Environment:**
    ```bash
    python -m venv venv
    # Activate it:
    # On Windows:
    venv\Scripts\activate
    # On macOS/Linux:
    # source venv/bin/activate
    ```
3.  **Install Dependencies:**
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib
    ```

### Running the Project

1.  **Ensure Dataset is Available:**
    *   Place your `Fraud_Analysis_Dataset.csv` file in the project directory.
    *   **Note:** Update the dataset file path in the first code cell of `Fraud_detection.ipynb` if your file is located elsewhere.
2.  **Open the Jupyter Notebook:**
    ```bash
    jupyter notebook
    # or
    jupyter lab
    ```
3.  **Navigate and Open `Fraud_detection.ipynb`.**
4.  **Execute the Cells:** Run the cells in the notebook sequentially from top to bottom. This will perform all the steps:
    *   Data Loading
    *   Exploratory Data Analysis (EDA)
    *   Feature Engineering
    *   Data Preprocessing & Encoding
    *   Train-Test Split
    *   Class Balancing (SMOTE)
    *   Model Training (Logistic Regression, Random Forest, XGBoost)
    *   Model Evaluation
    *   Financial Impact Analysis
    *   Visualization of Results
5.  **View Results:** The notebook contains all outputs, visualizations, and the final model recommendations.

### Loading the Saved Model

After running the notebook, the best-performing model (XGBoost) is saved as `xgboost_best_model.joblib`. You can load it in another script or notebook as follows:

```python
import joblib
import pandas as pd

# Load the model
loaded_model = joblib.load('xgboost_best_model.joblib')

# Prepare your new data (ensure it has the same features as the training set)
# Example:
# new_data = pd.read_csv('your_new_data.csv')
# ... perform the same preprocessing steps as in the notebook ...
# X_new = new_data[final_feature_list] # Use the feature list from the notebook

# Make predictions
# predictions = loaded_model.predict(X_new)
# prediction_probabilities = loaded_model.predict_proba(X_new)[:, 1]
```

## Key Findings & Results

Based on the analysis typically performed in such projects (as inferred from the code structure):

*   **Data Insights:**
    *   Significant class imbalance (very few fraud cases compared to legitimate transactions).
    *   Fraudulent transactions often involve higher amounts.
    *   Certain transaction types (like TRANSFER, CASH_OUT) are more vulnerable to fraud.
    *   Strong correlations exist between old and new account balances.
*   **Model Performance:**
    *   Ensemble methods like XGBoost and Random Forest typically achieve very high AUC-ROC scores (> 0.99).
    *   High Precision is often achievable, which is crucial to minimize false alarms.
*   **Financial Impact:**
    *   The XGBoost model is often identified as the most financially beneficial due to its balance of performance and cost-effectiveness.
    *   The models can potentially prevent significant financial losses, far outweighing the operational costs of investigation.
*   **Final Recommendation:**
    *   **XGBoost** is generally recommended as the best model, excelling in both technical performance (high F1-Score) and financial impact (high Net Benefit and ROI).

## Contributing

Contributions to improve the analysis, try new models, or enhance visualizations are welcome! Please fork the repository and submit a pull request.

## Contact

Santhosh Manoharan
```