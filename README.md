# Predictive Modeling Project

This project aims to analyze the repayment behavior of different types of debtors using predictive modeling techniques. The goal is to identify characteristics that are associated with a high rate of repayment.

## Project Structure

- **data/**
  - **raw/**: Contains the raw data files used for the predictive modeling project.
  - **processed/**: Holds the processed data files that have been cleaned and transformed for analysis.
  
- **notebooks/**:
  - **exploratory_analysis.ipynb**: A Jupyter notebook for exploratory data analysis (EDA), including visualizations and statistical summaries.

- **src/**:
  - **data_preprocessing.py**: Functions for loading and preprocessing the data, including handling missing values and encoding categorical variables.
  - **feature_engineering.py**: Functions for creating new features from existing data.
  - **model_training.py**: Responsible for training the predictive models, including data splitting and model fitting.
  - **evaluation.py**: Functions for evaluating the performance of the trained models using various metrics.

- **tests/**:
  - **test_model_training.py**: Unit tests for the functions in model_training.py to ensure the model training process works as expected.

- **requirements.txt**: Lists the dependencies required for the project, including libraries such as pandas, scikit-learn, and matplotlib.

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd predictive-modeling-project
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Prepare the data:
   - Place your raw data files in the `data/raw/` directory.
   - Run the data preprocessing script to clean and transform the data.

4. Explore the data:
   - Open the `notebooks/exploratory_analysis.ipynb` to perform exploratory data analysis.

5. Train the model:
   - Use the functions in `src/model_training.py` to train your predictive models.

6. Evaluate the model:
   - Utilize the evaluation functions in `src/evaluation.py` to assess model performance.

## Usage Examples

- To preprocess data, you can call functions from `src/data_preprocessing.py`.
- For feature engineering, use `src/feature_engineering.py`.
- Train your model by executing the relevant functions in `src/model_training.py`.
- Evaluate your model's performance with functions from `src/evaluation.py`.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or suggestions.