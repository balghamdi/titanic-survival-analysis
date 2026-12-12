# Titanic Survival Analysis

A supervised classification project for **ISE 291: Introduction to Data Science**, Term T261. The project studies passenger records from the Titanic to describe historical survival patterns and compare classification models. It is an educational analysis; the results should not be used for present-day safety decisions.

## Project files

- `Titanic_Final_Submission_Dec5.ipynb` — data checks, preparation, exploratory analysis, model comparison, and discussion.
- `train.csv` — the labeled Kaggle training dataset used by the notebook. Keep it in the same folder as the notebook.
- `requirements.txt` — Python packages needed to run the notebook.

## Dataset

The Kaggle *Titanic - Machine Learning from Disaster* training file contains **891 passenger records** and **12 columns**. The target is `Survived` (0 = did not survive, 1 = survived). The notebook checks data quality, explores passenger characteristics, and prepares features from passenger, ticket, family, and cabin information.

Source: [Kaggle Titanic competition data](https://www.kaggle.com/c/titanic/data).

## Methods

The notebook compares a decision tree, random forest, and AdaBoost. It uses a stratified train/holdout split and five-fold stratified cross-validation on the development data. The decision tree is selected by its highest mean development cross-validation balanced accuracy.

Data preparation includes missing-value handling, categorical encoding, derived features, and 1.5 × IQR filtering for age and fare. The notebook estimates these IQR fences before the train/holdout split, so its evaluation applies to the filtered cohort and may be optimistic for the original passenger population.

## Main result

The selected decision tree achieved **81.0% mean five-fold development balanced accuracy** (sample SD 4.0%). On the holdout set, it achieved **82.4% accuracy** and **78.7% balanced accuracy**. These results describe this historical dataset and do not show that any passenger characteristic caused survival.

## Run the notebook

1. Download or clone this repository.
2. Install the packages: `pip install -r requirements.txt`.
3. Start Jupyter Notebook or JupyterLab.
4. Open `Titanic_Final_Submission_Dec5.ipynb` and run the cells from top to bottom.

The notebook reads `train.csv` using a relative path, so keep the CSV next to the notebook.
