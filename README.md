# Hindi end-of-turn detection (UCS551)

## Run in this order
1. pip install -r requirements.txt
2. python collect.py
3. 1_preprocessing.ipynb
4. 2_ml.ipynb
5. 3_dnn.ipynb
6. 4_comparison.ipynb

## Files
- collect.py: downloads the raw dataset
- common.py: cleaning, features, metrics
- 1_preprocessing.ipynb: cleaning, labelling, EDA, splits
- 2_ml.ipynb: feature comparison, six ML models, grid search
- optim.py: six optimizers from scratch
- 3_dnn.ipynb: NumPy DNN, experiments, tuning, regularization
- 4_comparison.ipynb: final tables, plots, errors, report.md
- synthetic.csv: AI-written extra test set
- sources.md: data documentation to fill in

SGD, batch GD and Mini-batch GD share one update rule and differ in batch size.
