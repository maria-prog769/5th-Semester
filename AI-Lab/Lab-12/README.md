# Lab 12 - Fruit Classification Web Application

## Files
- `train_model.py`: creates the dataset, trains/evaluates the Decision Tree, prints accuracy and confusion matrix, and saves model + accuracy.
- `app.py`: loads the saved model and validates browser inputs.
- `templates/index.html`: responsive UI with five color themes.

## Run in VS Code terminal
```powershell
python -m pip install pandas scikit-learn flask joblib
python train_model.py
python app.py
```
Open http://127.0.0.1:5000

## Required test cases
- Sweetness 3, Sourness 8, Weight 100 -> Lemon
- Sweetness 8, Sourness 3, Weight 155 -> Orange
- Sweetness 7, Sourness 3, Weight 210 -> Apple
- Invalid: Sweetness 11 -> rejected

The generated `model/` folder is not submitted to GitHub; run `train_model.py` to recreate it.
