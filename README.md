# Student Academic Performance Prediction

A beginner-friendly machine-learning mini project. It uses a Random Forest classifier and a Streamlit interface to estimate a student's performance category from study habits and learning indicators.

## Features
- Study hours per day
- Attendance percentage
- Previous exam score
- Assignment completion percentage
- Sleep hours per day
- Predicted category: At Risk, Average, or Good
- Probability chart for the predicted categories

## Requirements
Python 3.9 or newer is recommended.

## Run in VS Code / terminal
1. Extract the ZIP and open this project folder.
2. Create and activate a virtual environment (optional but recommended):

   Windows PowerShell:
   ```powershell
   py -m venv venv
   .\\venv\\Scripts\\Activate.ps1
   ```

   macOS/Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install packages:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Train the model:
   ```bash
   python train_model.py
   ```
   This creates `model.pkl`.
5. Start the app:
   ```bash
   streamlit run app.py
   ```

## Dataset
`data/student_data.csv` is a small synthetic sample dataset created for demonstrating the workflow. It is not real student data and must not be used to make actual academic decisions. For a meaningful project, replace it with an authorized, anonymized dataset and document its source, consent, limitations, and evaluation.

## Suggested future improvements
- Add a CSV upload page for batch predictions.
- Compare Random Forest with Logistic Regression and Decision Tree.
- Add cross-validation and confusion matrix.
- Include student-support recommendations reviewed by educators.

## Important limitation
Predictions can reflect bias or missing context. Do not use this application to rank, punish, admit, or deny opportunities to students. Use it only as a learning demonstration and combine any insights with human review.
