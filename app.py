from flask import Flask, render_template, request, redirect, url_for, session 
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
import pandas as pd
import joblib
import os

app = Flask(__name__)
app.secret_key = os.urandom(24)

model = joblib.load('xgb_model.pkl')


@app.route('/')
def home():
    result = session.pop('result', None)
    comparisons = session.get('comparisons', [])

    return render_template('index.html', result=result, comparisons=comparisons)


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    filename = file.filename

    df = pd.read_csv(file)

    if 'Class' in df.columns:
        y_true = df['Class']
        df = df.drop('Class', axis=1)
    else:
        y_true = None

    df = df.reindex(columns=model.feature_names_in_, fill_value=0)

    predictions = model.predict(df)

    fraud_count = int(sum(predictions))
    total = len(predictions)
    fraud_percent = (fraud_count / total) * 100

    result = f"""
    <b>File:</b> {filename} <br>
    <b>Total Transactions:</b> {total} <br>
    <b>Fraud Detected:</b> {fraud_count} <br>
    <b>Fraud Percentage:</b> {fraud_percent:.2f}% <br>
    """

    if y_true is not None:
        acc = accuracy_score(y_true, predictions)
        rec = recall_score(y_true, predictions)
        pre = precision_score(y_true, predictions)
        f1 = f1_score(y_true, predictions)

        result += f"""
        <br><b>Performance:</b><br>
        Accuracy: {acc*100:.2f}% <br>
        Recall: {rec*100:.2f}% <br>
        Precision: {pre*100:.2f}% <br>
        F1 Score: {f1*100:.2f}% <br>
        """

        # Store comparison
        if 'comparisons' not in session:
            session['comparisons'] = []

        comps = session['comparisons']
        comps.append({
            'file': filename,
            'f1': f1,
            'recall': rec,
            'precision': pre,
            'accuracy': acc
        })

        # keep only last 2 uploads
        session['comparisons'] = comps[-2:]

    session['result'] = result
    return redirect(url_for('home'))


if __name__ == '__main__':
    app.run(debug=True)