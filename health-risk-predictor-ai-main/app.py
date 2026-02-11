# app.py
from flask import Flask, render_template, request, jsonify
from src.prediction import predict_risk
from src.recommendations import get_recommendations
# from src.explainer import get_shap_explanation

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        app.logger.info('Incoming /predict JSON: %s', data)
        # Basic validation: ensure JSON payload and required fields exist
        if not data or not isinstance(data, dict):
            return jsonify({'error': 'Request must be JSON with form fields'}), 400
        required = ['age','gender','glucose','hba1c','systolic','diastolic','bmi','cholesterol','triglycerides','smoking','alcohol','activity','diet_score','family_history','sleep','stress']
        missing = [k for k in required if k not in data or data.get(k) in (None, '')]
        if missing:
            return jsonify({'error': 'Missing required fields', 'missing': missing}), 400

        # Additional validation for reasonable ranges
        try:
            age_val = float(data['age'].strip())
            if not (0 <= age_val <= 150):
                return jsonify({'error': 'Age must be between 0 and 150'}), 400
            glucose_val = float(data['glucose'].strip())
            if not (0 <= glucose_val <= 500):
                return jsonify({'error': 'Glucose must be between 0 and 500'}), 400
            bmi_val = float(data['bmi'].strip())
            if not (0 <= bmi_val <= 100):
                return jsonify({'error': 'BMI must be between 0 and 100'}), 400
            cholesterol_val = float(data['cholesterol'].strip())
            if not (0 <= cholesterol_val <= 1000):
                return jsonify({'error': 'Cholesterol must be between 0 and 1000'}), 400
            systolic_val = float(data['systolic'].strip())
            if not (0 <= systolic_val <= 300):
                return jsonify({'error': 'Systolic must be between 0 and 300'}), 400
            diastolic_val = float(data['diastolic'].strip())
            if not (0 <= diastolic_val <= 200):
                return jsonify({'error': 'Diastolic must be between 0 and 200'}), 400
        except ValueError:
            return jsonify({'error': 'Invalid numeric format for age, glucose, bmi, cholesterol, systolic, or diastolic'}), 400

        # Map form data with robust parsing: strip whitespace and convert numeric to float
        input_data = {
            'Age': float(data['age'].strip()),
            'Gender': data['gender'].strip(),
            'Glucose': float(data['glucose'].strip()),
            'HbA1c': float(data['hba1c'].strip()),
            'Systolic': float(data['systolic'].strip()),
            'Diastolic': float(data['diastolic'].strip()),
            'BMI': float(data['bmi'].strip()),
            'Cholesterol': float(data['cholesterol'].strip()),
            'Triglycerides': float(data['triglycerides'].strip()),
            'Smoking': data['smoking'].strip(),
            'Alcohol': data['alcohol'].strip(),
            'Physical_Activity': data['activity'].strip(),
            'Diet_Score': float(data['diet_score'].strip()),
            'Family_History': data['family_history'].strip(),
            'Sleep_Hours': float(data['sleep'].strip()),
            'Stress_Level': data['stress'].strip(),
            'TC_HDL_Ratio': 0  # placeholder
        }

        risks = predict_risk(input_data)
        recs = get_recommendations(risks, input_data)
        app.logger.info('Predicted risks: %s, recommendations: %s', risks, recs)

        return jsonify({
            'risks': risks,
            'recommendations': recs
            # 'shap_plot': get_shap_explanation(input_data)
        })
    except Exception as e:
        # Provide detailed error information in debug mode so the front-end can show it
        import traceback
        tb = traceback.format_exc()
        app.logger.exception('Error in /predict')
        return jsonify({'error': str(e), 'traceback': tb}), 500

if __name__ == '__main__':
    # Disable the auto-reloader/watchdog to avoid intermittent restarts while loading model artifacts
    app.run(debug=True, use_reloader=False)
