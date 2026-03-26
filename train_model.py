# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# Create model folder
os.makedirs('model', exist_ok=True)

# Generate synthetic data
np.random.seed(42)
n_samples = 500
attendance = np.random.randint(30, 100, n_samples)
assignments = np.random.randint(20, 100, n_samples)
engagement = np.random.randint(15, 100, n_samples)
study_hours = np.random.randint(0, 20, n_samples)
previous_grade = np.random.randint(20, 100, n_samples)
extra_curricular = np.random.randint(0, 6, n_samples)
parent_education = np.random.randint(1, 5, n_samples)

# Weighted score for performance
def determine_performance(att, ass, eng, study, prev, extra, parent_edu):
    score = (att*0.25 + ass*0.2 + eng*0.15 + (study/20*100)*0.15 +
             prev*0.15 + (extra/5*100)*0.05 + (parent_edu/4*100)*0.05)
    if score >= 85:
        return 'Excellent'
    elif score >= 70:
        return 'Good'
    elif score >= 50:
        return 'Average'
    else:
        return 'Poor'

performance = [determine_performance(a, ass, e, s, p, ex, pe) 
               for a, ass, e, s, p, ex, pe in zip(attendance, assignments, engagement, 
                                                 study_hours, previous_grade, extra_curricular, 
                                                 parent_education)]

df = pd.DataFrame({
    'attendance': attendance,
    'assignments': assignments,
    'engagement': engagement,
    'study_hours': study_hours,
    'previous_grade': previous_grade,
    'extra_curricular': extra_curricular,
    'parent_education': parent_education,
    'performance': performance
})

# Features and target
feature_columns = ['attendance', 'assignments', 'engagement', 
                   'study_hours', 'previous_grade', 'extra_curricular', 'parent_education']
X = df[feature_columns]
y = df['performance']

# Encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_scaled, y_encoded)

# Save artifacts
joblib.dump(model, 'model/model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(label_encoder, 'model/label_encoder.pkl')
joblib.dump(feature_columns, 'model/feature_columns.pkl')

print("✅ Model trained and saved in 'model/' folder!")