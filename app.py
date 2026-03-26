from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import LoginManager, login_user, login_required, logout_user, current_user, UserMixin
import joblib, numpy as np
import mysql.connector
import json

app = Flask(__name__)
app.secret_key = "your_secret_key"

# Login setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# Load models
model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")
label_encoder = joblib.load("model/label_encoder.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

# Dummy user class (replace with DB users later)
class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password

users = {"admin": User(1, "admin", "password")}

@login_manager.user_loader
def load_user(user_id):
    for user in users.values():
        if str(user.id) == user_id:
            return user
    return None

# MySQL connection
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="your_mysql_password",
        database="student_performance"
    )

# Routes
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        user = users.get(username)
        if user and user.password == password:
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Invalid username or password", "danger")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

@app.route("/")
@login_required
def dashboard():
    return render_template("dashboard.html", user=current_user)

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    if request.method == "POST":
        try:
            values = []
            for feature in feature_columns:
                values.append(float(request.form[feature]))

            input_array = np.array([values])
            input_scaled = scaler.transform(input_array)
            prediction = model.predict(input_scaled)
            result = label_encoder.inverse_transform(prediction)[0]

            # Store prediction in MySQL
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO predictions (username, input_features, prediction) VALUES (%s, %s, %s)",
                (current_user.username, json.dumps(values), result)
            )
            conn.commit()
            cursor.close()
            conn.close()

        except Exception as e:
            flash(f"Error: {e}", "danger")

    return render_template("predict.html", result=result, feature_columns=feature_columns)
def get_db_connection():
    return mysql.connector.connect(
        host="dpg-d726egvdiees739hojv0-a",
        user="student_performance_db_1f4u_user",
        password="DvLfjBlmxuwdQlyLPd7ZAfnBquaHgriJ",
        database="student_performance_db"
    )