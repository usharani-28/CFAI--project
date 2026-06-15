from flask import Flask, render_template, request
import pickle
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Load Model
model = pickle.load(open("model.pkl", "rb"))

# Database
conn = sqlite3.connect(
    "medical.db",
    check_same_thread=False
)

cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS history(
id INTEGER PRIMARY KEY AUTOINCREMENT,
patient_name TEXT,
age INTEGER,
gender TEXT,
fever INTEGER,
cough INTEGER,
headache INTEGER,
fatigue INTEGER,
sore_throat INTEGER,
body_pain INTEGER,
nausea INTEGER,
vomiting INTEGER,
skin_rash INTEGER,
breathlessness INTEGER,
disease TEXT,
doctor TEXT
)
""")

conn.commit()

# Disease Descriptions

disease_info = {

    "Flu":
    "Common viral infection causing fever, cough and body pain.",

    "Cold":
    "Mild viral infection affecting the upper respiratory tract.",

    "Covid":
    "Coronavirus infection causing respiratory illness.",

    "Dengue":
    "Mosquito-borne viral disease causing high fever and rash.",

    "Migraine":
    "Neurological disorder causing severe headaches.",

    "Malaria":
    "Parasitic infection transmitted through mosquito bites.",

    "Typhoid":
    "Bacterial infection causing fever and digestive problems.",

    "Asthma":
    "Condition affecting breathing and lungs.",

    "Pneumonia":
    "Lung infection causing breathing difficulties.",

    "Allergy":
    "Immune system reaction to allergens."
}

# Doctor Suggestions

doctor_details = {

    "Flu":
    {
        "doctor":"General Physician",
        "experience":"8 Years",
        "fee":"₹400"
    },

    "Cold":
    {
        "doctor":"ENT Specialist",
        "experience":"10 Years",
        "fee":"₹500"
    },

    "Covid":
    {
        "doctor":"Pulmonologist",
        "experience":"12 Years",
        "fee":"₹700"
    },

    "Dengue":
    {
        "doctor":"Internal Medicine Specialist",
        "experience":"9 Years",
        "fee":"₹600"
    },

    "Migraine":
    {
        "doctor":"Neurologist",
        "experience":"15 Years",
        "fee":"₹800"
    },

    "Malaria":
    {
        "doctor":"Infectious Disease Specialist",
        "experience":"11 Years",
        "fee":"₹650"
    },

    "Typhoid":
    {
        "doctor":"Gastroenterologist",
        "experience":"13 Years",
        "fee":"₹750"
    },

    "Asthma":
    {
        "doctor":"Pulmonologist",
        "experience":"10 Years",
        "fee":"₹600"
    },

    "Pneumonia":
    {
        "doctor":"Chest Specialist",
        "experience":"14 Years",
        "fee":"₹850"
    },

    "Allergy":
    {
        "doctor":"Dermatologist",
        "experience":"9 Years",
        "fee":"₹500"
    }
}

# Home Page

@app.route("/")
def home():
    return render_template("home.html")


# Login Page

@app.route("/login")
def login():
    return render_template("login.html")


# Dashboard

@app.route("/dashboard")
def dashboard():

    cur.execute(
        "SELECT COUNT(*) FROM history"
    )

    total_patients = cur.fetchone()[0]

    return render_template(
        "dashboard.html",
        total_patients=total_patients
    )


# Prediction

@app.route("/predict", methods=["POST"])
def predict():

    patient_name = request.form["patient_name"]
    age = request.form["age"]
    gender = request.form["gender"]

    fever = int(request.form["fever"])
    cough = int(request.form["cough"])
    headache = int(request.form["headache"])
    fatigue = int(request.form["fatigue"])
    sore_throat = int(request.form["sore_throat"])
    body_pain = int(request.form["body_pain"])
    nausea = int(request.form["nausea"])
    vomiting = int(request.form["vomiting"])
    skin_rash = int(request.form["skin_rash"])
    breathlessness = int(request.form["breathlessness"])

    symptoms = np.array([[
        fever,
        cough,
        headache,
        fatigue,
        sore_throat,
        body_pain,
        nausea,
        vomiting,
        skin_rash,
        breathlessness
    ]])

    disease = model.predict(symptoms)[0]

    doctor = doctor_details[disease]

    cur.execute("""
    INSERT INTO history(
    patient_name,
    age,
    gender,
    fever,
    cough,
    headache,
    fatigue,
    sore_throat,
    body_pain,
    nausea,
    vomiting,
    skin_rash,
    breathlessness,
    disease,
    doctor
    )
    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """,
    (
        patient_name,
        age,
        gender,
        fever,
        cough,
        headache,
        fatigue,
        sore_throat,
        body_pain,
        nausea,
        vomiting,
        skin_rash,
        breathlessness,
        disease,
        doctor["doctor"]
    ))

    conn.commit()

    cur.execute(
        "SELECT COUNT(*) FROM history"
    )

    total_patients = cur.fetchone()[0]

    return render_template(
        "dashboard.html",
        total_patients=total_patients,

        prediction=disease,

        description=disease_info[disease],

        doctor=doctor["doctor"],

        experience=doctor["experience"],

        fee=doctor["fee"],

        patient_name=patient_name
    )


# History

@app.route("/history")
def history():

    cur.execute(
        "SELECT * FROM history"
    )

    rows = cur.fetchall()

    return render_template(
        "history.html",
        rows=rows
    )


# Accuracy

@app.route("/accuracy")
def accuracy():

    data = pd.read_csv(
        "disease_data.csv"
    )

    X = data.drop(
        "disease",
        axis=1
    )

    y = data["disease"]

    pred = model.predict(X)

    acc = accuracy_score(
        y,
        pred
    )

    return render_template(
        "accuracy.html",
        accuracy=round(
            acc * 100,
            2
        )
    )


# Graph

@app.route("/graph")
def graph():

    cur.execute("""
    SELECT disease,
    COUNT(*)
    FROM history
    GROUP BY disease
    """)

    result = cur.fetchall()

    diseases = [x[0] for x in result]
    counts = [x[1] for x in result]

    plt.figure(figsize=(8,5))

    plt.bar(
        diseases,
        counts
    )

    plt.plot(
        diseases,
        counts,
        marker="o"
    )

    plt.xlabel("Disease")
    plt.ylabel("Patients")
    plt.title("Disease Statistics")

    for i in range(len(counts)):
        plt.text(
            diseases[i],
            counts[i],
            str(counts[i])
        )

    plt.savefig(
        "static/graph.png"
    )

    plt.close()

    return render_template(
        "graph.html"
    )


if __name__ == "__main__":
    app.run(debug=True)