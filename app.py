import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

data = pd.read_csv("complaints.csv")

X = data["Text"]
y = data["Category"]

nb_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

svm_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LinearSVC())
])

nb_model.fit(X, y)
svm_model.fit(X, y)

st.title("TNB AI-based Complaint Classification and Resolution Support System Prototype")

st.write("This prototype automatically classifies customer complaints and routes them to the appropriate department.")

st.subheader("Enter Customer Complaint")

complaint = st.text_area("Customer Complaint")

st.subheader("Or Upload Complaint File")

uploaded_file = st.file_uploader(
    "Upload TXT or CSV file",
    type=["txt", "csv"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".txt"):
        complaint = uploaded_file.read().decode("utf-8")

    elif uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        complaint = " ".join(df.astype(str).values.flatten())

if st.button("Classify Complaint"):

    if complaint.strip() == "":
        st.warning("Please enter or upload a complaint.")
    
    else:

        nb_prediction = nb_model.predict([complaint])[0]
        svm_prediction = svm_model.predict([complaint])[0]

        results = [
            ("Naive Bayes", nb_prediction),
            ("Support Vector Machine", svm_prediction)
        ]

        st.subheader("Classification Results")

        for name, p in results:

            if p == "power_outage":
                department = "Technical Operations Team"
                priority = "High"

            elif p == "billing_issue":
                department = "Billing Department"
                priority = "Medium"

            elif p == "meter_issue":
                department = "Metering Technician Team"
                priority = "High"

            elif p == "technical_support":
                department = "Infrastructure Maintenance Team"
                priority = "Medium"

            elif p == "customer_support":
                department = "Customer Service Team"
                priority = "Low"

            else:
                department = "Customer Service Team"
                priority = "Low"

            st.write("Model:", name)
            st.write("Category:", p)
            st.write("Department:", department)
            st.write("Priority:", priority)
            st.write("---")