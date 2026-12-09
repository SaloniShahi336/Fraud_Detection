---
title: Fraud Detection Demo
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: XGBoost card fraud risk scoring with FastAPI and Streamlit
---

# Card Fraud Risk Scoring

Pick a made-up card transaction, edit it, and see the fraud risk score from an
XGBoost model trained on the public IEEE-CIS Fraud Detection dataset.

The page (Streamlit) sends each request to a FastAPI service running in the same
container. Sample transactions are invented; no rows from the Kaggle dataset are included.

Source code, tests, and evaluation details: https://github.com/SaloniShahi336/Fraud_Detection

This Space is deployed automatically from GitHub Actions; edit the code there, not here.
