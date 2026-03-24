# 📊 Telco Customer Churn Analysis

This project analyzes customer churn for a telecommunications company using **Python, Pandas, Seaborn, and Scikit-Learn**. It includes **EDA**, **churn prediction**, and **business insights** with actionable recommendations.

---

## 🧾 Project Overview

**Problem:**  
The company is losing customers but doesn’t know why.  

**Goal:**  
- Identify patterns in customer churn  
- Predict which customers are likely to churn  
- Provide actionable insights to reduce churn  

**Dataset:**  
- Source: [Kaggle Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)  
- 7043 customers, 21 features including demographics, contract, usage, and charges

---

## 🔍 Exploratory Data Analysis (EDA)

**Missing Values:**  
Only `TotalCharges` had 11 missing values — filled and converted to numeric  

**Churn Distribution:**  
- 73% retained  
- 27% churned  

**Key Insights:**  
- Month-to-month contracts have highest churn  
- Customers with low tenure (new users) churn more  
- Higher monthly charges correlate with churn  
- Payment method (Electronic check) has higher churn rates  
