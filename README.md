# Employee Attrition Prediction using Machine Learning

## Why This Project
I chose employee attrition prediction because it represents a real business problem where model decisions must balance prediction accuracy with business cost.

---

## Problem Statement
Employee attrition is a major challenge for organizations, as losing experienced employees leads to increased hiring costs, loss of productivity, and operational disruption.

The goal of this project is to **predict whether an employee is likely to leave the company** so that HR teams can take **proactive retention actions**.

---

## Dataset Description
- **Dataset**: IBM HR Analytics Employee Attrition Dataset  
- **Records**: ~1470 employees  
- **Target Variable**: Attrition (`Yes` / `No`)

### Feature Categories
- **Demographics**: Age, Gender, MaritalStatus, Education  
- **Job & Role**: JobRole, Department, JobLevel, YearsAtCompany  
- **Compensation**: MonthlyIncome, PercentSalaryHike  
- **Work-Life & Behavior**: OverTime, WorkLifeBalance, JobSatisfaction  
- **Performance & Growth**: PerformanceRating, YearsSinceLastPromotion  

---

## Data Preprocessing
### Steps Performed
- Dropped identifier and constant columns:
  - EmployeeNumber
  - EmployeeCount
  - StandardHours
  - Over18
- Separated features (`X`) and target (`y`)
- Identified categorical and numerical features
- Applied **One-Hot Encoding** to categorical variables
- Used **stratified train–test split** to preserve class distribution

---

## Key Challenge — Class Imbalance
- Attrition cases are significantly fewer than non-attrition cases
- Accuracy alone is misleading in imbalanced datasets
- Focused on **Recall for Attrition = Yes** because missing an employee who is likely to leave is more costly than a false alarm

---

## Modeling Approach
### Models Tried

#### Decision Tree (Baseline Model)
- Easy to interpret
- Useful as a baseline
- Sensitive to data variations

#### Random Forest (Final Model)
- Reduces variance by averaging multiple trees
- More stable and reliable for production use

---

## Handling Class Imbalance
- Used `class_weight="balanced"` in Random Forest
- Penalized misclassification of minority class more heavily
- Improved learning of attrition patterns **without modifying the dataset**

---

## Threshold Tuning (Critical Business Step)
- Default threshold (0.5) was too strict for attrition detection
- Tuned decision threshold to **0.3**
- Improved recall for employees likely to leave
- Accepted a slight precision trade-off to meet business goals

---

## Final Model Summary
- **Model**: Random Forest Classifier  
- **Class Handling**: `class_weight="balanced"`  
- **Decision Threshold**: 0.3  
- **Primary Metric Optimized**: Recall (Attrition = Yes)

---

## Evaluation Metrics Used
- Confusion Matrix
- Precision
- Recall
- F1-score
- Train vs Test Accuracy (for overfitting detection)

---

## Business Impact
- HR can identify employees at high risk of leaving
- Enables targeted interventions such as:
  - Workload adjustment
  - Compensation review
  - Role or growth discussions
- Reduces attrition-related cost and operational disruption

---

## Key Learnings
- Accuracy is not reliable for imbalanced problems
- Model stability is more important than one-time performance
- Decision Trees are useful baselines but risky alone in production
- Random Forest with threshold tuning provides a safer solution
- Business context must guide model decisions
