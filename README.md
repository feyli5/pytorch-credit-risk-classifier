# 🏦 Deep Learning Credit Risk & Default Classifier (PyTorch)

An end-to-end binary classification neural network built in **PyTorch** to predict borrower default risk on imbalanced FinTech lending data. This project extends traditional tree-based credit scoring workflows with modular deep learning architecture, mini-batch training, and serialized model deployment.

---

## 📊 Key Results
* **Test ROC-AUC Score:** `0.9789`
* **Class Distribution:** `75%` Non-Default (`0`) / `25%` Default (`1`)
* **Validation Strategy:** 80/20 stratified train-test split with `StandardScaler` feature normalization

---

## 🧠 Model Architecture (`CreditRiskNet`)
Built using `torch.nn.Module` with regularization and normalization layers tailored for tabular financial data:
* **Input Layer:** 10 standardized borrower financial features
* **Hidden Block 1:** `Linear(10 → 64)` → `BatchNorm1d` → `ReLU` → `Dropout(0.3)`
* **Hidden Block 2:** `Linear(64 → 32)` → `BatchNorm1d` → `ReLU` → `Dropout(0.2)`
* **Output Layer:** `Linear(32 → 1)` (raw logits paired with `BCEWithLogitsLoss` for numerical stability)
* **Optimizer:** `Adam` (`lr=0.001`) trained across 30 epochs with mini-batch `DataLoader` (`batch_size=64`)

---

## 📂 Repository Structure
```text
├── PyTorch_Credit_Risk_Classifier.ipynb   # Full training, evaluation & visualization notebook
├── credit_risk_net.pth                    # Saved PyTorch model state_dict weights
├── credit_risk_scaler.pkl                 # Fitted scikit-learn StandardScaler for inference
└── README.md                              # Project documentation
```

---

## 🚀 Quick Inference Usage
```python
import torch
import joblib
import numpy as np

# Load scaler and model weights
scaler = joblib.load("credit_risk_scaler.pkl")
model = CreditRiskNet(input_features=10)
model.load_state_dict(torch.load("credit_risk_net.pth", map_location="cpu"))
model.eval()

# Example borrower feature vector
sample_applicant = np.zeros((1, 10))
scaled_input = torch.tensor(scaler.transform(sample_applicant), dtype=torch.float32)

with torch.no_grad():
    default_prob = torch.sigmoid(model(scaled_input)).item()
    print(f"Predicted Default Probability: {default_prob:.2%}")
```

---

## 👤 Author
**Okpe Levi Chinedu**  
Business Intelligence & Data Analyst | Machine Learning & AI Evaluation  
[LinkedIn](https://www.linkedin.com/in/okpe-levi-831b54443) . [GitHub](https://github.com/feyli5)
