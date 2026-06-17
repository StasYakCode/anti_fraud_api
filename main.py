from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="Anti-Fraud API", 
    description="Мікросервіс для оцінки ризику шахрайства у P2P-переказах"
)

model = joblib.load('fraud_model.pkl')

class Transaction(BaseModel):
    step: int
    type: str
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float

@app.post("/predict_fraud")
def predict_fraud(tx: Transaction):
    
    type_num = 1 if tx.type == 'CASH_OUT' else 0
    
    errorBalanceOrig = (tx.oldbalanceOrg - tx.newbalanceOrig) - tx.amount
    errorBalanceDest = (tx.newbalanceDest - tx.oldbalanceDest) - tx.amount

    input_data = pd.DataFrame([{
        'step': tx.step,
        'amount': tx.amount,
        'oldbalanceOrg': tx.oldbalanceOrg,
        'newbalanceOrig': tx.newbalanceOrig,
        'oldbalanceDest': tx.oldbalanceDest,
        'newbalanceDest': tx.newbalanceDest,
        'type_num': type_num,
        'errorBalanceOrig': errorBalanceOrig,
        'errorBalanceDest': errorBalanceDest
    }])

    prediction = model.predict(input_data)[0]            # 0 або 1
    probability = model.predict_proba(input_data)[0][1]  # Ймовірність від 0.0 до 1.0

    return {
        "status": "success",
        "fraud_probability": round(probability * 100, 2), # У відсотках
        "action": "BLOCK" if prediction == 1 else "ALLOW"
    }