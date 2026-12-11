import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load("artifacts/house_price_model.joblib")


@app.post("/estimate")
def estimate():
    data = request.get_json(force=True)
    df = pd.DataFrame([data])
    pred = float(model.predict(df)[0])
    return jsonify({"estimated_price": round(pred, 2)})


if __name__ == "__main__":
    app.run(port=5050, debug=True)
