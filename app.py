import os
import json
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Preload model and columns to keep memory low and fast startup
def load_model_and_columns():
    try:
        model = joblib.load('car_price_model.pkl.gz')
        with open('model_columns.json', 'r') as f:
            model_columns = json.load(f)
        return model, model_columns
    except Exception as e:
        print(f"Error loading model or columns: {e}")
        return None, None

model, model_columns = load_model_and_columns()

def extract_features():
    if model_columns is None:
        return [], [], [], [], []
        
    manufacturers = [col.replace("Manufacturer_", "") for col in model_columns if col.startswith("Manufacturer_")]
    categories = [col.replace("Category_", "") for col in model_columns if col.startswith("Category_")]
    fuel_types = [col.replace("Fuel type_", "") for col in model_columns if col.startswith("Fuel type_")]
    gear_box_types = [col.replace("Gear box type_", "") for col in model_columns if col.startswith("Gear box type_")]

    if "Automatic" not in gear_box_types:
        gear_box_types.insert(0, "Automatic")
    if "Left-hand drive" not in [col.replace("Wheel_", "") for col in model_columns if col.startswith("Wheel_")]:
        wheel_positions = ["Left-hand drive", "Right-hand drive"]
    else:
        wheel_positions = ["Right-hand drive", "Left-hand drive"]

    if "CNG" not in fuel_types:
        fuel_types.insert(0, "CNG")

    if "Cabriolet" not in categories:
        categories.insert(0, "Cabriolet")

    return sorted(manufacturers), sorted(categories), sorted(fuel_types), sorted(gear_box_types), wheel_positions

manufacturers, categories, fuel_types, gear_box_types, wheel_positions = extract_features()

@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        manufacturers=manufacturers,
        categories=categories,
        fuel_types=fuel_types,
        gear_box_types=gear_box_types,
        wheel_positions=wheel_positions
    )

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or model_columns is None:
        return jsonify({"success": False, "error": "Model failed to load on the server."})

    try:
        data = request.json
        
        # 1. Base input dictionary
        input_data = {
            "Prod. year": int(data.get("prod_year", 2015)),
            "Engine volume": float(data.get("engine_volume", 2.0)),
            "Mileage": float(data.get("mileage", 100000)),
            "Cylinders": int(data.get("cylinders", 4)),
            "Airbags": int(data.get("airbags", 4))
        }
        
        # 2. Add categorical dummies
        manuf_col = f"Manufacturer_{data.get('manufacturer')}"
        if manuf_col in model_columns:
            input_data[manuf_col] = 1
            
        cat_col = f"Category_{data.get('category')}"
        if cat_col in model_columns:
            input_data[cat_col] = 1
            
        if data.get("leather_interior") == "Yes":
            if "Leather interior_Yes" in model_columns:
                input_data["Leather interior_Yes"] = 1
                
        fuel_col = f"Fuel type_{data.get('fuel_type')}"
        if fuel_col in model_columns:
            input_data[fuel_col] = 1
            
        gear_col = f"Gear box type_{data.get('gear_box_type')}"
        if gear_col in model_columns:
            input_data[gear_col] = 1
            
        wheel_col = f"Wheel_{data.get('wheel_position')}"
        if wheel_col in model_columns:
            input_data[wheel_col] = 1

        # 3. Create DataFrame and enforce column schema
        input_df = pd.DataFrame([input_data])
        for col in model_columns:
            if col not in input_df.columns:
                input_df[col] = 0
                
        input_df = input_df[model_columns]
        
        # 4. Predict
        prediction = model.predict(input_df)[0]
        prediction = max(0, prediction) # No negative values
        
        return jsonify({
            "success": True,
            "predicted_price": round(prediction, 2),
            "formatted_price": f"${prediction:,.2f}"
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
