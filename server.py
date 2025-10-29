import os
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn
from tensorflow import keras

# 🔹 Force TensorFlow to use CPU instead of GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# 🔹 Load the pre-trained model and scaler
scaler = joblib.load("scaler.pkl")
model = keras.models.load_model("drowsiness_model.h5")

# 🔹 Initialize FastAPI app
app = FastAPI()

# 🔹 Health check endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy"}

# 🔹 HTML form for input
@app.get("/predict", response_class=HTMLResponse)
def predict_form():
    return """
  <!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Drowsiness Prediction</title>
    <script>
        document.addEventListener("DOMContentLoaded", function () {
            document.getElementById("predictForm").addEventListener("submit", async function (event) {
                event.preventDefault();
                var input = document.getElementById("features").value;
                var featuresArray = input.split(",").map(function (item) {
                    return parseFloat(item.trim());
                });

                try {
                    const response = await fetch('https://cloudcomputing-jqrf.onrender.com/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ features: featuresArray })
                    });

                    const data = await response.json();
                    document.getElementById("result").innerText = 'Prediction: ' + JSON.stringify(data);
                } catch (error) {
                    document.getElementById("result").innerText = 'Error: ' + error;
                }
            });
        });
    </script>
    <style>
        :root {
            --primary-color: #3498db;
            --primary-dark: #2980b9;
            --secondary-color: #2ecc71;
            --text-color: #333333;
            --light-gray: #f5f7fa;
            --box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            color: var(--text-color);
            padding: 20px;
        }

        .container {
            background: white;
            border-radius: 12px;
            box-shadow: var(--box-shadow);
            width: 100%;
            max-width: 450px;
            overflow: hidden;
        }

        .header {
            background-color: var(--primary-color);
            color: white;
            padding: 20px;
            text-align: center;
        }

        .header h2 {
            margin: 0;
            font-weight: 600;
        }

        .form-container {
            padding: 30px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 500;
            color: #555;
        }

        input {
            width: 100%;
            padding: 12px;
            border: 1px solid #ddd;
            border-radius: 6px;
            font-size: 16px;
            transition: border 0.3s ease;
        }

        input:focus {
            outline: none;
            border-color: var(--primary-color);
            box-shadow: 0 0 0 2px rgba(52, 152, 219, 0.2);
        }

        button {
            width: 100%;
            background-color: var(--primary-color);
            color: white;
            border: none;
            border-radius: 6px;
            padding: 14px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.3s ease;
        }

        button:hover {
            background-color: var(--primary-dark);
        }

        #result {
            margin-top: 20px;
            padding: 15px;
            border-radius: 6px;
            background-color: var(--light-gray);
            font-weight: 500;
            min-height: 50px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .placeholder {
            color: #888;
            font-style: italic;
        }

        .instructions {
            margin-top: 20px;
            color: #666;
            font-size: 14px;
            line-height: 1.5;
        }

        @media (max-width: 500px) {
            .container {
                border-radius: 0;
                box-shadow: none;
            }

            .form-container {
                padding: 20px;
            }
        }
    </style>
</head>

<body>
    <div class="container">
        <div class="header">
            <h2>Drowsiness Prediction</h2>
        </div>
        <div class="form-container">
            <form id="predictForm">
                <div class="form-group">
                    <label for="features">Enter Features (comma-separated):</label>
                    <input type="text" id="features" placeholder="e.g. 0.1, 0.5, 0.7" required>
                </div>
                <button type="submit">Predict</button>
            </form>
            <div id="result" class="placeholder">Prediction results will appear here</div>
            <div class="instructions">
                <p>Please enter the feature values separated by commas. Make sure all values are numeric.</p>
            </div>
        </div>
    </div>
</body>

</html>
    """

# 🔹 API Endpoint for Prediction
@app.post("/predict")
def predict(data: dict):
    """
    JSON Input Format:
    {
      "features": [feature1, feature2, ..., featureN]
    }
    """
    try:
        features = data.get("features")
        
        # Validate input
        if features is None or not isinstance(features, list) or len(features) == 0:
            raise ValueError("Invalid input format. 'features' must be a list of numbers.")

        # Convert to numpy array
        input_data = np.array(features).reshape(1, -1)

        # Scale the input features
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(np.expand_dims(input_scaled, axis=-1))

        # Return result as boolean (true = drowsy, false = not drowsy)
        return {"drowsy": bool(prediction[0][0] > 0.5)}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# 🔹 Run Server (for local testing)
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
