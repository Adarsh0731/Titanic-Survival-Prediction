from flask import Flask, render_template, request
import pickle
import numpy as np

# Load trained model
with open("titanic_model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        pclass = int(request.form['pclass'])
        sex = int(request.form['sex'])
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = float(request.form['fare'])
        embarked = int(request.form['embarked'])

        # Convert inputs into array
        data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])

        # Predict
        result = model.predict(data)[0]
        prediction = "Survived 😊" if result == 1 else "Did Not Survive 😔"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
