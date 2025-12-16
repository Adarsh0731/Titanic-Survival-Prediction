# 🚢 Titanic Survival Prediction – End-to-End ML Web Application

This project is a complete **machine learning + web application** that predicts whether a passenger survived the Titanic disaster based on their details.
It covers **data cleaning, model training, model saving, and deployment using Flask with an interactive HTML interface**.

---

## 📂 Project Structure

```
├── model_training.py     # Data cleaning + ML model training
├── titanic_model.pkl     # Saved trained ML model
├── app.py                # Flask backend application
├── templates/
│   └── index.html        # Frontend HTML UI
└── README.md             # Project documentation
```

---

## 📊 Dataset

* **Source:** Titanic Dataset
* **URL:** [https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
* **Target Variable:** `Survived` (0 = Did Not Survive, 1 = Survived)

---

## ⚙️ Step-by-Step Project Workflow

---

### **Step 1: Data Cleaning & Preprocessing (`model_training.py`)**

* Load Titanic dataset using **Pandas**
* Handle missing values:

  * `Age` → filled with **median**
  * `Embarked` → filled with **mode**
* Drop unnecessary columns:

  * `Cabin`, `Name`, `Ticket`, `PassengerId`
* Encode categorical features:

  * `Sex` → male = 0, female = 1
  * `Embarked` → S = 0, C = 1, Q = 2

---

### **Step 2: Model Training**

* Split data into **train (80%)** and **test (20%)**
* Train a **Logistic Regression** model
* Use `max_iter=1000` to ensure proper convergence

---

### **Step 3: Model Saving**

* Save the trained model using **pickle**
* Output file:

  ```
  titanic_model.pkl
  ```
* This allows reuse of the model without retraining

---

### **Step 4: Flask Backend (`app.py`)**

* Load the saved ML model
* Create a Flask web server
* Accept user inputs via HTML form
* Convert inputs into NumPy array
* Generate real-time predictions:

  * **Survived 😊**
  * **Did Not Survive 😔**

---

### **Step 5: Frontend UI (`index.html`)**

* Simple and clean HTML interface
* Input fields:

  * Passenger Class
  * Sex
  * Age
  * Siblings/Spouses
  * Parents/Children
  * Fare
  * Embarked Port
* Displays prediction result dynamically

---

## 🖥️ How to Run the Project Locally

### **1️⃣ Install Required Libraries**

```bash
pip install pandas numpy scikit-learn flask
```

---

### **2️⃣ Train the Model**

```bash
python model_training.py
```

✔ This will generate `titanic_model.pkl`

---

### **3️⃣ Run the Flask App**

```bash
python app.py
```

---

### **4️⃣ Open in Browser**

```
http://127.0.0.1:5000/
```

---

## 🧠 Machine Learning Algorithm Used

* **Logistic Regression**
* Simple, interpretable, and effective for binary classification problems
