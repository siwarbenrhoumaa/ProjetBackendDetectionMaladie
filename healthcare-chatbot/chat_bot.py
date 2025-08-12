import re
import pandas as pd
import pyttsx3
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier, _tree
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
import csv
import warnings
from flask import Flask, request, jsonify
from flask_bcrypt import Bcrypt
from flask_jwt_extended import JWTManager, create_access_token
import pymysql

app = Flask(__name__)
app.config['JWT_SECRET_KEY'] = 'your_jwt_secret_key'  # Clé secrète pour les jetons JWT
bcrypt = Bcrypt(app)
jwt = JWTManager(app)

# Configuration de la base de données
db_config = {
    "host": "localhost",
    "user": "root",
    "password": "1234",
    "database": "restdb"
}

# Fonction pour se connecter à la base de données
def get_db_connection():
    connection = pymysql.connect(**db_config)
    return connection

@app.route('/')
def home():
    return "Welcome to the Medical Decision Support System!"

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Load training and testing data
training = pd.read_csv('Data/Training.csv')
testing = pd.read_csv('Data/Testing.csv')
cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

# Group the training data by prognosis
reduced_data = training.groupby(training['prognosis']).max()

# Encode the target labels
le = preprocessing.LabelEncoder()
le.fit(y)
y = le.transform(y)

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
testx = testing[cols]
testy = testing['prognosis']
testy = le.transform(testy)

# Train a DecisionTreeClassifier
clf1 = DecisionTreeClassifier()
clf = clf1.fit(x_train, y_train)

# Perform cross-validation and print the mean score
scores = cross_val_score(clf, x_test, y_test, cv=3)
print("Decision Tree Classifier mean cross-validation score:", scores.mean())

# Train a Support Vector Classifier and print the score
model = SVC()
model.fit(x_train, y_train)
print("SVM score:", model.score(x_test, y_test))

# Get feature importances from the Decision Tree
importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
features = cols

def readn(nstr):
    engine = pyttsx3.init()
    engine.setProperty('voice', "english+f5")
    engine.setProperty('rate', 130)
    engine.say(nstr)
    engine.runAndWait()
    engine.stop()

severityDictionary = dict()
description_list = dict()
precautionDictionary = dict()
symptoms_dict = {}

for index, symptom in enumerate(x):
    symptoms_dict[symptom] = index

def calc_condition(exp, days):
    total_severity = sum(severityDictionary.get(item, 0) for item in exp)
    if (total_severity * days) / (len(exp) + 1) > 13:
        return "You should take the consultation from a doctor."
    else:
        return "It might not be that bad but you should take precautions."

def getSeverityDict():
    global severityDictionary
    with open('MasterData/symptom_severity.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            if len(row) < 2:
                continue  # Skip rows that do not have enough columns
            try:
                severityDictionary[row[0]] = int(row[1])
            except ValueError:
                print(f"Skipping row with invalid data: {row}")

def getDescription():
    global description_list
    with open('MasterData/symptom_Description.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            if len(row) < 2:
                continue
            description_list[row[0]] = row[1]

def getprecautionDict():
    global precautionDictionary
    with open('MasterData/symptom_precaution.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            if len(row) < 5:
                continue
            precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]

def check_pattern(dis_list, inp):
    pred_list = []
    inp = inp.replace(' ', '_')
    patt = f"{inp}"
    regexp = re.compile(patt)
    pred_list = [item for item in dis_list if regexp.search(item)]
    if len(pred_list) > 0:
        return 1, pred_list
    else:
        return 0, []

def sec_predict(symptoms_exp):
    df = pd.read_csv('Data/Training.csv')
    X = df.iloc[:, :-1]
    y = df['prognosis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)
    rf_clf = DecisionTreeClassifier()
    rf_clf.fit(X_train, y_train)

    symptoms_dict = {symptom: index for index, symptom in enumerate(X.columns)}
    input_vector = np.zeros(len(symptoms_dict))
    for item in symptoms_exp:
        input_vector[symptoms_dict[item]] = 1

    return rf_clf.predict([input_vector])

def print_disease(node):
    node = node[0]
    val = node.nonzero() 
    disease = le.inverse_transform(val[0])
    return list(map(lambda x: x.strip(), list(disease)))

def extract_symptoms(text, symptoms_list):
    symptoms_found = []
    text = text.lower() 
    for symptom in symptoms_list:
        pattern = re.escape(symptom).replace('_', '[ _]')
        if re.search(r'\b' + pattern + r'\b', text):
            symptoms_found.append(symptom)
    return symptoms_found

# Use a session-like approach for storing symptoms temporarily
stored_symptoms = []

@app.route('/getData', methods=['GET'])
def getData():
    global stored_symptoms
    message = request.args.get('message', '').lower()
    user_symptoms = extract_symptoms(message, list(symptoms_dict.keys()))
    
    if user_symptoms:
        stored_symptoms = user_symptoms
        return jsonify({"response": "How many days have you been experiencing these symptoms?"})
    else:
        return greet()

@app.route('/getDays', methods=['Get'])
def getDays():
    global stored_symptoms
    message = request.args.get('message', '').lower()
    
    match = re.search(r'\d+', message)
    if match:
        num_days = int(match.group())
        
        if stored_symptoms:
            return {
                "symptoms": stored_symptoms,
                "numdays": num_days
            }
    else:
        return {"response": "Please provide the number of days."}

@app.route('/diagnose', methods=['POST'])
def diagnose():
    data = request.json
    print(data)
   
    num_days = data.get('num_days')
    user_symptoms = data.get('user_symptoms', [])
    response = data.get('response')
    print(num_days)
    if num_days is None or not user_symptoms:
        return {"error": "num_days and user_symptoms are required"}, 400
    
    tree_ = clf.tree_
    feature_name = [
        cols[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    symptoms_present = []
    getSeverityDict()
    getDescription()
    getprecautionDict()
    def recurse(node, depth):
        questions=[]
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            val = 1 if name in user_symptoms else 0
            if val <= threshold:
                return recurse(tree_.children_left[node], depth + 1)
            else:
                symptoms_present.append(name)
                return recurse(tree_.children_right[node], depth + 1)
        else:
            present_disease = print_disease(tree_.value[node])
            red_cols = reduced_data.columns
            symptoms_given = red_cols[reduced_data.loc[present_disease].values[0].nonzero()]

            # Éviter les répétitions dans les questions
            questions = [syms for syms in list(symptoms_given) if syms not in user_symptoms]

            symptoms_exp = [symptom for symptom in symptoms_given if symptom in user_symptoms]
            second_prediction = sec_predict(symptoms_exp)
            calc_message = calc_condition(symptoms_exp, num_days)

            diagnosis = {
                "primary_disease": present_disease[0],
                "secondary_disease": second_prediction[0] if present_disease[0] != second_prediction[0] else None,
                "description_primary": description_list.get(present_disease[0], "No description available"),
                "description_secondary": description_list.get(second_prediction[0], "No description available") if present_disease[0] != second_prediction[0] else None,
                "precautions": precautionDictionary.get(present_disease[0], ["No precautions available"]),
                "calculated_condition": calc_message
            }

            if response == "ok":
                return diagnosis
            elif response == "NO":
                return {"questions": questions}

    return recurse(0, 1) 


@app.route('/greet', methods=['GET'])
def greet():
    greeting = ['hello', 'hi','hii','hey','heyy','good morning','good afternoon','good evening','what\'s up']
    question = ['how are you', 'how do you do','how are u']
    positive_response = ['i\'m fine', 'i\'m good','i\'m great','i\'m perfect','fine','good', 'great', 'perfect','i\'m doing well', 'i\'m doing good']
    negative_response = ['i\'m not fine', 'i\'m not good','i\'m not great','i\'m not perfect','not fine','not good', 'not great','i\'m not doing well', 'i\'m not doing good','i\'m sick','i\'m ill']
    
    message = request.args.get('message', '').lower()
    reponse = ""

    for greet in greeting:
        pattern = re.escape(greet)
        if re.search(pattern, message):
            reponse += f"{greet.capitalize()}! "
            break
    
    for q in question:
        pattern = re.escape(q)
        if re.search(r'\b' + pattern + r'\b', message):
            reponse += "I'm doing great, thanks for asking! "
            break
            
    for nres in negative_response:
        pattern = re.escape(nres)
        if re.search(r'\b' + pattern + r'\b', message):
            reponse += "I'm sorry to hear that, "
            break
    
    for pres in positive_response:
        pattern = re.escape(pres)
        if re.search(r'\b' + pattern + r'\b', message):
            reponse += "Good, "
            break
            
    if reponse:
        reponse += "How can I help you today?"
        return jsonify({"response": reponse})
    else:
        return jsonify({"response": "Sorry, I can't understand you."})

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    email = data['email']
    password = data['password']

    # Vérifier si l'email existe déjà
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
    user = cursor.fetchone()
    if user:
        return jsonify({'error': 'Email already exists!'}), 400

    # Hachage du mot de passe
    hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

    # Insérer l'utilisateur dans la base de données
    cursor.execute("INSERT INTO users (email, password) VALUES (%s, %s)", (email, hashed_password))
    connection.commit()
    connection.close()

    return jsonify({'message': 'User registered successfully!'}), 201

# Route pour la connexion
@app.route('/login', methods=['POST'])
def login():
    data = request.json
    email = data['email']
    password = data['password']

    # Vérifier les informations d'identification
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
    user = cursor.fetchone()
    connection.close()

    if not user or not bcrypt.check_password_hash(user[2], password):
        return jsonify({'error': 'Invalid email or password!'}), 401

    # Créer un jeton JWT
    access_token = create_access_token(identity={'id': user[0], 'email': user[1]})
    return jsonify({'token': access_token}), 200




if __name__ == '__main__':
    getSeverityDict()
    getDescription()
    getprecautionDict()
    app.run(debug=True)
