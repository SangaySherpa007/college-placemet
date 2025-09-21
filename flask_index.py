from flask import Flask ,render_template ,request ,jsonify
import joblib
import pandas as pd

app = Flask(__name__)
local_Model = joblib.load('placement_Prediction.joblib')
@app.get('/')
def home():
    return  render_template('index.html')

@app.route('/Predict', methods=['POST'])
def postData():
    prediction = None
    cgpa = request.form.get("CGPA")
    internships = request.form.get("Internships")
    projects = request.form.get("Projects")
    aptitudeTestScore = request.form.get("AptitudeTestScore")
    softSkillsRating = request.form.get("SoftSkillsRating")
    ssc_Marks = request.form.get("SSC_Marks")
    formData = pd.DataFrame([{
       'CGPA': cgpa,
       'Internships': internships,
       'Projects': projects,
       'AptitudeTestScore': aptitudeTestScore,
       'SoftSkillsRating': softSkillsRating,
       'SSC_Marks': ssc_Marks
    }])
    y_pred= local_Model.predict(formData)
    print('y_pred',y_pred)
    if(y_pred[0] == 0):
      prediction = "UNPLACED"
    else:
        prediction = "PLACED"
    print("Input received:", cgpa, internships, projects,aptitudeTestScore,softSkillsRating,ssc_Marks)
    return render_template("results.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
