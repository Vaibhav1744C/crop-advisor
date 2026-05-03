Requirements: Python 3.10 | app.py and crop_recommendation_model.pkl in the same folder

Step 1:
run a) python -m pip install streamlit joblib pandas numpy xgboost scikit-learn

or b) pip install streamlit joblib pandas numpy xgboost scikit-learn

Step 2:
run a) python -m streamlit run app.py

or b) streamlit run app.py


Datasources
1) gov
https://upag.gov.in/dash-reports/desdistrictwisecompletedatasetreport?rtab=Area%2C+Production+%26+Yield&rtype=reports

2)for crop Production
https://upag.gov.in/dash-reports/desdistrictwisecompletedatasetreport?rtab=Area%2C+Production+%26+Yield&rtype=reports

 predict('Maharashtra', 'NASHIK',    'Kharif', 1100, 27)
>> predict('Punjab',      'AMRITSAR',  'Rabi',   650,  20)
>> predict('West Bengal', 'MURSHIDABAD','Kharif', 1600, 28)
>> predict('Rajasthan',   'JODHPUR',   'Rabi',   400,  22)
>> predict('Kerala',      'KOZHIKODE', 'Kharif', 2800, 28)