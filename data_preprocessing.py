import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

data = pd.read_csv("data/telco-customer-churn.csv") 
print(data.head())

data['TotalCharges'] = data['TotalCharges'].replace(" ",np.nan)
print(data.isnull().sum())

data.dropna(subset=['TotalCharges'],inplace = True)
print(data.isnull().sum())

data['TotalCharges'] = data['TotalCharges'].astype(float)
print(data.dtypes)

data['Churn'] = data['Churn'].map({'Yes':1,'No':0})
print(data['Churn'].value_counts())

x = data.drop(['customerID','Churn'], axis=1)
y = data['Churn']

categorical_cols = x.select_dtypes(include=['object']).columns.tolist()
numerical_cols = x.select_dtypes(include=['int64','float64']).columns.tolist()

x_encoded = pd.get_dummies(x, columns=categorical_cols, drop_first=True)
print(x_encoded.head())

scaler = StandardScaler()
x_encoded[numerical_cols] = scaler.fit_transform(x_encoded[numerical_cols])
print(x_encoded.head())

x_train,x_test,y_train,y_test = train_test_split(x_encoded,y,test_size=0.2,random_state=42,stratify=y)
model = LogisticRegression(max_iter=1000)

model.fit(x_train,y_train)

predictions = model.predict(x_test)
accuracy = model.score(x_test,y_test)
print(f"Model Accuracy: {accuracy*100:.2f}%")
print(classification_report(y_test,predictions))

mat = confusion_matrix(y_test, predictions)
sns.heatmap(mat, annot=True,)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()