import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

data = pd.read_csv("data/telco-customer-churn.csv") 
print(data.head())

data['TotalCharges'] = data['TotalCharges'].replace(" ",np.nan)
print(data.isnull().sum())

data.dropna(subset=['TotalCharges'],inplace = True)
print(data.isnull().sum())