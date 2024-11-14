import missingno as msno

import numpy as np
import matplotlib.pyplot as plt
import scipy
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import  KNeighborsRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import pandas as pd
import seaborn as sns
import time

def baselineModel():
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')
    #TODO: Entender Melhor o que é para fazer aqui: Drop the columns containing the features with missing data and the censored data points, or missing survival time. How many points are there left?
    print("Number of Data Points In The Beginning: ", df.shape[0])
    filtered_df = df.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    filtered_df = filtered_df[filtered_df['Censored'] == 0].drop(columns=['Unnamed: 0']) 
    filtered_df = filtered_df.dropna(subset=['SurvivalTime'])
    
    print("Number of Data Points: ", filtered_df.shape[0])
        
    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #sns.pairplot(filtered_df)
    
    X = filtered_df.drop(columns=['SurvivalTime', 'Censored']).dropna(axis=1)
    
    y = filtered_df.drop(columns=['Age', 'Gender', 'Stage', 'TreatmentType', 'Censored'])
    
    print(X.head)
    print(y.head)
    
    #barGraf = msno.bar(df)
    #msno.matrix(df)
    #msno.heatmap(df)
    #msno.dendrogram(df)
    plt.show()
    
def error_metric(y, y_hat, c):
    import numpy as np
    err = y-y_hat
    err = (1-c)*err**2 + c*np.maximum(0,err)**2
    return np.sum(err)/err.shape[0]

baselineModel()