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
import matplotlib


def runModel():
    baselineModel()

def baselineModel():
        # Load the dataset
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')
    
    # Visualize missing data
    #visualize_missing_data(df)
    
    # Prepare data for training
    #x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets_old(df, 0.8, 0.5)~
    x_train, x_val, y_train, y_val = divide_data_sets_old(df, 0.8, 0.5)
    
    # Train and evaluate the model
    model = linearRegression(x_train, y_train, x_val, y_val)
    
    # Predict on the test set
    #y_test_pred = model.predict(x_test)
    #get_score(y_test, y_test_pred)


    # Save the predictions to a CSV file
    x_test = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/test_data.csv')
    x_test = x_test.drop(columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    y_test_csv(model, x_test, 'baseline-submission-01.csv')

    
    
    
def linearRegression(x_train, y_train, x_val, y_val):

    print("Linear Regression")
    start_time = time.time()

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())
    ])

    pipeline.fit(x_train, y_train)

    # Predict on the validation data
    y_validation_pred = pipeline.predict(x_val)

    print("Calculated cMSE: " + str(mean_squared_error(y_val, y_validation_pred)))
    #rmse(y_val, y_validation_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the linear model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)

    return pipeline
        
def plot_y_yhat(y_test, y_pred, plot_title="plot"):
    # Limit the number of points for visualization
    MAX = 500
    if len(y_test) > MAX:
        idx = np.random.choice(len(y_test), MAX, replace=False)
    else:
        idx = np.arange(len(y_test))

    plt.figure(figsize=(10, 10))

    # Scatter plot for true vs predicted
    x0 = np.min(y_test[idx])
    x1 = np.max(y_test[idx])
    plt.scatter(y_test[idx], y_pred[idx], alpha=0.7, label="Predictions")
    plt.plot([x0, x1], [x0, x1], color='red', linestyle='--', label="Ideal Fit")
    plt.xlabel('True Survival Time')
    plt.ylabel('Predicted Survival Time')
    plt.title("True vs Predicted Survival Time")
    plt.legend()
    plt.grid()

    plt.savefig(plot_title + '.pdf')
    plt.show()
    
def divide_data_sets(df, train_size, val_size):
    """Prepare the dataset by dropping unnecessary columns and handling missing data."""
    # Drop index column
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    
    # Drop rows with missing target values
    df = df.dropna(subset=['SurvivalTime'])
    
    # Fill missing values in feature columns with median values
    for column in ['GeneticRisk', 'ComorbidityIndex', 'TreatmentResponse']:
        df[column] = df[column].fillna(df[column].median())

    # Define features (x) and target (y)
    x = df.drop(columns=['SurvivalTime', 'Censored'])
    y = df['SurvivalTime']

    # Split the data into training, validation, and test sets
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, train_size=train_size, random_state=42)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=val_size / (1 - train_size), random_state=42)
    
    return x_train, x_val, x_test, y_train, y_val, y_test


    
def divide_data_sets_old(df, train_size, val_size): ## more updated?
    
    #TODO: Entender Melhor o que é para fazer aqui: Drop the columns containing the features with missing data and the censored data points, or missing survival time. How many points are there left?
    print("Number of Data Points In The Beginning: ", df.shape[0])
    filtered_df = df.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    filtered_df = filtered_df[filtered_df['Censored'] == 0].drop(columns=['Unnamed: 0']) 
    filtered_df = filtered_df.dropna(subset=['SurvivalTime'])

    print("Number of Filtered Data Points: ", filtered_df.shape[0])

    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #sns.pairplot(filtered_df)

    X = filtered_df.drop(columns=['SurvivalTime', 'Censored']).dropna(axis=1)

    y = filtered_df.drop(columns=['Age', 'Gender', 'Stage', 'TreatmentType', 'Censored'])

    print(X.head)
    print(y.head)
    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #plt.show()

    print(f"Percentage of Training Data: {train_size*100}%")
    print(f"Percentage of Validation Data: {val_size*100}%")
    #print(f"Percentage of Test Data: {(1-train_size-val_size)*100}%")
    x_train, x_temp, y_train, y_temp = train_test_split(X,y,train_size=train_size)
    #x_val, x_test, y_val, y_test= train_test_split(x_temp,y_temp,train_size=val_size)

    return x_train, x_temp, y_train, y_temp 
    #return x_train, x_val, x_test, y_train, y_val, y_test  
    
def y_test_csv(model,x_test,file_name):
    y_test_pred = model.predict(x_test)
    #print("Calculated TestFile cMSE: " + mean_squared_error(y_test_pred))
    y_test_pred = pd.DataFrame(y_test_pred).rename(columns={0:'0'})
    y_test_pred.index.name = 'id'

    y_test_pred.to_csv(file_name)
    
def error_metric(y, y_hat, c):
    import numpy as np
    err = y-y_hat
    err = (1-c)*err**2 + c*np.maximum(0,err)**2
    return np.sum(err)/err.shape[0]

def rmse(y, y_pred):
    return np.sqrt(mean_squared_error(y,y_pred))

def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))
    
def visualize_missing_data(df):
    """Visualize missing data using missingno."""
    #msno.bar(df)
    #msno.matrix(df)
    #msno.heatmap(df)
    #msno.dendrogram(df)

    # Plotting the distribution of SurvivalTime
    #plt.figure(figsize=(12, 6))

    # Histogram
    #plt.subplot(1, 2, 1)
    #plt.hist(df['SurvivalTime'].dropna(), bins=20, color='skyblue', edgecolor='black')
    #plt.title('Histogram of Survival Time')
    #plt.xlabel('Survival Time')
    #plt.ylabel('Frequency')
    plt.show()



runModel()