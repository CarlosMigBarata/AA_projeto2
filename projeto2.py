import missingno as msno

import numpy as np
import matplotlib.pyplot as plt
import scipy
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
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
    #x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets_old(df)
    x_train, x_test, y_train, y_test = divide_data_sets_old(df)

    weights, bias, loss_history = train_with_gradient_descent_Loss(x_train, y_train, x_test, y_test)
    y_test_pred = np.dot(x_test, weights) + bias
    
    # Train and evaluate the model
    #model = linearRegressionTrainValTestSplit(x_train, y_train, x_val, y_val, x_test, y_test)
    #model = linearRegressionTrainTestXValidation(x_train, y_train, x_test, y_test)
    
    # Predict on the test set
    #y_test_pred = model.predict(x_test)
    #get_score(y_test, y_test_pred)


    # Save the predictions to a CSV file
    x_test = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/test_data.csv')
    x_test = x_test.drop(columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    #y_test_csv(model, x_test, 'baseline-submission-03.csv')

    weights, bias, loss_history = train_with_gradient_descent(x_train, y_train, x_test, y_test)

    y_test_pred = np.dot(x_test, weights) + bias
    save_predictions_to_csv(y_test_pred, 'cMSE-baseline-submission-00.csv')

    
    
    
def linearRegressionTrainValTestSplit(x_train, y_train, x_val, y_val, x_test, y_test):

    print("Linear Regression")
    #start_time = time.time()

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())
    ])

    pipeline.fit(x_train, y_train)

    # Predict on the validation data
    y_validation_pred = pipeline.predict(x_val)
    print("Validation cMSE: " + str(mean_squared_error(y_val, y_validation_pred).round(4)))
    # Predict on the test data
    y_test_pred = pipeline.predict(x_test)
    print("Test cMSE: " + str(mean_squared_error(y_test, y_test_pred).round(4)))

    #end_time = time.time()
    #print("--- Elapsed %s seconds to train the linear model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)
    plot_y_yhat(y_test.to_numpy(), y_test_pred)

    return pipeline

def linearRegressionTrainTestXValidation(x_train, y_train, x_test, y_test):

    print("Linear Regression")
    #start_time = time.time()

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())
    ])

    pipeline.fit(x_train, y_train)

    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')

    print(f"Cross-validation scores (MSE): {-cv_scores}")
    print(f"Mean CV MSE: {-cv_scores.mean():.4f}")

    #end_time = time.time()
    #print("--- Elapsed %s seconds to train the linear model---" % (end_time - start_time))

    plot_y_yhat(y_test.to_numpy(), cv_predicts)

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


    
def divide_data_sets_old(df): ## more updated?
    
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

    #print(X.head)
    #print(y.head)
    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #plt.show()

    # Split into train and remaining (test + validation)
    x_train, x_remain, y_train, y_remain = train_test_split(X, y, test_size=0.1)

    # Split remaining into validation and test sets
    #x_val, x_test, y_val, y_test = train_test_split(x_remain, y_remain, test_size=0.5)

    print(f"Training set size: {x_train.shape[0]}")
    #print(f"Validation set size: {x_val.shape[0]}")
   # print(f"Test set size: {x_test.shape[0]}")

    #print(f"Percentage of Training Data: {train_size*100}%")
    #print(f"Percentage of Validation Data: {val_size*100}%")
    #print(f"Percentage of Test Data: {(1-train_size-val_size)*100}%")
    #x_train, x_temp, y_train, y_temp = train_test_split(X,y,train_size=train_size)
    #x_val, x_test, y_val, y_test= train_test_split(x_temp,y_temp,train_size=val_size)

    return x_train, x_remain, y_train, y_remain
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

def compute_cmse_gradient(y_true, y_pred, c):
    """
    Compute the gradient of the cMSE loss with respect to predictions.
    """
    N = len(y_true)
    grad = np.zeros_like(y_pred)
    
    for i in range(N):
        if c[i] == 0:  # Uncensored
            grad[i] = 2 * (y_pred[i] - y_true[i])
        else:  # Censored
            grad[i] = 2 * max(0, y_pred[i] - y_true[i])
    
    return grad / N

def gradient_descent(X, y, c, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0):
    """
    Gradient Descent with Lasso and Ridge regularization.
    """
    m, n = X.shape
    weights = np.zeros(n)
    bias = 0
    loss_history = []

    y = np.array(y).flatten()

    for _ in range(n_iter):
        y_pred = np.dot(X, weights) + bias
        y_pred = np.array(y_pred).flatten()
        error = y - y_pred
        
        # Compute cMSE gradient
        grad_w = -np.dot(X.T, compute_cmse_gradient(y, y_pred, c))
        grad_b = -np.sum(compute_cmse_gradient(y, y_pred, c))
        
        # Add Ridge and Lasso regularization terms
        grad_w += lambda_ridge * 2 * weights  # Ridge
        #grad_w += lambda_lasso * np.sign(weights)  # Lasso

        # Update weights and bias
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

        # Compute loss
        loss = np.mean((1 - c) * error**2 + c * np.maximum(0, error)**2)
        loss += lambda_ridge * np.sum(weights**2) + lambda_lasso * np.sum(np.abs(weights))
        loss_history.append(loss)
    
    return weights, bias, loss_history

def train_with_gradient_descent_Loss(x_train, y_train, x_test, y_test, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0):
    """
    Train the model using gradient descent and cMSE loss.
    """
    # Extract censoring information
    c_train = np.zeros_like(y_train)  
    c_test = np.zeros_like(y_test)   
    
    # Standardize features
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # Train using gradient descent
    weights, bias, loss_history = gradient_descent(
        X=x_train, y=y_train, c=c_train,
        learning_rate=learning_rate, n_iter=n_iter,
        lambda_ridge=lambda_ridge, lambda_lasso=lambda_lasso
    )

    # Plot loss history
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(loss_history)), loss_history, label="Loss over Iterations")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.title("Loss History")
    plt.legend()
    plt.show()

    # Evaluate on the test set
    y_pred_test = np.dot(x_test, weights) + bias
    test_loss = np.mean((1 - c_test) * (y_test.to_numpy().flatten() - y_pred_test)**2 + c_test * np.maximum(0, y_test.to_numpy().flatten() - y_pred_test)**2)
    print(f"Test Loss (cMSE): {test_loss:.4f}")

    # Return the trained weights and bias
    return weights, bias, loss_history

def train_with_gradient_descent(x_train, y_train, x_test, y_test, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0):
    """
    Train the model using gradient descent and cMSE loss.
    """
    # Extract censoring information
    c_train = np.zeros_like(y_train)  
    c_test = np.zeros_like(y_test)   
    
    # Standardize features
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # Train using gradient descent
    weights, bias, loss_history = gradient_descent(
        X=x_train, y=y_train, c=c_train,
        learning_rate=learning_rate, n_iter=n_iter,
        lambda_ridge=lambda_ridge, lambda_lasso=lambda_lasso
    )

    # Plot loss history
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(loss_history)), loss_history, label="Loss over Iterations")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.title("Loss History")
    plt.legend()
    plt.show()

    # Evaluate on the test set
    y_pred_test = np.dot(x_test, weights) + bias
    #test_loss = np.mean((1 - c_test) * (y_test.to_numpy().flatten() - y_pred_test)**2 + c_test * np.maximum(0, y_test.to_numpy().flatten() - y_pred_test)**2)
    #print(f"Test Loss (cMSE): {test_loss:.4f}")

    # Return the trained weights and bias
    return weights, bias, loss_history

def save_predictions_to_csv(y_pred, file_name):
    """
    Save predictions to a CSV file in the required format.
    """
    y_pred_df = pd.DataFrame(y_pred, columns=["0"])
    y_pred_df.index.name = "id"
    y_pred_df.to_csv(file_name)



runModel()