import missingno as msno

import numpy as np
import matplotlib.pyplot as plt
import scipy
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import  KNeighborsRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, SimpleImputer,IterativeImputer
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.base import BaseEstimator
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
    x_train, x_test, y_train, y_test, c_train, c_test = divide_data_sets(df)

    #cmse_scores = run_multiple_gradient_descent_runs(df, n_runs=10, learning_rate=0.01, n_iter=100)
    #cmse_scores = run_k_fold_cross_validation(df, n_splits=10, learning_rate=0.01, n_iter=100, lambda_ridge=0.1, lambda_lasso=0.1)
    weights, bias, loss_history, test_loss = train_with_gradient_descent_Loss(x_train, x_test, y_train, y_test, c_train, c_test, 
                                                                    learning_rate=0.001, n_iter=10000, lambda_ridge=0.01, lambda_lasso=0.01)

    # Train and evaluate the model
    #model = linearRegressionTrainValTestSplit(x_train, y_train, x_val, y_val, x_test, y_test)
    #model = linearRegressionTrainTestXValidation(x_train, y_train, x_test, y_test)
    #model = validate_poly_regression(x_train, y_train, x_test, y_test)
    #run_poly_regression_for_multiple_degrees(df, range(1,4), 10)
    #model = validate_knn_regression(x_train, y_train, x_test, y_test)
    #k_values = [5, 10, 30, 50, 100]
    #run_knn_multiple_times(df, k_values, 10)


    # Save the predictions to a CSV file
    #x_test_data = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/test_data.csv')
    #x_test_data = x_test_data.drop(columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    #y_test_csv(model, x_test_data, 'Nonlinear-submission-03.csv')

    x_test_data = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/test_data.csv')
    x_test_data = x_test_data.drop(columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    y_test_pred = np.dot(x_test_data, weights) + bias
    save_predictions_to_csv(y_test_pred, 'cMSE-baseline-submission-10.csv') 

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

def divide_data_sets(df):

    print("Number of Data Points In The Beginning: ", df.shape[0])
    filtered_df = df.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    #filtered_df = filtered_df[filtered_df['Censored'] == 0].drop(columns=['Unnamed: 0'])
    filtered_df = filtered_df.dropna(subset=['SurvivalTime'])

    print("Number of Filtered Data Points: ", filtered_df.shape[0])

    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #sns.pairplot(filtered_df)
    
    features = ['Age', 'Gender', 'Stage', 'TreatmentType']
    target = 'SurvivalTime'
    censor_col = 'Censored'
    
    X = filtered_df[features].values
    y = filtered_df[target].values
    c = filtered_df[censor_col].values

    #X = filtered_df.drop(columns=['SurvivalTime', 'Censored']).dropna(axis=1)

    #y = filtered_df.drop(columns=['Age', 'Gender', 'Stage', 'TreatmentType', 'Censored'])

    #print(X.head)
    #print(y.head)
    #sns.pairplot(filtered_df, y_vars=['SurvivalTime'])
    #plt.show()

    # Split into train and remaining (test + validation)
    #x_train, x_remain, y_train, y_remain = train_test_split(X, y, test_size=0.1)
    x_train, x_test, y_train, y_test, c_train, c_test = train_test_split(X, y, c, test_size=0.1)

    # Split remaining into validation and test sets
    #x_val, x_test, y_val, y_test = train_test_split(x_remain, y_remain, test_size=0.5)

    print(f"Training set size: {x_train.shape[0]}")
    #print(f"Validation set size: {x_val.shape[0]}")
    #print(f"Test set size: {x_test.shape[0]}")

    #print(f"Percentage of Training Data: {train_size*100}%")
    #print(f"Percentage of Validation Data: {val_size*100}%")
    #print(f"Percentage of Test Data: {(1-train_size-val_size)*100}%")
    #x_train, x_temp, y_train, y_temp = train_test_split(X,y,train_size=train_size)
    #x_val, x_test, y_val, y_test= train_test_split(x_temp,y_temp,train_size=val_size)

    #return x_train, x_remain, y_train, y_remain
    return x_train, x_test, y_train, y_test, c_train, c_test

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

def gradient_descent(X, y, c, learning_rate=0.01, n_iter=100, lambda_ridge=0.01, lambda_lasso=0):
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
        grad_w = np.dot(X.T, compute_cmse_gradient(y, y_pred, c))
        grad_b = np.sum(compute_cmse_gradient(y, y_pred, c))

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

def train_with_gradient_descent_Loss(x_train, x_test, y_train, y_test, c_train, c_test, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0):
    """
    Train the model using gradient descent and cMSE loss.
    """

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
    test_loss = np.mean((1 - c_test) * (y_test.flatten() - y_pred_test)**2 + c_test * np.maximum(0, y_test.flatten() - y_pred_test)**2)
    print(f"Test Loss (cMSE): {test_loss:.4f}")

    # Return the trained weights and bias
    return weights, bias, loss_history, test_loss

def save_predictions_to_csv(y_pred, file_name):
    """
    Save predictions to a CSV file in the required format.
    """
    y_pred_df = pd.DataFrame(y_pred, columns=["0"])
    y_pred_df.index.name = "id"
    y_pred_df.to_csv(file_name)

def run_multiple_gradient_descent_runs(
    df, n_runs=10, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0
):
    """
    Train the model multiple times on different data subsets and analyze cMSE performance.
    """
    cmse_scores = []

    for run in range(n_runs):
        print(f"Run {run + 1}/{n_runs}")

        # Split the dataset randomly for this run
        x_train, x_test, y_train, y_test, c_train, c_test = divide_data_sets(df)

        # Train the model using gradient descent
        weights, bias, loss_history = train_with_gradient_descent_Loss(
            x_train, x_test, y_train, y_test, c_train, c_test,
            learning_rate=learning_rate, n_iter=n_iter,
            lambda_ridge=lambda_ridge, lambda_lasso=lambda_lasso
        )

        # Compute predictions on the test set
        y_test_pred = np.dot(x_test, weights) + bias

        # Compute cMSE for this run
        cmse_score = error_metric(y_test.flatten(), y_test_pred, c_test)
        cmse_scores.append(cmse_score)

        print(f"Run {run + 1} cMSE: {cmse_score:.4f}")

    # Plot the cMSE scores for all runs
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, n_runs + 1), cmse_scores, marker='o', linestyle='-', color='b')
    plt.xlabel("Run")
    plt.ylabel("cMSE")
    plt.title("cMSE Performance Across Multiple Runs")
    plt.grid()
    plt.show()

    # Return the cMSE scores for further analysis if needed
    return cmse_scores

def run_k_fold_cross_validation(
    df, n_splits=10, learning_rate=0.01, n_iter=100, lambda_ridge=0, lambda_lasso=0
):
    """
    Perform k-fold cross-validation and analyze cMSE performance.
    """
    kf = KFold(n_splits=n_splits, shuffle=True)
    cmse_scores = []

    filtered_df = df.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    filtered_df = filtered_df.dropna(subset=['SurvivalTime'])

    # Extract features, targets, and censoring column
    features = ['Age', 'Gender', 'Stage', 'TreatmentType', 'Censored']
    target = 'SurvivalTime'
    censor_col = 'Censored'
    
    X = filtered_df[features].values
    y = filtered_df[target].values
    c = filtered_df[censor_col].values

    fold = 1
    for train_index, test_index in kf.split(X):
        print(f"Fold {fold}/{n_splits}")

        # Split data into training and testing for this fold
        x_train, x_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        c_train, c_test = c[train_index], c[test_index]

        # Train the model using gradient descent
        weights, bias, loss_history, test_loss = train_with_gradient_descent_Loss(
            x_train, x_test, y_train, y_test, c_train, c_test,
            learning_rate=learning_rate, n_iter=n_iter,
            lambda_ridge=lambda_ridge, lambda_lasso=lambda_lasso
        )

        # Compute predictions on the test set
        #y_test_pred = np.dot(x_test, weights) + bias

        # Compute cMSE for this fold
        #cmse_score = error_metric(y_test.flatten(), y_test_pred, c_test)
        cmse_scores.append(test_loss)

        #print(f"Fold {fold} cMSE: {cmse_score:.4f}")
        fold += 1

    # Plot the cMSE scores for all folds
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, n_splits + 1), cmse_scores, marker='o', linestyle='-', color='b')
    plt.xlabel("Fold")
    plt.ylabel("cMSE")
    plt.title(f"{n_splits}-Fold Cross-Validation: cMSE Loss Performance")
    plt.grid()
    plt.show()

    # Return the cMSE scores for further analysis if needed
    print(f"Mean cMSE: {np.mean(cmse_scores):.4f}")
    print(f"Standard Deviation of cMSE: {np.std(cmse_scores):.4f}")
    return cmse_scores

    
runModel()