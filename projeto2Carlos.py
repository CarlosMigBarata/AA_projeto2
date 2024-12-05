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
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, SimpleImputer,IterativeImputer
import pandas as pd
import seaborn as sns
import time
import matplotlib

from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor
import catboost
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import GridSearchCV
from lifelines.utils import concordance_index

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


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

    #weights, bias, loss_history = train_with_gradient_descent_Loss(x_train, y_train, x_test, y_test)
    #y_test_pred = np.dot(x_test, weights) + bias

    # Train and evaluate the model
    #model = linearRegressionTrainValTestSplit(x_train, y_train, x_val, y_val, x_test, y_test)
    model = linearRegressionTrainTestXValidation(x_train, y_train, x_test, y_test)
    #model = validate_poly_regression(x_train, y_train, x_test, y_test)
    #run_poly_regression_for_multiple_degrees(df, range(1,4), 10)
    #model = validate_knn_regression(x_train, y_train, x_test, y_test)
    #k_values = [5, 10, 30, 50, 100]
    #run_knn_multiple_times(df, k_values, 10)


    # Save the predictions to a CSV file
    #x_test_data = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/test_data.csv')
    #x_test_data = x_test_data.drop(columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    #y_test_csv(model, x_test_data, 'Nonlinear-submission-03.csv')

    #weights, bias, loss_history = train_with_gradient_descent(x_train, y_train, x_test, y_test)

    #y_test_pred = np.dot(x_test, weights) + bias
    #save_predictions_to_csv(y_test_pred, 'cMSE-baseline-submission-00.csv')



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

    #plot_y_yhat(y_test.to_numpy(), cv_predicts)

    return pipeline, -cv_scores.mean()
    
    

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

def divide_data_sets_and_create_pool(df, cat_features):
    # Initial data processing
    print("Number of Data Points In The Beginning: ", df.shape[0])
    
    # Drop unwanted columns and filter rows with missing values or censored data
    filtered_df = df.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
    filtered_df = filtered_df.drop(columns=['Unnamed: 0'], errors='ignore')
    filtered_df = filtered_df.dropna(subset=['SurvivalTime'])

    print("Number of Filtered Data Points: ", filtered_df.shape[0])

    # Features (X) and target (y)
    X = filtered_df.drop(columns=['SurvivalTime', 'Censored']).dropna(axis=1)
    y = np.column_stack((filtered_df['SurvivalTime'], filtered_df['Censored']))  # Return both SurvivalTime and Censored
    
    # Split into train and remaining (test + validation)
    x_train, x_remain, y_train, y_remain = train_test_split(X, y, test_size=0.1)

    print(f"Training set size: {x_train.shape[0]}")
    
    # Create the train pool
    train_pool = Pool(x_train, label=y_train, cat_features=cat_features)
    
    return x_train, x_remain, y_train, y_remain, train_pool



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

def validate_poly_regressions(x_train, y_train, x_val, y_val, degrees=range(1, 5), regressor=None, max_features=None):
    start_time = time.time()

    # Default regressor (RidgeCV with defined alphas)
    if regressor is None:
        regressor = RidgeCV(alphas=[1e-4, 1e-3, 1e-2, 1e-1])

    smallest_mse = float('inf')

    for degree in degrees:
        pipeline = make_pipeline(PolynomialFeatures(degree), regressor)

        pipeline.fit(x_train, y_train)

        print(f'DEGREE {degree}\nno. of features: {pipeline.named_steps["polynomialfeatures"].n_output_features_}')

        # Cross-validation
        cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
        cv_scores_mean = -cv_scores.mean()

        print(f"Cross-validation scores (MSE): {-cv_scores}")
        print(f"Mean CV MSE: {cv_scores_mean}")

        # Check if this model has the smallest MSE
        if cv_scores_mean < smallest_mse:
            smallest_mse = cv_scores_mean
            best_model = pipeline
            best_degree = degree

        # Plot results for each degree
        plot_y_yhat(y_val.to_numpy(), cv_predicts)

    end_time = time.time()
    print(f"--- Elapsed {end_time - start_time} seconds to train the polynomial model---")

    print(f'The Best Degree is: {best_degree}, with validation error: {smallest_mse}')
    print(f"The Best Model is: {best_model}")

    return best_model

def validate_poly_regression(x_train, y_train, x_val, y_val, degree=2, regressor=None, max_features=None):
    start_time = time.time()

    # Default regressor (RidgeCV with defined alphas)
    if regressor is None:
        regressor = LassoCV(alphas=[1e-4, 1e-3, 1e-2, 1e-1], cv=10, max_iter=10000)

    smallest_mse = float('inf')

    pipeline = make_pipeline(PolynomialFeatures(degree), regressor)

    pipeline.fit(x_train, y_train)

    print(f'DEGREE {degree}\nno. of features: {pipeline.named_steps["polynomialfeatures"].n_output_features_}')

    # Cross-validation
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()

    print(f"Cross-validation scores (MSE): {-cv_scores}")
    print(f"Mean CV MSE: {cv_scores_mean}")


    # Plot results for each degree
    #plot_y_yhat(y_val.to_numpy(), cv_predicts)

    end_time = time.time()
    print(f"--- Elapsed {end_time - start_time} seconds to train the polynomial model---")

    return pipeline, cv_scores_mean

def run_poly_regression_for_multiple_degrees(df, degree_range, num_runs):
    """
    Run polynomial regression for a range of degrees and visualize the results.
    """
    all_results = []

    for run in range(num_runs):
        print(f"\nRunning Polynomial regression for run {run + 1}/{num_runs}")

        x_train, x_test, y_train, y_test = divide_data_sets_old(df)

        run_results = []

        for degree in degree_range:
            print(f"\nRunning polynomial regression for degree = {degree}")
            pipeline = validate_poly_regression(x_train, y_train, x_test, y_test, degree=degree)

            # Collect mean CV MSE for this degree
            cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
            mean_cv_mse = -cv_scores.mean()
            run_results.append(mean_cv_mse)

        all_results.append(run_results)

    # Convert results to DataFrame for easy handling
    results_df = pd.DataFrame(all_results).T  # Transpose to have k values as rows

    # Plot the graph
    plt.figure(figsize=(10, 6))
    for run in range(num_runs):
        plt.plot(degree_range, results_df[run], marker='o', label=f'Run {run + 1}')

    plt.xlabel('Degree')
    plt.ylabel('Mean CV MSE')
    plt.title(f'Mean CV MSE vs. Degree for Polynomial ({num_runs} Runs)')
    plt.xticks(degree_range)
    plt.grid()
    plt.legend(title='Runs')
    plt.show()

def validate_knn_regression(x_train, y_train, x_val, y_val, k=30):
    print("K-Nearest Neighbors Regressor")

    start_time = time.time()

    pipeline = make_pipeline(KNeighborsRegressor(n_neighbors=k))

    pipeline.fit(x_train, y_train)

    # Cross-validation
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()

    print(f"Cross-validation scores (MSE): {-cv_scores}")
    print(f"Mean CV MSE: {cv_scores_mean}")

    print("Number of Neighbors = " + str(k))

    end_time = time.time()
    print("--- Elapsed %s seconds to train the KNN model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), cv_predicts)

    return pipeline

def validate_knn_with_different_k(x_train, y_train, x_val, y_val, k_values):
    """Run KNN regression for different values of k and plot histogram of MSE."""
    mse_scores = []  # To store mean MSE for each k
    k_neighbors = []  # To store k values for labeling

    for k in k_values:
        print(f"Running KNN with k={k}")
        # Use the existing validate_knn_regression function
        pipeline = make_pipeline(KNeighborsRegressor(n_neighbors=k))
        pipeline.fit(x_train, y_train)

        # Cross-validation
        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
        mean_cv_mse = -cv_scores.mean()

        print(f"Mean CV MSE for k={k}: {mean_cv_mse}")

        # Store results
        mse_scores.append(mean_cv_mse)
        k_neighbors.append(k)

    # Plot the histogram
    plt.figure(figsize=(10, 6))
    plt.bar(k_neighbors, mse_scores, color='skyblue', edgecolor='black')
    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Mean Cross-Validation MSE')
    plt.title('KNN Performance for Different k-values')
    plt.xticks(k_neighbors)  # Label bars with k values
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    return mse_scores

def run_knn_multiple_times(df, k_range, num_runs=10):
    """
    Run KNN for a range of k values multiple times and visualize the results.
    Each line in the plot represents one run.
    """
    all_results = []

    for run in range(num_runs):
        print(f"\nRunning KNN regression for run {run + 1}/{num_runs}")

        x_train, x_test, y_train, y_test = divide_data_sets_old(df)

        run_results = []

        for k in k_range:
            print(f"  Running KNN for k = {k}")

            # Initialize KNN Regressor
            knn_regressor = KNeighborsRegressor(n_neighbors=k)

            # Cross-validation to compute MSE
            cv_scores = cross_val_score(knn_regressor, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
            mean_cv_mse = -cv_scores.mean()  # Take the mean of negative MSE scores
            run_results.append(mean_cv_mse)

        all_results.append(run_results)

    # Convert results to DataFrame for easy handling
    results_df = pd.DataFrame(all_results).T  # Transpose to have k values as rows

    # Plot the graph
    plt.figure(figsize=(10, 6))
    for run in range(num_runs):
        plt.plot(k_range, results_df[run], marker='o', label=f'Run {run + 1}')

    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Mean CV MSE')
    plt.title(f'Mean CV MSE vs. Number of Neighbors (k) for KNN ({num_runs} Runs)')
    plt.xticks(k_range)
    plt.grid()
    plt.legend(title='Runs')
    plt.show()

def task3_1():
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')

    #É preciso fazer split antes do impute
    X = df.drop(columns=['SurvivalTime','Censored'])
    y = df[['SurvivalTime']]

    #80% train 10% validation 10% test
    x_train, x_test, y_train, y_test = train_test_split(X,y, train_size=0.9)
    #x_val, x_test, y_val, y_test = train_test_split(x_temp,y_temp, test_size=0.5)

    split = [x_train, y_train, x_test, y_test]

    diconst = impute_dfs(split,'constant')
    dimean = impute_dfs(split,'mean')
    diknn = impute_dfs(split,'knn')
    diiter = impute_dfs(split,'iterative')


    print('### cMSE test set ###')
    print('BASELINE MODEL (LINEAR REGRESSION)')
    print('# df imputed with zeros #')    
    execute_and_plot_10_runs(run_task ,runs=10)
    
    print('# df imputed with the mean #')
    #linearRegressionTrainTestXValidation(dimean[0],dimean[1],dimean[2],dimean[3])
    
    print('# df imputed knn #')
    #linearRegressionTrainTestXValidation(diknn[0],diknn[1],diknn[2],diknn[3])
    
    print('# df imputed iterative #')
    #linearRegressionTrainTestXValidation(diiter[0],diiter[1],diiter[2],diiter[3])
    




def impute_df(x, imputer_name):
    if imputer_name == 'constant' or imputer_name == 'mean':
        imputer = SimpleImputer(missing_values=np.nan, add_indicator=False, strategy=imputer_name, fill_value=0)
    elif imputer_name == 'knn':
        imputer = KNNImputer(missing_values=np.nan, add_indicator=False)
    elif imputer_name == 'iterative':
        imputer = IterativeImputer(missing_values=np.nan, add_indicator=False, n_nearest_features=3, max_iter=1)

    df = imputer.fit_transform(x)
    df = pd.DataFrame(df,columns=x.columns,index=x.index)
    return df

def impute_dfs(dfs, imputer_name):
    result = []
    for df in dfs:
        result.append(impute_df(df, imputer_name))

    return result

# Define a wrapper function for task execution
def run_task(model='none'):
    """
    Executes a single iteration of the linear regression task 
    and returns the test score.
    """
    # Load the data
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')

    # Split data
    x_train, x_test, y_train, y_test = divide_data_sets_old(df)
    #x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5)
    
        # Prepare data (removing unnecessary columns)
    cat_features = ['Gender', 'Stage', 'TreatmentType']

    # Impute missing data (replace with your specific logic)
    split = [x_train, y_train, x_test, y_test]
    
    diconst = impute_dfs(split, 'constant')
    dimean = impute_dfs(split,'mean')
    diknn = impute_dfs(split,'knn')
    diiter = impute_dfs(split,'iterative')
    
    x_train, x_test, y_train, y_test, train_pool = divide_data_sets_and_create_pool(df, cat_features)

    # Run linear regression and return the test score
    #pipeline, mean = linearRegressionTrainTestXValidation(split[0], split[1], split[2], split[3])
    
    #pipeline, mean = validate_poly_regression(diknn[0], diknn[1], diknn[2], diknn[3])
    
    #pipeline, mean = train_hist_gradient_boosting(split[0], split[1], split[2], split[3])
    
    pipeline, mean = train_catboost(diknn[0], diknn[1], diknn[2], diknn[3])
    
    #pipeline, mean = train_decision_tree(split[0], split[1], split[2], split[3])
    
    #pipeline, mean = train_random_forest(split[0], split[1], split[2], split[3])
    
    #mean = catBoostRegAFT(x_train, y_train, x_test, y_test)
    
    #mean = useModel(model, x_train, y_train, x_test ,y_test)
    
    return mean

def execute_and_plot_10_runs(task_function, runs=10, model='none'):
    """
    Executes a function 10 times and plots the results.

    Args:
        task_function: The function to execute, which must return a test score each time.
        runs (int): Number of executions (default is 10).

    Returns:
        None
    """
    scores = []

    for i in range(runs):
        print(f"Run {i+1}/{runs}")
        score = task_function(model)
        scores.append(score)
        print(f"Run {i+1} test score: {score:.4f}")
    
    # Convert to numpy array for easier analysis
    scores = np.array(scores)
    
    scores_series = pd.Series(scores)
    
    # Calculate statistics
    stats = {
        "Mean": scores_series.mean(),
        "Median": scores_series.median(),
        "Minimum": scores_series.min(),
        "Maximum": scores_series.max(),
        "Standard Deviation": scores_series.std()
    }
    
    # Convert statistics into a DataFrame
    stats_table = pd.DataFrame(stats, index=["Error Statistics"])
    
    print(stats_table)
    
    # Plot the results
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, runs + 1), scores, marker='o', label="Test Scores")
    plt.axhline(y=scores.mean(), color='r', linestyle='--', label=f"Score: {scores.mean():.4f}")
    plt.title("Test Scores Across 10 Runs")
    plt.xlabel("Run")
    plt.ylabel("Score")
    plt.xticks(range(1, runs + 1))
    plt.legend()
    plt.grid(True)
    plt.show()


def train_hist_gradient_boosting(x_train, y_train, x_test, y_test):
    """
    Train and evaluate the HistGradientBoostingRegressor model.
    """
    print("Training HistGradientBoostingRegressor...")
    pipeline = HistGradientBoostingRegressor(l2_regularization=2)

    # Fit the model
    pipeline.fit(x_train, y_train.values.ravel())

    # Predict on the test set
    y_pred = pipeline.predict(x_test)

    # Evaluate the model
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()
    print(f"HistGradientBoostingRegressor Test MSE: {cv_scores_mean:.4f}")

    return pipeline, cv_scores_mean


def train_catboost(x_train, y_train, x_test, y_test):
    """
    Train and evaluate the CatBoostRegressor model.
    """
    print("Training CatBoostRegressor...")
    #pipeline = CatBoostRegressor(verbose=0, l2_leaf_reg=10) #it has verbose=0
    pipeline = CatBoostRegressor(iterations=500,learning_rate=0.01, verbose=0)

    #pipeline = CatBoostRegressor(iterations=1000,loss_function='Cox',eval_metric='Cox',metric_period=50, learning_rate=0.01)

    # Fit the model
    pipeline.fit(x_train, y_train)

    # Predict on the test set
    y_pred = pipeline.predict(x_test)

    # Evaluate the model
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()
    
    
    print(f"CatBoostRegressor Test MSE: {cv_scores_mean:.4f}")
    
    y_test_csv(pipeline, x_test, 'handle-missing-submission-01.csv')

    return pipeline, cv_scores_mean

def train_decision_tree(x_train, y_train, x_test, y_test):
    """
    Train and evaluate the decision tree model.
    """
    print("Training decision tree...")
    pipeline = DecisionTreeRegressor(min_weight_fraction_leaf=0.1)

    # Fit the model
    pipeline.fit(x_train, y_train)

    # Predict on the test set
    y_pred = pipeline.predict(x_test)

    # Evaluate the model
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()
    
    
    print(f"Decision Tree Test MSE: {cv_scores_mean:.4f}")

    return pipeline, cv_scores_mean

def train_random_forest(x_train, y_train, x_test, y_test):
    """
    Train and evaluate the random forest model.
    """
    print("Training random forest...")
    pipeline = RandomForestRegressor(n_estimators=75, max_depth=30, min_impurity_decrease=0.1, min_samples_leaf=1, min_samples_split=5)

    # Fit the model
    pipeline.fit(x_train, y_train)

    # Predict on the test set
    y_pred = pipeline.predict(x_test)

    # Evaluate the model
    cv_predicts = cross_val_predict(pipeline, x_train, y_train, cv=10)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=10, scoring='neg_mean_squared_error')
    cv_scores_mean = -cv_scores.mean()
    
    
    print(f"RandomForest Test MSE: {cv_scores_mean:.4f}")

    return pipeline, cv_scores_mean

def catBoostRegAFT(X_train, y_train, X_test, y_test):
    print("\n\n\n\n\n CATBOOST \n")
    print(catboost.__version__)
    
    
    cat_features = ['Gender', 'Stage', 'TreatmentType']

    #Initialize CatBoost AFT model
    '''
loss_function='SurvivalAft:dist=Normal', eval_metric='SurvivalAft',
loss_function='SurvivalAft:dist=Logistic;scale=1.2', eval_metric='SurvivalAft',
loss_function='SurvivalAft:dist=Extreme;scale=2',eval_metric='SurvivalAft',
    '''


    model = CatBoostRegressor(
        loss_function='SurvivalAft:dist=Extreme;scale=2',
        eval_metric='SurvivalAft',
        iterations=250,
        learning_rate=0.01, #default 0.1
        depth=10, #default 6
        verbose=100
    )
    
    #model = CatBoostRegressor(iterations=500, loss_function='AFT',eval_metric='SurvivalAft',verbose=0, learning_rate=0.1, depth=6, cat_features=cat_features)

    # Train the model
    model.fit(X_train, y_train, verbose=True)

    # Predict survival times
    y_pred = model.predict(X_test)
    
    #c_index = concordance_index(y_test['SurvivalTime'], y_pred, y_test['Censored'])
    c_index = concordance_index(event_times=y_test[:,0],predicted_scores=y_pred, event_observed=1 - y_test[:,1] )

    # Evaluate model
    #mse = mean_squared_error(y_test['SurvivalTime'], y_pred)
    print(f"score: {c_index:.4f}")


    return c_index
    # Visualize true vs predicted survival times
    '''''''''
    plt.scatter(y_test['SurvivalTime'], y_pred, alpha=0.7, color='blue')
    plt.plot([y_test['SurvivalTime'].min(), y_test['SurvivalTime'].max()], [y_test['SurvivalTime'].min(), y_test['SurvivalTime'].max()], color='red', linestyle='--')
    plt.xlabel('True Survival Times')
    plt.ylabel('Predicted Survival Times')
    plt.title('True vs Predicted Survival Times')
    plt.grid(alpha=0.3)
    '''''''''
    #plt.show()
    
    
def getBestModel(x_train, y_train, x_test, y_test):
    """
    Train and evaluate the decision tree model with GridSearchCV.
    """
    print("Training decision tree with GridSearchCV...")
    
    # Define the parameter grid for decisionTree
    #param_grid = {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4], 'min_weight_fraction_leaf': [0, 0.01, 0.1]}
    
    #random forest
    #param_grid = {'n_estimators': [75, 100, 500],'max_depth': [None, 10, 20, 30],'min_samples_split': [2, 5, 10],'min_samples_leaf': [1, 2, 5], 'min_impurity_decrease': [0, 0.1, 1.0]}

    param_grid = {'learning_rate': [0.01, 0.1, 0.2],'max_iter': [100, 200, 300],'max_depth': [None, 10, 20],'l2_regularization': [0, 1, 2, 5],}

    # Initialize the model
    #model = RandomForestRegressor()

    # Initialize the model
    #model = DecisionTreeRegressor()
    
    model = HistGradientBoostingRegressor()

    # Apply GridSearchCV
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='neg_mean_squared_error',
        cv=10,
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(x_train, y_train)

    # Get the best model
    best_model = grid_search.best_estimator_

    # Predict on the test set
    y_pred = best_model.predict(x_test)

    # Evaluate the model
    cv_scores_mean = -grid_search.best_score_
    print(f"Best Decision Tree Parameters: {grid_search.best_params_}")
    print(f"Decision Tree Test MSE: {cv_scores_mean:.4f}")

    return best_model, cv_scores_mean
    


def task3_2():
    """
    Task 3.2: Train models that do not require imputation.
    """
    # Load the dataset
    #df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')
    
    
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')
    
        #random forest
    param_grid = {'n_estimators': [75, 100, 500],'max_depth': [None, 10, 20, 30],'min_samples_split': [2, 5, 10],'min_samples_leaf': [1, 2, 5], 'min_impurity_decrease': [0, 0.1, 1.0]}

    # Initialize the model
    model = RandomForestRegressor()
    
    cat_features = ['Gender', 'Stage', 'TreatmentType']

    # Split data
    x_train, x_test, y_train, y_test, pool = divide_data_sets_and_create_pool(df, cat_features)
    #x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5)
    
        # Prepare data (removing unnecessary columns)
        
    #bestModel, mean=  getBestModel(x_train, y_train, x_test, y_test)

    #gridsearch_and_plot_10_runs(model, param_grid, x_train, y_train, x_test, y_test, 10)
    
    execute_and_plot_10_runs(run_task, 1)


    print("\nTask 3.2 Summary:")
    #print("bestModel " + bestModel + " mean " + mean)

    
    
#runModel()
task3_2()




''''

def task3_1():
    df = pd.read_csv('machine-learning-nova-multiple-myeloma-survival/train_data.csv')

    #É preciso fazer split antes do impute
    X = df.drop(columns=['SurvivalTime','Censored'])
    y = df[['SurvivalTime']]

    #80% train 10% validation 10% test
    x_train, x_temp, y_train, y_temp = train_test_split(X,y, train_size=0.8)
    x_val, x_test, y_val, y_test = train_test_split(x_temp,y_temp, test_size=0.5)

    split = [x_train, y_train, x_val, y_val]

    diconst = impute_dfs(split,'constant')
    dimean = impute_dfs(split,'mean')
    diknn = impute_dfs(split,'knn')
    diiter = impute_dfs(split,'iterative')

    print('BASELINE MODEL (LINEAR REGRESSION)')
    print('# df imputed with zeros #')
    zeros_pipeline = linearRegressionTrainTestXValidation(diconst[0],diconst[1],diconst[2],diconst[3])
    print('# df imputed with the mean #')
    mean_pipeline = linearRegressionTrainTestXValidation(dimean[0],dimean[1],dimean[2],dimean[3])
    print('# df imputed knn #')
    knn_pipeline = linearRegressionTrainTestXValidation(diknn[0],diknn[1],diknn[2],diknn[3])
    print('# df imputed iterative #')
    iter_pipeline = linearRegressionTrainTestXValidation(diiter[0],diiter[1],diiter[2],diiter[3])

    #Vamos tirar os NaN's do test set
    x_test = x_test.dropna()
    y_test = y_test.dropna()
    
    idx_test = x_test.index.intersection(y_test.index) # Encontrar linhas sem NaN's em ambos

    x_test = x_test.loc[idx_test]
    y_test = y_test.loc[idx_test]


    print('### cMSE test set ###')
    print('# df imputed with zeros #')
    cv_scores_zero = cross_val_score(zeros_pipeline, x_test, y_test, cv=10, scoring='neg_mean_squared_error')
    print('mean CV MSE:', -cv_scores_zero.mean())

    print('# df imputed with the mean #')
    cv_scores_mean = cross_val_score(mean_pipeline, x_test, y_test, cv=10, scoring='neg_mean_squared_error')
    print('mean CV MSE:', -cv_scores_mean.mean())

    print('# df imputed iterative #')
    cv_scores_knn = cross_val_score(knn_pipeline, x_test, y_test, cv=10, scoring='neg_mean_squared_error')
    print('mean CV MSE:', -cv_scores_knn.mean())

    print('# df imputed iterative #')
    cv_scores_iter = cross_val_score(iter_pipeline, x_test, y_test, cv=10, scoring='neg_mean_squared_error')
    print('mean CV MSE:', -cv_scores_iter.mean())

'''