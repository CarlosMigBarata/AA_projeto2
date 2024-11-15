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


def divide_data_sets(train_size, val_size):
    data = read_file_pandas('data_files/X_train.csv')

    #to show extra information
    sns.pairplot(data.sample(200), kind="hist")
    
    
    #corr = data.corr()
    #sns.heatmap(corr,annot=True)

    idx = range(0,data.shape[0], 257)
    
    #column transformer. used to add features.
    #data = column_transformer(data)
    
    colsToDrop = ['Id']
    

    x = data.iloc[idx]
    x = x.drop(columns=colsToDrop)
    x = pd.DataFrame(np.repeat(x.values, 256, axis=0), columns=x.columns)
    x['t'] = data['t']

    y = data.iloc[data.index.delete(idx)]
    y = y.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id', 't'])

    print(f"Percentage of Training Data: {train_size*100}%")
    print(f"Percentage of Validation Data: {val_size*100}%")
    print(f"Percentage of Test Data: {(1-train_size-val_size)*100}%")
    x_train, x_temp, y_train, y_temp = train_test_split(x,y,train_size=train_size)
    x_val, x_test, y_val, y_test= train_test_split(x_temp,y_temp,train_size=val_size/(1-train_size))


    colsToDrop = ['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id']

    droppedData = data.drop(columns=colsToDrop)
    
    corr = droppedData.corr()
    sns.heatmap(corr,annot=True)


    return x_train, x_val, x_test, y_train, y_val, y_test

def linearRegression(x_train, y_train, x_val, y_val, x_test, y_test):

    print("Linear Regression")
    start_time = time.time()

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())
    ])

    pipeline.fit(x_train, y_train)

    # Predict on the validation data
    y_validation_pred = pipeline.predict(x_val)

    print("Validation Score:")
    rmse(y_val, y_validation_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the linear model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)

    return pipeline


def validate_poly_regression(x_train, y_train, x_val, y_val, degrees=range(1,15), regressor=None, max_features=None):
    start_time = time.time()

    if regressor == None:
        regressor = RidgeCV(alphas = [1**-4, 1**-3, 1**-2,1**-1])

    for degree in degrees:
        pipeline = make_pipeline(PolynomialFeatures(degree), regressor)

        pipeline.fit(x_train, y_train)

        print('DEGREE',degree,'\nno. of features:',pipeline.named_steps.polynomialfeatures.n_output_features_)

        y_pred = pipeline.predict(x_val)

        poly_rmse = rmse(y_val,y_pred)
        print('poly_rmse degree', degree, ':', poly_rmse)

        if degree == degrees[0] or poly_rmse < smallest_rmse:
            smallest_rmse = poly_rmse
            best_model = pipeline

        plot_y_yhat(y_val.to_numpy(), y_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the polynomial model---" % (end_time - start_time))

    print('The best model is:',best_model, '\nWith validation error:',smallest_rmse)
    return best_model, smallest_rmse

def validate_knn_regression(x_train, y_train, x_val, y_val, k=30):
    print("K-Nearest Neighbors Regressor")

    start_time = time.time()

    pipeline = make_pipeline(KNeighborsRegressor(n_neighbors=k))

    pipeline.fit(x_train, y_train)

    y_validation_pred = pipeline.predict(x_val)

    print("Number of Neighbors = " + str(k))
    get_score(y_val, y_validation_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the KNN model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)

    return pipeline

def y_test_csv(model,x_test,file_name):
    y_test_pred = model.predict(x_test)
    y_test_pred = pd.DataFrame(y_test_pred).rename(columns={0:'x_1',1:'y_1',2:'x_2',3:'y_2',4:'x_3',5:'y_3'})
    y_test_pred.index.name = 'id'

    y_test_pred.to_csv(file_name)

def plot_y_yhat(y_test,y_pred, plot_title = "plot"):
    labels = ['x_1','y_1','x_2','y_2','x_3','y_3']
    MAX = 500
    if len(y_test) > MAX:
        idx = np.random.choice(len(y_test),MAX, replace=False)
    else:
        idx = np.arange(len(y_test))
    plt.figure(figsize=(10,10))

    for i in range(6):
        x0 = np.min(y_test[idx,i])
        x1 = np.max(y_test[idx,i])
        plt.subplot(3,2,i+1)
        plt.scatter(y_test[idx,i],y_pred[idx,i])
        plt.xlabel('True '+labels[i])
        plt.ylabel('Predicted '+labels[i])
        plt.plot([x0,x1],[x0,x1],color='red')
        plt.axis('square')
    plt.savefig(plot_title+'.pdf')
    plt.show()

def read_file_pandas(path):
    if path.endswith('.csv'):
        return pd.read_csv(path)
    elif path.endswith('.tsv'):
        return pd.read_csv(path, sep='\t')
    elif path.endswith('.xls'):
        return pd.read_excel(path)
    else:
        raise ValueError('File format not supported')

def rmse(y, y_pred):
    return np.sqrt(mean_squared_error(y,y_pred))

def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))

    #acc_score = accuracy_score(actual, predicted)
    #print('accuracy score : ', acc_score)

#calculate the position vectors of the newtonian equations of motion
def calculateR (data):
    gravConst = scipy.constants.G

    colX1 = data['x_1']
    colY1 = data['y_1']
    colX2 = data['x_2']
    colY2 = data['y_2']
    colX3 = data['x_3']
    colY3 = data['y_3']

    r1X = []
    r1Y = []
    r2X = []
    r2Y = []
    r3X = []
    r3Y = []

    for i in range(len(colX1)):
        r1X.append(calculateRi(colX1, colX2, colX3, gravConst, i))
        r1Y.append(calculateRi(colY1, colY2, colY3, gravConst, i))
        r2X.append(calculateRi(colX2, colX1, colX3, gravConst, i))
        r2Y.append(calculateRi(colY2, colY1, colY3, gravConst, i))
        r3X.append(calculateRi(colX3, colX1, colX2, gravConst, i))
        r3Y.append(calculateRi(colY3, colY1, colY2, gravConst, i))

    return r1X, r1Y, r2X, r2Y, r3X, r3Y

def calculateRi(col1, col2, col3, gravConst, i):
    r1r2V = col1[i] - col2[i]
    r1r3V = col1[i] - col3[i]
    r1r2Div = 0
    r1r3Div = 0

    if (r1r2V) != 0:
        r1r2Div = -1 * gravConst * (r1r2V / (r1r2V ** 3))

    if (r1r3V) != 0:
        r1r3Div = -1 * gravConst * (r1r3V / (r1r3V ** 3))

    r1 = r1r2Div + r1r3Div

    return r1

def column_transformer(data):
    col1X = data['x_1']
    col1Y = data['y_1']
    col2X = data['x_2']
    col2Y = data['y_2']
    col3X = data['x_3']
    col3Y = data['y_3']
    
    
    #newtonian equation vectors
    #r1x, r1y, r2x, r2y, r3x, r3y = calculateR(data)
    #data = data.assign(r2x = r2x)
    #data = data.assign(r2y = r2y)

    #x squared
    newCol = col1X**2
    data = data.assign(xSquared = newCol)  

    #mean dist between points
    dist1_3 = ((col3Y - col1Y)**2 + (col3X - col1X)**2)**1/2
    dist1_2 = ((col2Y - col1Y)**2 + (col2X - col1X)**2)**1/2
    dist2_3 = ((col3Y - col2Y)**2 + (col3X - col2X)**2)**1/2
    newCol2 = (dist1_2 + dist1_3 + dist2_3)/3
    data = data.assign(dist = newCol2)

    #mean of x
    newCol3 = (col1X + col2X + col3X)/3
    data = data.assign(mean = newCol3)
        
    return data

x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets(0.8,0.1)

test_data = read_file_pandas('data_files/X_test.csv')
X_TEST = test_data.set_index('Id').rename(columns={'x0_1':'x_1','y0_1':'y_1','x0_2':'x_2','y0_2':'y_2','x0_3':'x_3','y0_3':'y_3'})

##Linear Regression
linear_regression = linearRegression(x_train, y_train, x_val, y_val, x_test, y_test)

y_pred = linear_regression.predict(x_test)
print('The test error of linear reg is: ', rmse(y_pred,y_test))

y_test_csv(linear_regression,X_TEST,'baseline-model.csv')

##Polynomial Regression
#Sample 1%
if False:
    x_train_1p, x_val_1p, x_test_1p, y_train_1p, y_val_1p, y_test_1p = divide_data_sets(0.1,0.5)

    #Train our model
    poly_reg, poly_reg_rmse = validate_poly_regression(x_train_1p, y_train_1p, x_val_1p, y_val_1p, range(4, 5), RidgeCV(alphas=[1**-4, 1**-3, 1**-2,1**-1]))

    #Evaluate how good the model is
    y_pred = poly_reg.predict(x_test_1p)
    print('The test error of poly_reg is: ', rmse(y_pred,y_test_1p))

#Create submission file
#y_test_csv(poly_reg,X_TEST,'polynomial_submission.csv')

##KNN
#knn_regression = validate_knn_regression(x_train, y_train, x_val, y_val)

#Evaluate how good the model is
#y_pred = knn_regression.predict(x_test)
#print('The test error of KNN is: ', rmse(y_pred,y_test))

#Create submission file
#y_test_csv(knn_regression,X_TEST,'knn_submission.csv')
