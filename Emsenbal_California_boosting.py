import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.ensemble import GradientBoostingRegressor

#----------------------------------------------------------------------------------------------------
#Step 1 : Load The data
#----------------------------------------------------------------------------------------------------


df = pd.read_csv("california_housing.csv")
print("Shape of dataset :",df.shape)
 
print("First few records : ", df.head())


#----------------------------------------------------------------------------------------------------
#Step 2: Seperate features and labels
#----------------------------------------------------------------------------------------------------

X = df.drop("target",axis = 1)
Y = df['target']

print("Shape of X : ",X.shape)

print("Shape of Y : ",Y.shape)


#----------------------------------------------------------------------------------------------------
#Step 3 : Split dataset for training and testing
#----------------------------------------------------------------------------------------------------
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)


#----------------------------------------------------------------------------------------------------
#Step 4 : Create The Boosting  Model
#----------------------------------------------------------------------------------------------------

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

#----------------------------------------------------------------------------------------------------
#Step 5 : Train The Model
#----------------------------------------------------------------------------------------------------
model = model.fit(X_train,Y_train)


#----------------------------------------------------------------------------------------------------
#Step 6 : test The model
#----------------------------------------------------------------------------------------------------
Y_pred = model.predict(X_test)


#----------------------------------------------------------------------------------------------------
#Step 7 : Evaluate The Model
#----------------------------------------------------------------------------------------------------
print("MSE(Mean Square Error) : ",mean_squared_error(Y_test,Y_pred))

print("R2 : ", r2_score(Y_test,Y_pred))

