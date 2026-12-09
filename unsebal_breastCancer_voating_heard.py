import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.ensemble import VotingClassifier

#-----------------------------------------------------
#Step 1 : Load the dataset
#-----------------------------------------------------

df = pd.read_csv("breast_cancer.csv")
print("Shape of dataset",df)
print("First feew rcords")

print(df.head())

#-----------------------------------------------------
#Step 2 : Seapreat Features and labels
#-----------------------------------------------------
X = df.drop("target",axis=1)

Y = df['target']

print("X Shape ", X.shape)
print("Y Shape ",Y.shape)

#-----------------------------------------------------
#Step  : Split dataset for training and testing
#-----------------------------------------------------
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)


#-----------------------------------------------------
#Step  4: Scal the feature 
#-----------------------------------------------------  

Scaler = StandardScaler()
X_train = Scaler.fit_transform(X_train)

X_test = Scaler.transform(X_test)

#-----------------------------------------------------
#Step  5.1 : Create the individual models
#-----------------------------------------------------

model_log = LogisticRegression(max_iter=1000) 
model_det = DecisionTreeClassifier(random_state=42)
model_KNN = KNeighborsClassifier(n_neighbors=5)



#-----------------------------------------------------
#Step  5.2 : Create the voating models
#-----------------------------------------------------
model = VotingClassifier(
    estimators=[
        ('logistic',model_log),
        ('decision_tree',model_det),
        ('knn',model_KNN)
    ],
    voting='hard'
)

#-----------------------------------------------------
#Step  6: Train the model
#-----------------------------------------------------

model = model.fit(X_train,Y_train)


#-----------------------------------------------------
#Step  7: test Test model
#-----------------------------------------------------

y_pred = model.predict(X_test)


#-----------------------------------------------------
#Step  8: Evaluate the model
#-----------------------------------------------------
print("Accirecy :", accuracy_score(Y_test,y_pred))

print(confusion_matrix(Y_test,y_pred))
