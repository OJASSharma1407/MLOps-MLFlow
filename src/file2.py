import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub

dagshub.init(repo_owner='OJASSharma1407', repo_name='MLOps-MLFlow', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/OJASSharma1407/MLOps-MLFlow.mlflow")

# load wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# define params for the model
max_depth = 8
n_estimators = 5
test_size = 0.35

# train test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size,random_state=42)

# Mention your experiment name
mlflow.set_experiment("EXP-2")

with mlflow.start_run():
    # initializing randomForest model
    rf = RandomForestClassifier(max_depth=max_depth,
                                n_estimators=n_estimators,
                                random_state=2)
    
    rf.fit(X_train,y_train)

    # predictions & metrics evaluation
    y_preds = rf.predict(X_test)
    acc = accuracy_score(y_test,y_preds)
    cm = confusion_matrix(y_test,y_preds)

    mlflow.log_metric("Accuracy",acc)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("n_estimator",n_estimators)
    mlflow.log_param("test_size",test_size)
    
    
    plt.figure(figsize = (6,6))
    sns.heatmap(cm,annot=True,fmt = 'd',cmap='Blues',xticklabels=wine.target_names,yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('predicted')
    plt.title('Confusion matrix')

    #save plot
    plt.savefig("Confusion Matrix.png")

    # log artifat using mlflow
    mlflow.log_artifact("Confusion Matrix.png") # tracking apis 
    mlflow.log_artifact(__file__)

    # tags
    mlflow.set_tags({"Author":"Ojas","Project":"Wine classification"})

    # log model
    mlflow.sklearn.log_model(rf,"RnadomForestModel")

    print(acc)
    # print(cf)




