import mlflow
print("printing tracking URI Scheme")
print(mlflow.get_tracking_uri())
print('\n')

mlflow.set_tracking_uri("http://http://127.0.0.1:5000")

print("printing new tracking URI Scheme")
print(mlflow.get_tracking_uri())
print('\n')