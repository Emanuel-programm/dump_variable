import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib


#file path
path='G:/data-file/carprices.csv'

# Load dataset
df=pd.read_csv(path)
df.head()


# One-hot encode the 'Car Model' column
dummy=pd.get_dummies(df['Car Model'])

merged=pd.concat([df,dummy], axis='columns')
merged
final=merged.drop(['Car Model','Audi A5'], axis='columns')
final

# prepare features and target variable
X=final.drop('Sell Price($)', axis='columns')
Y=final['Sell Price($)']

# Split the dataset into training and testing sets
X_train,X_test,Y_train,Y_test=train_test_split(
   X,Y,test_size=0.2,random_state=2 
)


# Create and train the model
model=LinearRegression()
model.fit(X_train,Y_train)
# Create a small dataframe for the prediction
test_data = pd.DataFrame([[69000, 6, 1, 0]], columns=X.columns)
predictions = model.predict(test_data)
predictions
# Evaluate the model
accuracy=model.score(X_test,Y_test) 
accuracy

# Save the trained model to a file
joblib.dump(model, 'car_price_model')

# Load the model from the file
loaded_model = joblib.load('car_price_model')
