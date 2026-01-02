#Data Cleaning 
#Data Cleaning Lab  (ON PROJECT DATA)
import pandas as pd
import datetime as datetime
import numpy as np 
from scipy import stats
#Importing Data
vid_game_data = pd.read_csv("C:/Users/nicke/OneDrive/Desktop/CSE 801 Dataset.csv")
# printing the first 5 rows of dataset
print(vid_game_data.head())

# Define the columns to remove
removing_columns = ['Critic_Score', 'Critic_Count', 'User_Count', 'Developer', 'index']

# Check if each column exists in the DataFrame before dropping it
removing_columns = [col for col in removing_columns if col in vid_game_data.columns]

# Drop the columns
vid_game_data = vid_game_data.drop(columns=removing_columns)

# Convert User_Score to Float64
vid_game_data['User_Score'] = pd.to_numeric(vid_game_data['User_Score'], errors='coerce')

# Print Data Column Data Types
print(vid_game_data.dtypes)

# Check Null Values
print('Null Values Table:', vid_game_data.isnull().mean())

# Identify numerical columns
numerical_cols = vid_game_data.select_dtypes(include=np.number).columns

# Remove all rows with null values for 'Name'
vid_game_data = vid_game_data.dropna(subset=['Name'])

# Fill all remaining categorical null values with the mode of the column
vid_game_data = vid_game_data.fillna(vid_game_data.mode().iloc[0])

# Remove all records with 'Year of Release' greater than 2015
vid_game_data = vid_game_data[vid_game_data['Year_of_Release'] < 2016]

# Fill Null Values (numeric) with Mean (Numerical Columns)
numerical_cols = vid_game_data.select_dtypes(include=np.number).columns
vid_game_data[numerical_cols] = vid_game_data[numerical_cols].fillna(vid_game_data[numerical_cols].mean())



#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#EU Sales Models 
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score

# Define the features and the target
X = vid_game_data.drop(['JP_Sales','Name', 'EU_Sales', 'Other_Sales', 'Rating', 'User_Score'], axis=1)
y = vid_game_data['EU_Sales']

# Filter out rows where EU_Sales is 0
X = X[y != 0]
y = y[y != 0]

# One-hot encode the categorical features
X = pd.get_dummies(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define the models
models = [
   RandomForestRegressor(n_estimators=500, random_state=42, max_depth= None, bootstrap=True, min_samples_leaf=1, min_samples_split=2),
   XGBRegressor(n_estimators=550, random_state=42, learning_rate=0.16, max_depth=3),
    GradientBoostingRegressor(n_estimators=550, random_state=42, learning_rate=0.16, max_depth=3)
]
# Define model names
model_names = ['Gradient Boosting Regressor', 'Random Forest Regressor']

# Loop over the models
for i, model in enumerate(models):
    # Fit the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Print the model name
    print(f'\nModel: {model_names[i]}')

    # Print the first 10 predictions
    print('First 10 predictions:', y_pred[:10])

    # Calculate the mean absolute error
    mae = mean_absolute_error(y_test, y_pred)
    print('Mean Absolute Error:', mae)

    # Calculate the mean squared error
    mse = mean_squared_error(y_test, y_pred)
    print('Mean Squared Error:', mse)

    # Calculate the R-squared score
    r2 = r2_score(y_test, y_pred)
    print('R-squared Score:', r2)

    # Perform K-fold cross-validation
    cv_scores = cross_val_score(model, X, y, cv=10)
    print('Cross-validation scores:', cv_scores)
    print('Average cross-validation score:', cv_scores.mean())
    
#Permutation Testing for EU Sales
from sklearn.model_selection import permutation_test_score

# Define the Gradient Boosting Regressor model
model = RandomForestRegressor(n_estimators=650, random_state=42, max_depth= None, bootstrap=True, min_samples_leaf=1, min_samples_split=2)

# Fit the model
model.fit(X_train, y_train)

# Compute the observed test statistic (e.g., R-squared score)
observed_score = model.score(X_test, y_test)

# Perform permutation testing
n_permutations = 1000  # Number of permutations
perm_test_score, _, _ = permutation_test_score(
    model, X, y, scoring='r2', cv=10, n_permutations=n_permutations, random_state=42)

# Calculate the p-value
p_value = (sum(perm_test_score >= observed_score) + 1) / (n_permutations + 1)

# Print the results
print('Observed R-squared Score:', observed_score)
print('Permutation Test Scores:', perm_test_score)
print('P-value:', p_value)

#Graphing the permutation test
import numpy as np
import matplotlib.pyplot as plt

# Plot the distribution of permutation test scores
plt.figure(figsize=(8, 6))
plt.hist(perm_test_score, bins=30, color='skyblue', alpha=0.7, edgecolor='black')

# Plot the vertical line representing the observed test statistic
plt.axvline(x=observed_score, color='red', linestyle='--', linewidth=2, label='Observed Score')

# Annotate the p-value
plt.text(observed_score + 0.005, 50, f'Observed Score\n(p-value = {p_value:.4f})', color='red', fontsize=12)

# Label the axes and add legend
plt.xlabel('Permutation Test Scores', fontsize=14)
plt.ylabel('Frequency', fontsize=14)
plt.title('Distribution of Permutation Test Scores for EU Sales', fontsize=16)
plt.legend()

# Show the plot
plt.show()
    
#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#JP Sales Models
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score

# Define the features and the target
X = vid_game_data.drop(['JP_Sales','Name', 'EU_Sales', 'Other_Sales', 'Rating', 'User_Score'], axis=1)
y = vid_game_data['JP_Sales']

# Filter out rows where JP_Sales is 0
X = X[y != 0]
y = y[y != 0]

# One-hot encode the categorical features
X = pd.get_dummies(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define the models
models = [
    GradientBoostingRegressor(n_estimators=582, random_state=42, learning_rate=0.1, max_depth=2),
    RandomForestRegressor(n_estimators=629, random_state=42, max_depth=10),
    XGBRegressor(n_estimators=480, random_state=42, max_depth=2, learning_rate=0.2)
]
# Define model names
model_names = ['Gradient Boosting Regressor', 'Random Forest Regressor', 'SVR']

# Loop over the models
for i, model in enumerate(models):
    # Fit the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Print the model name
    print(f'\nModel: {model_names[i]}')

    # Print the first 10 predictions
    print('First 10 predictions:', y_pred[:10])

    # Calculate the mean absolute error
    mae = mean_absolute_error(y_test, y_pred)
    print('Mean Absolute Error:', mae)

    # Calculate the mean squared error
    mse = mean_squared_error(y_test, y_pred)
    print('Mean Squared Error:', mse)

    # Calculate the R-squared score
    r2 = r2_score(y_test, y_pred)
    print('R-squared Score:', r2)

    # Perform K-fold cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5)
    print('Cross-validation scores:', cv_scores)
    print('Average cross-validation score:', cv_scores.mean())
    
    
#Permutation Testing for JP Sales
from sklearn.model_selection import permutation_test_score

# Define the Random Forest Regressor model
model = RandomForestRegressor(n_estimators=650, random_state=42, max_depth=None, min_samples_split=4, min_samples_leaf=2, bootstrap=True)

# Fit the model
model.fit(X_train, y_train)

# Compute the observed test statistic (e.g., R-squared score)
observed_score = model.score(X_test, y_test)

# Perform permutation testing
n_permutations = 1000  # Number of permutations
perm_test_score, _, _ = permutation_test_score(
    model, X, y, scoring='r2', cv=5, n_permutations=n_permutations, random_state=42)

# Calculate the p-value
p_value = (sum(perm_test_score >= observed_score) + 1) / (n_permutations + 1)

# Print the results
print('Observed R-squared Score:', observed_score)
print('Permutation Test Scores:', perm_test_score)
print('P-value:', p_value)

#Graphing the permutation test
import numpy as np
import matplotlib.pyplot as plt

# Plot the distribution of permutation test scores
plt.figure(figsize=(8, 6))
plt.hist(perm_test_score, bins=30, color='skyblue', alpha=0.7, edgecolor='black')

# Plot the vertical line representing the observed test statistic
plt.axvline(x=observed_score, color='red', linestyle='--', linewidth=2, label='Observed Score')

# Annotate the p-value
plt.text(observed_score + 0.005, 50, f'Observed Score\n(p-value = {p_value:.4f})', color='red', fontsize=12)

# Label the axes and add legend
plt.xlabel('Permutation Test Scores', fontsize=14)
plt.ylabel('Frequency', fontsize=14)
plt.title('Distribution of Permutation Test Scores for JP Sales', fontsize=16)
plt.legend()

# Show the plot
plt.show()

    




