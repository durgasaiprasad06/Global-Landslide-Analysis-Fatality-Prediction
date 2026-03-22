# =============================================================
# 1. IMPORTS AND GLOBAL SETTINGS
# =============================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import r2_score, mean_squared_error

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

sns.set_style("whitegrid")

# =============================================================
# 2. LOAD AND CLEAN DATA
# =============================================================

df = pd.read_csv(
    r"C:\Users\tunga\Downloads\Global_Landslide_Catalog_Export_rows (3) (1).csv"
)

# Convert event_date to datetime
df['event_date'] = pd.to_datetime(df['event_date'], errors='coerce')

# Define numerical and categorical columns
numerical_cols = ['latitude', 'longitude', 'fatality_count', 'injury_count']
categorical_cols = ['country_name', 'landslide_trigger', 'landslide_size']

# Fill missing values
df[numerical_cols] = df[numerical_cols].fillna(0)
df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])

# Drop duplicates
df.drop_duplicates(inplace=True)

# Only drop rows if other essential columns are missing
df.dropna(subset=['event_date'], inplace=True)

print("Data cleaned. Shape:", df.shape)

# =============================================================
# 3. PREPROCESSING
# =============================================================

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

# Fit-transform
X_processed = preprocessor.fit_transform(df)

# Get feature names
ohe_cols = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
feature_names = numerical_cols + list(ohe_cols)

# Create final X and target y
X = pd.DataFrame(X_processed, columns=feature_names)
y = df['fatality_count']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================================================
# 4. ESSENTIAL VISUALIZATIONS
# =============================================================

# 1. Correlation Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df[numerical_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix – Landslide Data")
plt.show()

# 2. Top 10 Countries by Fatalities
top_countries = df.groupby('country_name')['fatality_count'].sum().nlargest(10)
plt.figure(figsize=(10,5))
sns.barplot(x=top_countries.index, y=top_countries.values)
plt.xticks(rotation=45)
plt.title("Top 10 Countries by Landslide Fatalities")
plt.show()

# 3. Fatalities by Landslide Trigger
trigger_fatalities = df.groupby('landslide_trigger')['fatality_count'].sum()
plt.figure(figsize=(9,5))
sns.barplot(x=trigger_fatalities.index, y=trigger_fatalities.values)
plt.xticks(rotation=45)
plt.title("Fatalities by Landslide Trigger")
plt.show()

# 4. Geographic Distribution
plt.figure(figsize=(10,6))
plt.scatter(
    df['longitude'],
    df['latitude'],
    c=df['fatality_count'],
    cmap='hot',
    s=df['fatality_count'] + 10,
    alpha=0.6
)
plt.colorbar(label="Fatalities")
plt.title("Geographical Distribution of Landslides")
plt.show()

# =============================================================
# 5. SUPERVISED MODELS
# =============================================================

models = {
    "Linear Regression": LinearRegression(),
    "Lasso Regression": Lasso(max_iter=5000),
    "Decision Tree": DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"{name} → R2: {r2_score(y_test, preds):.3f}, "
          f"MSE: {mean_squared_error(y_test, preds):.3f}")

# Decision Tree Visualization
plt.figure(figsize=(18,8))
plot_tree(
    models["Decision Tree"],
    feature_names=feature_names,
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree – Landslide Fatality Prediction")
plt.show()

# =============================================================
# 6. UNSUPERVISED MODELS
# =============================================================

X_unsup = df[numerical_cols]

df['KMeans'] = KMeans(n_clusters=5, random_state=42).fit_predict(X_unsup)
df['Agglo'] = AgglomerativeClustering(n_clusters=5).fit_predict(X_unsup)
df['DBSCAN'] = DBSCAN(eps=0.5).fit_predict(X_unsup)

df['Anomaly'] = IsolationForest(contamination=0.01, random_state=42)\
                .fit_predict(X_unsup)

print("\nCluster & Anomaly Counts:")
print(df[['KMeans','Agglo','DBSCAN','Anomaly']].apply(pd.Series.value_counts))

# =============================================================
# 7. SAVE FINAL OUTPUT
# =============================================================

output_cols = [
    'event_date','country_name','latitude','longitude',
    'fatality_count','injury_count',
    'landslide_trigger','landslide_size',
    'KMeans','Agglo','DBSCAN','Anomaly'
]

df[output_cols].to_csv("global_landslide_results_final.csv", index=False)
print("\n✔ Final Output Saved: global_landslide_results_final.csv")
