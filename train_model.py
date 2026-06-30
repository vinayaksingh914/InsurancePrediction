import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv(r"archive\insurance.csv")


sex_encoder = LabelEncoder()
smoker_encoder = LabelEncoder()
region_encoder = LabelEncoder()

df["sex"] = sex_encoder.fit_transform(df["sex"])
df["smoker"] = smoker_encoder.fit_transform(df["smoker"])
df["region"] = region_encoder.fit_transform(df["region"])

X = df.drop("charges", axis=1)
y = df["charges"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


joblib.dump(model, "model.pkl")
joblib.dump(sex_encoder, "sex_encoder.pkl")
joblib.dump(smoker_encoder, "smoker_encoder.pkl")
joblib.dump(region_encoder, "region_encoder.pkl")

print("✅ Model trained successfully!")
print("✅ model.pkl created successfully!")