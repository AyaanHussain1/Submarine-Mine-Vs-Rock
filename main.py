import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pandas as pd
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

df = pd.read_csv("sonar_data.xls",header=None)
# print(df.head(5))

# print(df.info())
# print(df.describe())

# print(df[60].value_counts())

X = df.drop(columns = 60)
Y = df[60]

# Separating for training and testing

x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.1,random_state=1,stratify=Y)
# print(X.shape,x_train.shape,x_test.shape)

# Model Training with logistic regression

model_lg = LogisticRegression()
model_lg.fit(x_train,y_train)

model_prediction = model_lg.predict(x_train)
print(accuracy_score(model_prediction,y_train))

model_prediction = model_lg.predict(x_test)
print(accuracy_score(model_prediction,y_test))

# SCALE DATA & APPLY PCA (Fixed to 10 features)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

pca = PCA(n_components=10, random_state=1)
x_train_pca = pca.fit_transform(x_train_scaled)
x_test_pca = pca.transform(x_test_scaled)

smote = SMOTE(random_state=1)
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_pca, y_train)


params = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1e-4, 1e-3, 1e-2, 1e-1, 1],
    'kernel': ['rbf']
}

grid = GridSearchCV(
    SVC(),
    params,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1
)

grid.fit(x_train_resampled, y_train_resampled)


train_pred = grid.predict(x_train_resampled)
test_pred = grid.predict(x_test_pca)

print("Best Params:", grid.best_params_)
print("Train Accuracy:", accuracy_score(y_train_resampled, train_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))
print("\nClassification Report:\n", classification_report(y_test, test_pred))

# Making predictive system

chk = (-1.2470159298798258,3.7854841353222906,-1.9348156215174728,3.0392537371937913,-0.5429128445122079,-4.364243311091783,2.0573130337260324,-1.936682024405844,-0.7377305161908335,-1.3899330138036596)
chk_np = np.array(chk)
chk__rs = chk_np.reshape(1,-1)
prediction = grid.predict(chk__rs)
if (prediction[0] == "R"):
    print(f"Prediction is Rock")
else:
    print(f"Prediction is Mine")