import xml.dom.expatbuilder
from asyncio import print_call_graph
from unittest.mock import inplace
from zoneinfo import reset_tzpath

from pyexpat.errors import XML_ERROR_XML_DECL
from sklearn.linear_model import LogisticRegression
from PIL.ImageOps import scale, exif_transpose, SupportsGetMesh
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
# sns.countplot(
#     x = 'Pclass',
#     hue = 'Survived',
#     data = train
# )
# plt.show()
# sns.countplot(
#     x = 'Sex',
#     hue = 'Survived',
#     data = train
# )
# plt.show()
# print(train.isnull().sum())
train = train.drop(columns='Cabin')
train['Age'] = train['Age'].fillna(train['Age'].mean())
train['Fare'] = train['Fare'].fillna(train['Fare'].mean())
# print(train.isna().sum())
# print(train.shape)
train = train.dropna()
# print(train.shape)
sex = pd.get_dummies(train['Sex'], drop_first=True, dtype=int)
embarked = pd.get_dummies(train['Embarked'], drop_first=True, dtype=int)
pclass = pd.get_dummies(train['Pclass'], drop_first=True, dtype=int)
train = pd.concat([train,pclass,sex,embarked], axis=1)
# print(train)
train = train.drop([
    'PassengerId', 'Pclass', 'Name',
    'Sex', 'Ticket', 'Embarked'
],
axis =1)
# print(train.head(3))
scaler = StandardScaler()
cols_to_scale = ['Age', 'Fare']
scaler.fit(train[cols_to_scale])
train[cols_to_scale] = scaler.transform(train[cols_to_scale])
train.columns = train.columns.map(str)
x_train = train.drop('Survived', axis = 1)
y_train = train['Survived']
model = LogisticRegression()
model.fit (x_train, y_train)
LogisticRegression()
y_pred_train = model.predict(x_train)
conf_matrix = confusion_matrix(y_train, y_pred_train)
conf_matrix_df = pd.DataFrame(conf_matrix)
conf_matrix_labels = pd.DataFrame(conf_matrix, columns= ['Прогноз погиб', 'Прогноз выжил',], index = ['Факт погиб', 'Факт выжил'])
model_accurancy = accuracy_score(y_train, y_pred_train)
print('точность модели - ', (round(model_accurancy, 3))*100, '%')
X_test = test
X_test['Age'] = X_test ['Age'].fillna(X_test['Age'].mean())
X_test['Fare'] = X_test['Fare'].fillna(X_test['Fare'].mean())
sex = pd.get_dummies(X_test['Sex'], drop_first=True, dtype=int)
embarked = pd.get_dummies(X_test['Embarked'], drop_first=True, dtype=int)
pclass = pd.get_dummies(X_test['Pclass'], drop_first=True, dtype=int)
X_test = pd.concat([X_test,pclass,sex,embarked], axis=1)
X_test = X_test.drop([
    'PassengerId', 'Pclass', 'Name',
    'Sex', 'Ticket', 'Embarked', 'Cabin'
],
axis =1)
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
X_test.columns = X_test.columns.map(str)
y_pred_test = model.predict(X_test)
# print(y_pred_test[:10])
ids = test['PassengerId']
result = pd.DataFrame({'PassengerId': ids, 'Survived': y_pred_test})
# print(result.head())
result.to_csv('result.csv', index = False)
print('файл успешно сохранен в result.csv')
