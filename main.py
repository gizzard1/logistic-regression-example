from sklearn.linear_model import LogisticRegression
from sklearn_model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# cargar datos
df = pd.read_csv('titanic.csv')
x = df[['Sex', 'Pclass', 'Age']]
y = df['Survived']

# división datos
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# modelo
model = LogisticRegression()
model.fit(x_train, y_train)

# predicciones
y_pred = model.predict(x_test)

# evaluación
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))