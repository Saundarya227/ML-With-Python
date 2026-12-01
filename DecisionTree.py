from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

iris=datasets.load_iris()
X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
dt=DecisionTreeClassifier(criterion='entropy')
dt.fit(X_train,y_train)

y_pred=dt.predict(X_test)
print("Accuracy:",accuracy_score(y_test,y_pred))

plt.figure(figsize=(12,8))
plot_tree(dt,feature_names=iris.feature_names,class_names=iris.target_names,filled=True)
plt.show()
