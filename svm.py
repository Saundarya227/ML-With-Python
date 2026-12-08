import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X=np.array([[2,50],
            [4,60],
            [6,70],
            [8,80],
            [10,90]])
y=np.array([0,0,0,1,1])

model=svm.SVC(kernel='linear')
model.fit(X,y)

prediction = model.predict([[7,78]])
print("Predicted Class:",prediction[0])

y_pred=model.predict(X)
print("Accuracy:",accuracy_score(y,y_pred))

plt.scatter(X[:,0],X[:,0],c=y)
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Support Vector Machine")
plt.show()