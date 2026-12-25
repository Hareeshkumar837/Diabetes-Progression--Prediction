import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression , LogisticRegression,LassoCV
from sklearn.model_selection import cross_val_score,train_test_split
from sklearn.metrics import mean_absolute_error,r2_score,accuracy_score,confusion_matrix,precision_score,recall_score,f1_score,log_loss
import warnings

warnings.filterwarnings('ignore')

diabetes = load_diabetes(as_frame=True)
x = diabetes.data
y_reg = diabetes.target
y_class = (y_reg > y_reg.median()).astype(int)

x_train,x_test,y_reg_train,y_reg_test,y_class_train,y_class_test = train_test_split(x,y_reg,y_class,test_size=0.2,random_state=23)

scalar = StandardScaler()
x_train_scaled = scalar.fit_transform(x_train)
x_test_scaled = scalar.transform(x_test)

multi_model= LinearRegression()
multi_score = cross_val_score(multi_model,x_train_scaled,y_reg_train,cv=5,scoring='r2')
print(f"Multiple cv score:{multi_score}")

lassso_model = LassoCV(cv=5,random_state=42).fit(x_train_scaled,y_reg_train)
print(f"alpha:{lassso_model.alpha_:.2f}")

log_model = LogisticRegression().fit(x_train_scaled,y_class_train)

multi_model.fit(x_train_scaled,y_reg_train)
multi_pred = multi_model.predict(x_test_scaled)
print(multi_pred)
print(f"Multi r2 is:{r2_score(y_reg_test,multi_pred):.2f}")
print(f"Multi mae is:{mean_absolute_error(y_reg_test,multi_pred):.2f}")


lasso_pred = lassso_model.predict(x_test_scaled)
print(lasso_pred)
print(f"lasso r2 is:{r2_score(y_reg_test,lasso_pred):.2f}")
print(f"lasso mae is:{mean_absolute_error(y_reg_test,lasso_pred):.2f}")


log_pred = log_model.predict(x_test_scaled)
print(log_pred)
print(f"log accuracy :{accuracy_score(y_class_test,log_pred)*100:.1f}%")
conf =  confusion_matrix(y_class_test,log_pred)
print(conf)
ps =  precision_score(y_class_test,log_pred)
rs =  recall_score(y_class_test,log_pred)
f1 =  f1_score(y_class_test,log_pred)

print(f"Precision:{ps*100:.1f}%")
print(f"Recall:{rs*100:.1f}%")
print(f"Balance:{f1*100:.1f}%")

log_prob = log_model.predict_proba(x_test_scaled)

loss = log_loss(y_class_test,log_prob) 

print(f"log loss:{loss:.2f}")