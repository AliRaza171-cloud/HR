import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,PowerTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
data=pd.read_csv(r'C:\Users\hp\Desktop\HR\WA_Fn-UseC_-HR-Employee-Attrition (2).csv')
print(data.head())
print(data.info())
print(data.isnull().sum())
print(data.shape)
print(data.drop_duplicates())
print(data.shape)
LE=LabelEncoder()
for col in data.select_dtypes(include='object').columns:
    data[col]=LE.fit_transform(data[col])
print(data.head())
print(data.dtypes)
correlation=data.corr()
print(correlation)
plt.figure(figsize=(22,25))
sns.heatmap(data.corr(),annot=True,cmap='coolwarm')
plt.title('corrlaion map ')
plt.tight_layout()
plt.show()
# feature engineering
#Promotion Gap
"""
A higher value in promotion Gap identify dissatisfaction
+1 to avoid divison by zero
"""
data['Promotion_Gap'] = data['YearsSinceLastPromotion'] / (data['TotalWorkingYears'] + 1)

# tenure per company
# low value frequent job switiching 
# high value mean stable
data['Tenure_per_company']=data['NumCompaniesWorked']/(data['TotalWorkingYears']+1)
#experience Gap
#higher value = longer education time
#low value = early start of career
data['experience_gap']=data['Age']-data['TotalWorkingYears']
#satisfaction mean
statisfaction_columns=['EnvironmentSatisfaction','JobSatisfaction','RelationshipSatisfaction','WorkLifeBalance']
data['satisfaction_mean']=data[statisfaction_columns].mean(axis=1)
# overtimeimpact
data['overtimeimpact']=np.where(data['OverTime']==1,data['JobSatisfaction']*0.8,data['JobSatisfaction']*1.2)
#income per level
#It help model to compare employees of different job level
data['Income_per_joblevel']=data['MonthlyIncome']-data['JobLevel']
data['Age_group']=pd.cut(data['Age'],bins=[18,25,35,45,55,65],labels=['18-25','26-35','36-45','46-55','56-65'])
data['workbalancescore']=data['WorkLifeBalance']-data['OverTime']
#martal impact
data['marital_impact']=np.where(data['MaritalStatus']==1,data['WorkLifeBalance']+1,data['WorkLifeBalance'])
#yearstability\
# high value= loyal
# low value= new may leave
data['yearstability']=data['YearsAtCompany']/(data['TotalWorkingYears']+1)
#career progress
# high value = frequent promotion
# low value = stagnant career
data['career_progress']=data['JobLevel']/(data['TotalWorkingYears']+1)


print(" Feature Engineering Completed Successfully!")
print(data.head())
new_features = ['Promotion_Gap','Tenure_per_company','experience_gap','satisfaction_mean','Income_per_joblevel'
                ,'Age_group','workbalancescore','marital_impact','yearstability','career_progress']

print(data[new_features].head())
print(data[new_features].info())
print(data[new_features].isnull().sum())
numeric_features=data[new_features].select_dtypes(include=[np.number])
print(np.isinf(numeric_features).sum())
print(data[new_features].describe())
data['Age_group']=LE.fit_transform(data['Age_group'])
print(data[new_features].head())
# outlier detection and handling
# first we draw box plot (before handling outlier)
plt.figure(figsize=(16,8))
sns.boxplot(data=data[new_features])
plt.title('Before handling outlier')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
#handling Outlier Now
for col in numeric_features:
    Q1=data[col].quantile(0.25)
    Q3=data[col].quantile(0.75)
    IQR=Q3-Q1
    lower=Q1-1.5*IQR
    upper=Q3+1.5*IQR
    data[col] = np.where(
        data[col] < lower, lower,
        np.where(data[col] > upper, upper, data[col])
    )
# map after Handling outlier
plt.figure(figsize=(14,8))
sns.boxplot(data=data[new_features])
plt.title('Outlier after handling')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
#before transformation graph
plt.figure(figsize=(14,8))
sns.boxplot(data=data[new_features])
plt.title('Numeric feature after transformation and strandard scaling')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
# transformation
numeric_features=data[new_features].select_dtypes(include=[np.number]).columns
scalar=StandardScaler()
power=PowerTransformer(method='yeo-johnson')
data[numeric_features]=power.fit_transform(data[numeric_features])
data[numeric_features]=scalar.fit_transform(data[numeric_features])
print(data[numeric_features].describe().round(2))
# plot graph after transformation
plt.figure(figsize=(14,8))
sns.boxplot(data=data[numeric_features])
plt.title('Numeric feature after transformation and strandard scaling')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
X=data[new_features]
y=data['Attrition']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
#model training and predict
#logistic regression
log_regression=LogisticRegression()
log_regression.fit(X_train,y_train)
log_prdict=log_regression.predict(X_test)
#Randomforestregressor
RF=RandomForestClassifier()
RF.fit(X_train,y_train)
RF_model_predict=RF.predict(X_test)
#Support Vector machine
SVC_moedl=SVC(kernel='rbf',C=1,gamma='scale',random_state=42)
SVC_moedl.fit(X_train,y_train)
SVC_model_predict=SVC_moedl.predict(X_test)
#Evaluation of Randomforestclassifier
print('------------------------Evaluation of RandomForestClassifier--------------------------------')
print('Accuracy:',accuracy_score(y_test,RF_model_predict))
print('\nClassification Report\n',classification_report(y_test,RF_model_predict))
print('\nConfusion matrix\n',confusion_matrix(y_test,RF_model_predict))
print('---------------------------------------------------------------------------------------------')
#evaluation of SVM
print('---------------------------------------evaluation of SVM--------------------------------------------------------------')
print('Accuracy',accuracy_score(y_test,SVC_model_predict))
print('\nclassification Report\n',classification_report(y_test,SVC_model_predict))
print('\nConfusion Matrix\n',confusion_matrix(y_test,SVC_model_predict))
# evaluaiton of logistic regression
print('----------------------here we print accuracy of our model-------------------------')
print('Accuracy', accuracy_score(y_test,log_prdict))
print('\nclassification_report:\n', classification_report(y_test,log_prdict))
print('\nConfusion matix:\n', confusion_matrix(y_test,log_prdict))
print('-----------------------------------------------------------------------')
