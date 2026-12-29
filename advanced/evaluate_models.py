"""Model comparison and evaluation for the MSc capstone.
Input can be the existing wide symptom dataset or a normalized disease,symptoms CSV.
Produces held-out metrics, stratified CV metrics, confusion matrix and disease-wise report.
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix


def parse_symptoms(x):
    if pd.isna(x): return []
    return [s.strip().lower() for s in str(x).replace(';', ',').split(',') if s.strip()]

p=argparse.ArgumentParser()
p.add_argument('--input', required=True)
p.add_argument('--outdir', default='model/advanced_results')
args=p.parse_args(); os.makedirs(args.outdir, exist_ok=True)
df=pd.read_csv(args.input)
if {'disease','symptoms'}.issubset(df.columns):
    symptoms=df['symptoms'].map(parse_symptoms)
    y=df['disease'].astype(str)
else:
    disease_col='disease'
    symptom_cols=[c for c in df.columns if c not in {disease_col,'department','age','gender','duration','symptom_duration_days'}]
    symptoms=df[symptom_cols].apply(lambda r:[c for c,v in r.items() if str(v).lower() in {'1','true','yes','y'}],axis=1)
    y=df[disease_col].astype(str)
mlb=MultiLabelBinarizer(); X=mlb.fit_transform(symptoms)
le=LabelEncoder(); yy=le.fit_transform(y)
Xtr,Xte,ytr,yte=train_test_split(X,yy,test_size=.2,random_state=42,stratify=yy)
models={
 'Logistic Regression':Pipeline([('scale',StandardScaler(with_mean=False)),('model',LogisticRegression(max_iter=3000,C=1.0))]),
 'SVM':Pipeline([('scale',StandardScaler(with_mean=False)),('model',SVC(probability=True,C=1.0))]),
 'Random Forest':RandomForestClassifier(n_estimators=400,class_weight='balanced',random_state=42,n_jobs=-1),
}
try:
 from xgboost import XGBClassifier
 models['XGBoost']=XGBClassifier(n_estimators=400,max_depth=8,learning_rate=.08,subsample=.9,colsample_bytree=.9,tree_method='hist',eval_metric='mlogloss',random_state=42,n_jobs=-1)
except Exception as e:
 print('XGBoost unavailable:',e)
results=[]
for name,m in models.items():
    m.fit(Xtr,ytr); pred=m.predict(Xte)
    pr,re,f1,_=precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
    cv=cross_validate(m,X,yy,cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),scoring=['accuracy','f1_weighted'],n_jobs=1)
    results.append({'model':name,'accuracy':accuracy_score(yte,pred),'precision_weighted':pr,'recall_weighted':re,'f1_weighted':f1,'cv_accuracy_mean':cv['test_accuracy'].mean(),'cv_f1_weighted_mean':cv['test_f1_weighted'].mean()})
    pd.DataFrame(classification_report(yte,pred,target_names=le.classes_,output_dict=True,zero_division=0)).T.to_csv(os.path.join(args.outdir,name.lower().replace(' ','_')+'_disease_report.csv'))
    np.savetxt(os.path.join(args.outdir,name.lower().replace(' ','_')+'_confusion_matrix.csv'),confusion_matrix(yte,pred),delimiter=',',fmt='%d')
pd.DataFrame(results).to_csv(os.path.join(args.outdir,'model_comparison.csv'),index=False)
print(pd.DataFrame(results).to_string(index=False))
