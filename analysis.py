from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import json
P=Path(__file__).resolve().parent
raw=pd.read_csv(P/'diamonds.csv')
d=raw.drop_duplicates(); d=d[(d[['x','y','z']]>0).all(axis=1)].copy()
X=d.drop(columns='price'); y=d.price
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
cat=['cut','color','clarity']; num=[c for c in X if c not in cat]
def pipe(m): return make_pipeline(ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first'),cat),('num','passthrough',num)]),m)
models={'Mean baseline':DummyRegressor(),'Linear regression':LinearRegression(),'Random forest':RandomForestRegressor(n_estimators=70,max_depth=18,min_samples_leaf=3,n_jobs=4,random_state=42),'Histogram gradient boosting':HistGradientBoostingRegressor(max_iter=250,learning_rate=.1,max_leaf_nodes=31,random_state=42)}
results={}; preds={}; fitted={}
for name,m in models.items():
 p=pipe(m); p.fit(Xtr,ytr); pred=p.predict(Xte); preds[name]=pred; fitted[name]=p
 results[name]={'MAE':mean_absolute_error(yte,pred),'RMSE':mean_squared_error(yte,pred)**.5,'R2':r2_score(yte,pred),'train_MAE':mean_absolute_error(ytr,p.predict(Xtr))}
 print(name,results[name],flush=True)
best=min(results,key=lambda n:results[n]['MAE']); pred=preds[best]; e=yte.to_numpy()-pred
bins=pd.cut(Xte.carat,[0,.5,1,1.5,2,6]); sub=pd.DataFrame({'bin':bins,'err':abs(e),'residual':e}).groupby('bin',observed=True).agg(n=('err','size'),MAE=('err','mean'),bias=('residual','mean'))
imp=permutation_importance(fitted[best],Xte,yte,scoring='neg_mean_absolute_error',n_repeats=3,random_state=42,n_jobs=2); importance=pd.Series(imp.importances_mean,index=X.columns).sort_values()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
def save(n): plt.tight_layout(); plt.savefig(P/f'{n}.png',bbox_inches='tight'); plt.close()
plt.figure(figsize=(7,3)); plt.hist(ytr,bins=45,color='#426b82'); plt.xlabel('Price (USD)'); plt.ylabel('Training records'); save('distribution')
plt.figure(figsize=(7,3)); plt.scatter(Xtr.carat,ytr,s=3,alpha=.15,color='#426b82'); plt.xlabel('Carat'); plt.ylabel('Price (USD)'); save('carat')
plt.figure(figsize=(7,3)); plt.scatter(yte,pred,s=4,alpha=.22,color='#426b82'); plt.plot([0,19000],[0,19000],'--',color='black'); plt.xlabel('Observed price (USD)'); plt.ylabel('Predicted price (USD)'); save('predictions')
plt.figure(figsize=(7,3)); plt.scatter(pred,e,s=4,alpha=.2,color='#426b82'); plt.axhline(0,color='black',ls='--'); plt.xlabel('Predicted price (USD)'); plt.ylabel('Observed minus predicted (USD)'); save('residuals')
plt.figure(figsize=(7,3)); importance.plot.barh(color='#426b82'); plt.xlabel('Increase in MAE after shuffling (USD)'); save('importance')
flags=pd.DataFrame({'actual':yte,'prediction':pred,'residual':e,'carat':Xte.carat,'cut':Xte.cut,'color':Xte.color,'clarity':Xte.clarity}); flags['relative_gap']=flags.residual/flags.prediction; flags.to_csv(P/'test_predictions.csv',index=False)
summary={'raw':len(raw),'duplicates':int(raw.duplicated().sum()),'invalid':int(len(raw.drop_duplicates())-len(d)),'missing':int(raw.isna().sum().sum()),'clean':len(d),'train':len(Xtr),'test':len(Xte),'median':float(ytr.median()),'mean':float(ytr.mean()),'correlation':float(Xtr.carat.corr(ytr)),'results':results,'best':best,'subgroups':sub.reset_index().astype({'bin':str}).to_dict('records'),'importance':importance.to_dict(),'high_flags':int((flags.relative_gap>.2).sum()),'low_flags':int((flags.relative_gap<-.2).sum()),'flag_examples':pd.concat([flags.nlargest(2,'relative_gap'),flags.nsmallest(2,'relative_gap')]).to_dict('records')}
(P/'results.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
