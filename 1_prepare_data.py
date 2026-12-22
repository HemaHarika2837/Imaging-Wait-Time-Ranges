"""Reads one sheet, builds the known-at-arrival inputs and writes <sheet>.pkl to the current folder.
Usage: 1_prepare_data.py F1 <WaitData_Published.xlsx>"""
import sys, pandas as pd, numpy as np, joblib, json
f,xlsx=sys.argv[1:3]; d=pd.read_excel(xlsx,sheet_name=f)
n0=len(d); d=d.dropna().sort_values('x_ArrivalDTTM',kind='stable').reset_index(drop=True)
A,S,B=[d[c].values.astype('datetime64[s]').astype('int64')/60 for c in ('x_ArrivalDTTM','x_ScheduledDTTM','x_BeginDTTM')]
y=d.Wait.values.astype(float); ref=A if f=='F4' else S
info=dict(rows=n0,kept=len(d),wait_match=float((np.abs((B-ref)-y)<=1.01).mean()),begin_before_arrival=float((B<A).mean()),prev_not_started=float((B[:-1]>=A[1:]).mean()))
X=d.drop(columns=['Wait']).select_dtypes('number').copy(); raw=list(X.columns)
if f!='F4': X['Minutes_To_Scheduled']=S-A
o=np.argsort(B,kind='stable'); ys=y[o]; pos=np.searchsorted(B[o],A,side='left'); i=np.arange(len(y))
def lag(get):
    L=np.column_stack([get(k) for k in range(1,11)]); return np.column_stack([L[:,:3],L[:,:5].mean(1),L.mean(1),L[:,:5].std(1),L.std(1)])
safe=lag(lambda k: np.where(pos-k>=0, ys[np.maximum(pos-k,0)], np.nan)); naive=lag(lambda k: np.where(i-k>=0, y[np.maximum(i-k,0)], np.nan))
# still waiting at arrival: arrived earlier (row order), exam not begun, same day window
W=np.full((len(y),7),np.nan)
for r in range(len(y)):
    a=max(0,r-150); j=np.arange(a,r); j=j[(B[j]>=A[r])&(A[r]-A[j]<720)]
    if len(j)==0: W[r]=[0,0,0,0,0,0,0]; continue
    el=A[r]-ref[j]; w=A[r]-A[j]     # minutes past the reference time so far; minutes since arrival
    W[r]=[len(j),el.max(),el.mean(),el[-1],w.max(),w.mean(),(el>0).sum()]
ok=~np.isnan(safe).any(1)&~np.isnan(naive).any(1); info['warmup_dropped']=int((~ok).sum())
D=dict(X=X.values[ok].astype('float32'),cols=list(X.columns),safe=safe[ok],naive=naive[ok],wait=W[ok],y=y[ok],A=A[ok],mts=(S-A)[ok],day=d.x_ArrivalDTTM.dt.to_period('M').astype(str).values[ok])
D['n']=int(ok.sum()*.8)   # first 80%: training and correction exams
joblib.dump(D,f+'.pkl'); print(f,json.dumps(info),'n_train',D['n'],'n_test',len(D['y'])-D['n'])
