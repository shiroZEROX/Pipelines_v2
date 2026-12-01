"""Busqueda de features/objetivo/modelo para la lineal. Usa solo train (CV por escena) y val; no lee test. Salida: resultados/exp_<csv>.csv"""
import numpy as np, pandas as pd, warnings, itertools
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge, RidgeCV, ElasticNetCV, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def met(y,p): return dict(mae=mean_absolute_error(y,p), rmse=mean_squared_error(y,p)**.5, r2=r2_score(y,p))

def feats(d, nivel):
    X = pd.DataFrame(index=d.index)
    for c in ["distancia","ancho","largo","alto","visibilidad"]: X[c]=d[c].astype(float)
    if nivel=="base_sin_vis": X=X.drop(columns="visibilidad")
    cat = pd.get_dummies(d.categoria).reindex(columns=["vehiculo","peaton","otros"],fill_value=0).astype(float)
    if nivel in ("base","base_sin_vis"): return pd.concat([X,cat],axis=1)
    dist=d.distancia.clip(lower=1.0); area=d.ancho*d.largo; vol=area*d.alto
    F=pd.DataFrame(index=d.index)
    F["log_d"]=np.log(dist); F["inv_d"]=1/dist; F["inv_d2"]=1/dist**2
    F["log_area"]=np.log(area); F["log_vol"]=np.log(vol)
    F["log_ancho"]=np.log(d.ancho); F["log_largo"]=np.log(d.largo); F["log_alto"]=np.log(d.alto)
    F["area_d2"]=area/dist**2; F["vol_d2"]=vol/dist**2; F["alto_d2"]=d.alto*d.ancho/dist**2
    F["vis"]=d.visibilidad.astype(float)
    for v in (1,2,3): F[f"vis{v}"]=(d.visibilidad==v).astype(float)
    F["vis_area_d2"]=F.vis*F.area_d2/4
    F["vis_inv_d2"]=F.vis*F.inv_d2/4
    F=pd.concat([F,cat],axis=1)
    if nivel=="rico_cat":  # interacciones con categoria
        for c in ["vehiculo","peaton","otros"]:
            for k in ["log_d","log_area","vis","area_d2"]: F[f"{c}_{k}"]=cat[c]*F[k]
    return F

class Mod:
    def __init__(s, kind, target, clip, alpha=None, l1=None):
        s.kind,s.target,s.clip,s.alpha,s.l1=kind,target,clip,alpha,l1
    def fit(s,X,y,groups=None):
        y=np.asarray(y,float)
        if s.clip: s.cap=np.quantile(y,s.clip); y=np.minimum(y,s.cap)
        s.sc=StandardScaler().fit(X); Z=s.sc.transform(X)
        t=s.tf(y)
        cv=list(GroupKFold(n_splits=min(5,len(np.unique(groups)))).split(Z,t,groups)) if groups is not None else 5
        if s.kind=="ridge": s.m=Ridge(alpha=s.alpha)
        elif s.kind=="ridgecv": s.m=RidgeCV(alphas=np.logspace(-3,3,25),cv=cv)
        elif s.kind=="enet": s.m=ElasticNetCV(l1_ratio=[.1,.5,.9,1.],alphas=np.logspace(-4,1,30),cv=cv,max_iter=20000,random_state=42)
        elif s.kind=="huber": s.m=HuberRegressor(alpha=s.alpha or 1e-3,epsilon=1.35,max_iter=1000)
        s.m.fit(Z,t)
        if s.target=="log1p":  # smearing de Duan
            r=t-s.m.predict(Z); s.smear=np.mean(np.exp(r))
        return s
    def tf(s,y): return np.log1p(y) if s.target=="log1p" else (np.sqrt(y) if s.target=="sqrt" else y)
    def predict(s,X):
        p=s.m.predict(s.sc.transform(X))
        if s.target=="log1p": p=np.expm1(p)*1.0
        elif s.target=="sqrt": p=np.maximum(p,0)**2
        return np.maximum(p,0)
    def predict_smear(s,X):
        p=s.m.predict(s.sc.transform(X)); return np.maximum(np.expm1(p)*s.smear,0)
    def cvrmse(s,X,y,g):  # CV por escena solo en train
        out=np.zeros(len(y)); y=np.asarray(y,float)
        for tr,te in GroupKFold(n_splits=min(5,len(np.unique(g)))).split(X,y,g):
            m=Mod(s.kind,s.target,s.clip,s.alpha,s.l1).fit(X.iloc[tr],y[tr],g[tr]); out[te]=m.predict(X.iloc[te])
        return mean_squared_error(y,out)**.5

def run(csv, etiqueta):
    d=pd.read_csv(csv)
    tr=d[d.particion=="entrenamiento"]; va=d[d.particion=="validacion"]
    g=tr.escena.values
    ytr,yva=tr.puntos_lidar.values,va.puntos_lidar.values
    print(f"\n##### {etiqueta}  (baseline media-train val: {met(yva,np.full(len(yva),ytr.mean()))})")
    filas=[]
    for nivel in ("base_sin_vis","base","rico","rico_cat"):
        if etiqueta=="v1" and nivel in("base",): continue
        Xtr,Xva=feats(tr,nivel),feats(va,nivel)
        for kind,target,clip in itertools.product(["ridgecv","enet","huber"],["raw","log1p","sqrt"],[None,.99,.995]):
            try:
                m=Mod(kind,target,clip).fit(Xtr,ytr,g); p=m.predict(Xva); r=met(yva,p)
                cv=m.cvrmse(Xtr,ytr,g)
                filas.append(dict(nivel=nivel,modelo=kind,objetivo=target,recorte=clip,cv_rmse_train=cv,val_mae=r["mae"],val_rmse=r["rmse"],val_r2=r["r2"]))
            except Exception as e: print("fallo",nivel,kind,target,clip,e)
    df=pd.DataFrame(filas).sort_values("cv_rmse_train")
    df.to_csv(f"{SP}/exp_{etiqueta}.csv",index=False)
    print(df.head(12).round(3).to_string(index=False))
    print("-- mejor por val_rmse (solo informativo):"); print(df.sort_values("val_rmse").head(5).round(3).to_string(index=False))
SP="resultados"
run("datos/procesados/objetos_v1.csv","v1")
run("datos/procesados/objetos.csv","v2")
