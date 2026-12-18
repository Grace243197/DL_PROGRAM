from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
import cv2
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
from src.data.facial_features import FaceExtractor,summarize_priors
from src.data.corruptions import corrupt_frame

CONDS=['original','low_light','motion_blur','eye_occlusion','mouth_occlusion']
CONFIG=dict(face_size=160,face_margin=.20,window_seconds=5,ear_closed_threshold=.2,mar_yawn_threshold=.6)


def delta(a,b):
    x=np.abs(a-b)
    x[:,2:]=np.abs((a[:,2:]-b[:,2:]+180)%360-180)
    return x


def sample(df,n):
    return df.iloc[np.linspace(0,len(df)-1,n,dtype=int)]


def main():
    d=pd.read_csv(ROOT/'features/windows.csv')
    rows=[]
    keys=['ear','mar','pitch','yaw','roll']
    imgs=[]
    test=d[d.split=='test'].sort_values('window_index')
    for _,group in test.groupby('video_key'):
        for i in sample(group,3).index:
            with np.load(ROOT/d.npz_path[i]) as f:
                imgs.append(('uta',i,f['frames']))
    base=ROOT/'data/external/nthu_ddd_small/ikhlaselhamly__nthu-ddd'
    ext=pd.read_csv(ROOT/'features/nthu_ddd/index.csv')
    for _,group in ext.groupby(['subject','label']):
        for i in sample(group,24).index:
            frame=cv2.imdecode(np.fromfile(base/ext.path[i],np.uint8),cv2.IMREAD_COLOR)
            imgs.append(('nthu',i,[frame]))
    with FaceExtractor(CONFIG) as face:
        for count,(source,i,frames) in enumerate(imgs):
            for c in CONDS:
                if source=='nthu' and 'occlusion' in c:
                    continue
                face.last_box=None
                t=time.perf_counter()
                results=[face.extract(corrupt_frame(f,c)) for f in frames]
                valid=np.array([r.detected for r in results])
                a=np.array([r.prior for r in results])
                if c=='original':
                    clean=a.copy()
                diff=delta(a,clean)
                row=dict(source=source,row=i,condition=c,frames=len(a),failed=(~valid).sum(),
                         paired=np.isfinite(diff[:,0]).sum(),ms=(time.perf_counter()-t)*1000)
                for j,k in enumerate(keys):
                    row[k]=np.nansum(diff[:,j])
                    row[k+'_n']=np.isfinite(diff[:,j]).sum()
                if source=='uta':
                    row.update(summarize_priors(a,valid,CONFIG))
                rows.append(row)
            if count%30==0:
                print(count,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'drift_windows.csv',index=False)
    tab=df.groupby(['source','condition']).sum(numeric_only=True)
    tab['failure']=tab.failed/tab.frames
    for k in keys:
        tab[k]/=tab[k+'_n']
    tab[['frames','failed','failure','paired']+keys].to_csv(OUT/'drift.csv')


if __name__=='__main__':
    main()
