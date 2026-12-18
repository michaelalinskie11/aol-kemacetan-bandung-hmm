"""Varian: transisi per jam dikalikan faktor cuaca R_g[i,j] = A_homogen_g / A_homogen (g = hujan atau tidak pada jam t).
Hanya validasi silang per hari pada data latih."""
import numpy as np
from gen_data_b import bangkitkan
from eksperimen_b import siapkan, urutan_dari
from hmm_model import HMMSupervised
HUJAN={"Cerah":0,"Mendung":0,"Hujan Ringan":1,"Hujan Lebat":1}
def run(seed):
    df=siapkan(bangkitkan(seed)); lat=df[df.latih].copy(); lat["g"]=lat.weather_condition.map(HUJAN)
    hari=np.array(sorted(lat.hari_ke.unique())); out={"per jam":[],"per jam x cuaca":[]}
    for f in np.array_split(hari,5):
        tr,va=lat[~lat.hari_ke.isin(f)],lat[lat.hari_ke.isin(f)]
        m=HMMSupervised().fit(urutan_dari(tr))
        h=np.ones((2,3,3)); hall=np.ones((3,3))
        for u in urutan_dari(tr):
            g=tr.loc[u["index"],"g"].to_numpy(); s=u["state"]
            for t in range(len(s)-1): h[g[t],s[t],s[t+1]]+=1; hall[s[t],s[t+1]]+=1
        R=(h/h.sum(-1,keepdims=True))/(hall/hall.sum(-1,keepdims=True))
        b=[0,0];n=0
        for u in urutan_dari(va):
            g=va.loc[u["index"],"g"].to_numpy(); al=m.filter(u["obs"],u["weekend"])
            for t in range(len(al)-1):
                A=m._A(u["weekend"],t); A2=A*R[g[t]]; A2/=A2.sum(-1,keepdims=True)
                b[0]+=(al[t]@A).argmax()==u["state"][t+1]; b[1]+=(al[t]@A2).argmax()==u["state"][t+1]; n+=1
        out["per jam"].append(b[0]/n); out["per jam x cuaca"].append(b[1]/n)
    return {k:round(np.mean(v)*100,1) for k,v in out.items()}
for s in [2026,11,22,33,44]: print(s,run(s))
