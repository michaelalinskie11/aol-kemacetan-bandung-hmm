"""Validasi silang per hari HANYA pada data latih (hari 1-50) untuk memilih varian HMM.
Data uji (hari 51-62) tidak disentuh di skrip ini."""
import numpy as np, pandas as pd
from gen_data_b import bangkitkan
from eksperimen_b import siapkan, urutan_dari
from hmm_model import HMMSupervised
HUJAN={"Cerah":0,"Mendung":0,"Hujan Ringan":1,"Hujan Lebat":1}
W4={"Cerah":0,"Mendung":1,"Hujan Ringan":2,"Hujan Lebat":3}

class HMMCuaca(HMMSupervised):
    """Emisi B bergantung pada kelompok cuaca g: b_i(k | g). Transisi tetap per jam dan jenis hari."""
    def __init__(self, G, **kw): super().__init__(**kw); self.G=G
    def fit(self, urutan):
        super().fit(urutan)
        h=np.full((self.G,self.K,self.M),self.alpha)
        for u in urutan:
            for s,o,g in zip(u["state"],u["obs"],u["g"]): h[g,s,o]+=1
        self.Bg=h/h.sum(-1,keepdims=True); return self
    def filter(self, obs, weekend, g):
        a=self._pi(weekend)*self.Bg[g[0]][:,obs[0]]; a/=a.sum(); out=[a]
        for t in range(1,len(obs)):
            a=(out[-1]@self._A(weekend,t-1))*self.Bg[g[t]][:,obs[t]]; a/=a.sum(); out.append(a)
        return np.array(out)

def run(seed):
    df=siapkan(bangkitkan(seed)); lat=df[df.latih].copy()
    lat["g2"]=lat.weather_condition.map(HUJAN); lat["g4"]=lat.weather_condition.map(W4)
    hari=np.array(sorted(lat.hari_ke.unique())); folds=np.array_split(hari,5)
    res={k:[] for k in ["HMM per jam","HMM+cuaca 2 kel.","HMM+cuaca 4 kel."]}
    for f in folds:
        tr,va=lat[~lat.hari_ke.isin(f)],lat[lat.hari_ke.isin(f)]
        U=lambda d,col:[dict(u,g=d.loc[u["index"],col].to_numpy()) for u in urutan_dari(d)]
        base=HMMSupervised().fit(urutan_dari(tr))
        m2=HMMCuaca(2).fit(U(tr,"g2")); m4=HMMCuaca(4).fit(U(tr,"g4"))
        for nama,mod,col in [("HMM per jam",base,None),("HMM+cuaca 2 kel.",m2,"g2"),("HMM+cuaca 4 kel.",m4,"g4")]:
            b1=n1=b2=n2=0
            for u in (U(va,col) if col else urutan_dari(va)):
                al=mod.filter(u["obs"],u["weekend"],u["g"]) if col else mod.filter(u["obs"],u["weekend"])
                b1+=(al.argmax(1)==u["state"]).sum(); n1+=len(al)
                nx=np.array([al[t]@mod._A(u["weekend"],t) for t in range(len(al)-1)])
                b2+=(nx.argmax(1)==u["state"][1:]).sum(); n2+=len(nx)
            res[nama].append((b1/n1,b2/n2))
    return {k:np.mean(v,0) for k,v in res.items()}
for s in [2026,11,22,33,44]:
    r=run(s); print(s,{k:[round(x*100,1) for x in v] for k,v in r.items()})
