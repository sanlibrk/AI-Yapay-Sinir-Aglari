"""Çevrimdışı Iris gösterimi ve GitHub hareketli önizlemesi."""
from pathlib import Path
import io,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

P=Path(__file__).resolve().parent
D=load_iris(); X=StandardScaler().fit_transform(D.data); p=PCA(2).fit(X); xy=p.transform(X)
frames={}
for k,starts in [(2,[7,55]),(3,[7,55,110])]:
 c=X[starts].copy();f=[]
 for n in range(30):
  dist=((X[:,None]-c[None])**2).sum(2); z=dist.argmin(1)
  f.append(dict(z=z.tolist(),c=p.transform(c).round(5).tolist(),cost=round(float(dist.min(1).sum()),4),sizes=np.bincount(z,minlength=k).tolist()))
  new=np.array([X[z==i].mean(0) if (z==i).any() else c[i] for i in range(k)])
  if np.allclose(new,c,rtol=0,atol=1e-12):break
  c=new
 assert all(a['cost']>=b['cost'] for a,b in zip(f,f[1:])) and sum(f[-1]['sizes'])==150
 frames[k]=f
PLOT=['#177B60','#BA5235','#6250AC']
images=[]
for idx,f in enumerate(frames[3]):
 fig,ax=plt.subplots(figsize=(8.2,4.1),dpi=100,facecolor='#F8F5EE');ax.set_facecolor('#F8F5EE')
 ax.scatter(xy[:,0],xy[:,1],s=25,c=[PLOT[i] for i in f['z']],alpha=.84)
 cent=np.array(f['c']);ax.scatter(cent[:,0],cent[:,1],s=132,c=PLOT,marker='D',edgecolors='black',linewidths=1.2)
 ax.set(xlabel='PCA 1',ylabel='PCA 2',xlim=(-3.5,3.7),ylim=(-3.2,3.2))
 fig.text(.079,.925,'Iris · 150 gerçek ölçüm · K-means (k = 3)',size=16,weight='bold',color='#152B25')
 fig.text(.079,.861,f"Tur {idx+1}/{len(frames[3])}  |  Inertia: {f['cost']:.2f}  |  Kümeler: "+' / '.join(map(str,f['sizes'])),size=11,color='#294D43')
 ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);fig.subplots_adjust(left=.095,right=.97,bottom=.14,top=.79)
 with io.BytesIO() as b:
  fig.savefig(b,format='png');b.seek(0);images.append(Image.open(b).convert('P',palette=Image.Palette.ADAPTIVE).copy())
 plt.close(fig)
images[0].save(P/'iris-kmeans.gif',save_all=True,append_images=images[1:],duration=[1300]*(len(images)-1)+[2500],loop=0,optimize=True)
data=dict(xy=xy.round(5).tolist(),measure=D.data.tolist(),species=D.target.tolist(),names=D.target_names.tolist(),frames=frames)
page=(P/'iris-kmeans-sablon.html').read_text()
(P/'iris-kmeans.html').write_text(page.replace('__DATA__',json.dumps(data,separators=(',',':'))))
print({k:[len(v),v[-1]['cost']] for k,v in frames.items()})
