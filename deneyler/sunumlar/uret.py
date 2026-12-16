"""Görsel sunumlar: python deneyler/sunumlar/uret.py [--fonts ROOT]."""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse,csv,json,math
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from sklearn.datasets import load_diabetes,load_iris,load_digits
from sys import path as module_path

P=Path(__file__).resolve().parent; E=P.parent
module_path.insert(0, str(E))
from siniflandirma.run_classification import load_penguins
ap=argparse.ArgumentParser();ap.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/truetype/artifacts'));args=ap.parse_args()
font_files={'Head':'fraunces/Fraunces_700Bold.ttf','Sans':'ibm-plex-sans/IBMPlexSans_400Regular.ttf','Bold':'ibm-plex-sans/IBMPlexSans_700Bold.ttf'}
for k,v in font_files.items(): pdfmetrics.registerFont(TTFont(k,str(args.fonts/v)))
def J(path):return json.loads((E/path).read_text())
R=J('regresyon/sonuclar.json'); N=J('sinir_aglari/neural-results.json'); F=J('temeller/sonuclar.json')
S=J('siniflandirma/results/results.json');K=J('kumeleme/sonuclar/sonuclar.json');D=J('sunumlar/veri_kaniti.json')
iris=load_iris(); penguins=load_penguins(); digits=load_digits(); dia=load_diabetes(scaled=False)
with (E/'kumeleme/sonuclar/ornek_kumeleri.csv').open() as f: assign=list(csv.DictReader(f))
with (E/'kumeleme/sonuclar/k_taramasi.csv').open() as f: kval=list(csv.DictReader(f))
with (E/'siniflandirma/results/predictions.csv').open() as f: classpred=list(csv.DictReader(f))
cc=['#007963','#B24C30','#5B51A5']
styles=[('#096959','#E5F2E9','#E8B754'),('#A34332','#F8E9E1','#F1C16D'),('#4E4996','#ECE9F8','#EABB68'),('#24608B','#E5F0F6','#F2B667')]
W=1280;H=720;ink='#181E25';mute='#465561';paper='#F9F7F1';white='#FFFFFF'
def fmt(v,n=2):return f'{float(v):.{n}f}'.replace('.',',')
def col(x):return HexColor(x) if isinstance(x,str) else x
def rect(c,x,y,w,h,color,r=0):
    c.setFillColor(col(color));c.roundRect(x,y,w,h,r,fill=1,stroke=0) if r else c.rect(x,y,w,h,fill=1,stroke=0)
def line(c,x,y,x2,y2,color='#CBD3D0',width=1):
    c.setStrokeColor(col(color));c.setLineWidth(width);c.line(x,y,x2,y2)
def text(c,x,y,s,size=16,font='Sans',color=ink):
    c.setFont(font,size);c.setFillColor(col(color));c.drawString(x,y,str(s))
def para(c,x,top,w,s,size=20,leading=None,font='Sans',color=ink):
    p=Paragraph(escape(s),ParagraphStyle('p',fontName=font,fontSize=size,leading=leading or size*1.29,textColor=col(color),splitLongWords=True))
    _,h=p.wrap(w,H);p.drawOn(c,x,top-h);return top-h
def dot(c,x,y,r,color):
    c.setFillColor(col(color));c.circle(x,y,r,fill=1,stroke=0)
def foot(c,n,total,i):
    line(c,54,43,1226,43);text(c,54,22,'YAPAY SİNİR AĞLARI  /  DERS PROJESİ  /  BURAK ŞANLI',11,'Bold',mute)
    text(c,1131,22,f'{i:02d}    /    {n:02d}–{total:02d}',11,'Bold',mute)
def title(c,x,y,t,accent):
    text(c,x,y,t,16,'Bold',accent)
def card(c,x,y,w,h,accent,t,value,sub):
    rect(c,x,y,w,h,white,11);text(c,x+15,y+h-25,t,16,'Bold',accent)
    text(c,x+15,y+34,value,26,'Head');para(c,x+15,y+27,w-30,sub,13,17,color=mute)
def rows(c,x,y,w,labels,data,accent):
    cell=w/len(labels)
    for j,t in enumerate(labels): text(c,x+j*cell,y,t,13,'Bold',accent)
    for i,row in enumerate(data):
        yy=y-34*(i+1)
        rect(c,x-7,yy-7,w+7,26,white,5)
        for j,t in enumerate(row):text(c,x+j*cell,yy,t,14,'Bold' if j==0 else 'Sans')
def chain(c,x,y,w,items,accent):
    unit=w/len(items)
    for i,(t,v) in enumerate(items):
        xx=x+i*unit
        rect(c,xx,y,unit-11,88,white,9);text(c,xx+12,y+61,t,14,'Bold',accent)
        para(c,xx+12,y+56,unit-35,v,15,18)
        if i<len(items)-1:text(c,xx+unit-14,y+40,'›',24,'Bold',accent)
def bars(c,x,y,w,h,labels,vals,accent,maximum,labels_fmt=None):
    step=h/len(labels)
    for i,(label,value) in enumerate(zip(labels,vals)):
        yy=y+h-(i+1)*step
        text(c,x,yy+24,label,15,'Bold')
        rect(c,x,yy+7,w,9,white,4);rect(c,x,yy+7,w*value/maximum,9,accent,4)
        v=(labels_fmt or [fmt(a) for a in vals])[i];tw=pdfmetrics.stringWidth(v,'Bold',15)
        text(c,x+w-tw,yy+24,v,15,'Bold',accent)
def scatter(c,x,y,w,h,xs,ys,labels,tx,ty):
    xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    for i in range(5):line(c,x,y+h*i/4,x+w,y+h*i/4,'#CDDAD5')
    for a,b,l in zip(xs,ys,labels):dot(c,x+(a-xmin)/(xmax-xmin)*w,y+(b-ymin)/(ymax-ymin)*h,3.4,cc[int(l)%3])
    line(c,x,y,x+w,y,ink);line(c,x,y,x,y+h,ink)
    text(c,x,y-23,tx,13,'Bold',mute);text(c,x,y+h+9,ty,13,'Bold',mute)
def matrix(c,x,y,m,names,s,accent):
    mx=max(max(row) for row in m);base=col(accent)
    for i,n in enumerate(names):text(c,x+i*s+5,y+11,n,12,'Bold',accent);text(c,x-26,y-(i+1)*s+12,n,12,'Bold',accent)
    for i,row in enumerate(m):
        for j,v in enumerate(row):
            a=0.09+0.85*v/mx;u=Color(1-a+a*base.red,1-a+a*base.green,1-a+a*base.blue)
            rect(c,x+j*s,y-(i+1)*s,s-2,s-2,u,3)
            text(c,x+j*s+s*.27,y-(i+1)*s+s*.32,str(v),int(s*.34),'Bold',white if a>0.62 else ink)
def pixels(c,x,y,data,size=13):
    for i,row in enumerate(data):
      for j,v in enumerate(row):
        sh=0.96-float(v)/16*.88
        rect(c,x+j*size,y+(7-i)*size,size-1,size-1,Color(sh,sh,sh),1)
def example_diab(c,x,y,accent):
    rid=0;t=R['predictions'];n=t['row_ids'].index(rid)
    x0=dia.data[rid]; rows(c,x,y,515,['Satır','Yaş','BMI','Kan basıncı'],[['#0',fmt(x0[0],0),fmt(x0[2],1),fmt(x0[3],0)]],accent)
    bars(c,x,y-196,508,125,['Gerçek hedef','BMI tahmini','10 özellik tahmini'],[t[j][n] for j in ('actual','linear_bmi','linear_all')],accent,260)
def extras(i):
    return [
      [('Test satırı #0: gerçek ve tahmin','Diabetes’te tek satırı veri kaynağından tahmine kadar okuyalım.',[('Model neyi görüyor?','59 yaş, BMI 32,1 ve kan basıncı 101. Çoklu model bu satırdaki toplam 10 başlangıç ölçümünü kullanıyor.'),('Hedef ve tahmin','Gerçek sonuç 151. BMI modeli 213,61; çoklu model 210,74 tahmin etti. Bu kayıtta ikisi de yüksek kaldı.'),('Yorum','Bu tek örnek genel performans değildir. %15,50 iyileşme 89 kaydın RMSE karşılaştırmasıdır.')],'patient')],
      [('Iris ve Palmer Penguins','Aynı yöntemler çiçek ve penguen saha ölçümlerinde deneniyor.',[('Iris · 150 × 4','Dört uzunluk/genişlik ölçümü santimetre cinsindendir. Etiket setosa, versicolor veya virginica.'),('Penguen · 342 × 4','Gaga, yüzgeç ve kütle ölçümleriyle üç tür tahmin edilir. Ölçümleri eksik iki kayıt çıkarıldı; ada, yıl ve cinsiyet modele girmedi.'),('Gerçek penguen #296','Tür Chinstrap. Gaussian NB Adelie dedi; ağaç ve orman doğru bildi. Ölçümler sağda, Iris hatası son slaytta.')],'classdata')],
      [('Aynı Iris satırı, bu kez etiketsiz','Kümeleme deneyinde dört ölçüm var; tür sütunu eğitimde kapalı.',[('Ölçüm satırı #7','Çanak yaprak 5,0 × 3,4 cm; taç yaprak 1,5 × 0,2 cm. Bu satır gerçek Iris kaydıdır.'),('İşlenen veri','Dört sütun standartlaştırılır. Atama bu 4B uzayda en yakın merkeze yapılır; sağdaki iki eksen yalnız okunur bir görünüm.'),('Uygulama karşılığı','Etiketi olmayan ölçümlerde grupları keşfetmeye yarar. Küme bir tür adı ya da teşhis değildir.')],'irisdata')],
      [('Digits: piksellerden model hatasına','450 ayrı test görüntüsünden seçilmiş dört örnek; görsel açıklama, örneklem değil.',[('Veri','1.797 el yazısı rakam örneği. Her örnek 8 × 8, yani 64 adet 0–16 yoğunluk girdisi. Hedef 0–9.'),('İki model aynı görüntüyü gördü','430 örnekte ikisi doğru, 10’da yalnız lojistik, 3’te yalnız MLP, 7’sinde ikisi de yanlış.'),('Örnek niye var?','Sağdaki her kart bir durumdan seçildi. Başarı yüzdesi bu dört görselden değil, 450 kayıttan gelir.')],'digits')]
    ][i]
def visual(c,i,mode,accent,soft):
    x,y,w,h=665,94,554,453;rect(c,x,y,w,h,soft,18)
    a=x+22;top=y+h-35
    dataTitle={'patient':'Gerçek test kaydı #0 · Diabetes','regbars':'Test RMSE · 89 ortak kayıt','poly':'Polinom derece taraması · RMSE','regflow':'Ham kayıt → eğitim → test','regplot':'89 test kaydı · Gerçek ve tahmin','classdata':'Gerçek test satırı · Penguen #296','classbars':'Penguen türü · 86 test örneği','bayes':'Bir mavi top gözlendiğinde','matrix':'Random Forest · Iris test matrisi','classflow':'İki veri seti · aynı deney kurgusu','irisdata':'Iris ölçümleri · taç yapraklar','irisk':'Etiketsiz k seçimi · 150 kayıt','iriscomp':'K-means ve Ward · karşılaştırma','irisflow':'Etiketi kapat, sonra denetle','digits':'Dört gerçek test görüntüsü','digitbars':'Digits · 450 ayrılmış test','xor':'AND ve XOR · tüm girişler','found':'Sentetik ve kontrollü örnekler','som':'Kohonen · kuantalama hatası','nnflow':'Görüntüden sınıfa · Digits'}[mode]
    title(c,a,top,dataTitle,accent)
    if mode=='patient':example_diab(c,a,top-48,accent)
    elif mode=='regbars':
        keys=['mean','linear_bmi','linear_all'];vals=[R['models'][j]['test']['rmse'] for j in keys]
        bars(c,a,y+103,505,248,['Hedef ortalaması','Yalnız BMI','10 özellik'],vals,accent,80)
        text(c,a,y+47,'%15,50 daha düşük RMSE',25,'Head',accent)
    elif mode=='poly':
        rr=R['cv'];rows(c,a,top-48,508,['Derece','Eğitim RMSE','Doğrulama RMSE'],[[str(z['degree']),fmt(z['train_rmse']),fmt(z['validation_rmse'])] for z in rr],accent)
        para(c,a,y+103,500,'Derece 15’in uç doğrulama hatası grafiği ezmesin diye değerleri aynı tabloda gösterdik. Seçim testten önce.',16,color=mute)
    elif mode=='regplot':
        t=R['predictions'];scatter(c,a+8,y+105,495,205,t['actual'],t['linear_all'],[0]*R['test_n'],'Gerçek hedef puanı →','↑ 10 özellikli tahmin')
        text(c,a,y+47,'Her nokta ayrı bir test kaydı.',18,'Bold',accent)
    elif mode=='regflow':
        chain(c,a,y+246,510,[('01','442 gerçek ölçüm'),('02','353 eğitim kaydı'),('03','89 ayrı test kaydı')],accent)
        card(c,a,y+93,244,111,accent,'GİRDİ','10 sütun','Yaş, BMI, kan basıncı vb.')
        card(c,a+256,y+93,244,111,accent,'HEDEF','1 yıl','İlerleme puanı, tanı değil.')
    elif mode=='classdata':
        u=penguins.data[296];pred=next(z for z in classpred if z['dataset']=='penguen' and z['model']=='Gaussian NB' and z['row']=='296')
        rows(c,a,top-52,506,['Gaga U.','Gaga D.','Yüzgeç','Kütle'],[[fmt(v,1)+' mm' for v in u[:2]]+[fmt(u[2],0)+' mm',fmt(u[3],0)+' g']],accent)
        card(c,a,y+180,244,101,accent,'GERÇEK',pred['true'],'Random Forest da doğru bildi.')
        card(c,a+256,y+180,244,101,accent,'GAUSSIAN NB',pred['predicted'],'Bu test kaydında model yanıldı.')
        rows(c,a,y+138,509,['Veri','Satır','Sütun','Test'],[['Iris','150','4','38'],['Penguen','342','4','86']],accent)
    elif mode=='classbars':
        scores=[r for r in S['scores'] if r['dataset']=='penguen']
        vals=[r['accuracy_pct'] for r in scores]
        bars(c,a,y+65,507,301,[f"{r['model']} · {r['correct']}/{r['test_n']}" for r in scores],vals,accent,100,['%'+fmt(v) for v in vals])
    elif mode=='bayes':
        chain(c,a,y+238,508,[('Önsel','A ve B eşit'),('Kanıt','Mavi top'),('Sonsal','A %37,50 · B %62,50')],accent)
        bars(c,a,y+91,505,114,['A | mavi','B | mavi'],[37.5,62.5],accent,100,['%37,50','%62,50'])
        text(c,a,y+46,'Koşullu olasılık, doğruluk yüzdesi değildir.',16,'Bold',mute)
    elif mode=='matrix':
        m=S['confusion']['iris / Random Forest'];m=m['matrix'] if isinstance(m,dict) else m
        matrix(c,a+43,top-90,m,['S','Ve','Vi'],86,accent);para(c,a+322,top-100,180,'Satır gerçek tür, sütun tahmin. Köşegen doğru örnekleri gösterir.',19,color=mute)
        text(c,a,y+43,'35 doğru / 38 test  ·  %92,11',22,'Head',accent)
        text(c,a,y+16,'Iris #134: Virginica → Versicolor (yanlış).',14,'Bold',mute)
    elif mode=='classflow':
        chain(c,a,y+239,510,[('Veri','Iris ve penguen'),('Bölme','%25 tabakalı test'),('Eğitim','3 × 5 iç doğrulama'),('Ölçüm','F1 ve doğruluk')],accent)
        card(c,a,y+82,244,108,accent,'IRIS','112 + 38','Eğitim + ayrı test')
        card(c,a+255,y+82,244,108,accent,'PENGUEN','256 + 86','Eğitim + ayrı test')
    elif mode=='irisdata':
        scatter(c,a+5,y+107,500,211,iris.data[:,2],iris.data[:,3],[int(r['kmeans']) for r in assign],'Taç yaprak uzunluğu (cm) →','↑ Taç yaprak genişliği (cm)')
        text(c,a,y+47,'Renkler model kümeleri; gerçek tür değil.',16,'Bold',accent)
    elif mode=='irisk':
        bars(c,a,y+45,510,323,[f'k = {r["k"]}' for r in kval],[float(r['silhouette']) for r in kval],accent,.65,[fmt(r['silhouette'],3) for r in kval])
    elif mode=='iriscomp':
        rows(c,a,top-48,512,['Yöntem','Silüet','ARI','NMI'],[['K-means 2','0,582','0,568','0,734'],['Ward 2','0,577','0,544','0,692'],['K-means 3','0,460','0,620','0,659']],accent)
        barY=y+122;rect(c,a,barY,340,26,accent,6);rect(c,a+340,barY,170,26,'#B86446',6)
        text(c,a,barY+40,'100 / 150  ·  %66,67',17,'Bold',accent);text(c,a+340,barY+40,'50 / 150  ·  %33,33',16,'Bold',accent)
        text(c,a,y+68,'Oranlar K-means k=2 küme payı.',16,'Bold',mute)
    elif mode=='irisflow':
        chain(c,a,y+235,510,[('01','150 × 4 ölçüm'),('02','Ölçekle'),('03','Merkeze ata'),('04','Etiketi sonra aç')],accent)
        para(c,a,y+193,499,'Ölçekleme, daha büyük sayılı sütunların uzaklığa tek başına hâkim olmasını engeller. Silüet gerçek türü görmez; ARI ve NMI görür.',21,color=mute)
    elif mode=='digits':
        for p,(key,v) in enumerate(D['examples'].items()):
            u=v[0]; xx=a+(p%2)*255;yy=y+202-(p//2)*160;rect(c,xx,yy-8,243,145,white,9)
            pixels(c,xx+10,yy+14,u['pixels_8x8'],12)
            text(c,xx+114,yy+99,f"Satır #{u['dataset_index_zero_based']}",13,'Bold',accent)
            for q,(ttl,kk) in enumerate([('Gerçek','true'),('Lojistik','logistic'),('MLP','mlp')]):text(c,xx+114,yy+72-22*q,f"{ttl}: {u[kk]}",16,'Bold' if q==0 else 'Sans')
    elif mode=='digitbars':
        bars(c,a,y+106,510,238,['Çoğunluk · 46/450','Lojistik · 440/450','MLP · 433/450'],[46/450*100,440/450*100,433/450*100],accent,100,['%10,22','%97,78','%96,22'])
        text(c,a,y+47,'Fark: 7 örnek, 1,56 yüzde puan',23,'Head',accent)
    elif mode=='xor':
        t=N['truth_table'];v=[]
        for q,i2 in enumerate(t['inputs']):v.append([str(i2).replace(' ','')]+[str(t[z][q]) for z in ['xor_targets','adaline_xor_predictions','madaline_xor_predictions']])
        rows(c,a,top-52,500,['Girdi','Hedef XOR','ADALINE','MADALINE'],v,accent)
        text(c,a,y+83,'XOR: 2/4 → 4/4',24,'Head',accent);text(c,a,y+48,'Dördü de doğruluk tablosu; ayrı test yok.',16,'Bold',mute)
    elif mode=='found':
        rows(c,a,top-52,509,['Deney','Sonuç','Payda'],[['Genetik','6 optimum','50 koşu'],['Rastgele','6 optimum','50 koşu'],['Hopfield','44 doğru','56 bozulma']],accent)
        para(c,a,y+145,500,'GA ve rastgele arama: %12. Hopfield iki bit bozulmada %78,57. İki yüzde farklı sorulara yanıt verir.',20,color=mute)
    elif mode=='som':
        bars(c,a,y+137,506,173,['Başlangıç','Eğitimden sonra'],[.10904,.06767],accent,.12,['0,1090','0,0677'])
        text(c,a,y+72,'120 eğitim + 60 sentetik test',23,'Head',accent)
    elif mode=='nnflow':
        chain(c,a,y+224,507,[('Girdi','8 × 8 piksel'),('Özellik','64 yoğunluk'),('Gizli','64 MLP birimi'),('Çıkış','0–9 rakam')],accent)
        card(c,a,y+74,243,107,accent,'EĞİTİM','1.347','Erken durdurma içeride.')
        card(c,a+255,y+74,243,107,accent,'DIŞ TEST','450','Seçime veya fit’e girmez.')
cmap=[['regflow','patient','poly','regbars','poly','regplot','regflow'],['bayes','classdata','classflow','classflow','classbars','bayes','matrix'],['irisflow','irisdata','irisflow','irisk','iriscomp','irisdata'],['nnflow','xor','nnflow','xor','digitbars','digitbars','found','som','xor','digits']]
coverModes=['patient','classdata','irisdata','digits']
labels=[('Sağlık ölçümleri','Diabetes · 442 kayıt / 10 özellik'),('Çiçek ve penguen','Iris + Palmer Penguins · 492 kayıt'),('Etiketsiz çiçekler','Iris · 150 kayıt / 4 özellik'),('El yazısı ve öğrenme','Digits · 1.797 rakam / 64 piksel')]
data=[['Diabetes','Veri satırı → tahmin'],['Iris / Penguen','Ölçüm → sınıf'],['Iris','Ölçüm → küme'],['Digits','Piksel → rakam']]
for i,deck in enumerate(json.loads((P/'icerik.json').read_text())):
    accent,soft,gold=styles[i];file=P/deck['file'];cv=canvas.Canvas(str(file),pagesize=(W,H),invariant=1)
    cv.setTitle(deck['title']);cv.setAuthor('Burak Şanlı')
    pages=[(p['title'],p['lead'],p['body'],cmap[i][j]) for j,p in enumerate(deck['pages'])]
    pages.insert(1,extras(i)[0]);total=len(pages)+1
    for n,(t,lead,body,mode) in enumerate([(deck['title'],deck['subtitle'],[],coverModes[i])]+pages,1):
        rect(cv,0,0,W,H,paper);rect(cv,0,708,W,12,accent)
        text(cv,54,672,f'{i+1:02d}   /   {labels[i][0].upper()}',17,'Bold',accent)
        text(cv,54,641,labels[i][1],14,'Sans',mute)
        top=para(cv,54,626,1170,t,42 if n>1 else 48,46 if n>1 else 50,'Head')
        top=para(cv,55,top-4,1160,lead,19,23,color=mute)
        if top<548: raise ValueError(f'Title exceeds body: {t}')
        visual(cv,i,mode,accent,soft)
        if n==1:
            rect(cv,54,94,576,453,soft,18)
            text(cv,80,503,'VERİ / YÖNTEM / ÖLÇÜM',18,'Bold',accent)
            text(cv,79,447,data[i][0],49,'Head')
            text(cv,81,399,data[i][1],23,'Bold',accent)
            yy=365
            for a,b,_,_ in pages[:5]:
                dot(cv,86,yy-12,3.6,accent);yy=para(cv,100,yy,496,a,21,25,'Sans')-19
            text(cv,80,120,'Bir kayıtla başla; bütün deneyi izle.',17,'Bold',accent)
        else:
            top=527
            for j,(heading,sub) in enumerate(body):
                rect(cv,55,top-24,31,26,accent,6);text(cv,62,top-18,f'{j+1:02d}',12,'Bold',white)
                top=para(cv,98,top+3,531,heading,23,28,'Bold')
                top=para(cv,98,top-5,523,sub,19,24)-21
            if top<110:raise ValueError(f'Body exceeds slide: {t}, {top}')
            line(cv,55,85,629,85,accent,1)
            text(cv,55,64,['VERİ KAYNAĞI  scikit-learn Diabetes', 'VERİ KAYNAĞI  scikit-learn Iris · Palmer Penguins (Horst vd.)', 'VERİ KAYNAĞI  scikit-learn Iris','VERİ KAYNAĞI  scikit-learn Digits veya belirtilen öğretim örneği'][i],12,'Bold',mute)
        foot(cv,n,total,i+1);cv.showPage()
    cv.save()
