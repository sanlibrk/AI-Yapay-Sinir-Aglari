"""Deney kanıtlarından akademik PDF üretir: python deneyler/rapor/uret.py."""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from sklearn.datasets import load_iris
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
W,H = A4
M = 46
CW = W-2*M
INK = '#16253B'
MUTED = '#42576D'
ACCENT = '#006B63'
LIGHT = '#E6F4F2'
RULE = '#D5E0E8'
PAPER = '#F5F8FC'


def read(path):
    return json.loads((DATA/path).read_text(encoding='utf-8'))


def n(v, d=2):
    return f'{v:.{d}f}'.replace('.', ',')


def C(value):
    return colors.HexColor(value)


def register(path):
    fonts = {
        'Regular': ('Lato_400Regular.ttf', 'Lato-Regular.ttf', 'LiberationSans-Regular.ttf'),
        'Bold': ('Lato_700Bold.ttf', 'Lato-Bold.ttf', 'LiberationSans-Bold.ttf'),
    }
    paths = [path] if path else [Path(p) for p in (
        '/usr/share/fonts/truetype/artifacts/lato', '/usr/share/fonts/truetype/lato',
        '/usr/share/fonts/truetype/liberation2', '/usr/share/fonts/truetype/liberation')]
    for folder in paths:
        options = {alias: next((folder/f for f in names if (folder/f).exists()), None)
                   for alias,names in fonts.items()}
        if all(options.values()):
            faces = [TTFont(alias, str(file)) for alias,file in options.items()]
            if not all(ord(x) in f.face.charWidths for f in faces for x in 'ıİşŞğĞçÇöÖüÜ'):
                continue
            for face in faces:
                pdfmetrics.registerFont(face)
            pdfmetrics.registerFontFamily('Regular',normal='Regular',bold='Bold',italic='Regular',boldItalic='Bold')
            return
    raise SystemExit('Lato ya da Liberation Sans bulunamadı; --fonts ile klasör belirtin.')


class Report:
    def __init__(self, out):
        self.c = Canvas(str(out), pagesize=A4, invariant=1)
        self.c.setTitle('Yapay Sinir Ağları ve Makine Öğrenmesi — Akademik Rapor')
        self.c.setAuthor('Burak Şanlı')
        self.page = 0
        self.y = 0

    def rect(self,x,y,w,h,fill):
        self.c.setFillColor(C(fill)); self.c.rect(x,y,w,h,stroke=0,fill=1)

    def label(self,x,y,s,size=9,face='Bold',color=ACCENT):
        self.c.setFont(face,size); self.c.setFillColor(C(color)); self.c.drawString(x,y,s)

    def begin(self,tag,title,sub):
        self.page += 1
        self.rect(0,H-7,W,7,ACCENT)
        self.label(M,H-36,'UYGULAMALI MAKİNE ÖĞRENMESİ  /  AKADEMİK RAPOR',8.4)
        self.label(M,30,'BURAK ŞANLI  /  DERS PROJESİ  /  ARALIK 2026',8,color=MUTED)
        self.label(W-M-38,30,f'{self.page:02d} / 10',8,color=MUTED)
        self.c.setStrokeColor(C(RULE)); self.c.line(M,44,W-M,44)
        self.rect(M,H-164,CW,109,LIGHT)
        self.label(M+18,H-77,tag,9,color=ACCENT)
        self.par_at(title,M+18,H-88,CW-36,25,28,'Bold',INK)
        self.y = H-181
        self.para(sub,10,14,after=13,color=MUTED)

    def par_at(self,s,x,y,w,size,leading,face,color):
        p = Paragraph(s,ParagraphStyle('p',fontName=face,fontSize=size,leading=leading,
                                       textColor=C(color),alignment=TA_LEFT))
        _,height = p.wrap(w,H)
        p.drawOn(self.c,x,y-height)
        return height

    def para(self,s,size=10.6,leading=14.7,after=9,color=INK):
        self.y -= self.par_at(s,M,self.y,CW,size,leading,'Regular',color)+after

    def head(self,s):
        self.y -= 6
        self.label(M,self.y-13,s,14.5,color=INK)
        self.y -= 24

    def table(self,rows,weights):
        widths=[CW*w/sum(weights) for w in weights]
        styles=[ParagraphStyle('cell',fontName='Regular',fontSize=9.2,leading=12,textColor=C(INK)),
                ParagraphStyle('th',fontName='Bold',fontSize=8.9,leading=11,textColor=C('#FFFFFF'))]
        cells=[[Paragraph(escape(str(s)),styles[i==0]) for s in row] for i,row in enumerate(rows)]
        t=Table(cells,colWidths=widths)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),C(ACCENT)),
                 ('ROWBACKGROUNDS',(0,1),(-1,-1),[C(PAPER),colors.white]),
                 ('LINEBELOW',(0,-1),(-1,-1),.5,C(RULE)),
                 ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                 ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
                 ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8)]))
        _,h=t.wrap(CW,H); self.y-=h; t.drawOn(self.c,M,self.y); self.y-=12

    def callout(self,s):
        self.rect(M,self.y-44,CW,44,LIGHT); self.rect(M,self.y-44,3,44,ACCENT)
        h=self.par_at(s,M+13,self.y-8,CW-25,10,14,'Regular',INK)
        assert h<=28
        self.y-=57

    def bars(self,values,max_x,unit):
        for name,value in values:
            self.label(M,self.y-10,name,9.4,face='Regular',color=INK)
            self.rect(M+145,self.y-11,CW-218,10,RULE)
            self.rect(M+145,self.y-11,(CW-218)*value/max_x,10,ACCENT)
            self.label(W-M-62,self.y-10,n(value)+unit,9.2)
            self.y-=20
        self.y-=8

    def end(self):
        assert self.y>=47, (self.page,self.y)
        self.c.showPage()


def build(out, student_number=None):
    r=Report(out)
    reg=read('regresyon/sonuclar.json'); cls=read('siniflandirma/results/results.json')
    km=read('kumeleme/sonuclar/sonuclar.json'); nn=read('sinir_aglari/neural-results.json')
    f=read('temeller/sonuclar.json')
    r.begin('ARAŞTIRMA ÖZETİ','Yapay Sinir Ağları ve<br/>Makine Öğrenmesi',
            'Ders projesi • Orijinal Python deneyleri, ayrılmış testler ve yeniden üretilebilir bulgular')
    r.table([['Öğrenci','Dersi veren'],['Burak Şanlı'+('  /  '+student_number if student_number else ''),'Mehmet Bilal Er']], [1,1])
    r.head('Araştırma sorusu')
    r.para('Modeli karmaşıklaştırmak ya da daha fazla girdi eklemek her zaman yarar sağlar mı? Sayısal tahmin, sınıf ayrımı, etiketsiz kümeleme ve öğrenme kuralları, amaçlarına uygun farklı ölçütlerle sınandı. Öğretim amaçlı küçük senaryolar gerçek kayıtlarla karıştırılmadı.')
    r.table([['Deney ailesi','Veri ve kanıt','Kısa bulgu'],
             ['Regresyon','Diabetes; 89 ayrılmış test satırı','10 özellik ile RMSE %15,50 düştü'],
             ['Sınıflandırma','Iris ve penguen; 38 / 86 test','Iris: NB ve orman 35/38; Penguen: ağaç ve orman 86/86'],
             ['Kümeleme','Iris; etiket kullanılmadan 150 satır','İç ölçüt k=2; üç tür, üç küme zorunluluğu değil'],
             ['Sinir ağları','Mantık örnekleri + Digits; 450 test görüntüsü','MADALINE XOR’u çözdü; Digits’te lojistik 440/450'],
             ['YZ temelleri','Sentetik ve kesin referanslı küçük deneyler','GA ve rastgele arama aynı optimum oranında']], [1.2,1.7,1.8])
    r.head('Okuma haritası')
    r.para('<b>02</b> Tasarım ve veri • <b>03</b> Regresyon • <b>04</b> Sınıflandırma • <b>05</b> Kümeleme • <b>06</b> Sinir ağları • <b>07</b> YZ temelleri • <b>08</b> Tekrar ve kaynaklar')
    r.callout('<b>Özet:</b> Model ailesi veriyle birlikte değişir. Başarı yüzdesi, hata azalması, küme payı ve yapay kontrol çıktısı birbirinin yerine kullanılmaz.')
    r.end()

    r.begin('01  /  DENEY TASARIMI','Aynı soru, aynı test','Veri kökeni, deney birimi ve değerlendirme sınırları')
    r.table([['Veri','Örnek ve özellik','Hedef / protokol'],
             ['Diabetes','442 kişi, 10 başlangıç ölçümü','Bir yıl sonraki ilerleme puanı; 353 eğitim / 89 test'],
             ['Iris','150 bitki, 4 çanak/taç yaprak ölçümü','Sınıflandırma 112 / 38; kümeleme tüm 150, etiketsiz'],
             ['Palmer Penguins','344 saha kaydı; 342 tam, 4 ölçüm','3 tür; 256 eğitim / 86 test'],
             ['Digits','1.797 adet 8×8 gri tonlu görüntü','0–9 rakamları; 1.347 eğitim / 450 test'],
             ['Sentetik örnekler','Mantık tabloları, kontrol, çanta, bellek, SOM','Dört durumun tamamı, arama bütçesi veya ayrı sentetik test']], [1,1.45,2.05])
    r.head('Öğrenme türleri ve veri sızıntısı')
    r.para('<b>Denetimli:</b> Tahmin edilecek değer eğitimde bilinir. Regresyonda sayı, sınıflandırmada kategori üretilir. Aynı ailedeki modeller aynı test örneklerini paylaşır. <b>Denetimsiz:</b> Iris etiketleri merkezleri, ölçüm ölçeklerini veya k seçimini belirlemez; yalnız sonradan yorumda kullanılır.')
    r.para('<b>Model seçimi:</b> Polinom derecesi eğitim içindeki beş katla belirlenir. Her katta ölçekleyici baştan öğrenilir; testte veya doğrulama satırlarından istatistik alınmaz. Sınıflandırmada sabit modeller aynı 15 eğitim içi katla karşılaştırılır.')
    r.head('Yüzdeleri doğru okuma')
    r.para('Doğruluk = 100 × doğru / toplam. Yüzde puan = iki oranın farkı. Göreli hata azalması = 100 × (referans hata − yeni hata) / referans hata. R² hedef varyansına göre uyumu ölçer; negatif çıkabilir ve doğruluk değildir.')
    r.callout('<b>Kanıt düzeyi:</b> Küçük veri ve tek dış bölünme, dağılım kayması ya da genel model üstünlüğü için yeterli değildir.')
    r.end()

    r.begin('02  /  SAYISAL TAHMİN','Regresyon: daha çok girdi<br/>her zaman daha iyi mi?','Diabetes • Aynı hedef ve aynı 89 test satırı')
    r.head('En küçük kareler ve karşılaştırma')
    r.para('Basit model yalnız BMI’ı, çoklu model 10 ölçümü kullanır. Her iki model de eğitimde kareli artıkları en aza indirir. Hedef kan şekeri veya tanı değil, bir yıl sonraki ilerleme puanıdır. Sabit referans, eğitim hedeflerinin ortalamasını her satır için tekrarlar.')
    rows=[['Test modeli','R²','MAE','MSE','RMSE']]
    for k,label in [('mean','Eğitim hedef ortalaması'),('linear_bmi','Doğrusal BMI'),('linear_all','Doğrusal 10 özellik'),('polynomial_selected','CV ile seçilen BMI')]:
        v=reg['models'][k]['test']; rows.append([label,n(v['r2'],3),n(v['mae']),n(v['mse']),n(v['rmse'])])
    r.table(rows,[2.4,1,1,1,1])
    r.head('Ayrılmış testte hata boyutu  |  RMSE')
    r.bars([(label,reg['models'][k]['test']['rmse']) for k,label in [('mean','Ortalama referansı'),('linear_bmi','Doğrusal BMI'),('linear_all','Doğrusal 10 özellik')]],80,'')
    p=reg['predictions']; r.para(f'<b>Tek test satırı:</b> sıfır tabanlı satır {p["row_ids"][0]} için gerçek değer {n(p["actual"][0],0)}. BMI tahmini {n(p["linear_bmi"][0])}, 10 girdili tahmin {n(p["linear_all"][0])}. Bu örnek çoklu modelin tek tek bütün satırlarda daha iyi olmadığını gösterir.')
    r.head('Karmaşıklığın bedeli: eğitim içi derece taraması')
    vals=reg['cv']
    r.table([['Derece']+[v['degree'] for v in vals],['Eğitim RMSE']+[n(v['train_rmse']) for v in vals],
             ['Doğrulama RMSE']+[n(v['validation_rmse']) for v in vals]], [2.25,1,1,1,1,1,1.25])
    r.para('Derece 15 eğitimi biraz iyileştirirken özellikle bir doğrulama katında uç hata verdi (16.796,64). Derece 1 en düşük ortalama doğrulama RMSE’sine sahipti. Düşük eğitim hatası, veri dışı tahminin iyi olacağı anlamına gelmez.')
    r.callout('<b>Sonuç:</b> 10 ölçüm RMSE’yi %15,50, MSE’yi %28,60 ve MAE’yi %18,11 düşürdü. Tek BMI için polinom genişletme, bu taramada kazanç getirmedi.')
    r.end()

    r.begin('03  /  DENETİMLİ SINIFLANDIRMA','Bayes, tek ağaç ve orman','Iris ve penguen • Aynı satırlarda dört yöntem')
    r.para('<b>Gaussian Naive Bayes:</b> sınıf önselini ve sınıf içindeki özellik yoğunluklarını birleştirir. Varsayım, özelliklerin sınıf bilindiğinde bağımsız olmasıdır. <b>Gini:</b> 1 − Σ p². Örneğin %80/%20 düğümünde safsızlık 0,32’dir. <b>Orman:</b> 100 bootstrap ağacının sınıf olasılıkları ortalanır; aday özellikler her düğümde rastgele alt kümeden gelir.')
    acc_key=next(k for k in cls['scores'][0] if k in ('accuracy_pct','test_accuracy_pct'))
    f1_key=next(k for k in cls['scores'][0] if 'macro_f1' in k and 'cv' not in k)
    r.table([['Veri','Model','Doğru / test','Doğruluk (%)','Makro F1 (%)']]+
            [[s['dataset'].title(),s['model'],f"{s['correct']}/{s['test_n']}",n(s[acc_key]),n(s[f1_key])] for s in cls['scores']], [1,1.8,1,1.15,1.1])
    r.head('Random Forest  |  ayrılmış test')
    r.bars([(s['dataset'].title(),s[acc_key]) for s in cls['scores'] if s['model']=='Random Forest'],100,' %')
    r.para('<b>Somut karşılaştırma:</b> Iris’te orman ve Gaussian NB, 38 satırın 35’ini doğru bildi. Orman, çoğunluğun 26 hatasını 3’e indirdi: +60,53 yüzde puan; göreli hata azalması %88,46. Penguenlerde ağaç ve orman 86/86; Bayes 85/86. Bir örnek, 1,16 yüzde puan fark.')
    r.para('<b>Saha örneği #296:</b> Gaga 43,2 × 16,6 mm, yüzgeç 187 mm, kütle 2.900 g. Gerçek tür Chinstrap; Bayes Adelie dedi, ağaç ve orman doğru bildi.',after=5)
    r.head('Bayes’in sayısal mantığı')
    r.para('Eşit olasılıkla seçilen iki kavanozda mavi payları 3/7 ve 5/7 ise mavi gelme olasılığı 4/7’dir. Mavi gözlendikten sonra ikinci kavanozun seçilmiş olma olasılığı 5/8 (%62,50). Önsel sonuçla güncellenir.')
    r.callout('<b>OOB ayrı ölçümdür:</b> Iris %95,54; penguen %97,27. OOB, örneği görmemiş ağaçlarla ölçülür; ayrı test değildir.')
    r.end()

    r.begin('04  /  DENETİMSİZ ÖĞRENME','K-means: kaç küme?','Iris • 150 örnek • 4 standartlaştırılmış özellik')
    r.para('K-means, bir örneği en yakın merkeze atar ve her merkezi üyelerin ortalamasıyla yeniler. Amaç küme içi kareli Öklid uzaklıkları toplamını küçültmektir. Farklı başlangıçlara duyarlı olduğu için her k için 30 başlangıç kullanıldı. Ward, kümeleri birleştirirken küme içi kareler toplamındaki en düşük artışı arar.')
    r.head('İç geometri ve dış etiket örtüşmesi')
    rows=[['Yöntem','Silüet','ARI','NMI']]
    for k,label in [('kmeans','K-means, k=2'),('ward','Ward, k=2'),('kmeans_k3_posthoc','K-means, k=3; sonradan')]:
        v=km['methods'][k];rows.append([label]+[n(v[m],3) for m in ('silhouette','ari','nmi')])
    r.table(rows,[2.6,1,1,1])
    r.head('Küme boyutları')
    r.bars([('K-means küme A',100/150*100),('K-means küme B',50/150*100)],100,' %')
    r.para('İki grubun payı sırasıyla 100/150 ve 50/150’dir. Bu yüzdeler kaç satırın hangi gruba atandığını söyler; doğruluk değildir. Üç grup zorlandığında ARI 0,568’den 0,620’ye yükselir, ama silüet 0,582’den 0,460’a düşer.')
    r.head('Bu fark neden önemli?')
    r.para('Silüet örneğin kendi kümesine yakınlığı ile en yakın diğer kümeye uzaklığını karşılaştırır. ARI ve NMI ise küme kimliği ile gerçek tür arasındaki örtüşmeyi etiketlerle ölçer. Farklı soruları yanıtladıkları için aynı k’yı seçmeleri gerekmez. PCA grafiği yalnız görsel projeksiyondur; kümeleme dört özellikte yapılmıştır.')
    r.callout('<b>Sınır:</b> k taraması ve betimleyici ölçümler aynı 150 örneğe dayanır. Yeni örneklerde küme kararlılığı ayrıca sınanmadı.')
    r.end()

    r.begin('05  /  SİNİR AĞLARI','Doğrusal sınırdan<br/>çok katmanlı modele','ADALINE ve MADALINE mantık tabloları; Digits üzerinde MLP')
    r.para('<b>ADALINE:</b> eşik yalnız sınıf tahmini içindir; LMS güncellemesinde sürekli net değer z kullanılır: w ← w + η(t − z)x. <b>MADALINE Rule I:</b> gizli elemanları sabit OR çıkışıyla birleştirir. Hedef +1 iken yanlış kalan çıktı için sıfıra en yakın negatif gizli birim düzeltilir.')
    tt=nn['truth_table']
    r.table([['Girdi','AND hedef','ADALINE AND','XOR hedef','ADALINE XOR','MADALINE XOR']]+
            [[str(x),tt['and_targets'][i],tt['adaline_and_predictions'][i],tt['xor_targets'][i],
              tt['adaline_xor_predictions'][i],tt['madaline_xor_predictions'][i]] for i,x in enumerate(tt['inputs'])],
            [1,1,1.25,1,1.25,1.25])
    r.para('AND doğrusal ayrılabilir; XOR’un pozitifleri karşı köşelerdedir ve tek doğruyla ayrılamaz. ADALINE burada 2/4 XOR, MADALINE 4/4 XOR sonucuna ulaştı. Bunlar dört olası girişin tamamıdır; bağımsız test yüzdesi değildir.')
    r.head('El yazısı rakamlarında dış test')
    r.bars([('Çoğunluk  46 / 450',46/450*100),('Lojistik regresyon  440 / 450',440/450*100),('MLP  433 / 450',433/450*100)],100,' %')
    r.para('64 gizli birimli MLP erken durdurmada eğitimden ayrılan iç doğrulamayı kullanır. Ayrılmış 450 görüntü, ağırlık öğrenimine katılmaz. Lojistik regresyon bu ayrımda 7 örnek ve +1,56 yüzde puan önde; makro F1 %97,76’ya karşı %96,18.')
    r.callout('<b>Yorum:</b> Daha karmaşık model teorik olarak daha esnek olabilir, ama bu ayarda dış testi kazanmadı.')
    r.end()

    r.begin('06  /  TEMEL YZ YÖNTEMLERİ','Kural, arama, bellek<br/>ve kendini düzenleme','Bu sayfadaki görevler sentetiktir; amaç mekanizmayı kontrollü göstermek')
    r.head('Elle tanımlanan karar ile öğrenilen model aynı değildir')
    r.para('Uzman sistem, öncelikli kuralları sırayla dener ve ilk eşleşme için çıkarım izi döndürür. Örneğin 65 °C / %35 yükte “hızlandır” der. Aynı girişte Sugeno denetleyici üyeliklerle ağırlıklı ortalama alır ve %47,50 fan komutu üretir. Bu sayı doğruluk değildir.')
    r.head('Eşit arama bütçesi: genetik algoritma')
    r.para('12 nesneli 0/1 çantada 4.096 seçim tam tarandı, kesin optimum 47 bulundu. Her arama 50 tohumda 108 değerlendirme kullanır. Genetik ve rastgele yöntem 6/50 (%12) optimum buldu. Ortalama en iyi değer 44,22 ve 44,06; 0,16 puan fark genellenemez.')
    r.head('Hebb–Hopfield: bozulmuş desenin tamamlanması')
    r.table([['Terslenen bit']+[v['flips'] for v in f['hopfield']],
             ['Tam geri çağırma']+[f'{v["recovered"]}/{v["trials"]}' for v in f['hopfield']],
             ['Başarı (%)']+[n(v['recall_pct']) for v in f['hopfield']]], [2.2,1,1,1,1])
    r.bars([(str(v['flips'])+' ters bit',v['recall_pct']) for v in f['hopfield']],100,' %')
    r.para('Hebb dış-çarpımları simetrik bağlar üretir. Asenkron güncellemede 256 başlangıcın tarama enerjisi artmadı; enerji düşüşü doğru anıya yakınsama garantisi değildir.')
    r.head('Kohonen SOM: topolojik komşuluk')
    r.para('120 sentetik eğitim ve 60 tutulmuş test örneğiyle altı nöron eğitildi. Kazanan nöron ve komşuları örneğe yaklaşır. Ortalama nicemleme hatası 0,10904’ten 0,06767’ye; topografik hata 44/60’tan 0/60’a indi. Bu sonuç, yaklaşık doğrusal üretim düzenine özgüdür.')
    r.end()

    r.begin('07  /  GERÇEK KAYIT İZİ','Bir ölçüm satırından<br/>tahmine ve kümeye','Örnek kimlikleri 0 tabanlı veri seti satırlarıdır; modele girdi olarak verilmez.')
    v=reg['predictions']; j=v['row_ids'].index(0)
    r.head('Diabetes #0 · testte iki tahmin')
    r.para('Ölçülen girdilerden üçü: yaş 59, BMI 32,1, ortalama kan basıncı 101. Hedef bir yıl sonraki ilerleme puanıdır. Aşağıdaki tahminler, eğitimde hiç görülmemiş aynı satır içindir.')
    r.table([['Model','Tahmin','Gerçek','Artık (gerçek − tahmin)'],
             ['Yalnız BMI',n(v['linear_bmi'][j]),n(v['actual'][j],0),n(v['actual'][j]-v['linear_bmi'][j])],
             ['10 özellik',n(v['linear_all'][j]),n(v['actual'][j],0),n(v['actual'][j]-v['linear_all'][j])]], [1.4,1,1,1.6])
    r.head('Iris #134 ve #7 · iki farklı görev')
    r.para('#134 sınıflandırma testinde gerçek Virginica, Random Forest tahmini Versicolor. #7 kümeleme çalışmasında 1 numaralı kümeye atandı; bu numara tür etiketi değildir. Aşağıdaki dağılımda renkler yalnız K-means’in k=2 atamalarını gösterir.')
    a=load_iris().data
    with (DATA/'kumeleme/sonuclar/ornek_kumeleri.csv').open() as f:
        z=[int(q['kmeans']) for q in csv.DictReader(f)]
    x0,y0=M+48,r.y-183
    width,height=CW-55,157
    r.rect(x0,y0,width,height,'#EBF5F2')
    for k in range(5):
        yy=y0+height*k/4
        r.c.setStrokeColor(C(RULE));r.c.line(x0,yy,x0+width,yy)
        r.label(M+1,yy-3,n(0.1+0.6*k,1),9,face='Regular',color=MUTED)
    for xx,yy,label in zip(a[:,2],a[:,3],z):
        r.c.setFillColor(C(['#007868','#A44935'][label]))
        r.c.circle(x0+(xx-1)/6*width,y0+(yy-.1)/2.4*height,2.4,stroke=0,fill=1)
    for k in range(1,8):r.label(x0+width*(k-1)/6-2,y0-13,str(k),9,face='Regular',color=MUTED)
    r.label(x0,y0+height+7,'Taç yaprak genişliği (cm)',9)
    r.label(x0+width-124,y0-29,'Taç yaprak uzunluğu (cm)',9)
    r.y=y0-43
    r.para('<b>Şekil 1.</b> İki ham ölçüm üzerinde 150 kayıt; model dört ölçekli ölçümü kullandı. Ekrandaki bu iki boyut, modelin tek başına kullandığı veri değildir.',10,13)
    r.end()

    r.begin('08  /  AYRILMIŞ TESTTEN ÖRNEKLER','Rakam görüntüsünden<br/>modelin yanıldığı yere','Digits: 8 × 8 gerçek piksel değerleri; 450 ayrı test görüntüsünden dört örnek')
    fd=read('sunumlar/veri_kaniti.json')
    r.para('Görüntü, her pikseli 0–16 yoğunlukta bir 64 sayılık vektöre çevrilir. Soldan sağa dört örnek, iki model de doğru / yalnız lojistik / yalnız MLP / ikisi de yanlış durumlarını gösterir. Örnekler testten sonra açıklama amacıyla seçildi.')
    cw=CW/4;vtop=r.y-2
    for i,items in enumerate(fd['examples'].values()):
        f=items[0];x0=M+i*cw
        r.rect(x0,vtop-161,cw-9,161,LIGHT)
        r.label(x0+9,vtop-17,'Satır #'+str(f['dataset_index_zero_based']),10)
        for y,row in enumerate(f['pixels_8x8']):
            for x,val in enumerate(row):
                g=0.98-val*.89/16
                r.c.setFillColor(colors.Color(g,g,g));r.c.rect(x0+9+x*10,vtop-110+(7-y)*10,9,9,stroke=0,fill=1)
        r.label(x0+9,vtop-126,f'Gerçek: {f["true"]}',9,color=INK)
        r.label(x0+9,vtop-141,f'Lojistik: {f["logistic"]}  MLP: {f["mlp"]}',9,color=INK)
    r.y=vtop-175
    r.table([['Ortak değerlendirme','Örnek sayısı','450 testte pay'],
             ['İki model de doğru','430','%95,56'],
             ['Yalnız lojistik doğru','10','%2,22'],
             ['Yalnız MLP doğru','3','%0,67'],
             ['İki model de yanlış','7','%1,56']],[2,1,1.1])
    r.para('<b>Şekil 2 ve tablo.</b> İki model arasındaki fark 7 doğru tahmindir, fakat hata yaptıkları satırlar tam olarak aynı değildir. Bu satırlar karşılaştırmanın neyi gösterdiğini somutlaştırır.')
    r.callout('Gerçek OCR uygulaması ayrıca görüntü bölütleme, farklı tarayıcılar ve okunaksız girişte insan kontrolü gerektirir; bunlar burada sınanmadı.')
    r.end()

    r.begin('09  /  ŞEFFAFLIK','Yeniden üretim ve kaynaklar','Kod ► veri ► protokol ► ham çıktı ► rapor')
    r.head('Çalıştırma')
    r.para('Depo kökünde: <b>python -m pip install -r requirements.txt</b> komutuyla ortamı kur; ardından <b>python deneyler/dogrula.py</b> ile paket denetimini yürüt. Her yöntem klasörünün README dosyası tek deney komutunu, JSON/CSV çıktılarını ve varsayımları verir.')
    r.table([['Kanıt dosyası','İçerik'],
             ['regresyon/sonuclar.json','Beş kat skorları, ayrılmış satır kimlikleri ve tahminler'],
             ['siniflandirma/results/','Örnek tahminleri, 15 katın skorları, karışıklık matrisleri'],
             ['kumeleme/sonuclar/','k taraması, küme atamaları ve tür–küme çapraz tablosu'],
             ['sinir_aglari/neural-results.json','Doğruluk tabloları ve eğitim izleri'],
             ['temeller/sonuclar.json','Kesin referans, koşu özetleri ve geri çağırma sayıları']], [1.55,2.5])
    r.head('Kaynak ve kapsam')
    r.para('<b>Ders notları:</b> ders1.pdf, ders1_1.pdf, ders2.pdf, Ders04.pdf, ders4_regresyon.pdf, ders5_regresyon_Devam.pdf, ders6_random_forest.pdf ve ADALİNE-MADALİNE.pdf. Dosya–yöntem eşlemesi <b>deneyler/temeller/README.md</b> içinde. CNN, RNN ve Transformer kavramsal kapsamda; bunlar eğitilmedi.')
    r.para('<b>Veri ve yöntem kaynakları:</b> <link href="https://scikit-learn.org/stable/datasets/toy_dataset.html" color="#006B63">scikit-learn öğretim veri kümeleri</link>; Horst, Hill ve Gorman (2020), <link href="https://doi.org/10.5281/zenodo.3960218" color="#006B63">Palmer Penguins</link>; <link href="https://scikit-learn.org/stable/modules/cross_validation.html" color="#006B63">çapraz doğrulama belgeleri</link>; Fisher (1936), <i>The Use of Multiple Measurements in Taxonomic Problems</i>; Breiman (2001), <i>Random Forests</i>; Hopfield (1982), <i>Neural networks and physical systems with emergent collective computational abilities</i>.')
    r.callout('<b>Devam:</b> Tekrar bölünmelerle belirsizlik, dağılım kayması, farklı öğrenme tohumları ve küme kararlılığı ayrı çalışmalar gerektirir.')
    r.end()
    r.c.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fonts',type=Path)
    parser.add_argument('--student-number')
    parser.add_argument('--output',type=Path,default=HERE/'Akademik_Rapor.pdf')
    args=parser.parse_args()
    register(args.fonts)
    build(args.output, args.student_number)
