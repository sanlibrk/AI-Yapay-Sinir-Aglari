"""Akademik rapor üretimi: python deneyler/rapor/uret.py"""
from pathlib import Path
from xml.sax.saxutils import escape
import re
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from PIL import Image as PILImage
import argparse

P = Path(__file__).resolve().parent
E = P.parent
parser = argparse.ArgumentParser()
parser.add_argument('--fonts', type=Path, default=Path('/usr/share/fonts/truetype/dejavu'))
fonts = parser.parse_args().fonts
for suffix,filename in [('','DejaVuSans.ttf'),('B','DejaVuSans-Bold.ttf'),('I','DejaVuSans-Oblique.ttf')]:
    pdfmetrics.registerFont(TTFont('D'+suffix,str(fonts/filename)))
pdfmetrics.registerFontFamily('D',normal='D',bold='DB',italic='DI',boldItalic='DB')
navy='#102641'
teal='#006555'
ink='#263547'
def st(n,size,leading,space=6,**kw):
    return ParagraphStyle(n,fontName='D',fontSize=size,leading=leading,spaceAfter=space,textColor=colors.HexColor(ink),alignment=TA_LEFT,**kw)
styles={'body':st('body',10,15), 'cell':st('cell',8.8,12,0), 'code':st('code',8.3,12,7,leftIndent=10), 'cap':st('cap',8.7,13,10), 'title':st('title',31,37,18,keepWithNext=True), 'part':st('part',22,28,14,keepWithNext=True), 'h2':st('h2',15,20,8,spaceBefore=9,keepWithNext=True), 'h3':st('h3',12,16,7,spaceBefore=7,keepWithNext=True)}
def inline(s):
    s=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s)
    s=s.replace(r'\mid','|').replace(r'\times','×').replace(r'\sum','Σ').replace(r'\leftarrow','←').replace(r'\%','%')
    s=escape(s)
    s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
    return re.sub(r'`([^`]+)`',r'<font color="#006555">\1</font>',s)
story=[]
def para(s,style='body'):
    story.append(Paragraph(inline(s),styles[style]))
def figure(path,caption):
    with PILImage.open(path) as im:
        w,h=im.size
    k=min(471/w,235/h)
    story.extend([Spacer(1,5),Image(str(path),width=w*k,height=h*k)])
    para(caption,'cap')
def grid(rows):
    cells=[[Paragraph(inline(c),styles['cell']) for c in row] for row in rows]
    n=len(rows[0])
    widths=[475/n]*n
    if n<=3: widths=[135]+[(475-135)/(n-1)]*(n-1) if n>1 else [475]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D7ECE7')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F5FA')]),('LINEBELOW',(0,0),(-1,0),0.6,colors.HexColor(teal)),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.extend([t,Spacer(1,9)])
def read_md(path):
    lines=path.read_text().splitlines()
    i=1
    code=False
    while i<len(lines):
        line=lines[i].strip();i+=1
        if line.startswith('```'):
            code=not code;continue
        if not line or line.startswith('!['): continue
        if code: para(line,'code');continue
        if line.startswith('|') and line.endswith('|'):
            raw=[line]
            while i<len(lines) and lines[i].strip().startswith('|') and lines[i].strip().endswith('|'):
                raw.append(lines[i].strip());i+=1
            rows=[[c.strip() for c in l[1:-1].split('|')] for l in raw if not re.fullmatch(r'[| :\-]+',l)]
            if rows and all(len(r)==len(rows[0]) for r in rows):grid(rows)
        elif line.startswith('### '): para(line[4:],'h3')
        elif line.startswith('## '): para(line[3:],'h2')
        elif line.startswith('- '): para('• '+line[2:])
        else: para(line)
def sheet(c,doc):
    width,height=A4
    c.setFillColor(colors.HexColor(navy));c.rect(0,height-34,width,34,fill=1,stroke=0)
    c.setFont('DB',9);c.setFillColor(colors.white);c.drawString(55,height-22,'YAPAY SİNİR AĞLARI  /  AKADEMİK RAPOR')
    c.setStrokeColor(colors.HexColor('#C6D8E2'));c.line(55,44,width-55,44)
    c.setFillColor(colors.HexColor(ink));c.setFont('D',8);c.drawString(55,30,'Burak Şanlı  •  Ders projesi deney dosyası');c.drawRightString(width-55,30,f'{doc.page:02d}')
story.append(Spacer(1,46))
para('Yapay Sinir Ağları ve<br/>Makine Öğrenmesi'.replace('<br/>',' '),'title')
para('Akademik Rapor','part')
para('Burak Şanlı  /  Aralık 2026','h2')
para('**Amaç.** Ders notlarındaki regresyon, olasılıksal sınıflandırma, ağaçlar, kümeleme ve sinir ağlarını uygulamak; yardımcı yapay zekâ yöntemlerini küçük, tekrarlanabilir deneylerle göstermek.')
para('**Yöntem.** Soruya göre referans model, ayrılmış test, eğitim içi çapraz doğrulama, etiketsiz iç ölçüt veya bütün durumları tarayan kesin örnek kullanıldı. Veri, kod ve ham çıktılar çalışma klasörlerinde birlikte tutulur.')
para('**Bulgular.** Diabetes testinde 10 girdiyle RMSE %15,50 azaldı. Wine testinde orman 45/45; Iris’te orman ve Gaussian NB 35/38 yaptı. Iris silüeti iki küme seçti. Digits testinde lojistik regresyon 440/450, MLP 433/450 doğru bildi.')
para('**Yorum.** Bütün sayılar yalnız ait oldukları veri, bölünme ve ölçüt için geçerlidir. Küme payı ve bulanık kontrol çıkışı doğruluk değildir. CNN, RNN ve Transformer kavramsal kapsamda kalır; eğitim deneyi yoktur.')
para('**Bölümler:** 1. Regresyon · 2. Sınıflandırma · 3. Kümeleme · 4. Sinir ağları · 5. Yapay zekâ temelleri ve sekiz PDF kapsamı · 6. Yeniden üretim ve sınırlılıklar.')
sections=[
('regresyon','Doğrusal ve polinom regresyon'),
('siniflandirma','Bayes, karar ağacı ve Random Forest'),
('kumeleme','K-means ve Ward'),
('sinir_aglari','ADALINE, MADALINE ve MLP'),
('temeller','Yapay zekâ temelleri ve ders kapsamı')]
for i,(folder,title) in enumerate(sections,1):
    story.append(PageBreak())
    para(f'{i:02d}  {title}','part')
    read_md(E/folder/'README.md')
    if folder=='regresyon':
        figure(E.parent/'regresyon_grafikleri.png','Şekil 1. Doğrusal örnekler ve ayrılmış test tahminlerinin karşılaştırması.')
    if folder=='kumeleme':
        figure(E/'kumeleme'/'sonuclar'/'kumeleme.png','Şekil 2. Silüet taraması ve PCA gösterimi. Kümeleme dört özellikte yürütüldü.')
story.append(PageBreak())
para('06  Yeniden üretim ve sınırlılıklar','part')
para('**Tekrar.** Depo kökünde Python 3.11 veya üstü ortam açılır, requirements.txt yüklenir ve doğrulayıcı çalıştırılır. Kod sonuçları geçici konuma yazar; depodaki kanıt dosyalarını değiştirmez.')
para('python -m pip install -r requirements.txt','code')
para('python deneyler/dogrula.py','code')
para('**Ölçütlerin ayrımı.** Yüzde puan, iki oranın farkıdır. Göreli değişimde farkı başlangıç değeriyle böleriz. R² doğruluk değildir; kümelemede dış etiket örtüşmesi ile iç geometri farklıdır.')
para('**Geçerlik sınırları.** Küçük öğretim veri kümeleri, çoğunlukla tek dış test ayrımı ve bazı yöntemler için yalnız sentetik görevler kullanıldı. Sınıf dengesizliği, dağılım kayması, çalışma zamanı ve farklı veri aileleri sistematik test edilmedi.')
para('**Olası devam deneyleri.** Regresyonda farklı dış test ayrımlarıyla karşılaştırma; sınıflandırmada tekrarlı dış katlar ve eşleştirilmiş belirsizlik aralıkları; kümelemede yeniden örnekleme ve ölçekleme duyarlılığı; MLP için tohum ve kapasite ablation çalışması.')
para('**Kaynak ve veri kökeni.** Sekiz ders PDF’inin adları ve hangi deney ya da kavramsal bölüme bağlandıkları Bölüm 05’te listelenir. Diabetes, Iris, Wine ve Digits girdileri scikit-learn paketindeki veri yükleyicilerinden alınır. Sentetik girişler deney kaynaklarında tanımlıdır.')
doc=SimpleDocTemplate(str(P/'Akademik_Rapor.pdf'),pagesize=A4,rightMargin=55,leftMargin=55,topMargin=56,bottomMargin=59,title='Yapay Sinir Ağları ve Makine Öğrenmesi | Akademik Rapor',author='Burak Şanlı',invariant=1)
doc.build(story,onFirstPage=sheet,onLaterPages=sheet)
