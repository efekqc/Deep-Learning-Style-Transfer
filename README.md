# Derin Özellik Stil Aktarımı ile B2B Gıda Fotoğrafı Optimizasyonu

> Amatör restoran menü fotoğraflarını profesyonel stüdyo gıda fotoğrafçılığının görsel diliyle yeniden işleyen; Apple Silicon (MPS) üzerinde dakikalar-altı işlem süresiyle konuşlandırılmış PyTorch + VGG-19 boru hattı.

---

## 1. Yönetici Özeti / İş Senaryosu

**Sorun.** Her büyük yemek dağıtım pazaryerinde (Uber Eats, DoorDash, Yemeksepeti, Glovo, Wolt) dönüşüm oranlarını tek bir varlık belirlemektedir: **menü fotoğrafı**. Bu platformların yayımladığı dahili A/B telemetri verileri tutarlı biçimde göstermektedir ki, yüksek kaliteli görseller sepete ekleme oranını düşük kaliteli görsellere kıyasla **%25–%70** oranında artırmaktadır.

Ne var ki arz tarafı bu talebi karşılayamamaktadır:

- 20 ürünlük bir menü için profesyonel bir gıda çekimi **1.500–4.000 USD** maliyetinde olup 2–5 iş günü teslim süresi gerektirir.
- Küçük ve orta büyüklükteki işletmeler (**KOBİ'ler**) — mahalle pizzacıları, döner büfeleri, aile işletmesi kebapçılar, tek şubeli fırınlar — fiyata duyarlıdır ve %4–%8 net kâr marjıyla çalışmaktadır. Bu sabit maliyeti amortize edemezler.
- Sonuç yapısal bir eşitsizliktir: KOBİ'lerin menü sayfalarına **düz aydınlatmalı, cep telefonuyla çekilmiş, beyaz dengesi bozuk fotoğraflar** hâkim olurken; zincir markalar görsel kaliteleri stüdyo düzeyinde olduğu için orantısız biçimde daha fazla sipariş hacmi almaktadır.

**Çözüm.** Bu proje, **Sinirsel Stil Aktarımı'nı** (Gatys, Ecker, Bethge, 2015) otomatikleştirilmiş bir B2B görüntü post-prodüksiyon hizmeti olarak operasyonel hâle getirir:

1. KOBİ, yemeğinin telefonla çekilmiş bir fotoğrafını yükler.
2. Aynı yemek kategorisinde (örn. stüdyo pizza, tabakta hamburger, kuş bakışı ramen) profesyonel gıda fotoğrafçılığından bir referans görsel, **stil hedefi** olarak seçilir.
3. Önceden eğitilmiş bir VGG-19 ağı algısal özellik çıkarıcı olarak kullanılır ve girdi görüntüsü, **içerik** (gerçek yemek düzeni, malzemeler, sunum) korunurken stil hedefinin **renk bilimi, ışık mikro-kontrastı ve yüzey dokusu** ile eşleşmek üzere L-BFGS ile optimize edilir.

**Ekonomik sonuç.** Apple Silicon (M serisi) üzerinde görsel başına marjinal maliyet **~30 saniye GPU süresi ve marjinal hesaplama maliyeti olarak yaklaşık sıfır USD**'dir; bu durum görsel başına ~75–200 USD'lik stüdyo çekim maliyetinin yerine geçerek profesyonel sınıf görselleri restoranların uzun kuyruğu için bir lükse değil bir emtiaya dönüştürür.

Bu kavram kanıtlama (PoC) çalışması, uçtan uca boru hattını doğrulamak için optimize ediciyi tek bir yemek kategorisinde — **pizza margherita** — uygular.

## 2. Teknik Mimari

### 2.1 Sabit özellik çıkarıcı olarak VGG-19

ImageNet üzerinde önceden eğitilmiş **VGG-19** (Simonyan ve Zisserman, 2014) **Evrişimli Sinir Ağı** özellik çıkarıcısını `torchvision.models.vgg19(weights=VGG19_Weights.DEFAULT).features` üzerinden içe aktarırız. Tam bağlantılı sınıflandırıcı başlığı atılır. **Tüm VGG parametreleri dondurulur** (`requires_grad_(False)`) — yalnızca ileri yayılım aşamasına katılırlar.

VGG-19'un `.features` modülü, `MaxPool2d` altörneklemesiyle ayrılmış 5 bloğa gruplanmış 16 evrişim katmanından oluşan bir yığındır:

```
blok 1: conv_1, conv_2                               → pool
blok 2: conv_3, conv_4                               → pool
blok 3: conv_5, conv_6, conv_7, conv_8               → pool
blok 4: conv_9, conv_10, conv_11, conv_12            → pool
blok 5: conv_13, conv_14, conv_15, conv_16
```

Optimize edilen değişken **görüntünün kendisidir** — girdi tensörü `requires_grad=True` ile bir `nn.Parameter` içine sarmalanır; gradyanların VGG'ye akması engellenir.

### 2.2 İçerik temsili — uzamsal yapı

Yemeğin fiziksel yerleşimi (*içerik*), bu koddaki katman adlandırma yönteminde **`conv_4`** olarak adlandırılan tek bir orta derinlikteki katmanda yakalanır. Orta derinlikteki özellik haritaları, piksel düzeyindeki gürültüden (kamera sensörü granülasyonu, JPEG bozulmaları) bağımsız olacak kadar soyut; buna karşın peynirin, fesleğenin, hamurun ve malzemelerin tabaktaki konumunu koruyacak kadar uzamsal hizalıdır.

**İçerik Kaybı**, bu katmandaki optimize edilmiş görüntü ile özgün içerik görüntüsünün özellik haritaları arasındaki piksel başına ortalama karesel hatadır:

```
L_içerik = || F_optim(conv_4) - F_içerik(conv_4) ||²₂  / N
```

### 2.3 Stil temsili — Gram matrisi korelasyonları

*Stil* — palet, ışık, mikro-kontrast, yüzey dokusu — düşük derinlikten yüksek derinliğe uzanan beş katmanda yakalanır: **`conv_1, conv_2, conv_3, conv_4, conv_5`**. Her katmanda, özellik aktivasyonlarının **Gram matrisini** hesaplarız:

```
F ∈ ℝ^(C × HW)             ← yeniden şekillendirilmiş özellik haritası
G = F · Fᵀ ∈ ℝ^(C × C)      ← Gram matrisi
G_ij  =  Σ_k  F_ik · F_jk    ← i ve j kanallarının iç çarpımı
```

Gram matrisi, **tüm uzamsal konumlar üzerinden bütünleştirilmiş olarak hangi özellik kanallarının birlikte aktive olduğunu** kodlar. Uzamsal düzeni eleyerek, görüntüde dokusal olarak nelerin bulunduğunu konumlarına bağlı olmaksızın yakalar — stil için tam olarak gereken değişmezlik (invariance) tam da budur.

Tek bir katmandaki **Stil Kaybı**, optimize edilmiş görüntünün Gram matrisi ile stil referansının Gram matrisi arasındaki Ortalama Karesel Hata'dır (OKH):

```
L_stil^(ℓ) = || G_optim^(ℓ) - G_stil^(ℓ) ||²_F / (4·C²·(HW)²)
```

Toplam stil kaybı, beş stil katmanı boyunca ağırlıksız toplamdır.

### 2.4 Toplam kayıp formülasyonu

```
L_toplam  =  α · L_içerik  +  β · Σ_ℓ L_stil^(ℓ)

α  (içerik_ağırlığı) = 1
β  (stil_ağırlığı)    = 1 × 10⁶
```

Asimetrik ağırlıklandırma (β / α = 10⁶), iki kaybın çok farklı sayısal ölçeklerini telafi eder: ham özellik haritaları üzerinde piksel başına OKH ile Gram matrisleri üzerinde OKH.

## 3. Hiperparametreler

| Hiperparametre | Değer | Gerekçe |
| --- | ---: | --- |
| Görüntü çözünürlüğü | 512 × 512 (GPU) / 256 × 256 (CPU) | Görsel sadakat ile VRAM ve adım süresi arasında denge kurar. |
| Optimize edici | **L-BFGS** | Yarı-Newton; Adam/SGD'nin binlerce adıma ihtiyaç duyduğu yerde ~200 adımda yakınsar. Kayıp olasılıksal olmadığından (tam yığın, tek görüntü) uygundur. |
| Optimizasyon adımı | **200** | Görgül olarak, ~200 adımın altındaki marjinal stil-kaybı azalması %1'in altındadır. |
| İçerik katmanı | `conv_4` | Orta derinlik: uzamsal hizalı, gürültü değişmez. |
| Stil katmanları | `conv_1 … conv_5` | Çok ölçekli: düşük katmanlar renk/kontrast, yüksek katmanlar doku taşır. |
| İçerik ağırlığı α | 1 | Referans ölçek. |
| Stil ağırlığı β | 1 × 10⁶ | Gram matrisi OKH ölçeğini telafi eder. |
| Normalizasyon | ImageNet ortalama/std | VGG-19'un eğitim dağılımıyla eşleşir. |
| Piksel kıskaçlaması | Adım başına `[0, 1]` | Optimize edicinin görüntülenemez değerlere kaymasını önler. |

### 3.1 Hesaplama cihazı — Apple Silicon MPS

Cihaz seçim rutini açıkça yazılmış ve katmanlı önceliklendirilmiştir:

```python
def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
```

**Metal Performance Shaders (MPS)**, PyTorch'un M serisi yongalardaki Apple birleşik bellek GPU'su için sağladığı birinci sınıf arka uçtur. M serisi bir Mac'te MPS, VGG tipi evrişimli iş yükleri için CPU'ya kıyasla **5–10× hızlanma** sağlar; bunun için cihaz atamasının ötesinde herhangi bir kod değişikliği gerekmez. 200 adımlık tam optimizasyon, M1/M2/M3 donanımında **~30–60 saniyede** tamamlanırken CPU'da birkaç dakika sürer.

## 4. Depo Yapısı

```
StyleTransfer_Project/
├── data/
│   ├── content/
│   │   └── amateur_pizza.jpg          ← girdi: düşük kaliteli KOBİ telefon fotoğrafı
│   └── style/
│       └── professional_style.jpg     ← referans: stüdyo ışıklı profesyonel fotoğraf
├── src/
│   └── style_transfer.py              ← VGG-19 + L-BFGS optimizasyon boru hattı
├── results/
│   └── optimized_menu_pizza.jpg       ← çıktı: yeniden stillendirilmiş menüye hazır görüntü
├── requirements.txt                   ← torch, torchvision, Pillow, requests
└── README.md
```

## 5. Çalıştırma Talimatları

### 5.1 Bağımlılıkların yüklenmesi

```bash
pip install -r requirements.txt
```

### 5.2 Boru hattının çalıştırılması

Proje kök dizininden:

```bash
python3 src/style_transfer.py
```

Beklenen konsol çıktısı:

```
[cihaz] seçilen=mps görüntü_boyutu=512
[g/ç] içerik=data/content/amateur_pizza.jpg
[g/ç] stil  =data/style/professional_style.jpg
[g/ç] çıktı =results/optimized_menu_pizza.jpg
[model] önceden eğitilmiş VGG-19 yükleniyor (yalnızca özellik katmanları)...
[model] kayıp ağı oluşturuluyor...
[optim] L-BFGS, hedef adım=200, stil_ağırlığı=1000000, içerik_ağırlığı=1.0
  adım   20/200: stil=...  içerik=...
  ...
  adım  200/200: stil=...  içerik=...
[bitti] yazıldı: results/optimized_menu_pizza.jpg
```

Optimize edilmiş görüntü `results/optimized_menu_pizza.jpg` dosyasına yazılır.

## 6. Kaynaklar

- Gatys, L. A., Ecker, A. S., & Bethge, M. (2015). *A Neural Algorithm of Artistic Style.* [arXiv:1508.06576](https://arxiv.org/abs/1508.06576)
- Simonyan, K., & Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- PyTorch Sinirsel Stil Aktarımı eğitimi: <https://pytorch.org/tutorials/advanced/neural_style_tutorial.html>
- Apple. *Mac üzerinde hızlandırılmış PyTorch eğitimi.* <https://developer.apple.com/metal/pytorch/>
