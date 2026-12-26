# Sudoku Çözücü

Çözülmemiş bir sudokunun fotoğrafını okuyup çözen ve çözümü fotoğrafın üzerine yazan Python programı.

## Nasıl çalışır?

1. **Ön işleme:** ölçekleme, gri ton, Gaussian bulanıklaştırma, adaptif eşikleme, dilatasyon
2. **Izgara tespiti:** kontur, dışbükey örtü ve dört köşe
3. **Perspektif düzeltme:** ızgara 450x450 piksellik kareye dönüştürülür
4. **Çizgi silme:** morfolojik açma ile yatay ve dikey çizgiler ayrılır
5. **Rakam tespiti:** bağlı bileşen analizi, boyut ve konum süzgeci
6. **Rakam tanıma:** yazı tiplerinden üretilen veriyle eğitilmiş küçük bir CNN
7. **Çözme:** geri izleme (backtracking)
8. **Gösterim:** çözüm, ters perspektif dönüşümüyle fotoğrafa yazılır

## Kurulum

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Kullanım

```
python main.py                        # Örnek görüntüleri işler
python main.py fotograf.jpg           # Kendi fotoğrafınızı işler
```

Çözülmüş görüntü `outputs/<görüntü_adı>_cozum.png`, ara adımlar `outputs/<görüntü_adı>/` konumuna kaydedilir.

Eğitilmiş model `models/digit_cnn.pt` olarak depoda bulunur. Yeniden eğitmek için:

```
python -m src.dataset                 # Rakam veri setini üretir
python train.py                       # Modeli eğitir ve kaydeder
```

## Klasör yapısı

| Dosya               | Görevi                                |
| ------------------- | ------------------------------------- |
| `main.py`           | Ana program                           |
| `train.py`          | Model eğitimi                         |
| `src/preprocess.py` | Ön işleme                             |
| `src/grid.py`       | Izgara tespiti ve perspektif düzeltme |
| `src/cells.py`      | Çizgi silme ve rakam tespiti          |
| `src/dataset.py`    | Rakam veri seti üretimi               |
| `src/model.py`      | CNN modeli                            |
| `src/predict.py`    | Rakam tanıma                          |
| `src/solver.py`     | Sudoku çözücü                         |
| `src/overlay.py`    | Çözümün fotoğrafa yazılması           |

## Sınırlamalar

- Yalnızca basılı rakamlı, çözülmemiş sudokular desteklenir.
- Belirgin biçimde kıvrık sayfalarda kenardaki rakamların uçları kesilebilir.
- Yanlış okunan bir rakam sudokuyu çözümsüz bırakabilir; program bu durumu bildirir.
