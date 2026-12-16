# Datasets

All datasets are free and downloadable without an account. Download each one only when you
reach the project that needs it. Each goes into its own sub-folder of `data/`. The commands
below assume you run them from this `data/` folder.

Links were verified in December 2026. If one breaks, search for the dataset name and
the exact file name; most of these are mirrored widely.

> Downloaded archives are untrusted input. Your loaders should validate sizes and magic
> numbers and fail cleanly on malformed files. Writing a robust parser is part of the
> exercise.

## Overview

| Dataset | Used in | Size (download) | Format | License / terms |
| --- | --- | --- | --- | --- |
| California Housing | 01-01, 01-02, 01-03, 02-03 | 1.4 MB | CSV | from StatLib; widely redistributed (via *Hands-On ML* repo) |
| Breast Cancer Wisconsin (Diagnostic) | 01-03, 02-02 | 124 KB | CSV (no header) | UCI, CC BY 4.0 |
| MNIST | 02-01, 03-01, 03-03, 04-03, 06-02, 07-01 | 11 MB | IDX (gzip) | freely available for research/education |
| Fashion-MNIST | 04-03, 05-xx, 06-01, 07-01 | 30 MB | IDX (gzip) | MIT |
| Wine Quality | 02-02 | 350 KB | CSV (`;`-separated) | UCI, CC BY 4.0 |
| Mushroom | 02-03 | 374 KB | CSV (categorical letters) | UCI, CC BY 4.0 |
| Adult (Census Income) | 02-03 | 6 MB | CSV | UCI, CC BY 4.0 |
| Thyroid (ann-thyroid) | 03-01 | 500 KB | whitespace-separated | UCI, CC BY 4.0 |
| MovieLens 100K | 03-02 | 5 MB | tab/pipe-separated | GroupLens: research/education use, do not redistribute |
| AT&T (ORL) faces | 03-03, 07-04 | 4 MB | PGM images | AT&T Laboratories Cambridge, free for research |
| CIFAR-10 (binary) | 04-01, 04-03, 07-02, 07-04 | 162 MB | binary records | free for research/education |
| CIFAR-100 (binary) | 07-02 | 161 MB | binary records | free for research/education |
| USPS digits | 06-02 | ~2 MB | LIBSVM sparse text (bz2) | public research dataset (LIBSVM mirror) |
| Names (32k first names) | 08-01 | 228 KB | text, one per line | from *makemore* repo (MIT) |
| Tiny Shakespeare | 08-01, 08-05 | 1.1 MB | plain text | public domain text |
| text8 | 08-02 | 31 MB (100 MB unzipped) | single line of text | from Wikipedia (CC BY-SA) |
| Google analogy test set | 08-02 | 600 KB | text | Apache 2.0 (word2vec repo) |
| IMDb Large Movie Review | 08-02 | 84 MB | one text file per review | Stanford AI Lab, research use |
| Speech Commands v0.02 | 08-04 | 2.3 GB | 16 kHz mono WAV | CC BY 4.0 |
| SMS Spam Collection | 09-01 | 200 KB | TSV | UCI, CC BY 4.0 |
| EMNIST | 09-02 | ~560 MB | IDX (gzip inside zip) | NIST, public |
| Oxford-IIIT Pet (optional) | 07-03 stretch | 790 MB + 19 MB | JPEG + PNG trimaps | CC BY-SA 4.0 |
| font8x8 (bitmap font) | 01-01 (plot text) | 10 KB | C header (data only) | public domain |

Synthetic data that you generate yourself (no download needed): planar "flower" and moons
datasets (04-02, 05-01), gridworld/CartPole environments (03-04), 2-D optimizer test
functions (05-02), ShapeWorld scenes (06-03, 07-03), human-readable dates (08-03, 08-05),
trigger-word training clips (built from Speech Commands, 08-04), OCR "photos" (built from
EMNIST, 09-02).

---

## Download commands

### California Housing

```sh
mkdir -p housing && curl -L -o housing/housing.csv \
  https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv
```

Columns: `longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population,
households, median_income, median_house_value, ocean_proximity`. `total_bedrooms` has
missing values; `ocean_proximity` is categorical.

### Breast Cancer Wisconsin (Diagnostic)

```sh
mkdir -p wdbc && curl -L -o wdbc/wdbc.data \
  https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data
```

569 rows: `id, diagnosis (M/B), 30 real-valued features`.

### MNIST

```sh
mkdir -p mnist && cd mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -L -O https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz && gunzip -f $f.gz
done
cd ..
```

Mirror: `https://storage.googleapis.com/cvdf-datasets/mnist/<file>.gz`.

### Fashion-MNIST

```sh
mkdir -p fashion-mnist && cd fashion-mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -L -O http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f.gz && gunzip -f $f.gz
done
cd ..
```

Same file format as MNIST. Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal,
Shirt, Sneaker, Bag, Ankle boot.

### Wine Quality

```sh
mkdir -p wine && cd wine
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv
cd ..
```

Semicolon-separated with a quoted header. 11 physico-chemical features + `quality` (0–10).

### Mushroom

```sh
mkdir -p mushroom && curl -L -o mushroom/agaricus-lepiota.data \
  https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data
```

8124 rows, first column is the class (`e` edible / `p` poisonous), 22 categorical
attributes coded as letters; `?` marks missing values in attribute 11 (stalk-root).

### Adult (Census Income)

```sh
mkdir -p adult && cd adult
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test
cd ..
```

Gotchas: values are separated by `", "`; missing values are `?`; `adult.test` has a junk
first line and its labels end with a period (`>50K.`).

### Thyroid (ann-thyroid)

```sh
mkdir -p thyroid && cd thyroid
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-train.data
curl -L -O https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-test.data
cd ..
```

3772 train / 3428 test rows, 21 features (15 binary, 6 continuous) + class (1 = hyperthyroid,
2 = hypothyroid, 3 = normal), with class counts 93/191/3488 (train) and 73/177/3178 (test).
Rows have trailing spaces.

### MovieLens 100K

```sh
curl -L -O https://files.grouplens.org/datasets/movielens/ml-100k.zip && unzip -q ml-100k.zip && rm ml-100k.zip
```

100,000 ratings (1–5) from 943 users on 1682 movies. `u.data` (tab-separated ratings),
`u.item` (pipe-separated movie info incl. 19 genre flags; Latin-1 encoded), `u.user`
(age, gender, occupation, zip). The provided `u1.base`/`u1.test` split has no unseen users,
but 32 test ratings are for movies that never appear in `u1.base`.

### AT&T (ORL) faces

```sh
mkdir -p att_faces && cd att_faces
curl -L -O https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip && unzip -q att_faces.zip && rm att_faces.zip
cd ..
```

40 subjects (`s1`…`s40`, unpacked directly, plus a README) × 10 grayscale images, 92×112 pixels,
binary PGM (`P5`).

### CIFAR-10 and CIFAR-100 (binary versions)

```sh
curl -L -O https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz && tar xzf cifar-10-binary.tar.gz && rm cifar-10-binary.tar.gz
curl -L -O https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz && tar xzf cifar-100-binary.tar.gz && rm cifar-100-binary.tar.gz
```

These unpack to `data/cifar-10-batches-bin/` and `data/cifar-100-binary/` (the archives'
own folder names). The guides use those paths.

The Toronto server can be slow; let the download run in the background.

CIFAR-10 record = 1 label byte + 3072 pixel bytes (1024 R, 1024 G, 1024 B; row-major
32×32). CIFAR-100 record = 1 coarse label byte + 1 fine label byte + 3072 pixel bytes.

### USPS digits

```sh
mkdir -p usps && cd usps
curl -L -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2 && bunzip2 -f usps.bz2
curl -L -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2 && bunzip2 -f usps.t.bz2
cd ..
```

7291 train / 2007 test, 16×16 grayscale digits in LIBSVM format:
`label index:value index:value ...` with labels 1–10 and pixel values scaled to [-1, 1].
Every line lists all 256 indices, but your loader shouldn't rely on that (missing
indices mean 0 in LIBSVM format). Work out the label→digit mapping yourself by rendering a few examples per label. It makes a
good first sanity check for your loader.

### Names, Tiny Shakespeare

```sh
mkdir -p names && curl -L -o names/names.txt https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
mkdir -p shakespeare && curl -L -o shakespeare/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### text8 and the analogy test set

```sh
mkdir -p text8 && cd text8
curl -L -O http://mattmahoney.net/dc/text8.zip && unzip -q text8.zip && rm text8.zip
curl -L -O https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
cd ..
```

### IMDb Large Movie Review

```sh
curl -L -O https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz && tar xzf aclImdb_v1.tar.gz && rm aclImdb_v1.tar.gz
```

Unpacks to `data/aclImdb/`. 25k train / 25k test reviews, balanced positive/negative, in `aclImdb/{train,test}/{pos,neg}/*.txt`.

### Speech Commands v0.02

```sh
mkdir -p speech_commands && cd speech_commands
curl -L -O http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz && tar xzf speech_commands_v0.02.tar.gz && rm speech_commands_v0.02.tar.gz
cd ..
```

~105k one-second 16 kHz WAV clips of 35 words, plus `_background_noise_/` with several
longer noise recordings: `dishes` (95 s), `dude_miaowing`, `exercise_bike`, `running_tap`
(about 61 s each), `pink_noise` and `white_noise` (60 s each), 6.7 min in total. Some of
these files have `LIST`/`id3 ` chunks after the `data` chunk; your WAV parser must skip
unknown chunks. The trigger word `marvin` has 2,100 clips. (v0.01, 1.4 GB, also works:
`http://download.tensorflow.org/data/speech_commands_v0.01.tar.gz`.)

### SMS Spam Collection

```sh
mkdir -p sms_spam && cd sms_spam
curl -L -o sms.zip https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip && unzip -q sms.zip && rm sms.zip
cd ..
```

5574 messages (747 spam), `SMSSpamCollection` file: `label<TAB>text` with label `ham`/`spam`.
UTF-8 encoded (e.g. `£` is the two bytes `C2 A3`); contains 403 exact duplicates, mostly ham.

### EMNIST

```sh
mkdir -p emnist && cd emnist
curl -L -O https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip && unzip -q gzip.zip && rm gzip.zip
gunzip -f gzip/*.gz
cd ..
```

Several splits; 09-02 uses `emnist-balanced-*` (47 classes, 112,800 train / 18,800 test,
label names in `gzip/emnist-balanced-mapping.txt`); `byclass` is an alternative.
**EMNIST images are stored transposed** relative to MNIST. Your loader must transpose them.

### Oxford-IIIT Pet (optional stretch for 07-03)

```sh
mkdir -p oxford_pets && cd oxford_pets
curl -L -O https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz && tar xzf images.tar.gz
curl -L -O https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz && tar xzf annotations.tar.gz
cd ..
```

Images are JPEG and trimaps are PNG. Since you are not writing JPEG/PNG decoders, convert
them once with ImageMagick to downscaled PPM/PGM (e.g. `magick in.jpg -resize 64x64! out.ppm`).

### font8x8 (for text in your plots)

```sh
mkdir -p fonts && curl -L -o fonts/font8x8_basic.h \
  https://raw.githubusercontent.com/dhepper/font8x8/master/font8x8_basic.h
```

A public-domain 8×8 bitmap font for ASCII as a C array: pure data, no code. Copy it into
`core/` or design your own 5×7 font if you prefer.
