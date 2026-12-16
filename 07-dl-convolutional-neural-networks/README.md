# DL 4: Convolutional Neural Networks

In this course you add convolution to the engine you built in courses 04–05 and use it for
classification, transfer learning, object detection, segmentation, face verification and
neural style transfer. Every network is trained from scratch on a laptop CPU. That means
small images, narrow networks and a lot of attention to the speed of one operation: the
convolution, implemented as `im2col` + your `gemm` from 04-01.

## Syllabus modules covered

From the source syllabus (*DL Course 4, Convolutional Neural Networks*):

1. **Convolution, padding, stride, and pooling.** Edge detection, "same" vs "valid"
   convolutions, convolutions over volumes, one layer of a ConvNet, pooling layers, and why
   convolutions work (parameter sharing, sparse connections).
2. **CNN architectures such as ResNet, and transfer learning.** Classic networks (LeNet-5,
   AlexNet, VGG), residual networks, 1×1 convolutions, Inception, MobileNet, data
   augmentation, transfer learning.
3. **Object detection with YOLO and image segmentation with U-Net.** Localization, landmarks,
   sliding windows and their convolutional implementation, IoU, non-max suppression, anchor
   boxes, YOLO, region proposals, transposed convolutions, U-Net.
4. **Face recognition and neural style transfer.** One-shot learning, Siamese networks,
   triplet loss, verification as binary classification, what deep ConvNets learn, content
   and style cost functions.

## Projects

| Project | Syllabus modules | New in `core/` | Est. time |
| --- | --- | --- | --- |
| [01-convolution-engine-lenet](01-convolution-engine-lenet/README.md) | 1 | `conv`: `Conv2d` (naive + `im2col`/`col2im`), `MaxPool2d`, `AvgPool2d`, `Flatten`, `BatchNorm2d`; filter/feature-map grids | 1.5–2 weeks |
| [02-resnet-and-transfer-learning](02-resnet-and-transfer-learning/README.md) | 2 | residual blocks, `GlobalAvgPool`, depthwise conv, FLOP/param counter, CIFAR augmentation in `augment`, CIFAR-100 in `cifar`, feature caching | 2–3 weeks (incl. overnight runs) |
| [03-object-detection-and-segmentation](03-object-detection-and-segmentation/README.md) | 3 | `detect` (IoU, NMS, mAP, YOLO encode/decode), `ConvTranspose2d`, masked/weighted losses, per-pixel softmax-CE, anchor k-means with IoU distance in `cluster` | 2–3 weeks |
| [04-face-verification-and-style-transfer](04-face-verification-and-style-transfer/README.md) | 4 | L2-normalize op, triplet loss, P×K batch sampler, Gram matrix, input-gradient optimization | 1.5–2 weeks |

## What you'll have by the end

- A tested, reasonably fast convolution engine (forward and backward, naive and `im2col`)
  that the rest of the curriculum (08-04 `Conv1d`, 09-02 OCR) builds on.
- LeNet-5 on MNIST/Fashion-MNIST, a small VGG-style network and ResNet-8/14/20 on CIFAR-10,
  each with measured parameter counts, multiply-adds and epoch times.
- Your own measurement of the **degradation problem** and how residual connections fix it.
- A YOLO-style detector and a U-Net-style segmenter trained on ShapeWorld scenes, evaluated
  with an mAP@0.5 and mean-IoU implementation you wrote and tested.
- A face-verification system on unseen identities, compared with your eigenfaces from 03-03.
- Neural style transfer driven by *your own* CIFAR network, and (optionally) an honest
  comparison with a random-weight network.

## Prerequisites

- Courses 04–06: the `tensor`/`autograd`/`nn`/`optim`/`data` stack, `gradcheck`,
  `BatchNorm`, `serialize`, `hparam`, `eval`, `augment` and `shapeworld`.
- Your `gemm` from 04-01 must be multithreaded and cache-blocked. If it isn't fast yet, fix it
  first: in this course, nearly all training time is spent inside it.
- Datasets: MNIST, Fashion-MNIST (07-01); CIFAR-10, CIFAR-100 (07-02); AT&T faces, CIFAR-10
  (07-04); optional Oxford-IIIT Pet (07-03 stretch). See [data/README.md](../data/README.md).

## Compute budget: how to live with a CPU

The i7-1165G7 is a capable laptop chip, but a hand-written engine will reach only a fraction of
its peak FLOPs. Rough rule: **multiply-adds per image × 3 (forward + backward) × images per
epoch ÷ your measured GEMM throughput** gives a lower bound on epoch time. Measure your
throughput in 07-01 and use this formula before every long run.

- **Iterate on subsets.** Develop and debug on 5–10k images and 3–5 epochs. Run the full
  dataset only once the small run behaves.
- **Narrow first, then deep.** Halving all channel widths cuts compute about 4×. Most
  architectural lessons (residual vs plain, augmentation vs none) show up in narrow networks
  too.
- **Overfit a tiny batch first.** Every new model must reach near-100% training accuracy on
  about 64 examples within a minute. If it doesn't, there's a bug, and a long run won't fix
  it.
- **Checkpoint everything.** Save model + optimizer state + epoch + RNG state every epoch
  (`serialize`). Resume after crashes, reboots and laptop sleeps. Log every epoch to CSV so you
  can plot curves while a run is in progress.
- **Run long jobs overnight** and on AC power with the lid open (thermal throttling is real:
  compare epoch times across a run). Don't benchmark while compiling.
- **Use Release builds** (`-O3 -march=native`) for every timed or long run. Debug with
  sanitizers on tiny shapes.
- **Cache what doesn't change.** Frozen backbone features (07-02), style Gram matrices (07-04)
  and fixed dev sets (07-03) can be computed once and stored on disk.
- **Thread at one level only.** If `gemm` already uses all threads, don't also run batch
  elements in parallel on top of it. Oversubscribing threads makes things slower.

Expected numbers in the guides are hedged ranges. Your own engine's speed decides how many
epochs you can afford, and that decides the accuracy.

## Core path and fast track

Steps marked **(optional)** are not needed by later projects; everything else is on the core
path. The guide headers give core and full hours.

| Project | Core | Optional | Core / full |
| --- | --- | --- | --- |
| 07-01 | Steps 1–11, 13: `Conv2d` naive + `im2col`, gradchecks, throughput measurement (used by every later epoch-time estimate), pooling, `BatchNorm2d`, LeNet on MNIST (09-02 builds on it), filter grids | Step 12 (Fashion-MNIST comparison) | ~22 h / ~25 h |
| 07-02 | Steps 1–3, 5–9, 11–12: CIFAR loading/augmentation, `model_summary`, `GlobalAvgPool`, residual blocks, degradation experiment, the overnight ResNet-20 run (07-04 needs the trained network), transfer with cached features | Step 4 (VGG-ish baseline), Step 10 (Inception/depthwise; do the Background exercises anyway) | ~26 h + 1–2 nights / ~35 h |
| 07-03 | Steps 1–10, 12–14: `detect` (09-02 reuses IoU, NMS, mAP), sliding windows and their conv implementation (09-02), anchors, YOLO-lite on the easy config, `ConvTranspose2d`, U-Net-lite | Step 11 (hard config), Step 15 (U-Net ablations) | ~30 h / ~37 h |
| 07-04 | Steps 1–8, 10–14: identity splits, triplet loss and mining, eigenfaces baseline, receptive fields, content/style costs, style transfer | Step 9 (binary-classification Siamese), Step 15 (random-weight comparison) | ~18 h / ~23 h |

**Fast track and compute savers.**

- **Measure throughput once (07-01 Step 7) and predict every run** with the formula above
  before starting it. If a prediction says "more than a night", shrink widths or data first.
- **One overnight run is enough for the core path:** the full ResNet-20 run in 07-02 Step 9.
  If you are short on time, train it for ~15 epochs; 07-04 only needs a reasonable backbone,
  not the best one.
- **Degradation experiment (07-02 Step 8):** run depths 8, 20 and 32 first (narrow widths,
  10k subset); add 44 only if the trend is unclear.
- **07-03 at 64×64:** do all of Part A at 64×64 (S = 4) until the round-trip and 8-scene
  overfit tests pass; switch to 96×96 only for the final training. Cache the fixed dev set.
- **07-04 is cheap:** the face encoder trains in minutes, and style transfer is a few hundred
  forward/backward passes on one image. Spend the saved time on the experiments.
