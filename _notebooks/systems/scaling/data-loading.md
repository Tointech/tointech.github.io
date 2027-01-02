---
title: Data Loading and Storage
updated: 2027-01-02
order: 2
tags: [scaling, data, pytorch]
aliases: [Input Pipeline, Data Stall, WebDataset, Shuffle Buffer]
---
> **Why it matters.** A GPU can only train on data that has already arrived. The disk and the CPU prepare each batch: they read the files, decode them, and augment them (change them at random, for example by flipping an image). If this takes longer than training on the batch, the expensive part of the machine, the GPU, waits for the cheaper parts, and a faster GPU changes nothing. For images, video and 3D scans this is common; for text it is rare. This note shows how to tell which case you are in, why millions of small files are slow, how to store and shuffle a large dataset, and which fixes to try first.

**Builds on:** [[PyTorch Essentials]] · [[Monitoring GPUs]] · [[Memory Hierarchy and Bandwidth]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Profiling and Speeding Up Training]] · [[Data Parallelism]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## The slowest stage sets the speed

Before the GPU sees a training example, four things happen. The bytes are **read** from storage into CPU memory. They are **decoded** (a JPEG becomes pixels, a compressed scan becomes an array). They are **preprocessed**: cropped, flipped, normalized, stacked into a batch. Then the batch is **copied** to the GPU.

These stages overlap in time: while the GPU trains on one batch, the CPU prepares the next ones. So their times do not add up. The pipeline moves at the rate of its slowest stage:

$$
\text{training rate} = \min(F,\, P,\, G),
$$

where $$F$$ is how many examples per second storage can deliver, $$P$$ how many the CPU can decode and preprocess, and $$G$$ how many the GPU can train on. If storage delivers 4,000 images per second, the CPU prepares 1,000 and the GPU could train on 3,000, training runs at 1,000. When $$F$$ or $$P$$ is below $$G$$, as here, the GPU sits idle between batches. This is a **data stall** (Mohan et al., 2021).

**By hand.** Train ResNet-50, a convolutional network for images, on ImageNet, a collection of 1.28 million labelled photos. One H100 GPU trains on about 2,900 images per second, so $$G = 2{,}900$$. An average ImageNet JPEG is about 112 KiB, where 1 KiB is 1,024 bytes (both numbers from Andersen et al., 2026). To keep up with the GPU:

- **Storage** must deliver $$2{,}900 \times 112$$ KiB, about 330 MB/s. A fast NVMe drive, a flash disk inside the machine, reads 6.7 GB/s, twenty times more.
- **The CPU** must decode and augment 2,900 images per second. In the same study 8 loader processes, each using one CPU core, were just enough, so one core handles about $$2{,}900 / 8 \approx 360$$ images per second. A server with 8 such GPUs needs $$8 \times 8 = 64$$ cores for this job alone.

So for this model on a local disk, the CPU is the stage to worry about. Now do the same for text. The authors measured how much text Llama-3.2-3B, a language model with about 3 billion parameters, consumes while it keeps an H100 fully busy: under 50 KiB per second. A token is only a few bytes, but training on it takes billions of operations (about 6 per parameter, [[FLOPs and Memory of a Transformer]]), so almost any disk is fast enough.

<figure class="nb-fig">
<svg viewBox="0 0 640 222" width="640" role="img" aria-label="Share of one batch's time spent on disk reads, decoding, preprocessing and GPU compute for four models. 3D-UNet: 83% decode, 6% GPU. ResNet-50: 34% decode, 43% preprocess, 16% GPU. Whisper-small: 63% GPU. Llama-3.2-1B: 96% GPU">
<rect class="f3" fill-opacity="0.75" x="130" y="6" width="12" height="12"/>
<text class="t" x="147" y="16">disk read</text>
<rect class="f2" fill-opacity="0.75" x="222" y="6" width="12" height="12"/>
<text class="t" x="239" y="16">decode</text>
<rect class="f2" fill-opacity="0.3" x="312" y="6" width="12" height="12"/>
<text class="t" x="329" y="16">preprocess, copy to GPU</text>
<rect class="f1" fill-opacity="0.75" x="506" y="6" width="12" height="12"/>
<text class="t" x="523" y="16">GPU compute</text>
<text class="t" x="120" y="48" text-anchor="end">3D-UNet</text>
<text class="ts" x="120" y="62" text-anchor="end">3D scans</text>
<rect class="f2" fill-opacity="0.75" x="130.0" y="36" width="406.7" height="28"/>
<text class="t tc" x="333.4" y="55">83</text>
<rect class="f2" fill-opacity="0.3" x="536.7" y="36" width="53.9" height="28"/>
<text class="t tc" x="563.7" y="55">11</text>
<rect class="f1" fill-opacity="0.75" x="590.6" y="36" width="29.4" height="28"/>
<text class="t tc" x="605.3" y="55">6</text>
<text class="t" x="120" y="90" text-anchor="end">ResNet-50</text>
<text class="ts" x="120" y="104" text-anchor="end">images</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="78" width="29.7" height="28"/>
<text class="t tc" x="144.8" y="97">6</text>
<rect class="f2" fill-opacity="0.75" x="159.7" y="78" width="168.3" height="28"/>
<text class="t tc" x="243.8" y="97">34</text>
<rect class="f2" fill-opacity="0.3" x="328.0" y="78" width="212.8" height="28"/>
<text class="t tc" x="434.4" y="97">43</text>
<rect class="f1" fill-opacity="0.75" x="540.8" y="78" width="79.2" height="28"/>
<text class="t tc" x="580.4" y="97">16</text>
<text class="t" x="120" y="132" text-anchor="end">Whisper-small</text>
<text class="ts" x="120" y="146" text-anchor="end">speech</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="120" width="34.3" height="28"/>
<text class="t tc" x="147.2" y="139">7</text>
<rect class="f2" fill-opacity="0.75" x="164.3" y="120" width="49.0" height="28"/>
<text class="t tc" x="188.8" y="139">10</text>
<rect class="f2" fill-opacity="0.3" x="213.3" y="120" width="98.0" height="28"/>
<text class="t tc" x="262.3" y="139">20</text>
<rect class="f1" fill-opacity="0.75" x="311.3" y="120" width="308.7" height="28"/>
<text class="t tc" x="465.6" y="139">63</text>
<text class="t" x="120" y="174" text-anchor="end">Llama-3.2-1B</text>
<text class="ts" x="120" y="188" text-anchor="end">text</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="162" width="19.6" height="28"/>
<text class="t tc" x="139.8" y="181">4</text>
<rect class="f1" fill-opacity="0.75" x="149.6" y="162" width="470.4" height="28"/>
<text class="t tc" x="384.8" y="181">96</text>
<text class="ts tc" x="130.0" y="212">0%</text>
<text class="ts tc" x="252.5" y="212">25%</text>
<text class="ts tc" x="375.0" y="212">50%</text>
<text class="ts tc" x="497.5" y="212">75%</text>
<text class="ts tc" x="620.0" y="212">100%</text>
</svg>
<figcaption>Figure 1. Where the time of one batch goes when a single process does everything in turn, on an H100 with a local NVMe drive (percent; rounded values may not add to 100). The models: 3D-UNet marks regions in 3D medical scans, ResNet-50 classifies images, Whisper-small turns speech into text, and Llama-3.2-1B is a language model. Reading the disk is a small part everywhere. Decoding and preprocessing take most of the time for scans and images; the GPU takes most of it for text.
<span class="nb-credit">Data: Andersen et al. (2026), <a href="https://arxiv.org/abs/2611.37532">Anatomy of a Data Pipeline in Deep Learning Training</a>, Fig. 7. Figure drawn for this notebook.</span></figcaption>
</figure>

The answer also depends on the machine. Five years earlier, Mohan et al. found models that spent 10 to 70% of each epoch (one pass over the dataset) waiting for storage. Their SSD read 530 MB/s, about 13 times less than the NVMe drive above, and only a third of the dataset was cached, that is, already held in memory from an earlier read. Both results are right: whether storage is the bottleneck depends on your data, your model and your disk.

## Finding out which stage is slow

The **data loader** is the part of the training program that reads, decodes and preprocesses batches. Measuring how long the training loop waits for it at each step shows *that* the GPU waits, but not *why*. [[Monitoring GPUs]] shows how to do this first check. To find the cause, compare three short runs of a few hundred steps, the idea behind the tool of Mohan et al.:

1. **No loading.** Create one batch on the GPU and train on it again and again. This gives $$G$$, the best speed you can reach.
2. **Loading without the disk.** Train on a small subset that fits in memory, after one pass over it that loads it there. This gives $$\min(P, G)$$. If it is slower than run 1, the CPU work (decoding, augmentation) is the limit.
3. **The real thing.** Train on the full dataset, starting with nothing cached. If this is slower than run 2, storage is the limit.

Suppose the three runs give 2,900, 1,500 and 1,400 images per second (invented numbers). Without the disk you would get 1,500 instead of 1,400, so a faster disk can gain at most 7%. Without the CPU work you could get up to 2,900 instead of 1,500, so fixing the CPU work can nearly double the speed. If run 3 is as fast as run 1, your loader is fine: stop here.

**Trap:** the first epoch and the second are different experiments. Linux keeps the contents of recently read files in memory that no program is using. This store is called the **page cache**, because memory is managed in small blocks called pages ([[Processes and Resources]]). If the whole dataset fits there, the second epoch never touches the disk. A benchmark on a subset that fits says nothing about storage.

A dataset slightly too big for memory gains less than you might hope. In Mohan et al., memory held 35% of the data, so you might expect the other 65% to be read from disk in every epoch. It was 85%. When memory is full, the cache throws out what has gone unused the longest. But each epoch uses every example once, in a new random order. An image loaded at the end of this epoch stays in the cache, while most of those you need early in the next epoch have been thrown out already.

## Why millions of small files are slow

Every read has two costs. First comes a fixed waiting time before the first byte arrives, the **latency**. Then the bytes are transferred at the **bandwidth**. The wait is the same for a small file as for a large one, so small files spend nearly all their time waiting.

Take a file system with a wait of 11 ms per file and a bandwidth of 1100 MB/s, the values that fit Figure 2:

| file size | wait | transfer | speed you get |
|---|---|---|---|
| 10 KB | 11 ms | 0.01 ms | 0.9 MB/s |
| 1 MB | 11 ms | 0.9 ms | 84 MB/s |
| 12 MB | 11 ms | 10.9 ms | 548 MB/s |
| 1 GB | 11 ms | 909 ms | 1,087 MB/s |

In the second row, 1 MB at 1100 MB/s takes 0.9 ms, so with the wait you get 1 MB in 11.9 ms, which is 84 MB/s.

In symbols, with latency $$L$$ and bandwidth $$B$$, reading $$s$$ bytes takes

$$
t(s) = L + \frac{s}{B}, \qquad \text{speed} = \frac{s}{t(s)} = \frac{s}{L + s/B}.
$$

For large files the second term dominates and you get the advertised bandwidth. For small files the first dominates, and bandwidth hardly matters. The two are equal at $$s = L \times B$$, where you get half the full speed. Here that is $$0.011 \times 1100 \approx 12$$ MB, the third row.

The wait is longest when the files are not in your machine. In a cluster, a group of connected servers, all machines usually share one **network file system**: the files are stored on separate servers and read over the network. To open a file, your machine must first ask a **metadata server** where the file is and whether you may read it, sometimes once per folder in the path. Only then can it fetch the bytes from another server. Figure 2 shows the result on a university cluster, whose shared file system is called Lustre.

<figure class="nb-fig">
<svg viewBox="0 0 640 285" width="640" role="img" aria-label="Read rate against file size, both axes logarithmic. Measurements rise from 0.04 MB/s for 512-byte files to 1100 MB/s for 10 GB files and follow the model curve closely">
<line class="grid" x1="70" y1="240.0" x2="470" y2="240.0"/>
<text class="ts" x="63" y="244.0" text-anchor="end">0.01</text>
<line class="grid" x1="70" y1="201.8" x2="470" y2="201.8"/>
<text class="ts" x="63" y="205.8" text-anchor="end">0.1</text>
<line class="grid" x1="70" y1="163.6" x2="470" y2="163.6"/>
<text class="ts" x="63" y="167.6" text-anchor="end">1</text>
<line class="grid" x1="70" y1="125.5" x2="470" y2="125.5"/>
<text class="ts" x="63" y="129.5" text-anchor="end">10</text>
<line class="grid" x1="70" y1="87.3" x2="470" y2="87.3"/>
<text class="ts" x="63" y="91.3" text-anchor="end">100</text>
<line class="grid" x1="70" y1="49.1" x2="470" y2="49.1"/>
<text class="ts" x="63" y="53.1" text-anchor="end">1000</text>
<text class="ts tc" x="96.0" y="256">1 KB</text>
<text class="ts tc" x="147.9" y="256">10 KB</text>
<text class="ts tc" x="199.9" y="256">100 KB</text>
<text class="ts tc" x="251.8" y="256">1 MB</text>
<text class="ts tc" x="303.8" y="256">10 MB</text>
<text class="ts tc" x="355.7" y="256">100 MB</text>
<text class="ts tc" x="407.7" y="256">1 GB</text>
<text class="ts tc" x="459.6" y="256">10 GB</text>
<line class="ax" x1="70" y1="240" x2="470" y2="240"/>
<line class="ax" x1="70" y1="240" x2="70" y2="28"/>
<text class="t tc" x="270" y="278">file size</text>
<text class="t" x="20" y="16">read rate (MB/s)</text>
<path class="c1 thick" d="M75.2,218.7 L80.3,214.9 L85.3,211.2 L90.4,207.5 L95.5,203.8 L100.5,200.1 L105.6,196.3 L110.6,192.6 L115.7,188.9 L120.8,185.2 L125.8,181.4 L130.9,177.7 L136.0,174.0 L141.0,170.3 L146.1,166.6 L151.2,162.8 L156.2,159.1 L161.3,155.4 L166.4,151.7 L171.4,148.0 L176.5,144.3 L181.6,140.6 L186.6,136.8 L191.7,133.1 L196.8,129.4 L201.8,125.8 L206.9,122.1 L211.9,118.4 L217.0,114.7 L222.1,111.1 L227.1,107.4 L232.2,103.8 L237.3,100.2 L242.3,96.7 L247.4,93.2 L252.5,89.7 L257.5,86.3 L262.6,83.0 L267.7,79.8 L272.7,76.6 L277.8,73.6 L282.9,70.7 L287.9,68.0 L293.0,65.5 L298.1,63.1 L303.1,60.9 L308.2,59.0 L313.2,57.2 L318.3,55.7 L323.4,54.3 L328.4,53.2 L333.5,52.2 L338.6,51.3 L343.6,50.6 L348.7,50.0 L353.8,49.6 L358.8,49.2 L363.9,48.9 L369.0,48.6 L374.0,48.4 L379.1,48.2 L384.2,48.1 L389.2,48.0 L394.3,47.9 L399.4,47.8 L404.4,47.7 L409.5,47.7 L414.5,47.7 L419.6,47.6 L424.7,47.6 L429.7,47.6 L434.8,47.6 L439.9,47.6 L444.9,47.5 L450.0,47.5 L455.1,47.5 L460.1,47.5 L465.2,47.5"/>
<line class="cm dash" x1="308.1" y1="240" x2="308.1" y2="59.0"/>
<circle class="f2" cx="80.9" cy="217.0" r="4.5"/>
<circle class="f2" cx="147.9" cy="165.4" r="4.5"/>
<circle class="f2" cx="251.8" cy="89.0" r="4.5"/>
<circle class="f2" cx="355.7" cy="49.3" r="4.5"/>
<circle class="f2" cx="459.6" cy="47.5" r="4.5"/>
<circle class="f2" cx="496" cy="70" r="4.5"/>
<text class="t" x="510" y="74">measured</text>
<line class="c1 thick" x1="486" y1="96" x2="504" y2="96"/>
<text class="ts" x="510" y="100">model: 11 ms per file</text>
<text class="ts" x="510" y="115">+ bytes / (1100 MB/s)</text>
<text class="ts" x="315.1" y="200">12 MB: half speed</text>
</svg>
<figcaption>Figure 2. Read speed when reading many files of one size from a cluster's shared Lustre file system (an old system, before 2016; both axes logarithmic). The curve is the formula above with its two numbers, 11 ms and 1100 MB/s, chosen by hand to fit. It passes close to all five measurements: up to about 1 MB the system delivers 80 to 90 files per second, whatever their size.
<span class="nb-credit">Data: Aalto Scientific Computing, <a href="https://scicomp.aalto.fi/triton/usage/smallfiles/">Small files</a>. Curve computed. Figure drawn for this notebook.</span></figcaption>
</figure>

**By hand.** ImageNet has 1.28 million training images, about 147 GB in total. At 90 files per second, one epoch takes $$1.28 \times 10^6 / 90 \approx 14{,}000$$ seconds, nearly four hours. The same bytes in a few large files, at 1100 MB/s, take $$147{,}000 / 1100 \approx 134$$ seconds, a little over two minutes. The disk and the data are the same, but reading is about a hundred times faster.

There are two ways out:

- **Bigger reads.** Pack many examples into one large file, so that one wait is shared by thousands of examples.
- **More reads at once.** While one request waits, others can wait too. To receive $$r$$ files per second when each takes $$L$$ seconds, about $$r \times L$$ requests must be under way at any moment. Suppose each image takes 50 ms. For the 2,900 images per second of the H100 above, that is $$2{,}900 \times 0.05 = 145$$ requests at once.

The second is why cloud storage can need more loader processes than CPU cores: most of them are only waiting. AWS, Amazon's cloud service, measured this on its storage service S3, on a machine with 8 virtual CPUs (the cores a cloud machine offers). When single images were fetched, throughput kept rising up to 64 processes. When the images were packed in tar files (archives that store many files one after another in a single file), 8 processes kept the GPU fully busy.

## Choosing a file format

The right format depends on how you read: whole examples one after another, or arbitrary pieces at random.

| Your data | Format | Why |
|---|---|---|
| Tens of thousands of files on a local disk | plain files | easy to inspect; packing gains little |
| Images, audio or clips, millions of them | **tar shards** (WebDataset) | read front to back in large pieces; any tool can open them; no quick access to example number *i* |
| Tables, or text with metadata | **Parquet** | stored by column, so you read only the columns you need; compressed; not made for fetching single rows |
| Text already turned into tokens | flat binary file, **memory-mapped** | one array of integers; any window is a cheap read |
| Large arrays: scans, satellite images, simulations | **HDF5** or **Zarr**, in chunks | read a small region without loading the whole array |

A **shard** is one of the large files that together hold the dataset. In AWS's tests, shards of 100 MB to 1 GB worked well.

**Memory mapping** makes a file look like an array in memory; the operating system loads a page, a small block of a few KB, only when the program reads something in it. Stanford's language-model course CS336 recommends it for language model training: the token file can be far larger than RAM. With 2 bytes per token, a billion tokens is a 2 GB file.

**Chunks must match how you read.** Chunked formats store an array as small blocks, and must read and decompress a whole block even if you want one pixel of it. Take an image of 40,000 × 40,000 pixels from which you cut random 256 × 256 patches:

- Stored row by row, a patch touches 256 full rows: $$256 \times 40{,}000 \approx 10$$ million pixels are read for the $$256 \times 256 \approx 65{,}000$$ used, 156 times too many.
- Stored in 256 × 256 chunks, a random patch almost never lines up with the grid. It usually overlaps 4 chunks: 4 times too many.
- Stored in 2,048 × 2,048 chunks, most patches fall inside one chunk, and the average is about 1.3 chunks. But each chunk has 64 times as many pixels as a patch, so about 80 times too many are read.

Very small chunks bring back the small-files problem if each chunk is its own file; Zarr's **sharding** option packs many chunks into one file.

**Store data that is cheap to decode.** An image is decoded again in every epoch, so if the CPU is the limit, change what you store. PNG is a costly choice for photographs: in the 2026 study, training from PNG files ran at about half the speed of JPEG, because the CPU could not decode them fast enough. If your model sees 224-pixel crops, store images at 300 or so pixels, not at the camera's 4,000.

## Shuffling without random access

[[Stochastic Gradient Descent]] assumes that each batch is a random sample. With plain files, that is easy: shuffle the list of names. But then every example is read from a random place, one small read each (random access). Large shards exist to avoid that. The usual compromise has two parts: read the shards in random order, and pass the examples through a **shuffle buffer**. The buffer holds, say, 5,000 examples; each step takes out a random one and puts the next one from the stream in its place.

A buffer mixes only examples that are close together in the stream. To come out, an example must first have entered the buffer, so it can move forward by at most 5,000 places. If a shard holds 1,250 images, a buffer of 5,000 mixes roughly four shards. That is fine if each shard is already a random mix, and bad if the shards follow the order of the original folders, one class after another.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-loading-shuffling.png" alt="Four panels of training accuracy against epochs for VGG19 and ResNet18. Top row, data stored class by class: shuffling every epoch and shuffling once both reach about 100%, a sliding-window buffer stays near 12% for VGG19 and 35% for ResNet18, and no shuffling stays at 10%. Bottom row, data shuffled once before storing: all methods overlap and reach about 100%." width="680" loading="lazy">
<figcaption>Figure 3. Training accuracy of two image classifiers, VGG19 and ResNet18, on CIFAR-10 (small images in 10 classes, so guessing gives 10%) with different kinds of shuffling. Top: the file is sorted by class. "Sliding-window" is the ordinary shuffle buffer, here as large as 10% of the dataset. At any moment it holds only one or two classes, and it ends near 12% for VGG19 and 35% for ResNet18. (MRS is another partial method.) Bottom: the file was shuffled once before training, and every method works, even reading straight through.
<span class="nb-credit">Source: Xu et al. (2022), <a href="https://arxiv.org/abs/2206.05830">Stochastic Gradient Descent without Full Data Shuffle</a>, Fig. 2, cropped to panels c, d, g and h, legend rearranged. CC BY 4.0.</span></figcaption>
</figure>

Figure 3 gives the practical rule: **shuffle the whole dataset once, before you write the shards.** After that, every shard is already a random mix, so a random shard order and a small buffer are enough. If you cannot rewrite the data, fill the buffer from many shards at once: in the same paper, a buffer of 2% of the data, filled from random blocks, matched a full shuffle.

Put the buffer *before* decoding. Five thousand JPEGs of 112 KiB take about 0.6 GB. Decoded, each becomes 3 colours × 224 × 224 pixels × 4 bytes, about 0.6 MB, so the same images take 3 GB. Every loader process has its own buffer and needs this much.

## Inside the PyTorch DataLoader

In PyTorch the data loader is an object called `DataLoader`, which wraps your dataset and hands out batches ([[PyTorch Essentials]] shows how to use it). Its argument `num_workers` sets how many separate processes, called **workers**, prepare the data. With `num_workers=8`, eight workers each prepare whole batches, and each keeps `prefetch_factor` batches (2 by default) ready. Two consequences surprise people.

**Memory grows with workers.** A batch of 1,024 decoded images of 0.6 MB each, as above, is 617 MB. With 8 workers and 2 batches each, 16 batches wait in memory, almost 10 GB; with 48 workers it is 96 batches, 59 GB. In the 2026 study, the memory of the CPU side (host memory) grew by about 2.7 GiB per worker, to 137 GiB with 48 workers, while the speed stopped improving at 8 workers. So use the smallest number of workers that keeps the GPU busy. Sending images as 8-bit integers and converting to floats on the GPU makes each batch four times smaller, because a 32-bit float takes 4 bytes and an 8-bit integer 1.

A second kind of growth looks like a memory leak, memory that a program takes and never gives back. On Linux, workers start out sharing the memory of the main process, and the system copies a page only when a process writes to it. Suppose the dataset object holds a Python list of a million file names. Python keeps a counter next to every object (the reference count, how many places use the object) and updates it even when a program only reads the object. So reading the list is also writing, and every worker slowly ends up with its own copy. The fix is to keep such lists in one array. A `torch.Tensor` is the safest choice: it is placed in shared memory and stored once, however the workers are started (Wu, 2022).

**Randomness can repeat.** Random augmentation needs a random number generator. Such a generator starts from a number, its **seed**, and the same seed always gives the same sequence. So every worker should have a different seed. Current PyTorch takes care of this for `torch`, `random` and NumPy's global generator: each worker gets different seeds. It cannot reseed a generator that you create yourself.

Suppose you write `self.rng = np.random.default_rng(0)` in the dataset's `__init__`, which creates a generator with seed 0 when the dataset is built. Every worker then gets an identical copy. We checked with four workers, and all four produced the same "random" numbers. The next epoch repeated them again, because workers restart every epoch by default. Your augmentation is then less varied than you think, and nothing reports an error.

The fix is to create the generator inside the worker, seeded from `torch.initial_seed()`, which returns the worker's own PyTorch seed, or per example, from a seed and the example's index.

A dataset you stream (`IterableDataset`) repeats in another way: each worker runs the whole stream, so two workers deliver every example twice unless each takes its own shards. WebDataset and Hugging Face `datasets` split shards between workers for you; your own class must do it with `torch.utils.data.get_worker_info()`.

## Several GPUs, and resuming

Training on several GPUs usually runs one training process per GPU, and each process must see different examples. For a dataset whose examples can be fetched by number, `DistributedSampler` does it: it shuffles the numbers and gives each process its own share. Call `sampler.set_epoch(epoch)` every epoch, or the order never changes. If the dataset does not divide evenly, it repeats a few examples: 10,001 examples on 8 GPUs become 10,008, the next multiple of 8. That is harmless in training but slightly wrong in a reported test score. For sharded data, make the number of shards a multiple of the number of GPUs, so that every GPU gets the same share.

When a long run crashes in the middle of an epoch, restoring only the model is not enough: the loader starts the epoch again, and the examples from its first part are seen twice. `StatefulDataLoader` from `torchdata`, an add-on library of the PyTorch project, is a replacement for `DataLoader` that can save and restore its position with `state_dict()`. By default it gets back by skipping through the examples already used, which can be slow.

## What to try, in order

Start with the three runs above. Then stop as soon as the GPU stays busy.

**If the CPU is the limit:**

1. Raise `num_workers` step by step, up to the number of CPU cores you may use. On a shared cluster you get only the cores you asked for, so check that your job really has them ([[Job Schedulers and Slurm]]).
2. Store smaller images, in JPEG rather than PNG.
3. Use `torchvision.transforms.v2`, PyTorch's image augmentations, on 8-bit tensors instead of images in the format of PIL, Python's common image library. Its documentation recommends this. Convert to float last.
4. Move decoding or augmentation to the GPU, with NVIDIA DALI or TorchCodec, two libraries made for this. This takes some GPU time and memory.

**If storage is the limit:**

1. Copy the dataset from the network file system to the disk inside the machine at the start of the job. Copy one archive, such as a tar file, not a million files.
2. Pack small files into shards, shuffled once.

**If neither is the limit,** the time is in the model: see [[Profiling and Speeding Up Training]].

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Your GPU can train on 1,200 images per second. Each image is a 500 KB JPEG, one CPU core decodes 80 per second, and you have 12 cores and a disk that reads 2 GB/s. How fast do you train, and what limits you?</summary>

Storage: $$2 \times 10^9 / (5 \times 10^5) = 4{,}000$$ images per second. CPU: $$12 \times 80 = 960$$. GPU: 1,200. The minimum is 960, so the CPU limits you. The GPU works at 960 of its 1,200 images per second, 80%, and is idle about 20% of the time. Storing smaller images helps; a faster disk does not.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A shared file system needs 5 ms per file and has a bandwidth of 1 GB/s. At what speed do you read 100 KB files one at a time, and how large should files be to reach half the bandwidth?</summary>

One file takes 5 ms of waiting plus $$100 \text{ KB} / (1 \text{ GB/s}) = 0.1$$ ms of transfer, 5.1 ms. That is $$1000 / 5.1 \approx 196$$ files or 20 MB per second: 2% of the bandwidth. Half speed is at $$s = L \times B = 0.005 \times 10^9 = 5$$ MB ([Why millions of small files are slow](#why-millions-of-small-files-are-slow)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You pack a dataset into tar shards by walking through folders named after the classes, and use a shuffle buffer of 2,000. Training loss jumps up and down and accuracy is poor. Why?</summary>

Each shard holds one or a few classes, and the buffer mixes only a few shards at a time, so each stretch of training sees few classes (Figure 3, top row). Shuffle the list of files once before writing the shards.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your first test run on 5% of the data shows the GPU fully busy. On the full dataset it drops to 40% after the first few minutes. What is the likely reason?</summary>

The 5% fitted in the page cache, so after one pass the test never read the disk. The full dataset does not fit, and storage cannot keep up. Measure with the full dataset, or with nothing cached.

</details>

## Learn more

- Andersen et al. (2026), [Anatomy of a Data Pipeline in Deep Learning Training](https://arxiv.org/abs/2611.37532): the most recent measurements across text, images, scans and speech, with clear advice.
- Mohan et al. (2021), [Analyzing and Mitigating Data Stalls in DNN Training](https://arxiv.org/abs/2007.06775): where the term and the three-run test come from.
- Yuxin Wu, [Demystify RAM Usage in Multi-Process Data Loaders](https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/): why worker memory grows, with measurements and fixes.
- AWS, [Applying data loading best practices for ML training with Amazon S3 clients](https://aws.amazon.com/blogs/machine-learning/applying-data-loading-best-practices-for-ml-training-with-amazon-s3-clients): small files against shards, measured on cloud storage.
- [PyTorch documentation, torch.utils.data](https://docs.pytorch.org/docs/stable/data.html): the reference for workers, seeds and start methods.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/): the first assignment builds a memory-mapped loader for tokens.
- Hugging Face, [Streaming datasets: 100x More Efficient](https://huggingface.co/blog/streaming-datasets): when streaming from the cloud can replace downloading.
- Zarr, [Performance guide](https://zarr.readthedocs.io/en/stable/user-guide/performance/): choosing chunk and shard sizes for large arrays.
