---
title: Pipes and Text Processing
updated: 2027-01-01
order: 2
tags: [linux, shell]
aliases: [Pipes, grep, sed, awk]
---

> **Why it matters.** A training run produces text: logs, metrics, config files, error messages. Most questions you ask about a run ("did the loss go NaN?", "which epoch had the best validation accuracy?", "which of my 40 runs crashed?") can be answered in one line at the terminal, in seconds, without opening a notebook or copying files to your laptop. This works because every program reads one stream of text and writes another, and the shell can plug the output of one into the input of the next.

**Builds on:** [[The Shell and the Filesystem]]<br>**Leads to:** [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[tmux and Long-Running Jobs]] · [[Debugging Training]]
{: .nb-path}

All examples use one small training log so you can check every output. Create it on any Linux machine by pasting this block (the `cat` command writes everything up to the line `EOF` into the file):

```bash
cat > train.log <<'EOF'
[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04
[2026-12-06 10:01:14] train epoch=1 step=200 loss=2.1135 lr=3.0e-04
[2026-12-06 10:01:51] train epoch=1 step=300 loss=1.8403 lr=3.0e-04
[2026-12-06 10:02:28] train epoch=1 step=400 loss=1.6164 lr=3.0e-04
[2026-12-06 10:02:48] val epoch=1 loss=0.9820 acc=0.6412
[2026-12-06 10:03:25] train epoch=2 step=500 loss=1.4503 lr=3.0e-04
[2026-12-06 10:04:02] train epoch=2 step=600 loss=1.2904 lr=3.0e-04
[2026-12-06 10:04:39] train epoch=2 step=700 loss=1.1833 lr=3.0e-04
[2026-12-06 10:05:16] train epoch=2 step=800 loss=1.0445 lr=3.0e-04
[2026-12-06 10:05:36] val epoch=2 loss=0.7714 acc=0.7290
[2026-12-06 10:06:13] train epoch=3 step=900 loss=0.9618 lr=3.0e-04
[2026-12-06 10:06:50] train epoch=3 step=1000 loss=0.8894 lr=3.0e-04
[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04
[2026-12-06 10:08:04] train epoch=3 step=1200 loss=0.7616 lr=3.0e-04
[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521
[2026-12-06 10:09:01] train epoch=4 step=1300 loss=0.7004 lr=3.0e-04
[2026-12-06 10:09:38] train epoch=4 step=1400 loss=0.6884 lr=3.0e-04
[2026-12-06 10:10:15] train epoch=4 step=1500 loss=0.6459 lr=3.0e-04
[2026-12-06 10:10:52] train epoch=4 step=1600 loss=0.5948 lr=3.0e-04
[2026-12-06 10:11:12] val epoch=4 loss=0.7102 acc=0.7488
EOF
```

It is the kind of log a mixed-precision run might write: a training line every 100 steps, a validation line per epoch, and one step where the loss became `nan`.

## stdin, stdout and stderr

Every process starts with three open **file descriptors**. A file descriptor is just a small integer that the program uses to say "this open thing" when it reads or writes; the kernel keeps a table that maps each number to a real file, a terminal, a pipe or a network connection. By convention:

| fd | Name | Default in an interactive shell |
|---|---|---|
| 0 | standard input (stdin) | your keyboard, through the TTY |
| 1 | standard output (stdout) | the terminal |
| 2 | standard error (stderr) | the terminal too |

A program does not know or care what is behind these numbers. `print()` in Python writes to fd 1; a traceback goes to fd 2. Because both default to the terminal, they look the same on screen, but they are separate streams, and the shell can send each one somewhere else. That is what makes "errors go to the screen, data goes to a file" possible.

You can see the table of any process in `/proc`:

```bash
ls -l /proc/self/fd    # the fds of this ls process: 0, 1, 2 point to /dev/pts/N (your TTY)
```

## Redirecting a stream to a file

```bash
python train.py > out.log           # stdout to out.log (file truncated first!)
python train.py >> out.log          # stdout appended to out.log
python train.py 2> err.log          # stderr to err.log
python train.py > out.log 2>&1      # stdout to out.log, then stderr to wherever stdout goes now
python train.py &> all.log          # bash shortcut for the line above
python eval.py < inputs.txt         # stdin read from a file
python train.py > /dev/null 2>&1    # discard everything
```

Two details catch everyone.

**`>` empties the file before the command runs.** `sort data.txt > data.txt` does not sort the file in place: the shell truncates `data.txt` to zero bytes, then starts `sort`, which reads an empty file. Write to a new file and rename it, or use the tool's own in-place option. `set -o noclobber` in your `~/.bashrc` makes `>` refuse to overwrite an existing file.

**`2>&1` means "make fd 2 a copy of what fd 1 is right now", and the shell processes redirections left to right.** So the order matters:

```bash
cmd > log 2>&1   # 1 -> log, then 2 -> (what 1 is) = log.       Both in the file.
cmd 2>&1 > log   # 2 -> (what 1 is) = terminal, then 1 -> log.  Errors still on screen.
```

`/dev/null` is a device that accepts and discards anything written to it and returns end-of-file when read. It is the standard place to send output you do not want.

## Connecting programs with pipes

A pipe, written as a vertical bar between two commands, connects the stdout of one process to the stdin of the next:

```bash
grep ' val ' train.log | wc -l     # count validation lines: prints 4
```

The shell starts both programs at the same time and creates a **pipe**, a small buffer in the kernel (64 KiB by default on Linux). `grep` writes into it; `wc` reads from it. If `wc` is slow, the buffer fills and `grep` is paused until there is room; if `grep` is slow, `wc` waits. Nothing is written to disk, and a pipeline over a 50 GB file uses almost no memory, because each program only ever holds a few lines (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 600 170" width="600" role="img" aria-label="A pipeline: train.log feeds grep, whose stdout goes through a pipe to wc; stderr of both goes to the terminal">
<rect class="fm" x="10" y="45" width="90" height="40" rx="5"/>
<text class="t tc" x="55" y="70">train.log</text>
<rect class="fb" x="160" y="40" width="120" height="50" rx="6"/>
<rect class="c1" x="160" y="40" width="120" height="50" rx="6"/>
<text class="t tc" x="220" y="62">grep ' val '</text>
<text class="ts tc" x="220" y="79">process 1</text>
<rect class="fb" x="390" y="40" width="100" height="50" rx="6"/>
<rect class="c1" x="390" y="40" width="100" height="50" rx="6"/>
<text class="t tc" x="440" y="62">wc -l</text>
<text class="ts tc" x="440" y="79">process 2</text>
<line class="c3 thick" x1="100" y1="65" x2="160" y2="65"/>
<text class="ts tc" x="130" y="58">fd 3</text>
<rect class="f3" fill-opacity="0.25" x="300" y="55" width="70" height="20" rx="3"/>
<text class="ts tc" x="335" y="69">pipe buffer</text>
<line class="c3 thick" x1="280" y1="65" x2="300" y2="65"/>
<line class="c3 thick" x1="370" y1="65" x2="390" y2="65"/>
<text class="ts tc" x="290" y="50">fd 1</text>
<text class="ts tc" x="380" y="50">fd 0</text>
<line class="c3 thick" x1="490" y1="65" x2="530" y2="65"/>
<rect class="fm" x="530" y="45" width="60" height="40" rx="5"/>
<text class="t tc" x="560" y="70">TTY</text>
<line class="c2 dash" x1="220" y1="90" x2="220" y2="135"/>
<line class="c2 dash" x1="440" y1="90" x2="440" y2="135"/>
<line class="c2 dash" x1="220" y1="135" x2="560" y2="135"/>
<line class="c2 dash" x1="560" y1="135" x2="560" y2="85"/>
<text class="ts" x="250" y="155">fd 2 (stderr) of both processes still goes to the terminal</text>
</svg>
<figcaption>Figure 1. A two-stage pipeline. Green: the data path. <code>grep</code> opens train.log itself (fd 3, the next free number) and writes to its stdout (fd 1); the kernel's pipe buffer carries the lines to the stdin (fd 0) of <code>wc</code>. Orange: stderr is not piped, so error messages from any stage still reach your screen.</figcaption>
</figure>

Because stderr is not part of the pipe, piping `python train.py` into `grep loss` shows tracebacks on the screen but does not let `grep` see them. To pipe both streams, redirect stderr into stdout first:

```bash
python train.py 2>&1 | grep loss    # tracebacks now pass through grep too
python train.py |& grep loss        # bash shortcut for the same
```

### The Unix philosophy

Each tool below does one small thing on lines of text: select lines (`grep`), cut out columns (`cut`, `awk`), rewrite (`sed`), sort, count. None of them knows about training logs. Combined with pipes, they answer questions their authors never thought of. The habit to build is incremental: write the first stage, look at the output, pipe it into `head` to keep it short, add the next stage, and repeat. Press the up arrow and extend the line; do not try to write the whole pipeline at once.

### Watching and saving with tee

```bash
python train.py 2>&1 | tee train.log        # show output on screen AND write it to train.log
python train.py 2>&1 | tee -a train.log     # append instead of overwrite
```

`tee` copies its stdin to stdout and to a file, like a T-junction in a pipe. It is the standard way to keep a log of an interactive run in [[tmux and Long-Running Jobs]].

### Why the log is empty

You start `python train.py > train.log`, and `tail -f train.log`, which prints new lines of a file as they arrive, shows nothing for minutes, or for hours. The program is fine. Its output is waiting in a **buffer**, a piece of memory that collects text before it is written out.

When stdout is a terminal, Python empties (flushes) the buffer after every line. When stdout is a file or a pipe, Python waits until the buffer is full and then writes everything at once. This is faster, but it delays what you see.

The delay depends on the size of the buffer. On a local disk it holds about 8 KiB up to Python 3.13 and 128 KiB since 3.14; on a network file system (NFS) it can be 1 MiB in every version. A line of the log above has about 66 characters, so 128 KiB holds about 2,000 lines. This run prints a line every 34 seconds on average, so with Python 3.14 on a local disk the file stays empty for the first 18 hours of training. Fix it with any of:

```bash
python -u train.py > train.log              # -u: unbuffered stdout and stderr
PYTHONUNBUFFERED=1 python train.py > train.log
```

or `print(..., flush=True)` in the code. Progress bars from `tqdm` go to stderr, which Python flushes after every line even when it is redirected. The same issue appears in the middle of a pipeline, because `grep` also buffers when its output is a pipe:

```bash
tail -f train.log | grep val | cut -c1-40                   # may print nothing for a long time
tail -f train.log | grep --line-buffered val | cut -c1-40   # prints each val line as it arrives
```

## Reading files and following logs

```bash
less train.log        # page through a file; it does not load the whole file, so it is fine on huge logs
head -n 5 train.log   # first 5 lines
tail -n 5 train.log   # last 5 lines
tail -f train.log     # print the end and keep printing new lines as they are written; Ctrl-C to stop
tail -F train.log     # like -f, but survives the file being deleted and recreated (log rotation, restarts)
wc -l train.log       # number of lines: 20 train.log
```

Inside `less`: Space and `b` page down and up, `g` and `G` jump to the start and end, `/nan` searches forward (then `n` for the next match, `N` for the previous), `F` switches into follow mode like `tail -f` (Ctrl-C returns to normal paging), and `q` quits. `less -S` stops long lines from wrapping, useful for wide CSV files. Do not `cat` a 2 GB log to the terminal: the terminal will spend minutes drawing text you cannot read.

## Finding lines with grep

`grep PATTERN FILE...` prints every line that matches a pattern.

```bash
grep nan train.log              # lines containing "nan"
grep -n 'loss=nan' train.log    # with line numbers: 13:[2026-12-06 10:07:27] train epoch=3 ...
grep -c 'loss=nan' train.log    # count matching lines: 1
grep -i error *.log             # case-insensitive, over several files (each line prefixed by its file name)
grep -v ' train ' train.log     # invert: lines that do NOT match (here the 4 val lines)
grep -r 'lr:' configs/          # recursive through a directory
grep -rl 'loss=nan' runs/       # only the names of files that contain a match
grep -w step train.log          # whole word only: "step" but not "steps"
grep -A 3 Traceback err.log     # each match plus 3 lines After (-B before, -C both)
grep -o 'acc=[0-9.]*' train.log # print only the matching part, one per line
```

The pattern is a **regular expression**: a small language for describing text. The pieces you need most:

| Pattern | Matches |
|---|---|
| `.` | any single character |
| `*` | the previous item zero or more times (`a*`) |
| `^` / `$` at the ends | start / end of the line (`^\[2026` lines starting with a date) |
| `[0-9]`, `[a-z_]`, `[^ ]` | one character from a set; `^` inside brackets negates it |
| `+`, `?`, `{2,4}` | one or more, optional, 2 to 4 times (extended regex, use `grep -E`) |
| `\.` | a literal dot |

```bash
grep -E 'loss=(nan|inf)' train.log     # a bar inside ( ) means or: NaN or infinite loss
grep -E 'step=[0-9]+000 ' train.log    # steps 1000, 2000, ...
grep -F '[2026-12-06 10:0' train.log   # -F: fixed string, no regex; [ and . are literal
```

Always put the pattern in single quotes, so the shell does not expand `*`, `$` or `[` in it first.

**ripgrep** (`rg`, optional, packaged as `ripgrep` on Ubuntu) is a modern replacement for `grep -r`. It searches recursively by default, skips files listed in `.gitignore` and binary files, uses all CPU cores, and is much faster on a large code base: `rg 'def forward'` in a project is instant. Keep plain `grep` for pipes and scripts, where it is always installed.

## Sorting, counting and cutting columns

```bash
awk '{print $3}' train.log | sort | uniq -c     # how many lines of each kind
```

```text
     16 train
      4 val
```

`uniq` removes *adjacent* duplicate lines, which is why it almost always follows `sort`; `uniq -c` prefixes each line with its count. Ending a pipeline with `sort`, `uniq -c` and `sort -rn` (count, then sort by count, largest first) is the command-line version of a histogram, and works on anything: error messages, which GPU each job ran on, the labels in a CSV.

```bash
sort -n file              # numeric sort (otherwise "10" comes before "9")
sort -rn file             # numeric, largest first
sort -t, -k3 -n data.csv  # split fields on commas, sort by field 3 numerically
sort -h sizes.txt         # human-readable sizes: 512K < 3M < 2G (use after du -sh)
sort -u file              # sort and drop duplicates
cut -d, -f1,3 data.csv    # fields 1 and 3 of a comma-separated file
cut -d' ' -f3 train.log   # third space-separated field: train, train, ..., val
column -t -s, data.csv    # align a CSV into readable columns
wc -l                     # count lines (-w words, -c bytes)
tr ',' '\t' < a.csv       # translate characters: commas to tabs
```

`cut` splits on exactly one delimiter character, so runs of spaces confuse it; `awk` (below) splits on any run of whitespace and is usually the better choice for logs.

The histogram idiom scales well beyond toy logs. This pipeline counts how often each word occurs in a text:

```bash
tr -cs 'A-Za-z' '\n' < text.txt | tr 'A-Z' 'a-z' | sort | uniq -c | sort -rn
```

1. The first `tr` replaces every run of characters that are not letters with one line break, so each word gets its own line. `-c` means "everything except these characters", and `-s` merges repeated line breaks into one.
2. The second `tr` makes all letters lowercase, so "The" and "the" count as the same word.
3. `sort` puts identical words next to each other, and `uniq -c` counts them.
4. `sort -rn` puts the most frequent word first.

Figure 2 runs this on real text and measures how its time and memory grow with the input, next to a one-line awk program and a Python script that do the same job.

<figure class="nb-fig">
<img src="/assets/img/notebook/pipes-text-word-count.png" alt="Three panels. a: horizontal bar chart of the twelve most frequent words in tiny-shakespeare as counted by the pipeline, led by the (6,287), and, i and to; 208,503 words, 11,455 distinct. b: log-log plot of wall time against input size from 5.6 to 178 MB; the sort pipeline and Python rise together to about 14 and 12 seconds, awk to 6 seconds, and grep -c, which only reads the file, to 0.3 seconds. c: log-log plot of peak memory against input size; awk and grep stay near 3 MiB, the pipeline near 8 MiB and Python near 12 MiB at every size, while sort given a file of words (dashed) grows from about 100 MiB to 3,200 MiB." loading="lazy">
<figcaption>Figure 2. Counting the words of Shakespeare. (a) What the pipeline prints: a histogram on the command line. (b) Time as the text grows to 178 MB: the pipeline and a Python script are close (14.2 s and 12.4 s), and one awk program is twice as fast (6.0 s) because it never sorts. (c) Peak memory: tools that stream stay flat; <code>sort</code> must see all its input first, and uses about 3,200 MiB when it is given a file. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: tiny-shakespeare from Karpathy's char-rnn repository (2015, MIT licence), text of Shakespeare's plays (public domain). Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Editing a stream with sed

`sed` applies editing commands to each line as it passes through. Nearly all everyday use is the substitute command `s/old/new/`:

```bash
sed 's/val/VAL/' train.log           # replace the first match on each line
sed 's/=/ /g' train.log              # g: replace every match on the line
sed -E 's/[a-z_]+=//g' train.log     # delete every "key=": keeps only the values
sed -n '10,15p' train.log            # print only lines 10 to 15 (-n: print nothing unless asked)
sed '/^#/d' config.txt               # delete comment lines
sed 's#/old/path#/new/path#g' f.sh   # any character can be the delimiter; # avoids escaping /
```

The third line turns `[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04` into `[2026-12-06 10:00:37] train 1 100 2.4176 3.0e-04`, a whitespace-separated table ready for other tools.

`sed -i` edits a file **in place**, which is destructive: a wrong pattern changes the file and there is no undo. Run the command without `-i` first and read the output, or let `sed` keep a backup with `sed -i.bak 's/lr: 3e-4/lr: 1e-4/' config.yaml` (the original is saved as `config.yaml.bak`). On macOS, BSD `sed` requires an argument after `-i`: `sed -i '' 's/a/b/' file`.

## Columns and arithmetic with awk

`awk` reads its input line by line, splits each line into fields on whitespace (`$1`, `$2`, ..., with `$NF` the last field and `$0` the whole line) and runs a small program on each. A program is a list of `condition { action }` pairs; an `END { }` block runs after the last line. Write awk programs in single quotes, because `$3` means "field 3" to awk but "the third argument" to the shell.

```bash
awk '{print $3}' train.log                         # field 3: train or val
awk '$3 == "val" {print $4, $6}' train.log         # epoch and acc of every val line
awk -F, '$2 > 0.9 {print $1}' preds.csv            # -F sets the separator: CSV, column 2 above 0.9
awk 'NR % 100 == 0' big.log                        # NR is the line number: every 100th line
```

In our log, field 6 holds `loss=2.4176` on train lines and `acc=0.6412` on val lines. `split(s, a, "=")` breaks a string into an array, so `a[2]` is the number after the `=`.

## Worked examples on the training log

**Extract the loss curve** as step and loss, ready for plotting:

```bash
awk '$3 == "train" { split($5, s, "="); split($6, l, "="); print s[2], l[2] }' train.log > loss.txt
head -3 loss.txt
```

```text
100 2.4176
200 2.1135
300 1.8403
```

Read the awk program from left to right:

1. `$3 == "train"` selects the training lines.
2. `split($5, s, "=")` cuts `step=100` at the `=`. The word `step` goes into `s[1]` and the number `100` into `s[2]`.
3. `split($6, l, "=")` does the same with `loss=2.4176`, so `l[2]` is `2.4176`.
4. `print s[2], l[2]` prints the two numbers.

A two-column text file like this loads with one line of NumPy (`np.loadtxt("loss.txt")`), or plots right in the terminal with optional tools such as `gnuplot`.

**Count and locate NaN losses:**

```bash
grep -c 'loss=nan' train.log      # 1
grep -n 'loss=nan' train.log      # 13:[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04
```

A single NaN step that does not repeat is typical of fp16 training with a gradient scaler that skips steps with overflowing gradients; a run where NaN appears and every later line is NaN has diverged ([[Debugging Training]] and [[Mixed-Precision Training]] explain both).

**Find the best validation accuracy and its epoch.** Two ways, both printing the epoch 3 line:

```bash
grep ' val ' train.log | sort -t= -k4 -n -r | head -1
awk '$3 == "val" { split($6, a, "="); if (a[2] > best) { best = a[2]; line = $0 } } END { print line }' train.log
```

```text
[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521
```

The `sort` version splits each line at `=` signs (`-t=`), so the fourth field is the accuracy, and sorts it numerically, largest first.

The `awk` version keeps the best accuracy seen so far. The variable `best` starts out empty, which counts as 0 here. Whenever a line has a larger accuracy, `best` takes that number and `line` takes the whole line (`$0`). After the last line, `END` prints the saved line.

Note that the last epoch (0.7488) is not the best one: if you evaluate the final checkpoint you are not reporting the model selected on validation.

**Average training loss, skipping the NaN:**

```bash
awk '$3 == "train" && $6 != "loss=nan" { split($6, kv, "="); s += kv[2]; n++ }
     END { printf "mean train loss %.4f over %d steps\n", s / n, n }' train.log
```

```text
mean train loss 1.2132 over 15 steps
```

For each training line that is not NaN, `s += kv[2]` adds the loss to a running sum and `n++` adds 1 to a counter. At the end, `s / n` is the mean.

Excluding the NaN explicitly matters: depending on the awk version, the string `nan` is read either as 0 or as NaN, and either way the mean is wrong.

**Summarize many runs at once.** Suppose there is one directory per run (`runs/seed0/train.log`, `runs/seed1/train.log`, ...). A `for` loop runs the same commands once per file, with the file name in the variable `f` ([[Users, Permissions and Scripts]] has more on loops):

```bash
for f in runs/*/train.log; do
  printf '%s ' "$f"                                       # file name, no newline
  grep ' val ' "$f" | sort -t= -k4 -n -r | head -1        # its best val line
done
grep -L ' val epoch=4 ' runs/*/train.log                  # -L: runs that never reached epoch 4 (crashed?)
```

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"files":{"~/projects/vit/logs/train.log":"[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04\n[2026-12-06 10:01:14] train epoch=1 step=200 loss=2.1135 lr=3.0e-04\n[2026-12-06 10:01:51] train epoch=1 step=300 loss=1.8403 lr=3.0e-04\n[2026-12-06 10:02:28] train epoch=1 step=400 loss=1.6164 lr=3.0e-04\n[2026-12-06 10:02:48] val epoch=1 loss=0.9820 acc=0.6412\n[2026-12-06 10:03:25] train epoch=2 step=500 loss=1.4503 lr=3.0e-04\n[2026-12-06 10:04:02] train epoch=2 step=600 loss=1.2904 lr=3.0e-04\n[2026-12-06 10:04:39] train epoch=2 step=700 loss=1.1833 lr=3.0e-04\n[2026-12-06 10:05:16] train epoch=2 step=800 loss=1.0445 lr=3.0e-04\n[2026-12-06 10:05:36] val epoch=2 loss=0.7714 acc=0.7290\n[2026-12-06 10:06:13] train epoch=3 step=900 loss=0.9618 lr=3.0e-04\n[2026-12-06 10:06:50] train epoch=3 step=1000 loss=0.8894 lr=3.0e-04\n[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04\n[2026-12-06 10:08:04] train epoch=3 step=1200 loss=0.7616 lr=3.0e-04\n[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521\n[2026-12-06 10:09:01] train epoch=4 step=1300 loss=0.7004 lr=3.0e-04\n[2026-12-06 10:09:38] train epoch=4 step=1400 loss=0.6884 lr=3.0e-04\n[2026-12-06 10:10:15] train epoch=4 step=1500 loss=0.6459 lr=3.0e-04\n[2026-12-06 10:10:52] train epoch=4 step=1600 loss=0.5948 lr=3.0e-04\n[2026-12-06 10:11:12] val epoch=4 loss=0.7102 acc=0.7488\n"},"cwd":"~/projects/vit/logs","tasks":[{"prompt":"Show the last 5 lines of train.log.","hint":"tail -n 5 train.log","check":[{"type":"command_matches","regex":"^\\s*tail\\b"},{"type":"output_contains","text":"acc=0.7488"},{"type":"output_not_contains","text":"step=1200 "}]},{"prompt":"Print the NaN line together with its line number.","hint":"grep -n nan train.log","check":{"type":"output_contains","text":"13:[2026-12-06 10:07:27]"}},{"prompt":"Extract only the loss column of the training lines.","hint":"grep train train.log | cut -d\" \" -f6 (field 6, fields split at spaces)","check":[{"type":"command_matches","regex":"(cut|awk)"},{"type":"output_contains","text":"2.4176"},{"type":"output_not_contains","text":"epoch="}]},{"prompt":"Print only the validation line with the best accuracy.","hint":"grep \" val \" train.log | sort -t= -k4 -n -r | head -1","check":[{"type":"command_matches","regex":"sort"},{"type":"output_contains","text":"acc=0.7521"},{"type":"output_not_contains","text":"acc=0.7488"}]},{"prompt":"Count the validation lines.","hint":"grep \" val \" train.log | wc -l, or grep -c \" val \" train.log","check":[{"type":"command_matches","regex":"(wc\\s+-l|grep\\s+-c)"},{"type":"output_contains","text":"4"}]}]}'></div>
<figcaption>Try it: the log above in a practice shell. Solve the tasks with grep, cut, sort, head, tail, wc or awk; Up recalls your last line to edit it.</figcaption>
</figure>

## xargs and parallel

Some programs do not read stdin; they want file names as arguments. `xargs` reads lines (or words) from stdin and appends them to a command:

```bash
find runs -name train.log | xargs grep -l 'loss=nan'      # which logs contain a NaN
find runs -name '*.log' -print0 | xargs -0 grep -l nan    # -print0/-0: safe with spaces in names
find videos -name '*.mp4' -print0 | xargs -0 -n 1 -P 8 python extract_frames.py   # 8 videos at a time
```

`-n 1` passes one file per command, and `-P 8` runs up to 8 commands in parallel, a cheap way to use all cores for preprocessing (on a shared server, choose a number well below the core count; see [[Processes and Resources]]). **GNU parallel** (optional, package `parallel`) does the same with more control, for example `parallel -j 8 python extract_frames.py ::: videos/*.mp4`, and keeps outputs from different jobs from mixing.

## Reading JSON logs with jq

Many loggers write **JSON lines** (JSONL): one JSON object per line, e.g. `{"split": "val", "epoch": 3, "loss": 0.7031, "acc": 0.7521}`. `jq` (optional, package `jq`) is `grep`, `cut` and `awk` for JSON.

```bash
jq -c 'select(.split == "val")' metrics.jsonl                   # val records, one per line (-c compact)
jq -r 'select(.split == "val") | "\(.epoch) \(.acc)"' metrics.jsonl   # epoch and acc as plain text (-r raw)
jq -s 'map(select(.split == "val")) | max_by(.acc)' metrics.jsonl     # -s: read all lines into one array
jq '.' config.json                                              # pretty-print any JSON file
```

In these filters, `.split` means the field `split` of the current record, and `select(...)` keeps a record only if the condition in the parentheses is true. The vertical bar passes the result on to the next filter, as in a shell pipe.

- In the second command, each `\(...)` puts a value into the printed text.
- In the third, `-s` first collects all records into one array. `map` then applies `select` to each of them, and `max_by(.acc)` returns the one with the highest accuracy.

On the same data as the text log, the third command prints the epoch 3 record. Parsing JSON is more robust than splitting text: fields can be reordered or added without breaking your one-liners. One trap: Python's `json.dumps` writes a NaN as a bare `NaN`, which is not valid JSON and which strict parsers reject; log `null` (or a string) instead.

## Cheat sheet

The commands from this note in one place.

| Command | Meaning |
|---|---|
| `cmd > f`, `cmd >> f` | stdout to a file (overwrite, append) |
| `cmd > f 2>&1` | stdout and stderr to the same file (order matters) |
| `cmd 2> /dev/null` | discard error messages |
| `a pipe b` (written with the bar) | stdout of `a` becomes stdin of `b` |
| `cmd 2>&1 pipe tee log` | show output and save it |
| `python -u train.py` | unbuffered output, so logs appear at once |
| `less f` (then `/`, `n`, `F`, `q`) | page through and search a file |
| `tail -f log`, `tail -F log` | follow a growing log |
| `grep -n -i pat f` | matching lines, with numbers, ignoring case |
| `grep -rl pat dir` | files under `dir` that contain `pat` |
| `grep -E 'step=[0-9]+'` | extended regular expressions |
| `sort -n`, `sort -rn`, `sort -h` | numeric, reverse numeric, human sizes |
| `sort pipe uniq -c pipe sort -rn` | count occurrences, most frequent first |
| `cut -d, -f2` | field 2 of a CSV |
| `sed 's/a/b/g'` | replace text in a stream (`-i.bak` in place with backup) |
| `awk '{print $3}'` | print a whitespace-separated column |
| `awk '{s += $2} END {print s / NR}'` | mean of column 2 |
| `xargs -0 -P 8 -n 1 cmd` | run `cmd` on each input, 8 at a time |
| `jq -c 'select(.split == "val")'` | filter JSON lines |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You want both the output and the tracebacks of `python train.py` in one file, `all.log`. What do you type, and why does `python train.py 2>&1 > all.log` leave the errors on the screen?</summary>

`python train.py > all.log 2>&1` (or `&> all.log` in bash). The shell applies redirections left to right, and `2>&1` copies wherever fd 1 points at that moment: in the wrong order that is still the terminal, and only afterwards is stdout moved to the file (see [Redirection](#redirecting-a-stream-to-a-file)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After running `sort data.txt > data.txt`, what is left in `data.txt`?</summary>

Nothing: the file is empty. The shell truncates `data.txt` to zero bytes before it starts `sort`, so `sort` reads an empty file. Write to a new file and rename it, or use `sort -o data.txt data.txt`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You start `python train.py > train.log`, and `tail -f train.log` shows nothing for several minutes although the job is running. What is the likely cause and the fix?</summary>

Output buffering. When stdout is a file rather than a terminal, Python collects output in a buffer (128 KiB since Python 3.14, sometimes 1 MiB on NFS) and writes it in chunks. Run `python -u train.py`, set `PYTHONUNBUFFERED=1`, or use `print(..., flush=True)`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On this note's `train.log`, what does `awk '{print $3}' train.log | sort | uniq -c` print, and why is the `sort` needed?</summary>

Two lines, `16 train` and `4 val`. `uniq` only merges *adjacent* identical lines; without `sort`, the alternating blocks of train and val lines would each be counted separately.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a pipeline of `grep`, `awk` and `wc` run over a 50 GB log with almost no memory, and which common stage breaks that rule?</summary>

The stages run at the same time and pass lines through a small kernel pipe buffer (64 KiB), so each one holds only a few lines and nothing is written to disk. `sort` is the exception: it must see all of its input before printing anything, so it keeps a large buffer or spills to temporary files (Figure 2).

</details>

## Learn more

- [The Missing Semester of Your CS Education (MIT), "Data Wrangling"](https://missing.csail.mit.edu/2020/data-wrangling/): a lecture of the 2020 edition that does exactly this kind of log analysis with `grep`, `sed`, `awk`, `sort` and `uniq`.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): the chapters "Redirection" (Part 1), "Regular Expressions" and "Text Processing" (both in Part 3).
- `man 7 regex` for the regular-expression syntax, and the GNU awk manual (`info gawk`, or `man awk` for your system's awk) for awk's built-in functions.
- [The jq manual](https://jqlang.org/manual/), with many examples of filters.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** A word count on tiny-shakespeare, repeated 5 to 160 times (5.6 to 178 MB), measured on a server CPU with 4 cores and the file already in the page cache.

(a) What the pipeline prints for the original 1.1 MB text: the command-line histogram.

(b) All three approaches grow linearly with the input; at 178 MB the pipeline takes 14.2 s, the Python <code>collections.Counter</code> script 12.4 s and the single awk program 6.0 s, because awk counts in a hash table and never sorts the 33 million words. Just reading the file (<code>grep -c</code>) takes 0.3 s, so the work, not the disk, sets the pace.

(c) Peak memory of the largest process. The streaming tools stay flat. <code>sort</code> is the one stage that must see all of its input before it prints anything: reading from a pipe it kept about 8 MiB and wrote 329 MB of temporary files, while given the same words as a file it sized its buffer to the file and reached about 3,200 MiB. Both are fine on a big server; on a small machine or a full <code>/tmp</code>, <code>sort -S</code> (buffer size) and <code>-T</code> (temporary directory) set the limits.

</div>
