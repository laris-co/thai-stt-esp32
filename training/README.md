# Making the models

These scripts made the two files in [../model/](../model/): the network and the language model. With them you can make both again from open data, train the
network further with your own recordings, or begin with another language. Nothing here needs an account.

## What comes out

Letters wrong per 100, in recordings and sentences that the training has not seen. A letter is a Thai consonant, vowel or mark; spaces do not count.

| | FLEURS, test set, 943 clips | Common Voice 22, test set, 3000 clips |
|---|---:|---:|
| `full`: the network with full precision | 9.4 | 5.3 |
| `full` with the language model | 7.7 | 3.9 |
| `quick`: a smaller one that learned from `full`, with 44 % of the computing time | 9.9 | 5.8 |
| `quick` with the language model | 7.9 | 4.3 |
| `board`: `quick` with 8-bit weights, as the chip computes it | 10.2 | 6.3 |
| `board` with the language model: this is what lies in `../model/` | 8.1 | 4.6 |

FLEURS has 1021 clips in its test set; those longer than 20 seconds are left out. `full` was measured on a Mac, the others on a server with an NVIDIA GPU. A rounded network
turns the smallest difference in the sound features into another text now and then, so another computer finds slightly other numbers for `board`. The same goes for the numbers in the log of a training: do not read much into 0.2 more or less.

## From nothing to a file for the board

You need Linux or macOS, Python 3.12, a C compiler, `curl`, 125 GB of disk, and for the three trainings an NVIDIA GPU.

```bash
cd training
python3 -m venv work/venv && . work/venv/bin/activate
pip install -r requirements.txt

./fetch.sh                                              # 18 GB of open data, into work/
python prep.py fleurs porjai cv22 noise nothing         # sound and labels as the training wants them, 97 GB

python train.py full --epochs 8 --every 1000 --workers 20
python faster.py begin quick --init work/runs/full/best.pt
python train.py quick --init work/runs/quick/start.pt --parent work/runs/full/best.pt --alike 1 \
    --lr 3e-4 --warm 200 --steps 30000 --workers 16
python train.py board --chip 8 --init work/runs/quick/best.pt --parent work/runs/full/best.pt \
    --sets porjai:1,cv_train:2,cv_other:1.5,fleurs_train:4,nothing:6 \
    --lr 1e-4 --warm 200 --steps 6000 --seconds 600 --every 1000 --workers 20

python texts.py work/texts/scb.txt work/texts/scb.zip   # sentences for the language model
python texts.py work/texts/wiki.txt work/texts/wiki/20231101.th/*.parquet
python lm.py build work/thai-stt.lm --text train:4 work/texts/scb.txt:1 work/texts/wiki.txt:0.2

./measure.sh board work/thai-stt.lm                     # its rows of the table above, and how it copes with noise, echo and silence
python ../tools/pc.py work/runs/board/model.mmrt work/thai-stt.lm ../test/speech/1.wav
```

To try your files on a board, put them in the place of `../model/thai-stt.mmrt` and `../model/thai-stt.lm` and build the app again, see [../README.md](../README.md).

What the steps took:

| Step | Time | Memory | Where |
|---|---|---|---|
| `prep.py fleurs` | 16 s | 1.3 GB | server with 72 ARM cores |
| `prep.py porjai` | 1 min 41 s | 11 GB | the same, with 32 processes: `W=32 python prep.py porjai` |
| `prep.py cv22` | 2 min 26 s | 1.4 GB | the same, `W=32` |
| `prep.py noise nothing` | 8 s | 5.5 GB | the same, with its GPU |
| `train.py full`: 27,810 steps, 911 hours of sound an epoch | 1 h 41 min | 11.6 GB on the GPU | the same, one data centre GPU |
| `train.py quick`: 30,000 steps | 2 h 14 min | 6.4 GB on the GPU | the same |
| `train.py board`: 6000 steps | 19 min | 4.5 GB on the GPU | the same |
| `texts.py`, both | 33 s | 4.4 GB | the same |
| `lm.py build` | 2 min 50 s | 13 GB | the same; on a Mac 2 min and 18 GB |
| `measure.sh` | 1 min 36 s | 3 GB | the same, with its GPU |

- The memory on the GPU was measured in the first 150 steps; the last line of a log says it for the whole training. It depends on `--seconds`, the sound in one
  step: with 300 instead of 1000, `full` took 3.7 GB, but we do not know how good the network gets that way. `--gb` sets a limit.
- Everything big lands in `work/`. If your large disk is elsewhere, make `work` a link to a folder there before you begin.
- `--workers` are the processes that prepare the sound. With too few of them the GPU waits.
- A training that was interrupted goes on from its last exam (`--every`) when you start the same command again.
- On a GPU with other work on it, the training rests in between, so that the others keep their speed. The log says for how long: `others on the GPU 0%, rested 0 s`.
- `measure.sh` tries the language model with five weights. The board uses `STT_WEIGHT` and `STT_BONUS` in `../components/thai_stt/stt.h`.

Our `quick` came about in a longer way: `faster.py cut` chose in many rounds which layers, knobs and channels go. What was left learned for 9000 steps, then for 30,000 more.
`faster.py begin` makes the same shape in one go. Whether `quick` gets as good that way has not been measured to the end.

Your numbers will not be exactly ours, even with the same commands. When we trained, FLEURS had 173 clips more (parts of recordings that are too long, with
labels from NECTEC's Pathumma), and Genius-Tree's Pruksa chose the pieces for `nothing`: four of five are the same. We tried both choices in trainings of 1200 steps:
the letters wrong differed by at most 0.25 per 100 on the dev sets, but this choice wrote something for a few more noises: 13 instead of 9 of 100 sounds, 6 instead of
5 of 100 pieces of music. The scripts were tidied up after our training. Since then every step has run again from the first line on, but the trainings only for up
to 1200 steps, not to their end.

## With your own recordings

The network goes on from where it is, so you need `quick` and `board` from above first: a finished `model.mmrt` cannot learn any more.

Collect recordings of 0.6 to 20 seconds as `.wav`, `.flac` or `.mp3`, each with a text file of the same name: in `one.txt` stands what is said in `one.wav`.
The best ones come from the microphone of your board: build its lab version, and [../tools/lab.py](../tools/lab.py) writes such pairs. Its texts are what the
board has understood: correct them by hand.

```bash
python prep.py own my_voice FOLDER               # recordings to learn from
python prep.py own my_voice_test FOLDER2         # others for the exam; a set called ..._test or ..._dev is never learned from
python prep.py room my_room FOLDER3              # if you like: what the microphone hears while nobody speaks

python train.py quick2 --init work/runs/quick/best.pt \
    --sets porjai:0.2,cv_train:1,cv_other:0.5,fleurs_train:2,my_voice:20 \
    --exam cv_dev:1000,fleurs_dev:420,my_voice_test:500 \
    --eq 0.3 --room my_room:0.5 --lr 1e-4 --warm 200 --epochs 2

python train.py board2 --chip 8 --init work/runs/quick2/best.pt --child work/runs/board/best.pt \
    --sets porjai:0.2,cv_train:1,cv_other:0.5,fleurs_train:2,nothing:6,my_voice:20,my_room:20 \
    --exam cv_dev:1000,fleurs_dev:420,my_voice_test:500 \
    --eq 0.3 --room my_room:0.5 --lr 1e-4 --warm 200 --steps 2000 --seconds 600
```

The numbers in these two commands show how it is written. They are not measured advice: how much your recordings help depends on them, and `my_voice_test` tells you.

| Switch | What it does |
|---|---|
| `--sets NAME:4` | every clip of this set comes four times in an epoch. The second line of the log says how many hours each set has: give yours a part that counts, and keep the open sets in, so that the network does not forget other people |
| `--exam NAME:500` | 500 clips of this set are examined every `--every` steps. `best.pt` is the best one on the sets with `dev` in their name |
| `--init FILE` | begins with the weights of another training. With `--chip`: the full-precision network, which is also the teacher |
| `--chip 8` | computes with the numbers of the chip, weights of 8 bits, and writes `model.mmrt`. For `quick` it has 6.2 MB. `full` would have 9.9 MB, too much for the 6.3 MB that `../partitions.csv` gives it: that one needs `--chip 4`, weights in 16 levels, 6.2 MB |
| `--parent FILE` | learns from this network, too, not only from the labels |
| `--alike 1` | with `--parent`: what comes out of its blocks counts as well, less and less towards the end |
| `--child FILE` | with `--chip`: goes on with a network that is rounded already. Without it, `--init` is rounded first and has to recover from that |
| `--eq 0.3` | 3 of 10 clips get duller or uneven, like a voice from the side or another microphone |
| `--room my_room:0.5` | half of the noises that are mixed in come from your own room |
| `nothing:6`, `my_room:20` in `--sets` | sounds without speech, with an empty label: so the network learns to write nothing. `full` had none of them and wrote something for 26 of 100 sounds and 25 of 100 pieces of music; `board` had them: 22 and 13 |

Sentences of the sets for exams are taken out of everything that the network and the language model learn from, also out of your recordings.

The language model can learn your words, too. Write sentences with them into a file, one per line, and give them a weight when you build it. Write as people speak:
numbers and times in words, no English letters, no space after every word. `texts.py` leaves out what does not fit; look into its output.

```bash
python texts.py work/texts/my_words.txt my_words.txt
python lm.py build work/my_words.lm --text train:4 work/texts/scb.txt:1 work/texts/wiki.txt:0.2 work/texts/my_words.txt:4
```

## Another language

Not tried yet. These parts know Thai:

- `thai_text.py`: how a label is written, and what a label may contain.
- `units.py` learns the 512 word pieces from the prepared labels, `tables.py` writes them into the C code. The number 512 is fixed.
- `fetch.sh` and `prep.py` name the Thai parts of FLEURS (`th_th`) and Common Voice (`th`); both have many other languages.
- `texts.py` leaves out sentences with Latin, Chinese and some other letters.
- On the board: the font (`../tools/font.py`), the places where a line may end (`breaks.py`), the words on the screen, and the list of grunts that it does not show
  (`nobody()` in `../components/thai_stt/listen.h`).

## What is what

| File | |
|---|---|
| `fetch.sh`, `prep.py` | get the open data, make sets of it |
| `sets.py`, `thai_text.py` | how a set is stored, how Thai is spelled in it |
| `net.py`, `train.py` | the network, the training |
| `chip.py` | the network in the numbers of the chip, and the `.mmrt` file |
| `even.py` | makes the channels of a network equally loud before they are rounded. It computes the same as before, but rounding costs less |
| `bits.py` | which layers get 8 bits and which 4, for a file of a given size: `train.py --chip 4 --bytes 6200000` |
| `faster.py`, `thin.py` | make a network that needs less time on the chips: longer frames sooner, fewer layers, fewer channels |
| `test_chip.py` | compares `chip.py` with the engine's C code, bit by bit: run it when you change one of them |
| `texts.py`, `lm.py` | sentences, the language model |
| `hear.py`, `noisy.py`, `silence.py`, `measure.sh` | what a network makes of recordings, of noise and echo, of sounds without speech, and all of it in one go |
| `clips.py` | takes clips out of a set as `.wav` files |
| `units.py`, `tables.py`, `breaks.py` | only for another language: word pieces, their C table, line ends |

The data have licences of their own: [../CREDITS.md](../CREDITS.md).
