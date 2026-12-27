# Making the models

These scripts made the two files in [../model/](../model/): the network and the language model. With them you can make both again from open data, train the
network further with your own recordings, or begin with another language. Nothing here needs an account.

## What comes out

Letters wrong per 100, in recordings and sentences that the training has not seen. A letter is a Thai consonant, vowel or mark; spaces do not count.

| | FLEURS, test set, 943 clips | Common Voice 22, test set, 3000 clips |
|---|---:|---:|
| `full`: the network with full precision | 9.4 | 5.3 |
| `full` with the language model | 7.7 | 3.9 |
| `board`: the same with 4-bit weights, as the chip computes it | 10.7 | 6.8 |
| `board` with the language model: this is what lies in `../model/` | 8.3 | 4.7 |

FLEURS has 1021 clips in its test set; those longer than 20 seconds are left out.

## From nothing to a file for the board

You need Linux or macOS, Python 3.12, a C compiler, `curl`, 120 GB of disk, and for the two trainings an NVIDIA GPU.

```bash
cd training
python3 -m venv work/venv && . work/venv/bin/activate
pip install -r requirements.txt

./fetch.sh                                              # 18 GB of open data, into work/
python prep.py fleurs porjai cv22 noise nothing         # sound and labels as the training wants them, 97 GB

python train.py full --epochs 8 --every 1000 --workers 20
python train.py board --chip 4 --init work/runs/full/best.pt \
    --sets porjai:1,cv_train:2,cv_other:1.5,fleurs_train:4,nothing:6 \
    --lr 1e-4 --warm 200 --steps 6000 --seconds 600 --every 1000 --workers 20

python texts.py work/texts/scb.txt work/texts/scb.zip   # sentences for the language model
python texts.py work/texts/wiki.txt work/texts/wiki/20231101.th/*.parquet
python lm.py build work/thai-stt.lm --text train:4 work/texts/scb.txt:1 work/texts/wiki.txt:0.2

./measure.sh board work/thai-stt.lm                     # the table above, and how it copes with noise, echo and silence
python ../tools/pc.py work/runs/board/model.mmrt work/thai-stt.lm ../test/speech/1.wav
```

To try your files on a board, put them in the place of `../model/thai-stt.mmrt` and `../model/thai-stt.lm` and build the app again, see [../README.md](../README.md).

What the steps took:

| Step | Time | Memory | Where |
|---|---|---|---|
| `prep.py fleurs` | 16 s | 1 GB | server with 72 ARM cores |
| `prep.py porjai` | 1 min 41 s | 0.6 GB for each process | the same, `W=32` |
| `prep.py cv22` | 2 min 26 s | 0.6 GB for each process | the same, `W=32` |
| `prep.py noise nothing` | 3 s and 33 s | 3 GB | the same, without its GPU |
| `train.py full`: 27,810 steps, 911 hours of sound an epoch | 1 h 41 min | 11.6 GB on the GPU | the same, one data centre GPU |
| `train.py board`: 6000 steps | 30 min | 10.2 GB on the GPU | the same |
| `texts.py`, both | 33 s | 2.3 GB | Mac with 18 cores |
| `lm.py build` | 2 min | 18 GB | the same |
| `measure.sh` | 2 min | 3 GB | the same, on its GPU |

- The memory on the GPU was measured in the first 150 steps; the last line of a log says it for the whole training. It depends on `--seconds`, the sound in one
  step: with 300 instead of 1000, `full` took 3.7 GB, but we do not know how good the network gets that way. `--gb` sets a limit.
- `--workers` are the processes that prepare the sound. With too few of them the GPU waits.
- A training that was interrupted goes on when you start the same command again.
- On a GPU with other work on it, the training rests in between, so that the others keep their speed.

Your numbers will not be exactly ours, even with the same commands. When we trained, FLEURS had 173 clips more (parts of recordings that are too long, with
labels from another recogniser), and another recogniser chose the pieces for `nothing`: four of five are the same. We tried both choices in trainings of 1200 steps:
the letters wrong differed by at most 0.25 per 100 on the dev sets, and of 100 sounds that neither had heard, 9 (our choice) and 10 (this one) became text.

## With your own recordings

The network goes on from where it is, so you need `full` and `board` from above first: a finished `model.mmrt` cannot learn any more.

Collect recordings of 0.6 to 20 seconds as `.wav`, `.flac` or `.mp3`, each with a text file of the same name: in `one.txt` stands what is said in `one.wav`.
The best ones come from the microphone of your board: build its lab version, and [../tools/lab.py](../tools/lab.py) writes such pairs. Its texts are what the
board has understood: correct them by hand.

```bash
python prep.py own my_voice FOLDER               # recordings to learn from
python prep.py own my_voice_test FOLDER2         # others for the exam; a set called ..._test or ..._dev is never learned from
python prep.py room my_room FOLDER3              # if you like: what the microphone hears while nobody speaks

python train.py full2 --init work/runs/full/best.pt \
    --sets porjai:0.2,cv_train:1,cv_other:0.5,fleurs_train:2,my_voice:20 \
    --exam cv_dev:1000,fleurs_dev:420,my_voice_test:500 \
    --eq 0.3 --room my_room:0.5 --lr 1e-4 --warm 200 --epochs 2

python train.py board2 --chip 4 --init work/runs/full2/best.pt --child work/runs/board/best.pt \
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
| `--chip 4` | computes with the numbers of the chip, weights in 16 levels, and writes `model.mmrt`, 6.2 MB. With `--chip 8` it has 9.9 MB: too much for the 6.3 MB that `../partitions.csv` gives it |
| `--child FILE` | with `--chip`: goes on with a network that is rounded already. Without it, `--init` is rounded first and has to recover from that |
| `--eq 0.3` | 3 of 10 clips get duller or uneven, like a voice from the side or another microphone |
| `--room my_room:0.5` | half of the noises that are mixed in come from your own room |
| `nothing:6`, `my_room:20` in `--sets` | sounds without speech, with an empty label: so the network learns to write nothing. `full` had none of them and wrote something for 26 of 100 sounds and 25 of 100 pieces of music; `board` had them: 17 and 9 |

Sentences of the sets for exams are taken out of everything that the network and the language model learn from, also out of your recordings.

The language model can learn your words, too. Write sentences with them into a file, one per line, and give them a weight when you build it:

```bash
python texts.py work/texts/my_words.txt my_words.txt
python lm.py build work/my_words.lm --text train:4 work/texts/scb.txt:1 work/texts/wiki.txt:0.2 work/texts/my_words.txt:4
```

## Another language

Not tried yet. These parts know Thai:

- `thai_text.py`: how a label is written, and what a label may contain.
- `units.py` learns the 512 word pieces from the prepared labels, `tables.py` writes them into the C code. The number 512 is fixed.
- `fetch.sh` and `prep.py` name the Thai parts of FLEURS (`th_th`) and Common Voice (`th`); both have many other languages.
- For the screen: the font (`../tools/font.py`) and the places where a line may end (`breaks.py`).

## What is what

| File | |
|---|---|
| `fetch.sh`, `prep.py` | get the open data, make sets of it |
| `sets.py`, `thai_text.py` | how a set is stored, how Thai is spelled in it |
| `net.py`, `train.py` | the network, the training |
| `chip.py` | the network in the numbers of the chip, and the `.mmrt` file |
| `test_chip.py` | compares `chip.py` with the engine's C code, bit by bit: run it when you change one of them |
| `texts.py`, `lm.py` | sentences, the language model |
| `hear.py`, `noisy.py`, `silence.py`, `measure.sh` | what a network makes of recordings, of noise and echo, of sounds without speech, and all of it in one go |
| `clips.py` | takes clips out of a set as `.wav` files |
| `units.py`, `tables.py`, `breaks.py` | only for another language: word pieces, their C table, line ends |

The data have licences of their own: [../CREDITS.md](../CREDITS.md).
