# The commands of book 2

"เสียงไทย + ESP32 เล่ม 2" shows commands and what they print. This tag, `book-2`, is the code as it was when they ran (commit 4187bc8), with the two folders
that the book uses and that the project itself does not need:

- `probe/`: the small programs `chNN.py`, one for each chapter that has some. `lab.py` reads the logs, `look.py` looks into the network.
- `data/`: what an ESP32-S3 and an ESP32-P4 reported while the recogniser became faster, 170 logs of measurements. The first line of each is its time.

Run them from the main folder, for example `python3 probe/ch02.py night`. Most need only Python 3; some also need gcc. All 46 commands of the book that use
these folders were run once more on a fresh copy of this tag, on Linux: they print what the book shows.

The newer, faster state of the recogniser is on the branch `main`.
