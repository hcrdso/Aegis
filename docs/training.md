# The network

Each side sees 24,576 piece-square inputs (32 mirrored king zones, 12 piece types, 64 squares) and 61,296 inputs for relations between pieces: 59,808 for one piece attacking or defending another, and 1,488 for pairs of pawns on the same or neighboring files. They feed 1,024 hidden units per side, which are multiplied in pairs and go through layers of 32, 32 and 1. There are eight sets of those small layers, picked by the number of pieces left. Every input also has eight piece-square values that are added to the result.

The inputs and the layer layout follow Stockfish 19.

## Data

The positions come from Stockfish 19 playing itself. `tools/stockfish19_datagen.patch` adds that mode to its source. Half of the games start from random moves, the other half from positions in the Lichess Elite Database, and the patch saves positions from inside the search tree, because those are what the network has to judge later.

| Batch | Threads | Nodes per move | Sampling interval | Seed | Tree positions |
|---|---:|---:|---:|---:|---:|
| a | 11 | 500 | 24 | 1907 | 68.9 million |
| b | 12 | 160 | 3 | 4021 | 441.7 million |
| c | 10 | 160 | 3 | 9137 | 135.9 million |
| d | 8 | 160 | 3 | 60211 | 115.7 million |
| e | 8 | 160 | 3 | 70321 | 1,072.7 million |

```bash
patch -p1 < stockfish19_datagen.patch
make -C src -j all ARCH=x86-64-bmi2 COMP=mingw
src/stockfish.exe datagen data/b 12 160 3 3600 4021 elite-0.tsv elite-1.tsv
```

The arguments are output prefix, threads, nodes per move, sampling interval, seconds to run, seed and files with starting positions. `aegis-corpus` makes those files from a PGN. The generator is multithreaded, so running it again gives different games.

## Training

The target is Stockfish's static evaluation. While training, `tools/train_deep.py` also asks the Stockfish 19 network for 32 intermediate outputs and one piece-square value per position, and pushes the Aegis network toward them. `tools/teacher.cpp` is the library that answers for Stockfish.

| Stage | Steps | Batch | Learning rate | Error |
|---|---:|---:|---:|---:|
| 1 | 80,000 | 32,768 | 0.0035 | 0.0243 |
| 2 | 60,000 | 32,768 | 0.0016 | 0.0188 |

The error is the root mean square difference in expected score on 150,000 positions the trainer never sees. Rounded to the integers the engine uses, the result of stage 2 has an error of 0.0202. For 0.6 a third stage of 4,200 steps adjusted only the small layers with that rounding in place and brought it down to 0.0197. All of it ran on one RTX 3060.

```bash
trees="data/a-tree.bin data/b-tree.bin data/c-tree.bin data/d-tree.bin data/e-tree.bin"
common="--links aegis-links.dll --teacher teacher.dll --data $trees --validation test/t-search.bin test/t-tree.bin --holdout 150000 --batch 32768"
python tools/train_deep.py $common --steps 80000 --lr 0.0035 --hint 0.4 --sparsity 0.05 \
    --output g1.nnue --metrics g1.json --vectors g1-vec.json --checkpoint g1.pt
python tools/train_deep.py $common --steps 60000 --lr 0.0016 --final 0.003 --hint 0.2 --sparsity 0.008 --resume g1.pt \
    --output g2.nnue --metrics g2.json --vectors g2-vec.json --checkpoint g2.pt
python tools/train_deep.py --links aegis-links.dll --data $trees --validation test/t-tree.bin test/t-search.bin --holdout 150000 \
    --resume g2.pt --refine-head --batch 8192 --capacity 16777216 --refresh 10 --seed 20261229 --lr 0.00065 --steps 4200 \
    --output aegis.nnue --metrics aegis.json --vectors aegis-vec.json --checkpoint aegis.pt
```

CMake builds `aegis-links.dll`. `teacher.dll` is `tools/teacher.cpp` linked with the Stockfish object files, except `main.o`. With GCC 15, Stockfish has to be compiled with `-fno-ipa-cp-clone`.

## What didn't work

A network trained on search results, with a target closer to what the search finds than the static evaluation is, had a lower error on those results than Stockfish's own evaluation. It still lost its games against stage 1. A lower error on paper has been wrong more than once, so networks are chosen by playing.
