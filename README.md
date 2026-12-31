# Aegis

Aegis is a chess engine written in C++20. It evaluates positions with its own NNUE network, speaks UCI, and comes with a small Windows board so you can play against it without installing a chess program.

![The Aegis board after 1. e4 e5 2. Nf3 Nc6](docs/board.png)

## How strong is it?

Our yardstick is Stockfish 19, and Stockfish 19 is still ahead. Version 0.6 draws most of the games and loses a few more than it wins:

| Time per move | Games | Wins | Draws | Losses | Elo difference |
|---|---:|---:|---:|---:|---:|
| 40 ms | 200 | 36 | 118 | 46 | −17 ± 29 |
| 100 ms | 120 | 16 | 86 | 18 | −6 ± 33 |

Both margins include zero, so these two matches are too short to measure the gap. The longer ones from 0.5 put it at −21 ± 15 with 200 ms per move, −38 ± 26 with one second and −53 ± 28 at 40 moves in 10 seconds. [docs/matches.md](docs/matches.md) has the conditions, and every game is in [benchmarks](benchmarks).

## Playing

Download the zip from [Releases](https://github.com/hcrdso/Aegis/releases), unpack it and start `aegis-board.exe`. Click a piece, then the square it should go to. The arrow button changes how long Aegis thinks.

To use Aegis in Cute Chess, Arena, Nibbler or another UCI program, add `aegis.exe` as an engine. `aegis.nnue` has to stay in the same folder. Without it the engine still runs, but on a handwritten evaluation that is far weaker.

The release needs a processor with AVX2, so any Ryzen works and so do most Intel processors from 2013 on.

## Building

You need CMake 3.20, a C++20 compiler and [Git LFS](https://git-lfs.com), because the network in `networks/aegis.nnue` has 116 MB. If that file is only a few lines of text after cloning, run `git lfs pull`.

```
cmake -S . -B build -DAEGIS_NATIVE=ON
cmake --build build --config Release
ctest --test-dir build -C Release
```

`tools/build_optimized.sh <folder>` makes the version used in the matches. It compiles with GCC, runs the benchmark, and compiles again with what the profiler saw.

## UCI options

| Option | Default | |
|---|---|---|
| Hash | 32 | table size in MB |
| Threads | 1 | up to 64 |
| MultiPV | 1 | number of lines to show |
| Move Overhead | 20 | milliseconds kept back for a slow interface |
| Ponder | false | think on the opponent's time |
| EvalFile | aegis.nnue | network to load |

`Use NNUE` and `NNUE Mix` switch to the handwritten evaluation or blend it in. They exist for testing. The console also takes `d`, `eval`, `perft <depth>`, `bench` and `selftest`.

## Where things are

`src/board.cpp` has the rules and move generation, `src/search.cpp` the search, `src/nnue.cpp` the network and `src/gui.cpp` the board. `tools` has the trainer, the program that plays the matches and the script that replays every game to check the result.

## Credits

Aegis would not be where it is without [Stockfish](https://github.com/official-stockfish/Stockfish). The search follows Stockfish 19 closely, down to many of its constants, the legal move filter is adapted from its `movegen.cpp`, and the network learned from its evaluation. The weights were trained from scratch and contain none of Stockfish's. [docs/training.md](docs/training.md) explains how.

Training games started partly from positions in the [Lichess Elite Database](https://database.nikonoel.fr/). The pieces are cburnett by Colin M.L. Burnett (GPLv2 or later).

Aegis is made by wiq1v, hcrdso and gagbp. It is free software under the [GPLv3](LICENSE).
