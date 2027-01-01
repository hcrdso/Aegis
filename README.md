# Aegis

Aegis is a chess engine written in C++20. It evaluates positions with its own NNUE network, speaks UCI, and comes with a small Windows board so you can play against it without installing a chess program.

![The Aegis board analysing the position after 1. e4 e5 2. Nf3 Nc6](assets/board.png)

## How strong is it?

Our yardstick is Stockfish 19, and Stockfish 19 is still ahead. Most games between the two end in a draw:

| Time | Games | Wins | Draws | Losses | Elo difference |
|---|---:|---:|---:|---:|---:|
| 100 ms per move | 400 | 44 | 271 | 85 | −36 ± 17 |
| 8 s + 0.08 s per move | 250 | 18 | 200 | 32 | −20 ± 15 |
| 40 moves in 10 s | 200 | 7 | 164 | 29 | −38 ± 17 |

Those are games of 0.6. It hasn't been tested at one second per move yet, where 0.5 was 38 ± 26 behind in 100 games. Against 0.5 itself, 0.6 scored +2 ± 20 in 300 games, so for now the two play equally well.

Both engines had one thread and 32 MB of hash on a Ryzen 7 5700X, and each opening was played twice with colors reversed. The margins are 95% intervals.

## Playing

Download the zip from [Releases](https://github.com/hcrdso/Aegis/releases), unpack it and start `aegis-board.exe`. Click a piece, then the square it should go to.

**Level** goes from 1 to 7, and then to full strength. The lower levels look only a few moves ahead and make mistakes on purpose, so they answer right away. At full strength you choose how long Aegis may think.

**Analysis** (or the A key) stops the game and lets you move both sides. The arrow is the move Aegis would play, and the bar next to the board fills with the color that stands better. Press it again to go on playing from there.

To use Aegis in Cute Chess, Arena, Nibbler or another UCI program, add `aegis.exe` as an engine. `aegis.nnue` has to stay in the same folder. Without it the engine still runs, but on a handwritten evaluation that is far weaker.

The release needs a processor with AVX2, so any Ryzen works and so do most Intel processors from 2013 on.

## Building

You need CMake 3.20, a C++20 compiler and [Git LFS](https://git-lfs.com), because the network in `networks/aegis.nnue` has 116 MB. If that file is only a few lines of text after cloning, run `git lfs pull`.

```
cmake -S . -B build -DAEGIS_NATIVE=ON
cmake --build build --config Release
ctest --test-dir build -C Release
```

The engine in Releases is compiled with GCC and a profile of its own benchmark, which makes it faster than this build. The commands are in [release.yml](.github/workflows/release.yml).

## UCI options

| Option | Default | |
|---|---|---|
| Hash | 32 | table size in MB |
| Threads | 1 | up to 64 |
| MultiPV | 1 | number of lines to show |
| Level | 8 | 1 to 7 play weaker on purpose, 8 is full strength |
| Move Overhead | 20 | milliseconds kept back for a slow interface |
| Ponder | false | think on the opponent's time |
| EvalFile | aegis.nnue | network to load |

`Use NNUE` and `NNUE Mix` switch to the handwritten evaluation or blend it in. They exist for testing. The console also takes `d`, `eval`, `perft <depth>`, `bench` and `selftest`.

## The network

Each side sees where every piece stands relative to its king, which pieces attack or defend each other, and which pawns stand next to each other. That feeds 1,024 units per side, followed by layers of 32, 32 and 1.

It was trained from scratch on 1.8 billion positions from Stockfish 19 playing itself, with Stockfish's evaluation and some of its intermediate values as the target, on a single RTX 3060. The layout of the inputs and layers follows Stockfish too.

## Credits

Aegis would not be where it is without [Stockfish](https://github.com/official-stockfish/Stockfish). The search follows Stockfish 19 closely, down to many of its constants, the legal move filter is adapted from its `movegen.cpp`, and the network learned from its evaluation. The weights contain none of Stockfish's.

The training games started partly from positions in the [Lichess Elite Database](https://database.nikonoel.fr/). The pieces are cburnett by Colin M.L. Burnett (GPLv2 or later).

Aegis is made by wiq1v, hcrdso and gagbp. It is free software under the [GPLv3](LICENSE).
