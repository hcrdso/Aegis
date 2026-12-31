# Matches

Every match uses one thread and 32 MB of hash per engine, with move overhead at zero, on a Ryzen 7 5700X that plays seven or eight games at once. Openings come from [openings.epd](../benchmarks/v05/openings.epd) and are played twice with colors reversed. They are random positions after eight or nine plies that an early 0.5 build scored within 0.55 pawns of equal.

A game stops early when both engines agree on ten pawns for eight plies, or when the score stays within 0.08 pawns for 16 plies after ply 80. `tools/arena.cpp` plays the games. `tools/verify_arena.py` replays them, checks that every move is legal and counts the score again.

The margins are 95% intervals computed from pairs of games. Stockfish 19 is the official Windows build at full strength.

## Against Stockfish 19

| Version | Time | Games | Wins | Draws | Losses | Elo |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | 40 ms per move | 200 | 36 | 118 | 46 | −17.4 ± 28.8 |
| 0.6 | 100 ms per move | 120 | 16 | 86 | 18 | −5.8 ± 33.2 |
| 0.5 | 40 ms per move | 96 | 15 | 52 | 29 | −51.0 ± 42.4 |
| 0.5 | 200 ms per move | 400 | 45 | 286 | 69 | −20.9 ± 14.7 |
| 0.5 | 1 s per move | 100 | 7 | 75 | 18 | −38.4 ± 26.4 |
| 0.5 | 40 moves in 10 s | 100 | 6 | 73 | 21 | −52.5 ± 28.4 |

The 0.5 match at 200 ms was cut off after 310 games when the computer shut down. The other 90 were played later from different openings.

## Against older versions

| Match | Limit | Games | Wins | Draws | Losses | Elo |
|---|---|---:|---:|---:|---:|---:|
| 0.6 against 0.5 | 40 ms per move | 200 | 45 | 116 | 39 | +10.4 ± 28.1 |
| 0.5 against 0.4 | 200 ms per move | 80 | 76 | 4 | 0 | above +340 |

## Changes that were tested

Changes play against the version without them. The ones that don't win are thrown out, like the second round of tuning below.

| Change | Limit | Games | Elo | Kept |
|---|---|---:|---:|---|
| First tuning of 46 search constants (SPSA) | 20,000 nodes | 1,400 | +31.6 ± 11.5 | yes |
| 13 search rules revised after comparing with Stockfish 19 | 20,000 nodes | 1,400 | +15.1 ± 10.9 | yes |
| Second stage of network training | 30,000 nodes | 1,000 | +15.3 ± 11.2 | yes |
| Limit on long thinks near the time control | 10 moves in 1 s | 700 | +25.9 ± 14.1 | yes |
| Second tuning | 25,000 and 30,000 nodes | 2,000 | +6.6 ± 8.4 | no |

The clock fix came from a real bug. Close to the time control, 0.5 could spend 98% of what was left on one move, and it lost 14 of those 700 games on time. The fixed build lost none.

## Playing one yourself

```bash
g++ -std=c++20 -O2 -march=native -static tools/arena.cpp src/{board,endgame,evaluate,neural_features,nnue}.cpp -o arena.exe
./arena.exe -a name=Aegis path=build/optimized/aegis.exe -b name=SF19 path=stockfish.exe \
    -each movetime=200 option=Hash=32 "option=Move Overhead=0" -book benchmarks/v05/openings.epd \
    -pairs 200 -jobs 6 -seed 2027 -pgn match.pgn -json match.json
python tools/verify_arena.py match.pgn
```

For a clock, replace `movetime=200` with `tc=40/10` (40 moves in 10 seconds) or `tc=60+0.6`.
