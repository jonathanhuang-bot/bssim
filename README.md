# BS Simulator

A C++ simulation pipeline replicating the game-theoretic analysis of the card game
BS/Cheat from Livesey (2018). Confirms that replicator dynamics converge on a
metagame triangle of three evolutionarily stable strategies in the restricted subgame.

## Results

Running replicator dynamics on the restricted 3-strategy subgame
{saint+believer, comeback_closer+believer, comeback_closer+salty_one} yields a unique
interior ESS regardless of starting population:

| Strategy                  | Equilibrium share |
|---------------------------|-------------------|
| saint+believer            | 0.519             |
| comeback_closer+believer  | 0.100             |
| comeback_closer+salty_one | 0.381             |

`payoffs.json` (pre-computed, 500 games/entry, ~230M total games) and `dynamics.json`
are included so you can skip straight to analysis without re-running the tournament.

## Dependencies

- [Conan 2.x](https://conan.io/) — C++ package manager
- CMake 3.28+
- A C++23/26-capable compiler (MSVC 2022, GCC 14+, or Clang 17+)

## Build

```bash
# 1. Install dependencies via Conan
conan install . --output-folder=build --build=missing

# 2. Configure
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release

# 3. Build
cmake --build . --config Release
```

On Windows with Visual Studio you can also use the generated preset:
```powershell
conan install . --output-folder=build --build=missing
cmake --preset conan-default
cmake --build --preset conan-release
```

Binaries land in `build/Release/` (Linux/Mac) or `build/build/Release/` (Windows).

## Usage

### Watch a single game
```bash
bs_play_one [seed]
# e.g. bs_play_one 42
```

### Run the full tournament (40 profiles, N games per entry)
```bash
bs_tournament <n_games> <output.json>
# e.g. bs_tournament 500 payoffs.json   (~230M games, takes ~30 min)
```

### Run replicator dynamics

Full 40-strategy game:
```bash
bs_evolve payoffs.json 30 2000
```

Restricted subgame (reproduces the paper's triangle ESS):
```bash
bs_evolve --restrict=saint+believer,comeback_closer+believer,comeback_closer+salty_one \
    payoffs.json 30 2000
```

Arguments: `[--restrict=...] [payoffs.json] [n_runs] [max_steps] [seed]`

## Strategy profiles

The tournament crosses 10 bluffing strategies with 4 calling strategies (40 profiles total).

**Bluffers:** saint, dabbler, coin_flipper, mr_pathological, pusher, game_theorist,
comeback_kid, closer, comeback_closer, pathological_closer

**Callers (tournament):** believer, once_in_a_while, two_face, salty_one

**Callers (implemented, not in tournament):** skeptic, nervous_norbert, collector,
accountant, salty_accountant

## Architecture

Header-only C++26 library (`bs` interface target). All game logic lives in headers;
executables are in `apps/`.

| File            | Purpose                                      |
|-----------------|----------------------------------------------|
| `rank.hpp`      | `rank` enum, `rank_for_turn()`, `distance_until()` |
| `hand.hpp`      | `rank_counts` multiset (hand / pile / play)  |
| `move.hpp`      | `play_move`, `challenge_move`, `pass_move`, `move` variant |
| `game_state.hpp`| `game_state`, `make_initial_state()`, phase enum |
| `strategy.hpp`  | `Strategy`/`Bluffer`/`Caller` concepts, `strategy_base`, `composite_strategy`, `player_view` |
| `bluffers.hpp`  | All bluffing strategies                      |
| `callers.hpp`   | All calling strategies                       |
| `engine.hpp`    | `apply()` overloads, `run_game()`            |
| `apps/play_one.cpp`   | Human-readable single-game transcript  |
| `apps/tournament.cpp` | Payoff tensor → `payoffs.json`         |
| `apps/evolve.cpp`     | Replicator dynamics → `dynamics.json`  |
