// apps/tournament.cpp
// Cross-product tournament across all strategy profiles in 4-player games.
//
// For each (focal profile i, unordered opponent triple {j,k,l}), runs N games
// with the focal player fixed in seat 0 and the three opponents shuffled into
// seats 1-3 each game. Records the focal player's win rate.
//
// Outputs:
//   stdout       — symmetric matchup table and per-strategy averages
//   payoffs.json — full payoff tensor for use by the replicator dynamics app
//
// Usage: bs_tournament [n_games] [output.json] [seed]
//   n_games   games per (focal, opponents) entry  (default 1000)
//   output    JSON output path                     (default payoffs.json)
//   seed      master RNG seed                      (default random)

#include "bluffers.hpp"
#include "callers.hpp"
#include "engine.hpp"
#include "strategy.hpp"

#include <fmt/core.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <execution>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace bs;
using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Strategy registry
// ---------------------------------------------------------------------------

struct profile {
    std::string name;
    std::string abbr;   // 5-char abbreviation for compact table headers
    std::function<std::unique_ptr<strategy_base>()> make;
};

template <Bluffer B, Caller C>
static std::unique_ptr<strategy_base>
make_cs(B b, C c, std::string name) {
    return std::make_unique<composite_strategy<B,C>>(
        std::move(b), std::move(c), std::move(name));
}

// Derive a profile from a pair of factory callables. Each factory is called
// once to obtain the name/abbr strings, then captured for repeated use.
template <typename BF, typename CF>
static profile make_profile_entry(BF bf, CF cf) {
    auto name = std::string{bf().name()} + "+" + std::string{cf().name()};
    auto abbr = std::string{bf().abbr()} + "." + std::string{cf().abbr()};
    return {name, abbr, [bf, cf, name]() mutable { return make_cs(bf(), cf(), name); }};
}

// Build the 10×4 cross-product of bluffer and caller factories using
// std::tuple + std::apply + fold expressions. Adding a new strategy only
// requires inserting one entry in the appropriate tuple below.
static std::vector<profile> build_profiles() {
    constexpr auto bluffers = std::tuple{
        +saint, +dabbler, +coin_flipper, +mr_pathological,
        +pusher, +game_theorist, +comeback_kid,
        +closer, +comeback_closer, +pathological_closer
    };
    constexpr auto callers = std::tuple{
        +believer, +once_in_a_while, +two_face, +salty_one
    };

    std::vector<profile> result;
    result.reserve(std::tuple_size_v<decltype(bluffers)> *
                   std::tuple_size_v<decltype(callers)>);

    // Outer fold: one iteration per bluffer type.
    // Inner fold: one iteration per caller type, expanding the Cartesian product.
    auto add_row = [&]<typename BF>(BF bf) {
        std::apply([&](auto... cf) {
            (result.push_back(make_profile_entry(bf, cf)), ...);
        }, callers);
    };
    std::apply([&](auto... bf) { (add_row(bf), ...); }, bluffers);

    return result;
}

// ---------------------------------------------------------------------------
// Payoff estimation
// ---------------------------------------------------------------------------

// Run n_games estimating the win rate of the focal strategy against opponents
// opp_idx[0..2]. All four players (including focal) are shuffled into random
// seats each game so no seat has a structural advantage. The focal player is
// tracked by their object identity, not seat index.
static double estimate_win_rate(
    profile const& focal,
    std::array<int, 3> opp_idx,
    std::vector<profile> const& profiles,
    int n_games,
    std::mt19937_64& rng)
{
    auto p0 = focal.make();
    auto p1 = profiles[opp_idx[0]].make();
    auto p2 = profiles[opp_idx[1]].make();
    auto p3 = profiles[opp_idx[2]].make();

    strategy_base* focal_ptr = p0.get();

    // All 4 players are shuffled each game; focal is identified by pointer.
    std::array<strategy_base*, 4> pool{p0.get(), p1.get(), p2.get(), p3.get()};
    std::vector<strategy_base*>   players(4);

    int wins = 0;
    for (int g = 0; g < n_games; ++g) {
        std::shuffle(pool.begin(), pool.end(), rng);
        players[0] = pool[0]; players[1] = pool[1];
        players[2] = pool[2]; players[3] = pool[3];

        auto const state = run_game(players, rng);
        if (state.winner.has_value() && pool[*state.winner] == focal_ptr)
            ++wins;
    }
    return static_cast<double>(wins) / n_games;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    int n_games          = (argc > 1) ? std::stoi(argv[1])   : 1'000;
    std::string out_path = (argc > 2) ? argv[2]              : "payoffs.json";
    std::uint64_t seed   = (argc > 3) ? std::stoull(argv[3]) : std::random_device{}();

    auto profiles = build_profiles();
    int const K = static_cast<int>(profiles.size());

    // Count total entries: K focal choices × C(K+2,3) unordered opponent triples
    int total_entries = 0;
    for (int j = 0; j < K; ++j)
        for (int k = j; k < K; ++k)
            for (int l = k; l < K; ++l)
                ++total_entries;
    total_entries *= K;

    fmt::print("BS Simulator — Tournament\n");
    fmt::print("  {} profiles, {} entries, {} games/entry\n", K, total_entries, n_games);
    fmt::print("  Total games: {}\n", static_cast<long long>(total_entries) * n_games);
    fmt::print("  Seed: {}\n\n", seed);

    // -------------------------------------------------------------------------
    // Build flat work list
    // -------------------------------------------------------------------------
    struct work_item { int i, j, k, l, idx; };
    struct work_result { int i, j, k, l; double win_rate; };

    std::vector<work_item> work;
    work.reserve(total_entries);
    {
        int idx = 0;
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j)
                for (int k = j; k < K; ++k)
                    for (int l = k; l < K; ++l)
                        work.push_back({i, j, k, l, idx++});
    }

    std::vector<work_result> results(work.size());

    // -------------------------------------------------------------------------
    // Parallel simulation — each entry gets its own RNG derived from master seed
    // -------------------------------------------------------------------------
    fmt::print("  Running {} entries in parallel...\n", total_entries);
    std::fflush(stdout);

    std::for_each(std::execution::par_unseq, work.begin(), work.end(),
        [&](work_item const& w) {
            // Derive a unique, reproducible seed per entry.
            std::uint64_t entry_seed = seed
                ^ (static_cast<std::uint64_t>(w.idx) * 6364136223846793005ULL
                   + 1442695040888963407ULL);
            std::mt19937_64 local_rng{entry_seed};

            double wr = estimate_win_rate(
                profiles[w.i], {w.j, w.k, w.l}, profiles, n_games, local_rng);
            results[w.idx] = {w.i, w.j, w.k, w.l, wr};
        });

    // -------------------------------------------------------------------------
    // Sequential post-processing
    // -------------------------------------------------------------------------
    std::vector<std::vector<double>> sym(K, std::vector<double>(K, 0.0));
    std::vector<double> sum_wr(K, 0.0);
    std::vector<int>    n_entries(K, 0);
    json j_entries = json::array();

    for (auto const& r : results) {
        if (r.j == r.k && r.k == r.l) sym[r.i][r.j] = r.win_rate;
        sum_wr[r.i]    += r.win_rate;
        n_entries[r.i] += 1;
        j_entries.push_back({
            {"focal",    r.i},
            {"opps",     {r.j, r.k, r.l}},
            {"win_rate", r.win_rate}
        });
    }

    fmt::print("\n=== Per-strategy average win rates ===\n");
    for (int i = 0; i < K; ++i)
        fmt::print("  {:<35} avg={:.3f}\n", profiles[i].name, sum_wr[i] / n_entries[i]);

    // -------------------------------------------------------------------------
    // Symmetric matchup table  A[i][j,j,j]
    // -------------------------------------------------------------------------
    fmt::print("\n=== Symmetric Matchup Win Rates ===\n");
    fmt::print("(row = focal strategy, col = all three opponents use that strategy)\n\n");

    // header
    fmt::print("{:<26}", "");
    for (int j = 0; j < K; ++j) fmt::print(" {:>5}", profiles[j].abbr);
    fmt::print("\n{}\n", std::string(26 + 6 * K, '-'));

    for (int i = 0; i < K; ++i) {
        fmt::print("{:<26}", profiles[i].name.substr(0, 26));
        for (int j = 0; j < K; ++j) fmt::print(" {:>5.3f}", sym[i][j]);
        fmt::print("\n");
    }

    // -------------------------------------------------------------------------
    // Overall average win rates
    // -------------------------------------------------------------------------
    fmt::print("\n=== Overall Average Win Rate (across all opponent triples) ===\n");
    for (int i = 0; i < K; ++i)
        fmt::print("  {:<35} {:.4f}\n", profiles[i].name, sum_wr[i] / n_entries[i]);

    // -------------------------------------------------------------------------
    // Write JSON payoff tensor
    // -------------------------------------------------------------------------
    json j_out;
    j_out["seed"]              = seed;
    j_out["n_games_per_entry"] = n_games;
    j_out["n_profiles"]        = K;
    j_out["profiles"]          = json::array();
    for (auto const& p : profiles) {
        j_out["profiles"].push_back({{"name", p.name}, {"abbr", p.abbr}});
    }
    j_out["entries"] = j_entries;

    std::ofstream f(out_path);
    f << j_out.dump(2);
    fmt::print("\nPayoff tensor written to {}\n", out_path);
    return 0;
}
