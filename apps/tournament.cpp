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
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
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

static std::vector<profile> build_profiles() {
    // 10 bluffers × 4 callers = 40 profiles.
    // Callers: believer, once_in_a_while, two_face, salty_one.
    return {
        // --- Saint ---
        {"saint+believer",                       "Sa.Be", [] { return make_cs(saint(),              believer(),        "saint+believer"); }},
        {"saint+once_in_a_while",                "Sa.Ow", [] { return make_cs(saint(),              once_in_a_while(), "saint+once_in_a_while"); }},
        {"saint+two_face",                       "Sa.Tf", [] { return make_cs(saint(),              two_face(),        "saint+two_face"); }},
        {"saint+salty_one",                      "Sa.S1", [] { return make_cs(saint(),              salty_one(),       "saint+salty_one"); }},
        // --- Dabbler ---
        {"dabbler+believer",                     "Da.Be", [] { return make_cs(dabbler(),            believer(),        "dabbler+believer"); }},
        {"dabbler+once_in_a_while",              "Da.Ow", [] { return make_cs(dabbler(),            once_in_a_while(), "dabbler+once_in_a_while"); }},
        {"dabbler+two_face",                     "Da.Tf", [] { return make_cs(dabbler(),            two_face(),        "dabbler+two_face"); }},
        {"dabbler+salty_one",                    "Da.S1", [] { return make_cs(dabbler(),            salty_one(),       "dabbler+salty_one"); }},
        // --- Coin Flipper ---
        {"coin_flipper+believer",                "Co.Be", [] { return make_cs(coin_flipper(),       believer(),        "coin_flipper+believer"); }},
        {"coin_flipper+once_in_a_while",         "Co.Ow", [] { return make_cs(coin_flipper(),       once_in_a_while(), "coin_flipper+once_in_a_while"); }},
        {"coin_flipper+two_face",                "Co.Tf", [] { return make_cs(coin_flipper(),       two_face(),        "coin_flipper+two_face"); }},
        {"coin_flipper+salty_one",               "Co.S1", [] { return make_cs(coin_flipper(),       salty_one(),       "coin_flipper+salty_one"); }},
        // --- Mr. Pathological ---
        {"mr_pathological+believer",             "Mr.Be", [] { return make_cs(mr_pathological(),   believer(),        "mr_pathological+believer"); }},
        {"mr_pathological+once_in_a_while",      "Mr.Ow", [] { return make_cs(mr_pathological(),   once_in_a_while(), "mr_pathological+once_in_a_while"); }},
        {"mr_pathological+two_face",             "Mr.Tf", [] { return make_cs(mr_pathological(),   two_face(),        "mr_pathological+two_face"); }},
        {"mr_pathological+salty_one",            "Mr.S1", [] { return make_cs(mr_pathological(),   salty_one(),       "mr_pathological+salty_one"); }},
        // --- Pusher ---
        {"pusher+believer",                      "Pu.Be", [] { return make_cs(pusher(),             believer(),        "pusher+believer"); }},
        {"pusher+once_in_a_while",               "Pu.Ow", [] { return make_cs(pusher(),             once_in_a_while(), "pusher+once_in_a_while"); }},
        {"pusher+two_face",                      "Pu.Tf", [] { return make_cs(pusher(),             two_face(),        "pusher+two_face"); }},
        {"pusher+salty_one",                     "Pu.S1", [] { return make_cs(pusher(),             salty_one(),       "pusher+salty_one"); }},
        // --- Game Theorist ---
        {"game_theorist+believer",               "GT.Be", [] { return make_cs(game_theorist(),      believer(),        "game_theorist+believer"); }},
        {"game_theorist+once_in_a_while",        "GT.Ow", [] { return make_cs(game_theorist(),      once_in_a_while(), "game_theorist+once_in_a_while"); }},
        {"game_theorist+two_face",               "GT.Tf", [] { return make_cs(game_theorist(),      two_face(),        "game_theorist+two_face"); }},
        {"game_theorist+salty_one",              "GT.S1", [] { return make_cs(game_theorist(),      salty_one(),       "game_theorist+salty_one"); }},
        // --- Closer ---
        {"closer+believer",                      "Cl.Be", [] { return make_cs(closer(),             believer(),        "closer+believer"); }},
        {"closer+once_in_a_while",               "Cl.Ow", [] { return make_cs(closer(),             once_in_a_while(), "closer+once_in_a_while"); }},
        {"closer+two_face",                      "Cl.Tf", [] { return make_cs(closer(),             two_face(),        "closer+two_face"); }},
        {"closer+salty_one",                     "Cl.S1", [] { return make_cs(closer(),             salty_one(),       "closer+salty_one"); }},
        // --- Comeback Kid ---
        {"comeback_kid+believer",                "CK.Be", [] { return make_cs(comeback_kid(),       believer(),        "comeback_kid+believer"); }},
        {"comeback_kid+once_in_a_while",         "CK.Ow", [] { return make_cs(comeback_kid(),       once_in_a_while(), "comeback_kid+once_in_a_while"); }},
        {"comeback_kid+two_face",                "CK.Tf", [] { return make_cs(comeback_kid(),       two_face(),        "comeback_kid+two_face"); }},
        {"comeback_kid+salty_one",               "CK.S1", [] { return make_cs(comeback_kid(),       salty_one(),       "comeback_kid+salty_one"); }},
        // --- Comeback Closer ---
        {"comeback_closer+believer",             "CC.Be", [] { return make_cs(comeback_closer(),    believer(),        "comeback_closer+believer"); }},
        {"comeback_closer+once_in_a_while",      "CC.Ow", [] { return make_cs(comeback_closer(),    once_in_a_while(), "comeback_closer+once_in_a_while"); }},
        {"comeback_closer+two_face",             "CC.Tf", [] { return make_cs(comeback_closer(),    two_face(),        "comeback_closer+two_face"); }},
        {"comeback_closer+salty_one",            "CC.S1", [] { return make_cs(comeback_closer(),    salty_one(),       "comeback_closer+salty_one"); }},
        // --- Pathological Closer ---
        {"pathological_closer+believer",         "PC.Be", [] { return make_cs(pathological_closer(), believer(),        "pathological_closer+believer"); }},
        {"pathological_closer+once_in_a_while",  "PC.Ow", [] { return make_cs(pathological_closer(), once_in_a_while(), "pathological_closer+once_in_a_while"); }},
        {"pathological_closer+two_face",         "PC.Tf", [] { return make_cs(pathological_closer(), two_face(),        "pathological_closer+two_face"); }},
        {"pathological_closer+salty_one",        "PC.S1", [] { return make_cs(pathological_closer(), salty_one(),       "pathological_closer+salty_one"); }},
    };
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

    std::mt19937_64 rng{seed};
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

    // sym[i][j] = win rate of profile i when all 3 opponents use profile j
    std::vector<std::vector<double>> sym(K, std::vector<double>(K, 0.0));

    // overall[i] accumulates win rates for computing the per-strategy average
    std::vector<double> sum_wr(K, 0.0);
    std::vector<int>    n_entries(K, 0);

    // JSON output accumulator
    json j_entries = json::array();

    int done = 0;
    for (int i = 0; i < K; ++i) {
        fmt::print("  focal {:2}/{}: {:<35} ", i + 1, K, profiles[i].name);
        std::fflush(stdout);
        for (int j = 0; j < K; ++j) {
            for (int k = j; k < K; ++k) {
                for (int l = k; l < K; ++l) {
                    double wr = estimate_win_rate(profiles[i], {j, k, l}, profiles, n_games, rng);

                    if (j == k && k == l) sym[i][j] = wr;
                    sum_wr[i]   += wr;
                    n_entries[i] += 1;
                    ++done;

                    j_entries.push_back({
                        {"focal",    i},
                        {"opps",     {j, k, l}},
                        {"win_rate", wr}
                    });
                }
            }
        }
        fmt::print("avg={:.3f}\n", sum_wr[i] / n_entries[i]);
    }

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
