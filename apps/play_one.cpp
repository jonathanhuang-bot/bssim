// apps/play_one.cpp
// Run one game and print a human-readable transcript.
//
// Usage: bs_play_one [seed]   (seed defaults to 42)

#include "bluffers.hpp"
#include "callers.hpp"
#include "engine.hpp"
#include "game_state.hpp"
#include "strategy.hpp"

#include <fmt/core.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

using namespace bs;

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

static std::string format_hand(hand const& h) {
    std::string out;
    for (std::uint8_t i = 0; i < num_ranks; ++i) {
        auto r = static_cast<rank>(i);
        if (h[r] == 0) continue;
        if (!out.empty()) out += ' ';
        out += fmt::format("{}×{}", h[r], to_string(r));
    }
    return out.empty() ? "(empty)" : out;
}

static std::string format_played(rank_counts const& cards) {
    std::string out;
    for (std::uint8_t i = 0; i < num_ranks; ++i) {
        auto r = static_cast<rank>(i);
        if (cards[r] == 0) continue;
        if (!out.empty()) out += ' ';
        out += fmt::format("{}×{}", cards[r], to_string(r));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Game transcript runner (n-player)
// ---------------------------------------------------------------------------

void play_and_print(std::vector<strategy_base*> const& players,
                    std::uint64_t seed,
                    std::size_t turn_limit = 10'000) {
    auto const n = players.size();
    std::mt19937_64 rng{seed};
    game_state state = make_initial_state(n, rng);
    for (auto* p : players) p->reset();

    fmt::print("\n=== BS Simulator ({} players) ===\n", n);
    for (std::size_t i = 0; i < n; ++i)
        fmt::print("  P{}: {}\n", i, players[i]->name());
    fmt::print("  Seed: {}", seed);
    for (std::size_t i = 0; i < n; ++i)
        fmt::print("  |  P{}: {} cards", i, state.hands[i].total());
    fmt::print("\n\n");

    fmt::print("{:>5}  {:>3}  {:<45}  {}\n", "Turn", "Decl", "Play", "Challenge");
    fmt::print("{}\n", std::string(90, '-'));

    while (!state.is_terminal() && state.turn_number < turn_limit) {
        // --- Play phase ---
        auto const ap   = state.active_player();
        auto const decl = state.declared_rank();
        auto const m    = players[ap]->choose_play(make_play_view(state), rng);

        bool const honest  = (m.cards[decl] == m.cards.total());
        auto const n_cards = m.cards.total();
        bool const last    = (state.hands[ap].total() == n_cards);

        std::string play_desc = fmt::format("P{} plays {:>2} [{:<12}] {:<8}{}",
            ap, n_cards, format_played(m.cards),
            honest ? "honest" : "BLUFF",
            last   ? " [LAST]" : "");

        apply(state, m);

        // --- Challenge phase: poll non-active players in turn order ---
        auto const pile_sz = state.current_pile.total();
        std::string challenge_desc;
        bool resolved = false;

        for (std::size_t off = 1; off < n && !resolved; ++off) {
            auto const ch  = (ap + off) % n;
            bool const call = players[ch]->should_challenge(make_challenge_view(state, ch), rng);

            if (!challenge_desc.empty()) challenge_desc += ", ";
            challenge_desc += fmt::format("P{} {}", ch, call ? "CALLS" : "passes");

            if (call) {
                apply(state, challenge_move{ch});
                for (auto* p : players) p->observe_resolution(ap, honest);
                challenge_desc += honest
                    ? fmt::format(" → honest  (P{} eats {} cards)", ch, pile_sz)
                    : fmt::format(" → BLUFF!  (P{} eats {} cards)", ap, pile_sz);
                resolved = true;
            }
        }
        if (!resolved)
            apply(state, pass_move{});

        fmt::print("{:>5}  {:>3}  {:<45}  {}\n",
                   state.turn_number - (state.is_terminal() ? 0 : 1),
                   to_string(decl),
                   play_desc,
                   challenge_desc);
    }

    fmt::print("{}\n", std::string(90, '-'));
    if (state.is_terminal()) {
        fmt::print("\nP{} wins after {} turns!\n", *state.winner, state.turn_number);
        for (std::size_t i = 0; i < n; ++i)
            fmt::print("  P{} final hand: {}\n", i, format_hand(state.hands[i]));
        fmt::print("  Pile:          {}\n\n", format_hand(state.current_pile));
    } else {
        fmt::print("\nTurn limit ({}) reached — no winner.\n\n", turn_limit);
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    std::uint64_t seed = (argc > 1)
        ? std::stoull(argv[1])
        : std::random_device{}();

    auto s0 = composite_strategy{
        coin_flipper(),
        with_last_card_tactic(two_face()),
        std::string{"coin_flipper + last_card(two_face)"}};

    auto s1 = composite_strategy{
        dabbler(),
        with_last_card_tactic(once_in_a_while()),
        std::string{"dabbler + last_card(once_in_a_while)"}};

    auto s2 = composite_strategy{
        saint(),
        believer(),
        std::string{"saint + believer"}};

    auto s3 = composite_strategy{
        mr_pathological(),
        with_last_card_tactic(two_face()),
        std::string{"mr_pathological + last_card(two_face)"}};

    play_and_print({&s0, &s1, &s2, &s3}, seed);
    return 0;
}
