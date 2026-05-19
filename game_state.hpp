#pragma once

// game_state.hpp
// -----------------------------------------------------------------------------
// Complete game state, with hidden information. The engine has full access;
// strategies see only the player_view defined in strategy.hpp.
//
// State machine:
//
//     awaiting_play
//          | active_player commits a play_move
//          v
//     awaiting_challenge_decision
//          | non-active player(s) decide: challenge or pass
//          v
//     awaiting_play  (turn_number incremented)   OR   terminal (winner set)
//
// Notes on derivation:
//   * `turn_number` is the single source of truth for whose turn it is and
//     what rank must be declared. We do NOT store active_player separately
//     to avoid keeping two fields consistent.
//   * `last_play_cards` is meaningful only in awaiting_challenge_decision;
//     it is cleared (zeroed) at the start of every new play.
//
// Player count:
//   * The state itself is n-player capable (hands is a vector). Engine logic
//     for the canonical 2-player variant is straightforward; n>2 introduces
//     "who can challenge" choices we defer to the engine layer.
// -----------------------------------------------------------------------------

#include "hand.hpp"
#include "rank.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace bs {

enum class phase : std::uint8_t {
    awaiting_play,
    awaiting_challenge_decision,
    terminal,
};

struct game_state {
    std::vector<hand> hands;            // hands[i] = player i's hand
    pile              current_pile;     // face-down pile on the table
    rank_counts       last_play_cards;  // valid in awaiting_challenge_decision

    std::size_t turn_number = 0;
    phase       current_phase = phase::awaiting_play;
    std::optional<std::size_t> winner;  // set iff current_phase == terminal

    [[nodiscard]] std::size_t num_players() const noexcept {
        return hands.size();
    }

    // Whose turn it is to act. In awaiting_play this is the player who must
    // play. In awaiting_challenge_decision this is still the player who just
    // played; the *challenger* is derived separately (see below).
    [[nodiscard]] std::size_t active_player() const noexcept {
        return turn_number % num_players();
    }

    // The rank the active player must declare when they play.
    [[nodiscard]] rank declared_rank() const noexcept {
        return rank_for_turn(turn_number);
    }

    // The (sole) player allowed to challenge in the 2-player variant.
    // For n>2 this concept does not generalize cleanly; the engine will
    // need a richer interface for multi-player challenge windows.
    [[nodiscard]] std::size_t challenger_2p() const noexcept {
        return (active_player() + 1) % num_players();
    }

    [[nodiscard]] bool is_terminal() const noexcept {
        return current_phase == phase::terminal;
    }
};

// Construct a fresh game with `num_players` players using `rng` to shuffle.
// Initial state: each player has a freshly dealt hand, the pile is empty,
// turn 0 belongs to player 0, who must declare Aces.
[[nodiscard]] inline game_state
make_initial_state(std::size_t num_players, std::mt19937_64& rng) {
    game_state s;
    s.hands = deal_hands(num_players, rng);
    s.current_pile = pile{};
    s.last_play_cards = rank_counts{};
    s.turn_number = 0;
    s.current_phase = phase::awaiting_play;
    return s;
}

} // namespace bs