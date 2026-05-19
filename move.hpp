#pragma once

// move.hpp
// -----------------------------------------------------------------------------
// The atomic moves a player can make in BS. We model these as distinct types
// (rather than tagged enums) so that:
//
//   * The strategy interface can have separate, well-typed entry points for
//     "choose your play" and "challenge or pass."
//   * A full game history is a `std::vector<move>` over `std::variant<...>`
//     — the design pattern emphasized in the C++ course (variant + visitor).
//   * Empty types (challenge_move, pass_move) are zero-cost and let visitors
//     dispatch on type without runtime checks.
//
// The *declared* rank of a play is NOT stored here: it is determined by the
// turn number on which the play happens (rank_for_turn(turn)). Only the
// player's actual face-down cards are carried, since those are what gets
// revealed on a challenge.
// -----------------------------------------------------------------------------

#include "hand.hpp"
#include "rank.hpp"

#include <optional>
#include <variant>

namespace bs {

// The active player commits 1..cards_per_play_max cards face-down.
struct play_move {
    rank_counts cards;
};

// The non-active player calls BS on the most recent play.
// `challenger_id` identifies who is challenging. In the 2-player engine the
// field is left empty and the engine derives it via challenger_2p(); in the
// n-player engine the runner fills it in before calling apply().
struct challenge_move {
    std::optional<std::size_t> challenger_id;
};

// The non-active player declines to challenge; play proceeds.
struct pass_move {};

// A full record of in-game decisions. Use std::visit to dispatch.
using move = std::variant<play_move, challenge_move, pass_move>;

// Maximum number of cards in a single play (canonical rule).
inline constexpr std::uint8_t cards_per_play_max = 4;

} // namespace bs