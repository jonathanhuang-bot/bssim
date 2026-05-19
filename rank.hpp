#pragma once

// rank.hpp
// -----------------------------------------------------------------------------
// Foundational value types for the BS simulator.
//
// Suit is irrelevant to BS: only rank affects declarations, challenges, and
// outcomes. We therefore model "cards" purely as ranks and represent hands,
// piles, and plays as multisets over the 13 ranks. This collapses the state
// space by a factor of four and makes the game-theoretic analysis cleaner.
//
// Design notes:
//   * Rank is a 0..12 index so the BS sequence (A -> 2 -> ... -> K -> A)
//     reduces to modular arithmetic.
//   * cards_per_rank = 4: a standard deck has four copies of each rank.
//   * No separate `card` type: a card *is* a rank in this model.
// -----------------------------------------------------------------------------

#include <array>
#include <cstdint>
#include <format>
#include <string_view>

namespace bs {

inline constexpr std::size_t  num_ranks      = 13;
inline constexpr std::uint8_t cards_per_rank = 4;
inline constexpr std::size_t  deck_size      = num_ranks * cards_per_rank;

enum class rank : std::uint8_t {
    ace = 0, two, three, four, five, six, seven,
    eight, nine, ten, jack, queen, king,
};

// Advance to the next rank in the BS sequence, wrapping King -> Ace.
[[nodiscard]] constexpr rank next(rank r) noexcept {
    return static_cast<rank>((static_cast<std::uint8_t>(r) + 1) % num_ranks);
}

// The rank that must be declared on a given (0-indexed) turn number.
// In the canonical sequence-driven variant, this is just turn % 13.
[[nodiscard]] constexpr rank rank_for_turn(std::size_t turn) noexcept {
    return static_cast<rank>(turn % num_ranks);
}

// Number of turns from `from` until `to` is next declared.
// Returns 0 when from == to (i.e. the current turn). Used by the
// worst-card tactic: among the ranks you hold, the worst one to keep
// is the one with the largest distance_until from the current rank.
[[nodiscard]] constexpr std::uint8_t
distance_until(rank from, rank to) noexcept {
    auto f = static_cast<std::uint8_t>(from);
    auto t = static_cast<std::uint8_t>(to);
    return static_cast<std::uint8_t>((t + num_ranks - f) % num_ranks);
}

[[nodiscard]] constexpr std::string_view to_string(rank r) noexcept {
    constexpr std::array<std::string_view, num_ranks> names{
        "A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K",
    };
    return names[static_cast<std::size_t>(r)];
}

} // namespace bs

template <>
struct std::formatter<bs::rank> : std::formatter<std::string_view> {
    auto format(bs::rank r, auto& ctx) const {
        return std::formatter<std::string_view>::format(bs::to_string(r), ctx);
    }
};