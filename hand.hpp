#pragma once

// hand.hpp
// -----------------------------------------------------------------------------
// Multiset-of-ranks value type, used for hands, the face-down pile, and the
// cards committed on a single play. All three are the same shape, a count
// per rank, so we use one underlying type and alias for vocabulary.
//
// Per-rank counts fit in a uint8_t (max 4 in a 52-card deck), and the total
// fits in a uint8_t (max 52), so the whole type is 13 bytes and trivially
// copyable. Pass by value for non-mutating use; the arithmetic operators
// support the natural "move cards from A to B" pattern.
// -----------------------------------------------------------------------------

#include "rank.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <format>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace bs {

class rank_counts {
public:
    constexpr rank_counts() = default;

    // Convenience: a singleton "n of rank r" multiset.
    constexpr rank_counts(rank r, std::uint8_t n) noexcept {
        counts_[index(r)] = n;
    }

    [[nodiscard]] constexpr std::uint8_t operator[](rank r) const noexcept {
        return counts_[index(r)];
    }

    [[nodiscard]] constexpr std::size_t total() const noexcept {
        return std::accumulate(counts_.begin(), counts_.end(), std::size_t{0});
    }

    [[nodiscard]] constexpr bool empty() const noexcept { return total() == 0; }

    constexpr void add(rank r, std::uint8_t n = 1) noexcept {
        counts_[index(r)] += n;
    }

    constexpr void remove(rank r, std::uint8_t n = 1) noexcept {
        counts_[index(r)] -= n;
    }

    constexpr rank_counts& operator+=(rank_counts const& other) noexcept {
        for (std::size_t i = 0; i < num_ranks; ++i)
            counts_[i] = static_cast<std::uint8_t>(counts_[i] + other.counts_[i]);
        return *this;
    }

    constexpr rank_counts& operator-=(rank_counts const& other) noexcept {
        for (std::size_t i = 0; i < num_ranks; ++i)
            counts_[i] = static_cast<std::uint8_t>(counts_[i] - other.counts_[i]);
        return *this;
    }

    // "Is `other` a sub-multiset of *this?"
    // True iff every rank's count in *this is at least the count in `other`.
    // Use this to check whether a proposed play is actually in a player's hand.
    [[nodiscard]] constexpr bool contains(rank_counts const& other) const noexcept {
        for (std::size_t i = 0; i < num_ranks; ++i)
            if (counts_[i] < other.counts_[i]) return false;
        return true;
    }

    // Raw access for iteration and serialization.
    [[nodiscard]] constexpr std::array<std::uint8_t, num_ranks> const&
    data() const noexcept {
        return counts_;
    }

    friend constexpr auto
    operator<=>(rank_counts const&, rank_counts const&) noexcept = default;

private:
    static constexpr std::size_t index(rank r) noexcept {
        return static_cast<std::size_t>(r);
    }

    std::array<std::uint8_t, num_ranks> counts_{};
};

[[nodiscard]] constexpr rank_counts
operator+(rank_counts a, rank_counts const& b) noexcept {
    a += b;
    return a;
}

[[nodiscard]] constexpr rank_counts
operator-(rank_counts a, rank_counts const& b) noexcept {
    a -= b;
    return a;
}

// A hand is just a rank_counts; the alias is for vocabulary in client code.
// A pile (the face-down stack on the table) has the same shape.
using hand = rank_counts;
using pile = rank_counts;

// The initial 52-card deck as a multiset: four of every rank.
[[nodiscard]] consteval rank_counts starting_deck() {
    rank_counts d;
    for (std::uint8_t r = 0; r < num_ranks; ++r)
        d.add(static_cast<rank>(r), cards_per_rank);
    return d;
}

// Deal a freshly shuffled standard deck out, round-robin, to `num_players`.
// When 52 doesn't divide evenly, the first (52 % num_players) players get
// one extra card.
[[nodiscard]] inline std::vector<hand>
deal_hands(std::size_t num_players, std::mt19937_64& rng) {
    std::array<rank, deck_size> deck{};
    std::size_t i = 0;
    for (std::uint8_t r = 0; r < num_ranks; ++r)
        for (std::uint8_t c = 0; c < cards_per_rank; ++c)
            deck[i++] = static_cast<rank>(r);
    std::shuffle(deck.begin(), deck.end(), rng);

    std::vector<hand> hands(num_players);
    for (std::size_t k = 0; k < deck_size; ++k)
        hands[k % num_players].add(deck[k]);
    return hands;
}

} // namespace bs

// Formats a rank_counts as space-separated "N×R" groups (e.g. "3×A 1×K").
// Inherits parse() from std::formatter<std::string> so width/alignment specs
// (e.g. {:<12}) are handled automatically.
template <>
struct std::formatter<bs::rank_counts> : std::formatter<std::string> {
    auto format(bs::rank_counts const& rc, std::format_context& ctx) const {
        std::string s;
        for (std::uint8_t i = 0; i < bs::num_ranks; ++i) {
            auto const r = static_cast<bs::rank>(i);
            if (rc[r] == 0) continue;
            if (!s.empty()) s += ' ';
            s += std::format("{}×{}", static_cast<unsigned>(rc[r]), r);
        }
        if (s.empty()) s = "(empty)";
        return std::formatter<std::string>::format(s, ctx);
    }
};