#pragma once

// bluffers.hpp
// -----------------------------------------------------------------------------
// Bluffing strategies.
//
//   parametric_bluffer { lie_prob }
//     saint (0%), dabbler (10%), coin_flipper (50%), mr_pathological (100%).
//
//   pusher_bluffer
//     Always bluffs when holding a singleton non-declared rank (exactly 1 copy
//     of some rank), using that singleton as the lie card. Otherwise plays
//     honestly like the Saint. Never holds onto singletons.
//
//   game_theorist_bluffer
//     Lies only when the EV of lying is positive: P(not called) × 1 card saved
//     exceeds P(called) × pile_size. Uses a pile-size-dependent lie probability
//     that declines linearly to zero as the pile grows.
//
//   comeback_kid_bluffer
//     Lies aggressively (90%) when losing (more cards than best opponent),
//     never lies voluntarily when winning.
//
//   closer_bluffer<Inner>
//     Plays honestly to clear the entire hand when can_finish_honestly() is
//     true, i.e. when every future declared rank this player will face has
//     enough cards in hand to play without lying. Otherwise delegates to Inner.
//
// can_finish_honestly() helper:
//     Simulates the next num_ranks of this player's turns. Returns true iff the
//     player can empty their hand entirely by playing honestly — holding at
//     least one card of each declared rank at each future turn, until empty.
// -----------------------------------------------------------------------------

#include "hand.hpp"
#include "move.hpp"
#include "rank.hpp"
#include "strategy.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace bs {

// Find the rank in `h` (other than `declared`) with the longest wait until
// its next turn. Precondition: `h` contains at least one non-`declared` card.
[[nodiscard]] inline rank
worst_card_to_dump(hand const& h, rank declared) {
    rank best = declared;
    std::uint8_t best_distance = 0;
    bool found = false;

    for (std::uint8_t i = 0; i < num_ranks; ++i) {
        auto r = static_cast<rank>(i);
        if (r == declared) continue;
        if (h[r] == 0)     continue;

        auto d = distance_until(declared, r);
        if (!found || d > best_distance) {
            best          = r;
            best_distance = d;
            found         = true;
        }
    }
    if (!found)
        throw std::logic_error{"worst_card_to_dump: no non-declared cards available"};
    return best;
}

// Build a voluntary lie move: dump up to cards_per_play_max non-declared cards,
// taking from the ranks with the longest wait first (greedy across mixed ranks).
// Precondition: `h` contains at least one non-`declared` card.
[[nodiscard]] inline play_move
voluntary_lie_move(hand const& h, rank declared) {
    // Collect non-declared ranks that we hold, sorted by distance descending.
    struct rd_t { rank r; std::uint8_t dist; };
    std::array<rd_t, num_ranks> buf{};
    std::uint8_t cnt = 0;
    for (std::uint8_t i = 0; i < num_ranks; ++i) {
        auto const r = static_cast<rank>(i);
        if (r == declared || h[r] == 0) continue;
        buf[cnt++] = {r, distance_until(declared, r)};
    }
    std::sort(buf.begin(), buf.begin() + cnt,
              [](rd_t const& a, rd_t const& b) { return a.dist > b.dist; });

    play_move m;
    std::uint8_t quota = cards_per_play_max;
    for (std::uint8_t i = 0; i < cnt && quota > 0; ++i) {
        auto const take = std::min<std::uint8_t>(h[buf[i].r], quota);
        m.cards.add(buf[i].r, take);
        quota -= take;
    }
    return m;
}

// ---------------------------------------------------------------------------
// Original parametric bluffer
// ---------------------------------------------------------------------------

class parametric_bluffer {
public:
    explicit parametric_bluffer(double lie_prob,
                                std::string_view name = "",
                                std::string_view abbr = "")
        : lie_prob_{lie_prob}, name_{name}, abbr_{abbr} {
        if (lie_prob < 0.0 || lie_prob > 1.0)
            throw std::invalid_argument{"lie_prob must be in [0, 1]"};
    }

    [[nodiscard]] std::string_view name() const noexcept { return name_; }
    [[nodiscard]] std::string_view abbr() const noexcept { return abbr_; }

    [[nodiscard]] play_move choose_play(player_view const& v, std::mt19937_64& rng) {
        auto const declared        = v.declared_rank;
        auto const held_declared   = v.my_hand[declared];
        auto const held_total      = static_cast<std::uint8_t>(v.my_hand.total());
        auto const held_non_decl   = static_cast<std::uint8_t>(held_total - held_declared);

        bool const forced = (held_declared == 0);
        bool will_lie;
        if (forced)                     will_lie = true;
        else if (held_non_decl == 0)    will_lie = false;
        else                            will_lie = (dist_(rng) < lie_prob_);

        if (will_lie) {
            // Parametric bluffers play 1 card when lying: they just sneak one
            // wrong card through, they don't use the lie to bulk-clear bad cards.
            play_move m;
            m.cards.add(worst_card_to_dump(v.my_hand, declared), 1);
            return m;
        }
        play_move m;
        m.cards.add(declared, std::min<std::uint8_t>(held_declared, cards_per_play_max));
        return m;
    }

    void reset() {}

private:
    double                                 lie_prob_;
    std::string                            name_;
    std::string                            abbr_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Bluffer<parametric_bluffer>);

[[nodiscard]] inline parametric_bluffer saint           () { return parametric_bluffer{0.00, "saint",           "Sa"}; }
[[nodiscard]] inline parametric_bluffer dabbler         () { return parametric_bluffer{0.10, "dabbler",         "Da"}; }
[[nodiscard]] inline parametric_bluffer coin_flipper    () { return parametric_bluffer{0.50, "coin_flipper",    "Co"}; }
[[nodiscard]] inline parametric_bluffer mr_pathological () { return parametric_bluffer{1.00, "mr_pathological", "Mr"}; }

// ---------------------------------------------------------------------------
// Win-condition helper (lookahead over future honest turns)
// ---------------------------------------------------------------------------

// Returns true iff the player can empty their entire hand by playing honestly
// over their next num_ranks active turns i.e. they hold the right cards for
// each declared rank they will face before their hand empties.
// If they would be forced to lie on any upcoming turn, returns false.
[[nodiscard]] inline bool can_finish_honestly(player_view const& v) noexcept {
    if (v.my_hand.empty()) return false;
    auto const n = v.opponent_hand_sizes.size() + 1;  // total players
    rank_counts remaining = v.my_hand;
    for (std::size_t k = 0; k < num_ranks; ++k) {
        if (remaining.empty()) return true;
        rank const r = rank_for_turn(v.turn_number + k * n);
        if (remaining[r] == 0) return false;  // forced to lie
        auto const play_n = std::min<std::uint8_t>(remaining[r], cards_per_play_max);
        remaining.remove(r, play_n);
    }
    return remaining.empty();
}

// ---------------------------------------------------------------------------
// Extended bluffers
// ---------------------------------------------------------------------------

// Pusher: aggressively dumps singleton ranks.
// Lies whenever holding exactly 1 copy of some non-declared rank, using that
// singleton as the bluff card (choosing the worst one). If no singleton exists
// among non-declared ranks, plays honestly. If forced (no declared cards),
// falls back to the worst-card tactic.
class pusher_bluffer {
public:
    [[nodiscard]] std::string_view name() const noexcept { return "pusher"; }
    [[nodiscard]] std::string_view abbr() const noexcept { return "Pu"; }

    [[nodiscard]] play_move choose_play(player_view const& v, std::mt19937_64& /*rng*/) {
        auto const declared = v.declared_rank;

        // Search for a singleton non-declared rank (worst one first).
        rank best_singleton = declared;
        std::uint8_t best_dist = 0;
        bool found_singleton = false;

        for (std::uint8_t i = 0; i < num_ranks; ++i) {
            auto const r = static_cast<rank>(i);
            if (r == declared) continue;
            if (v.my_hand[r] != 1) continue;  // only singletons
            auto const d = distance_until(declared, r);
            if (!found_singleton || d > best_dist) {
                best_singleton   = r;
                best_dist        = d;
                found_singleton  = true;
            }
        }

        play_move m;
        if (found_singleton) {
            m.cards.add(best_singleton, 1);
        } else {
            auto const n = v.my_hand[declared];
            if (n > 0) {
                m.cards.add(declared, std::min<std::uint8_t>(n, cards_per_play_max));
            } else {
                auto const r = worst_card_to_dump(v.my_hand, declared);
                m.cards.add(r, 1);
            }
        }
        return m;
    }

    void reset() {}
};

static_assert(Bluffer<pusher_bluffer>);

// Game Theorist: lies only when expected value is positive.
// EV(lie) > 0 iff p_call × pile_size < 1.  Uses a lie probability that falls
// linearly from 1.0 at pile_size=0 to 0.0 at pile_size=pile_cap (default 8).
class game_theorist_bluffer {
public:
    explicit game_theorist_bluffer(double pile_cap = 8.0) : pile_cap_{pile_cap} {}

    [[nodiscard]] std::string_view name() const noexcept { return "game_theorist"; }
    [[nodiscard]] std::string_view abbr() const noexcept { return "GT"; }

    [[nodiscard]] play_move choose_play(player_view const& v, std::mt19937_64& rng) {
        auto const declared      = v.declared_rank;
        auto const held_declared = v.my_hand[declared];
        auto const held_total    = static_cast<std::uint8_t>(v.my_hand.total());
        auto const held_non_decl = static_cast<std::uint8_t>(held_total - held_declared);

        bool const forced = (held_declared == 0);
        bool will_lie;
        if (forced)                  will_lie = true;
        else if (held_non_decl == 0) will_lie = false;
        else {
            double const lie_prob = std::max(
                0.0, 1.0 - static_cast<double>(v.pile_size) / pile_cap_);
            will_lie = dist_(rng) < lie_prob;
        }

        if (will_lie) {
            // GT also plays 1 card when lying: the EV model is for a single-card bluff.
            play_move m;
            m.cards.add(worst_card_to_dump(v.my_hand, declared), 1);
            return m;
        }
        play_move m;
        m.cards.add(declared, std::min<std::uint8_t>(held_declared, cards_per_play_max));
        return m;
    }

    void reset() {}

private:
    double                                 pile_cap_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Bluffer<game_theorist_bluffer>);

// Comeback Kid: lies aggressively (90%) when losing (more cards than the
// best-positioned opponent), never lies voluntarily when winning.
class comeback_kid_bluffer {
public:
    [[nodiscard]] std::string_view name() const noexcept { return "comeback_kid"; }
    [[nodiscard]] std::string_view abbr() const noexcept { return "CK"; }

    [[nodiscard]] play_move choose_play(player_view const& v, std::mt19937_64& rng) {
        auto const declared      = v.declared_rank;
        auto const held_declared = v.my_hand[declared];
        auto const held_total    = static_cast<std::uint8_t>(v.my_hand.total());
        auto const held_non_decl = static_cast<std::uint8_t>(held_total - held_declared);

        bool const forced = (held_declared == 0);
        bool will_lie;
        if (forced)                  will_lie = true;
        else if (held_non_decl == 0) will_lie = false;
        else {
            auto const min_opp = *std::min_element(
                v.opponent_hand_sizes.begin(), v.opponent_hand_sizes.end());
            double const lie_prob = (held_total > min_opp) ? 0.90 : 0.00;
            will_lie = dist_(rng) < lie_prob;
        }

        if (will_lie) {
            if (forced) {
                play_move m;
                m.cards.add(worst_card_to_dump(v.my_hand, declared), 1);
                return m;
            }
            return voluntary_lie_move(v.my_hand, declared);
        }
        play_move m;
        m.cards.add(declared, std::min<std::uint8_t>(held_declared, cards_per_play_max));
        return m;
    }

    void reset() {}

private:
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Bluffer<comeback_kid_bluffer>);

// Closer: plays honestly to close out the game when can_finish_honestly() is
// true; otherwise delegates to the wrapped Inner bluffer.
template <Bluffer Inner>
class closer_bluffer {
public:
    explicit closer_bluffer(Inner inner,
                            std::string_view name = "",
                            std::string_view abbr = "")
        : inner_{std::move(inner)}, name_{name}, abbr_{abbr} {}

    [[nodiscard]] std::string_view name() const noexcept { return name_; }
    [[nodiscard]] std::string_view abbr() const noexcept { return abbr_; }

    [[nodiscard]] play_move choose_play(player_view const& v, std::mt19937_64& rng) {
        if (can_finish_honestly(v)) {
            // Play the declared rank honestly this turn (step 1 of the honest
            // sequence). my_hand.total() may include other ranks handled on
            // future turns, so play only the declared-rank cards.
            play_move m;
            m.cards.add(v.declared_rank, std::min<std::uint8_t>(
                v.my_hand[v.declared_rank], cards_per_play_max));
            return m;
        }
        return inner_.choose_play(v, rng);
    }

    void reset() {
        if constexpr (requires { inner_.reset(); }) inner_.reset();
    }

    void observe_resolution(std::size_t ap, bool honest) {
        if constexpr (requires { inner_.observe_resolution(ap, honest); })
            inner_.observe_resolution(ap, honest);
    }

private:
    Inner       inner_;
    std::string name_;
    std::string abbr_;
};

template <Bluffer Inner>
closer_bluffer(Inner, std::string_view, std::string_view) -> closer_bluffer<Inner>;

static_assert(Bluffer<closer_bluffer<game_theorist_bluffer>>);

// ---------------------------------------------------------------------------
// Named factory functions
// ---------------------------------------------------------------------------

[[nodiscard]] inline pusher_bluffer        pusher()              { return pusher_bluffer{}; }
[[nodiscard]] inline game_theorist_bluffer game_theorist()       { return game_theorist_bluffer{}; }
[[nodiscard]] inline comeback_kid_bluffer  comeback_kid()        { return comeback_kid_bluffer{}; }
[[nodiscard]] inline auto                  closer()              { return closer_bluffer{game_theorist(),    "closer",              "Cl"}; }
[[nodiscard]] inline auto                  comeback_closer()     { return closer_bluffer{comeback_kid(),     "comeback_closer",     "CC"}; }
[[nodiscard]] inline auto                  pathological_closer() { return closer_bluffer{mr_pathological(), "pathological_closer", "PC"}; }

} // namespace bs
