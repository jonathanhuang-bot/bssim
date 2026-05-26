#pragma once

// callers.hpp
// -----------------------------------------------------------------------------
// Calling strategies.
//
//   parametric_caller { call_prob }
//     believer (0%), once_in_a_while (10%), two_face (50%).
//
//   last_card_caller<Inner>
//     Wraps any Caller. Always challenges when an opponent has just emptied
//     their hand (universal dominant tactic). Otherwise defers to Inner.
//
//   salty_caller
//     Only ever challenges the current leader (player with fewest cards),
//     and does so with a fixed probability ("every so often").
//
//   skeptic_caller
//     Challenges when the hypergeometric probability that all played cards
//     are the declared rank falls below a threshold (default 25%).
//
//   nervous_norbert_caller
//     Challenges to clear the pile when Norbert herself would be forced to
//     lie on her own next active turn (holds 0 of that upcoming rank).
//
//   collector_caller
//     Calls when last_play_size + my_hand[declared_rank] >= 4.
//     If honest, Collector absorbs the pile and gains four-of-a-kind.
//     If a bluff, the cheater eats the pile instead — low-risk opportunity.
//
//   accountant_caller
//     Tracks each opponent's bluff rate with exponential updating:
//     on a caught bluff, double that player's call probability;
//     on an honest play, halve it. Initial rate: 10% per player.
//
//   salty_accountant_caller
//     Like accountant, but adds a large bonus to the call probability when
//     the active player is the current leader (fewest cards).
// -----------------------------------------------------------------------------

#include "strategy.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bs {

// ---------------------------------------------------------------------------
// Helpers (used by several callers)
// ---------------------------------------------------------------------------

// True if the active player is currently the leader (tied-fewest or sole
// fewest cards among all players, including the challenger).
[[nodiscard]] inline bool active_player_is_leader(player_view const& v) noexcept {
    auto const ap_idx    = active_player_opp_idx(v);
    auto const ap_size   = v.opponent_hand_sizes[ap_idx];
    if (ap_size > v.my_hand.total()) return false;
    for (auto s : v.opponent_hand_sizes)
        if (ap_size > s) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Parametric caller and last-card wrapper
// ---------------------------------------------------------------------------

class parametric_caller {
public:
    explicit parametric_caller(double call_prob,
                               std::string_view name = "",
                               std::string_view abbr = "")
        : call_prob_{call_prob}, name_{name}, abbr_{abbr} {
        if (call_prob < 0.0 || call_prob > 1.0)
            throw std::invalid_argument{"call_prob must be in [0, 1]"};
    }

    [[nodiscard]] std::string_view name() const noexcept { return name_; }
    [[nodiscard]] std::string_view abbr() const noexcept { return abbr_; }

    [[nodiscard]] bool should_challenge(player_view const&, std::mt19937_64& rng) {
        return dist_(rng) < call_prob_;
    }

    void reset() {}

private:
    double                                 call_prob_;
    std::string                            name_;
    std::string                            abbr_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Caller<parametric_caller>);

// Wrapper that enforces the universal "call on the opponent's last card"
// tactic, delegating to an inner Caller otherwise.
template <Caller Inner>
class last_card_caller {
public:
    explicit last_card_caller(Inner inner) : inner_{std::move(inner)} {}

    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& rng) {
        bool const an_opponent_is_empty =
            std::any_of(v.opponent_hand_sizes.begin(),
                        v.opponent_hand_sizes.end(),
                        [](std::size_t s) { return s == 0; });
        if (an_opponent_is_empty) return true;
        return inner_.should_challenge(v, rng);
    }

    void reset() {
        if constexpr (requires { inner_.reset(); }) inner_.reset();
    }

    void observe_resolution(std::size_t ap, bool was_honest) {
        if constexpr (requires { inner_.observe_resolution(ap, was_honest); })
            inner_.observe_resolution(ap, was_honest);
    }

private:
    Inner inner_;
};

template <Caller Inner>
last_card_caller(Inner) -> last_card_caller<Inner>;

template <Caller Inner>
[[nodiscard]] auto with_last_card_tactic(Inner inner) {
    return last_card_caller<Inner>{std::move(inner)};
}


[[nodiscard]] inline parametric_caller believer        () { return parametric_caller{0.00, "believer",        "Be"}; }
[[nodiscard]] inline parametric_caller once_in_a_while () { return parametric_caller{0.10, "once_in_a_while", "Ow"}; }
[[nodiscard]] inline parametric_caller two_face        () { return parametric_caller{0.50, "two_face",        "Tf"}; }

// ---------------------------------------------------------------------------
// Extended callers
// ---------------------------------------------------------------------------

// Salty One: only challenges the current leader (fewest cards), and only
// probabilistically ("every so often"). Ignores all other players.
class salty_caller {
public:
    explicit salty_caller(double call_prob = 0.35) : call_prob_{call_prob} {}

    [[nodiscard]] std::string_view name() const noexcept { return "salty_one"; }
    [[nodiscard]] std::string_view abbr() const noexcept { return "S1"; }

    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& rng) {
        if (!active_player_is_leader(v)) return false;
        return dist_(rng) < call_prob_;
    }

    void reset() {}

private:
    double                                 call_prob_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Caller<salty_caller>);

// Skeptic: challenges when P(all played cards are honest) < threshold.
// Uses a hypergeometric model: given the cards the Skeptic holds of the
// declared rank, how likely is it that the opponent holds the rest?
//   P = d*(d-1)*...*(d-n+1) / (R*(R-1)*...*(R-n+1))
// where d = unseen copies of declared rank, R = total unseen cards, n = played.
class skeptic_caller {
public:
    explicit skeptic_caller(double threshold = 0.25) : threshold_{threshold} {}

    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& /*rng*/) {
        auto const n = static_cast<int>(v.last_play_size);
        if (n == 0) return false;

        int const d = static_cast<int>(cards_per_rank)
                    - static_cast<int>(v.my_hand[v.declared_rank]);
        int const R = static_cast<int>(deck_size)
                    - static_cast<int>(v.my_hand.total());

        if (R < n) return true;  // mathematically impossible to be honest

        double p = 1.0;
        for (int k = 0; k < n; ++k) {
            if (d - k <= 0) { p = 0.0; break; }
            p *= static_cast<double>(d - k) / static_cast<double>(R - k);
        }
        return p < threshold_;
    }

    void reset() {}

private:
    double threshold_;
};

static_assert(Caller<skeptic_caller>);

// Nervous Norbert: challenges to clear the pile when Norbert would be forced
// to lie on her own next active turn (holds 0 of the upcoming declared rank).
// Calls with high probability in that situation; never calls otherwise.
class nervous_norbert_caller {
public:
    explicit nervous_norbert_caller(double call_prob = 0.70) : call_prob_{call_prob} {}

    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& rng) {
        auto const n = v.opponent_hand_sizes.size() + 1;  // total players
        // Find the number of turns until Norbert's next active turn.
        std::size_t k = 1;
        while ((v.turn_number + k) % n != v.player_id) ++k;
        rank const norbert_next_rank = rank_for_turn(v.turn_number + k);
        if (v.my_hand[norbert_next_rank] != 0) return false;  // won't need to lie
        return dist_(rng) < call_prob_;
    }

    void reset() {}

private:
    double                                 call_prob_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Caller<nervous_norbert_caller>);

// Collector: challenges when the number of played "declared" cards plus the
// number of declared cards already in Collector's hand reaches cards_per_rank.
// If honest, Collector absorbs the pile and completes four-of-a-kind.
class collector_caller {
public:
    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& /*rng*/) {
        auto const held   = static_cast<int>(v.my_hand[v.declared_rank]);
        auto const played = static_cast<int>(v.last_play_size);
        return held + played >= static_cast<int>(cards_per_rank);
    }

    void reset() {}
};

static_assert(Caller<collector_caller>);

// Accountant: tracks per-player call probability with exponential updating.
// Starts each player at 10%. After a caught bluff: probability × 2 (cap 1).
// After an honest play: probability / 2 (floor 0.01).
class accountant_caller {
public:
    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& rng) {
        auto const ap = active_player_id(v);
        ensure(ap);
        return dist_(rng) < probs_[ap];
    }

    void observe_resolution(std::size_t ap, bool was_honest) {
        ensure(ap);
        if (!was_honest) probs_[ap] = std::min(1.0,  probs_[ap] * 2.0);
        else             probs_[ap] = std::max(0.01, probs_[ap] / 2.0);
    }

    void reset() { probs_.clear(); }

private:
    void ensure(std::size_t i) {
        if (i >= probs_.size()) probs_.resize(i + 1, 0.10);
    }

    std::vector<double>                    probs_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Caller<accountant_caller>);

// Salty Accountant: accountant logic, but adds a large probability boost
// when the active player is the current leader (fewest cards).
class salty_accountant_caller {
public:
    [[nodiscard]] bool should_challenge(player_view const& v, std::mt19937_64& rng) {
        auto const ap    = active_player_id(v);
        ensure(ap);
        double const boost = active_player_is_leader(v) ? 0.40 : 0.0;
        return dist_(rng) < std::min(1.0, probs_[ap] + boost);
    }

    void observe_resolution(std::size_t ap, bool was_honest) {
        ensure(ap);
        if (!was_honest) probs_[ap] = std::min(1.0,  probs_[ap] * 2.0);
        else             probs_[ap] = std::max(0.01, probs_[ap] / 2.0);
    }

    void reset() { probs_.clear(); }

private:
    void ensure(std::size_t i) {
        if (i >= probs_.size()) probs_.resize(i + 1, 0.10);
    }

    std::vector<double>                    probs_;
    std::uniform_real_distribution<double> dist_{0.0, 1.0};
};

static_assert(Caller<salty_accountant_caller>);

// ---------------------------------------------------------------------------
// Named factory functions for extended callers
// ---------------------------------------------------------------------------

[[nodiscard]] inline salty_caller            salty_one()        { return salty_caller{}; }
[[nodiscard]] inline skeptic_caller          skeptic()          { return skeptic_caller{}; }
[[nodiscard]] inline nervous_norbert_caller  nervous_norbert()  { return nervous_norbert_caller{}; }
[[nodiscard]] inline collector_caller        collector()        { return collector_caller{}; }
[[nodiscard]] inline accountant_caller       accountant()       { return accountant_caller{}; }
[[nodiscard]] inline salty_accountant_caller salty_accountant() { return salty_accountant_caller{}; }

} // namespace bs
