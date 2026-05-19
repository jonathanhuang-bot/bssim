#pragma once

// strategy.hpp
// -----------------------------------------------------------------------------
// The Strategy abstraction.
//
// Two complementary mechanisms, mirroring lecture 13 (concepts for static
// dispatch) and lecture 15 (std::polymorphic for runtime dispatch):
//
//   * `Strategy` concept           — what it means to be a strategy, used
//                                    wherever we know the concrete type at
//                                    compile time (template functions).
//   * `strategy_base` + std::polymorphic<strategy_base> — what we put in
//                                    a tournament's heterogeneous vector,
//                                    where the engine knows nothing about
//                                    concrete strategy types.
//
// Information hiding: a strategy receives a `player_view`, never the full
// `game_state`. The view contains the strategy's own hand and the public
// state (pile size, opponents' hand sizes), but not opponents' hand
// contents — that information is genuinely hidden, as in the real game.
// -----------------------------------------------------------------------------

#include "hand.hpp"
#include "move.hpp"
#include "rank.hpp"

#include <concepts>
#include <cstdint>
#include <memory>      // std::polymorphic (C++26)
#include <string_view>
#include <vector>

namespace bs {

// A read-only snapshot of the public + own-private state.
// Cheap to construct; treated as ephemeral — strategies must not retain it.
struct player_view {
    std::size_t              player_id;
    hand                     my_hand;
    std::vector<std::size_t> opponent_hand_sizes;
    std::size_t              pile_size;
    std::size_t              turn_number;
    rank                     declared_rank;       // the active turn's claim
    std::uint8_t             last_play_size = 0;  // valid in challenge calls
};

// ---------------------------------------------------------------------------
// View helpers (computed from the view, not stored)
// ---------------------------------------------------------------------------

// Player ID of the currently active (playing) player. Works in both
// play and challenge views; derived purely from turn_number.
[[nodiscard]] inline std::size_t
active_player_id(player_view const& v) noexcept {
    return v.turn_number % (v.opponent_hand_sizes.size() + 1);
}

// Index into v.opponent_hand_sizes for the active player.
// Only valid during a challenge view (active_player != v.player_id).
[[nodiscard]] inline std::size_t
active_player_opp_idx(player_view const& v) noexcept {
    auto ap = active_player_id(v);
    return ap < v.player_id ? ap : ap - 1;
}

// What it means to be a strategy. Any type satisfying this concept can be
// used directly (statically) wherever a strategy is needed. For runtime
// polymorphism (e.g. heterogeneous tournaments), wrap it via the
// strategy_base hierarchy below.
template <typename T>
concept Strategy = requires(T t, player_view const& v, std::mt19937_64& rng) {
    { t.choose_play(v, rng) }      -> std::same_as<play_move>;
    { t.should_challenge(v, rng) } -> std::convertible_to<bool>;
    { t.name() }                   -> std::convertible_to<std::string_view>;
};

// Livesey-style factoring: a player's behavior decomposes into a bluffing
// component (what to play) and a calling component (when to challenge).
// Splitting the concepts lets us assemble a strategy from any pair of
// components — the cross product the metagame analysis depends on.
template <typename T>
concept Bluffer = requires(T t, player_view const& v, std::mt19937_64& rng) {
    { t.choose_play(v, rng) } -> std::same_as<play_move>;
};

template <typename T>
concept Caller = requires(T t, player_view const& v, std::mt19937_64& rng) {
    { t.should_challenge(v, rng) } -> std::convertible_to<bool>;
};

// Abstract base for runtime-polymorphic storage and dispatch.
class strategy_base {
public:
    virtual ~strategy_base() = default;

    [[nodiscard]] virtual play_move
    choose_play(player_view const& v, std::mt19937_64& rng) = 0;

    [[nodiscard]] virtual bool
    should_challenge(player_view const& v, std::mt19937_64& rng) = 0;

    [[nodiscard]] virtual std::string_view
    name() const noexcept = 0;

    // Called by the engine at the start of each game so a strategy can
    // clear any per-game memory (card tracking, opponent models, …).
    virtual void reset() {}

    // Called after every challenge resolution so strategies can update
    // opponent models. `active_player_id` is the player who made the play;
    // `was_honest` is true iff all played cards matched the declared rank.
    // Default: no-op. Override to track bluff rates per opponent.
    virtual void observe_resolution(std::size_t /*active_player_id*/, bool /*was_honest*/) {}
};

// strategy_base itself satisfies the Strategy concept — the two mechanisms
// are mutually consistent.
static_assert(Strategy<strategy_base>);

// Fuse a Bluffer and a Caller into a single strategy_base-derived object.
// The two halves are owned by value (move-constructible required) so the
// composite is itself a value type, suitable for std::polymorphic storage.
//
// reset() is forwarded to whichever halves provide it, detected at compile
// time via a requires-expression (lecture 13 idiom).
template <Bluffer B, Caller C>
class composite_strategy : public strategy_base {
public:
    composite_strategy(B bluffer, C caller, std::string name)
        : bluffer_{std::move(bluffer)}
        , caller_ {std::move(caller)}
        , name_   {std::move(name)} {}

    [[nodiscard]] play_move
    choose_play(player_view const& v, std::mt19937_64& rng) override { return bluffer_.choose_play(v, rng); }

    [[nodiscard]] bool
    should_challenge(player_view const& v, std::mt19937_64& rng) override { return caller_.should_challenge(v, rng); }

    [[nodiscard]] std::string_view
    name() const noexcept override { return name_; }

    void reset() override {
        if constexpr (requires { bluffer_.reset(); }) bluffer_.reset();
        if constexpr (requires { caller_.reset();  }) caller_.reset();
    }

    void observe_resolution(std::size_t ap, bool honest) override {
        if constexpr (requires { bluffer_.observe_resolution(ap, honest); })
            bluffer_.observe_resolution(ap, honest);
        if constexpr (requires { caller_.observe_resolution(ap, honest); })
            caller_.observe_resolution(ap, honest);
    }

private:
    B           bluffer_;
    C           caller_;
    std::string name_;
};

// Class template argument deduction guide so callers can write
//   composite_strategy{my_bluffer, my_caller, "name"}
// without spelling out the template parameters.
template <Bluffer B, Caller C>
composite_strategy(B, C, std::string) -> composite_strategy<B, C>;

// Heterogeneous-container-friendly value type.
// std::polymorphic (P3019) provides value-semantics + deep copy; fall back
// to unique_ptr on toolchains that don't ship it yet (MSVC, older GCC/Clang).
#ifdef __cpp_lib_polymorphic
using any_strategy = std::polymorphic<strategy_base>;
#else
using any_strategy = std::unique_ptr<strategy_base>;
#endif

} // namespace bs