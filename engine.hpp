#pragma once

// engine.hpp
// -----------------------------------------------------------------------------
// Game engine: view construction, move application, complete-game runner.
//
// Move semantics:
//   apply(play_move)      — legal in awaiting_play only.
//                           Removes played cards from active player's hand,
//                           adds them to the pile, records last_play_cards,
//                           transitions to awaiting_challenge_decision.
//
//   apply(challenge_move) — legal in awaiting_challenge_decision only.
//                           Resolves the challenge: if the play was honest
//                           (all played cards match declared rank), the
//                           challenger eats the pile; if bluff, the active
//                           player eats the pile. Then checks win: active
//                           player wins iff their hand is now empty.
//
//   apply(pass_move)      — legal in awaiting_challenge_decision only.
//                           Cards stay in pile. Checks win: active player
//                           wins iff their hand is now empty.
//
// Win condition:
//   A player wins by emptying their hand as the active player, provided
//   their last play either goes unchallenged (pass) or is honest when
//   challenged. A caught bluff hands the pile back, so the hand refills.
//
// Two run_game overloads are provided: a templated 2-player version and a
// runtime-polymorphic n-player version (see below). The 2-player version uses
// challenger_2p(); the n-player version polls non-active players in turn order.
// -----------------------------------------------------------------------------

#include "game_state.hpp"
#include "move.hpp"
#include "strategy.hpp"

#include <stdexcept>
#include <variant>
#include <vector>

namespace bs {

// ---------------------------------------------------------------------------
// View construction
// ---------------------------------------------------------------------------

// View for the active player when they must choose a play.
// Call only in phase::awaiting_play.
[[nodiscard]] inline player_view
make_play_view(game_state const& s) {
    auto const ap = s.active_player();
    player_view v;
    v.player_id      = ap;
    v.my_hand        = s.hands[ap];
    v.pile_size      = s.current_pile.total();
    v.turn_number    = s.turn_number;
    v.declared_rank  = s.declared_rank();
    v.last_play_size = 0;
    v.opponent_hand_sizes.reserve(s.num_players() - 1);
    for (std::size_t i = 0; i < s.num_players(); ++i)
        if (i != ap)
            v.opponent_hand_sizes.push_back(s.hands[i].total());
    return v;
}

// View for a specific player deciding whether to challenge.
// `challenger` is the player being queried; for 2-player pass challenger_2p().
// Call only in phase::awaiting_challenge_decision.
[[nodiscard]] inline player_view
make_challenge_view(game_state const& s, std::size_t challenger) {
    player_view v;
    v.player_id      = challenger;
    v.my_hand        = s.hands[challenger];
    v.pile_size      = s.current_pile.total();
    v.turn_number    = s.turn_number;
    v.declared_rank  = s.declared_rank();
    v.last_play_size = static_cast<std::uint8_t>(s.last_play_cards.total());
    v.opponent_hand_sizes.reserve(s.num_players() - 1);
    for (std::size_t i = 0; i < s.num_players(); ++i)
        if (i != challenger)
            v.opponent_hand_sizes.push_back(s.hands[i].total());
    return v;
}

// ---------------------------------------------------------------------------
// Move application (mutates state in place)
// ---------------------------------------------------------------------------

inline void apply(game_state& s, play_move const& m) {
    if (s.current_phase != phase::awaiting_play)
        throw std::logic_error{"apply(play_move): wrong phase"};

    auto const ap = s.active_player();

    if (!s.hands[ap].contains(m.cards))
        throw std::logic_error{"apply(play_move): player does not hold the played cards"};

    s.hands[ap]       -= m.cards;
    s.current_pile    += m.cards;
    s.last_play_cards  = m.cards;
    s.current_phase    = phase::awaiting_challenge_decision;
}

inline void apply(game_state& s, challenge_move const& m) {
    if (s.current_phase != phase::awaiting_challenge_decision)
        throw std::logic_error{"apply(challenge_move): wrong phase"};

    auto const ap         = s.active_player();
    auto const challenger = m.challenger_id.value_or(s.challenger_2p());
    auto const declared   = s.declared_rank();

    // Honest iff every played card matches the declared rank.
    bool const honest =
        s.last_play_cards[declared] == s.last_play_cards.total();

    if (honest)
        s.hands[challenger] += s.current_pile;  // wrong call: challenger eats pile
    else
        s.hands[ap]         += s.current_pile;  // caught bluffing: bluffer eats pile

    s.current_pile    = pile{};
    s.last_play_cards = rank_counts{};

    // Active player wins iff hand is empty (pile already transferred above).
    if (s.hands[ap].empty()) {
        s.current_phase = phase::terminal;
        s.winner        = ap;
    } else {
        ++s.turn_number;
        s.current_phase = phase::awaiting_play;
    }
}

inline void apply(game_state& s, pass_move const&) {
    if (s.current_phase != phase::awaiting_challenge_decision)
        throw std::logic_error{"apply(pass_move): wrong phase"};

    auto const ap     = s.active_player();
    s.last_play_cards = rank_counts{};  // cards remain in pile

    if (s.hands[ap].empty()) {
        s.current_phase = phase::terminal;
        s.winner        = ap;
    } else {
        ++s.turn_number;
        s.current_phase = phase::awaiting_play;
    }
}

// Variant dispatch — lets callers work with a recorded move history.
inline void apply(game_state& s, move const& m) {
    std::visit([&s](auto const& mv) { apply(s, mv); }, m);
}

// ---------------------------------------------------------------------------
// Complete-game runner (2-player)
// ---------------------------------------------------------------------------

inline constexpr std::size_t default_turn_limit = 10'000;

// Run one 2-player game to completion. s0 is player 0, s1 is player 1.
// Returns the final state; state.winner is empty only if turn_limit was hit.
template <Strategy S0, Strategy S1>
[[nodiscard]] game_state
run_game(S0& s0, S1& s1, std::mt19937_64& rng,
         std::size_t turn_limit = default_turn_limit) {
    game_state state = make_initial_state(2, rng);
    s0.reset();
    s1.reset();

    while (!state.is_terminal() && state.turn_number < turn_limit) {
        if (state.current_phase == phase::awaiting_play) {
            auto const ap   = state.active_player();
            auto const view = make_play_view(state);
            auto const m    = (ap == 0) ? s0.choose_play(view, rng) : s1.choose_play(view, rng);
            apply(state, m);
        } else {
            auto const ap   = state.active_player();
            auto const ch   = state.challenger_2p();
            auto const view = make_challenge_view(state, ch);
            bool const call = (ch == 0) ? s0.should_challenge(view, rng)
                                        : s1.should_challenge(view, rng);
            bool const was_honest =
                state.last_play_cards[state.declared_rank()] == state.last_play_cards.total();
            apply(state, call ? move{challenge_move{}} : move{pass_move{}});
            if (call) {
                s0.observe_resolution(ap, was_honest);
                s1.observe_resolution(ap, was_honest);
            }
        }
    }
    return state;
}

// ---------------------------------------------------------------------------
// Complete-game runner (n-player)
// ---------------------------------------------------------------------------

// Run one n-player game to completion.
// `players` is a non-owning span ordered by player index; strategies are
// mutated in-place (RNG state, per-game memory).
// Challenge rule: after each play, non-active players are polled in turn
// order (starting from active+1); the first to return true is the challenger
// and the challenge is resolved immediately. If none challenge, the play
// passes unchallenged.
[[nodiscard]] inline game_state
run_game(std::vector<strategy_base*> const& players, std::mt19937_64& rng,
         std::size_t turn_limit = default_turn_limit) {
    auto const n = players.size();
    game_state state = make_initial_state(n, rng);
    for (auto* p : players) p->reset();

    while (!state.is_terminal() && state.turn_number < turn_limit) {
        if (state.current_phase == phase::awaiting_play) {
            auto const ap = state.active_player();
            apply(state, players[ap]->choose_play(make_play_view(state), rng));
        } else {
            auto const ap         = state.active_player();
            bool const was_honest =
                state.last_play_cards[state.declared_rank()] == state.last_play_cards.total();
            bool challenged = false;
            for (std::size_t off = 1; off < n && !challenged; ++off) {
                auto const ch = (ap + off) % n;
                if (players[ch]->should_challenge(make_challenge_view(state, ch), rng)) {
                    apply(state, challenge_move{ch});
                    for (auto* p : players) p->observe_resolution(ap, was_honest);
                    challenged = true;
                }
            }
            if (!challenged)
                apply(state, pass_move{});
        }
    }
    return state;
}

} // namespace bs
