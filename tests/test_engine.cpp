#include <catch2/catch_test_macros.hpp>

#include "bluffers.hpp"
#include "callers.hpp"
#include "engine.hpp"
#include "game_state.hpp"
#include "move.hpp"
#include "strategy.hpp"

using namespace bs;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Build a minimal 2-player state with explicit hands; pile is empty, turn 0.
static game_state make_2p(hand h0, hand h1) {
    game_state s;
    s.hands           = {h0, h1};
    s.current_pile    = pile{};
    s.last_play_cards = rank_counts{};
    s.turn_number     = 0;
    s.current_phase   = phase::awaiting_play;
    return s;
}

// Total cards in play (hands + pile). Should always be 52 in a valid game.
static std::size_t cards_in_play(game_state const& s) {
    std::size_t n = s.current_pile.total();
    for (auto const& h : s.hands) n += h.total();
    return n;
}

// Caller stubs — satisfy only the Caller concept, used for last_card_caller tests.
struct never_challenges {
    bool should_challenge(player_view const&, std::mt19937_64&) { return false; }
};
static_assert(Caller<never_challenges>);

struct always_challenges {
    bool should_challenge(player_view const&, std::mt19937_64&) { return true; }
};
static_assert(Caller<always_challenges>);

// ---------------------------------------------------------------------------
// apply(play_move)
// ---------------------------------------------------------------------------

TEST_CASE("apply play_move moves cards and transitions phase", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 2);
    h0.add(rank::king, 1);
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 2);
    apply(s, m);

    CHECK(s.current_phase             == phase::awaiting_challenge_decision);
    CHECK(s.hands[0][rank::ace]       == 0);
    CHECK(s.hands[0][rank::king]      == 1);
    CHECK(s.current_pile[rank::ace]   == 2);
    CHECK(s.last_play_cards[rank::ace] == 2);
    CHECK(s.turn_number               == 0);   // doesn't advance until challenge resolves
}

TEST_CASE("apply play_move in wrong phase throws", "[engine][apply]") {
    auto s = make_2p({}, {});
    s.current_phase = phase::awaiting_challenge_decision;
    CHECK_THROWS_AS(apply(s, play_move{}), std::logic_error);
}

TEST_CASE("apply play_move with cards player doesn't hold throws", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::two, 1);   // player 0 has no aces; turn 0 declares aces
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 1);
    CHECK_THROWS_AS(apply(s, m), std::logic_error);
}

// ---------------------------------------------------------------------------
// apply(challenge_move)
// ---------------------------------------------------------------------------

TEST_CASE("challenge on a bluff: active player eats the pile", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::king, 1);   // has no aces; forced to bluff on turn 0
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::king, 1);  // declared rank = ace, playing king = bluff
    apply(s, m);

    apply(s, challenge_move{});

    CHECK(s.hands[0][rank::king]  == 1);   // king returned from pile
    CHECK(s.current_pile.total()  == 0);
    CHECK(s.last_play_cards.empty());
    CHECK(s.current_phase         == phase::awaiting_play);
    CHECK(s.turn_number           == 1);
    CHECK(!s.winner.has_value());
    CHECK(cards_in_play(s)        == 5);
}

TEST_CASE("challenge on an honest play: challenger eats the pile", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 2);
    h0.add(rank::king, 1);
    h1.add(rank::three, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 2);   // honest
    apply(s, m);

    apply(s, challenge_move{});

    CHECK(s.hands[0].total()     == 1);   // only the king left
    CHECK(s.hands[1].total()     == 6);   // 4 + 2 aces from pile
    CHECK(s.current_pile.total() == 0);
    CHECK(s.current_phase        == phase::awaiting_play);
    CHECK(s.turn_number          == 1);
    CHECK(!s.winner.has_value());
    CHECK(cards_in_play(s)       == 7);
}

TEST_CASE("honest play challenged when hand is empty: active player wins", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 1);   // player 0's only card
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 1);
    apply(s, m);   // player 0 now has 0 cards

    apply(s, challenge_move{});   // play was honest → challenger eats pile

    CHECK(s.current_phase == phase::terminal);
    CHECK(s.winner        == 0u);
    CHECK(s.hands[0].empty());
    CHECK(s.hands[1].total() == 5);
}

TEST_CASE("caught bluff returns pile to bluffer, game continues", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::king, 1);
    h1.add(rank::two, 1);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::king, 1);   // bluff on turn 0 (aces required)
    apply(s, m);

    apply(s, challenge_move{});

    CHECK(s.current_phase != phase::terminal);
    CHECK(!s.winner.has_value());
    CHECK(s.hands[0][rank::king] == 1);   // got the king back
    CHECK(cards_in_play(s) == 2);
}

TEST_CASE("apply challenge_move in wrong phase throws", "[engine][apply]") {
    auto s = make_2p({}, {});
    CHECK_THROWS_AS(apply(s, challenge_move{}), std::logic_error);
}

// ---------------------------------------------------------------------------
// apply(pass_move)
// ---------------------------------------------------------------------------

TEST_CASE("pass_move advances turn and leaves cards in pile", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 2);
    h0.add(rank::king, 1);
    h1.add(rank::three, 3);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 2);
    apply(s, m);

    auto pile_before = s.current_pile.total();
    apply(s, pass_move{});

    CHECK(s.current_pile.total() == pile_before);   // cards stay in pile
    CHECK(s.last_play_cards.empty());
    CHECK(s.current_phase        == phase::awaiting_play);
    CHECK(s.turn_number          == 1);
    CHECK(!s.winner.has_value());
    CHECK(cards_in_play(s)       == 6);  
}

TEST_CASE("pass_move when active player emptied hand: active player wins", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 1);   // player 0's only card
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 1);
    apply(s, m);

    apply(s, pass_move{});

    CHECK(s.current_phase        == phase::terminal);
    CHECK(s.winner               == 0u);
    CHECK(s.hands[0].empty());
    CHECK(s.current_pile.total() == 1);   // played card stays in pile
}

TEST_CASE("apply pass_move in wrong phase throws", "[engine][apply]") {
    auto s = make_2p({}, {});
    CHECK_THROWS_AS(apply(s, pass_move{}), std::logic_error);
}

// ---------------------------------------------------------------------------
// Variant dispatch
// ---------------------------------------------------------------------------

TEST_CASE("apply(move variant) dispatches correctly", "[engine][apply]") {
    hand h0, h1;
    h0.add(rank::ace, 1);
    h1.add(rank::two, 3);
    auto s = make_2p(h0, h1);

    play_move pm;
    pm.cards.add(rank::ace, 1);
    apply(s, move{pm});
    CHECK(s.current_phase == phase::awaiting_challenge_decision);

    apply(s, move{pass_move{}});
    CHECK(s.current_phase == phase::terminal);
    CHECK(s.winner        == 0u);
}

// ---------------------------------------------------------------------------
// Card conservation invariant across a multi-move sequence
// ---------------------------------------------------------------------------

TEST_CASE("cards conserved through play / challenge / pass sequence", "[engine][apply]") {
    std::mt19937_64 rng{0xABCD};
    auto s = make_initial_state(2, rng);
    CHECK(cards_in_play(s) == deck_size);

    // Turn 0: player 0 plays aces
    auto& h0 = s.hands[0];
    play_move m0;
    auto n_aces = h0[rank::ace];
    if (n_aces > 0) m0.cards.add(rank::ace, n_aces);
    else            m0.cards.add(rank::king, 1);   // forced bluff
    apply(s, m0);
    CHECK(cards_in_play(s) == deck_size);

    // Challenger passes
    apply(s, pass_move{});
    CHECK(cards_in_play(s) == deck_size);

    // Turn 1: player 1 plays twos
    auto& h1 = s.hands[1];
    play_move m1;
    auto n_twos = h1[rank::two];
    if (n_twos > 0) m1.cards.add(rank::two, n_twos);
    else            m1.cards.add(rank::three, 1);
    apply(s, m1);
    CHECK(cards_in_play(s) == deck_size);

    // Challenger challenges
    apply(s, challenge_move{});
    CHECK(cards_in_play(s) == deck_size);
}

// ---------------------------------------------------------------------------
// View construction
// ---------------------------------------------------------------------------

TEST_CASE("make_play_view reflects correct state", "[engine][view]") {
    hand h0, h1;
    h0.add(rank::ace, 3);
    h0.add(rank::king, 1);
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);
    s.current_pile.add(rank::five, 2);   // artificial pile

    auto v = make_play_view(s);

    CHECK(v.player_id              == 0);
    CHECK(v.my_hand[rank::ace]     == 3);
    CHECK(v.my_hand[rank::king]    == 1);
    CHECK(v.pile_size              == 2);
    CHECK(v.turn_number            == 0);
    CHECK(v.declared_rank          == rank::ace);
    CHECK(v.last_play_size         == 0);
    REQUIRE(v.opponent_hand_sizes.size() == 1);
    CHECK(v.opponent_hand_sizes[0] == 4);
}

TEST_CASE("make_play_view switches to player 1 on turn 1", "[engine][view]") {
    hand h0, h1;
    h0.add(rank::ace, 2);
    h1.add(rank::two, 3);
    auto s = make_2p(h0, h1);
    s.turn_number = 1;   // player 1's turn, declared rank = two

    auto v = make_play_view(s);
    CHECK(v.player_id   == 1);
    CHECK(v.declared_rank == rank::two);
    REQUIRE(v.opponent_hand_sizes.size() == 1);
    CHECK(v.opponent_hand_sizes[0] == 2);   // player 0's hand size
}

TEST_CASE("make_challenge_view reflects post-play hand sizes", "[engine][view]") {
    hand h0, h1;
    h0.add(rank::ace, 2);
    h0.add(rank::king, 1);
    h1.add(rank::three, 3);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::king, 1);   // bluff: playing king when ace required
    apply(s, m);

    auto v = make_challenge_view(s, s.challenger_2p());

    CHECK(v.player_id              == 1);
    CHECK(v.my_hand[rank::three]   == 3);
    CHECK(v.pile_size              == 1);
    CHECK(v.declared_rank          == rank::ace);
    CHECK(v.last_play_size         == 1);
    REQUIRE(v.opponent_hand_sizes.size() == 1);
    CHECK(v.opponent_hand_sizes[0] == 2);   // player 0 still holds 2 aces
}

TEST_CASE("make_challenge_view shows zero when opponent played their last card", "[engine][view]") {
    hand h0, h1;
    h0.add(rank::ace, 1);   // only card
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 1);
    apply(s, m);   // player 0's hand is now empty

    auto v = make_challenge_view(s, s.challenger_2p());
    REQUIRE(v.opponent_hand_sizes.size() == 1);
    CHECK(v.opponent_hand_sizes[0] == 0);   // last_card_caller will catch this
}

// ---------------------------------------------------------------------------
// last_card_caller
// ---------------------------------------------------------------------------

TEST_CASE("last_card_caller always challenges when opponent hand reaches zero", "[callers]") {
    auto caller = last_card_caller{never_challenges{}};
    std::mt19937_64 rng{0};

    player_view v;
    v.opponent_hand_sizes = {0};
    CHECK(caller.should_challenge(v, rng) == true);
}

TEST_CASE("last_card_caller defers to inner when no opponent is empty", "[callers]") {
    auto caller = last_card_caller{never_challenges{}};
    std::mt19937_64 rng{0};

    player_view v;
    v.opponent_hand_sizes = {5};
    CHECK(caller.should_challenge(v, rng) == false);
}

TEST_CASE("last_card_caller via engine: triggers on last-card play", "[callers][engine]") {
    // Player 0 plays their last card (ace); player 1 uses last_card_caller
    // wrapping a never-challenges inner — should still challenge and win.
    hand h0, h1;
    h0.add(rank::ace, 1);
    h1.add(rank::two, 4);
    auto s = make_2p(h0, h1);

    play_move m;
    m.cards.add(rank::ace, 1);
    apply(s, m);   // player 0 has 0 cards now

    auto v    = make_challenge_view(s, s.challenger_2p());
    auto lcc  = last_card_caller{never_challenges{}};
    std::mt19937_64 rng{0};
    bool call = lcc.should_challenge(v, rng);

    // last_card_caller must challenge; if honest, challenger eats pile and player 0 wins
    CHECK(call == true);
    apply(s, challenge_move{});
    CHECK(s.current_phase == phase::terminal);
    CHECK(s.winner        == 0u);   // play was honest; player 0 wins
}

// ---------------------------------------------------------------------------
// run_game integration
// ---------------------------------------------------------------------------

TEST_CASE("run_game terminates and conserves cards (saint + believer)", "[engine][integration]") {
    // saint: never bluffs voluntarily + believer: never challenges.
    // Each turn at least 1 card leaves the active player's hand permanently
    // (believer never challenges, so played cards stay in the pile). The
    // active player's hand shrinks monotonically → terminates in <= 52 turns.
    auto s0 = composite_strategy{saint(),  parametric_caller{0.0}, std::string{"s0"}};
    auto s1 = composite_strategy{saint(),  parametric_caller{0.0}, std::string{"s1"}};
    std::mt19937_64 rng{12345};

    for (int i = 0; i < 50; ++i) {
        auto state = run_game(s0, s1, rng);
        CHECK(state.is_terminal());
        CHECK(state.winner.has_value());
        CHECK(cards_in_play(state) == deck_size);
    }
}

TEST_CASE("run_game respects turn limit", "[engine][integration]") {
    // Turn limit of 0: loop never executes, initial state returned, no winner.
    auto s0 = composite_strategy{saint(), parametric_caller{0.0}, std::string{"s0"}};
    auto s1 = composite_strategy{saint(), parametric_caller{0.0}, std::string{"s1"}};
    std::mt19937_64 rng{0};

    auto state = run_game(s0, s1, rng, /*turn_limit=*/0);
    CHECK(!state.is_terminal());
    CHECK(!state.winner.has_value());
    CHECK(cards_in_play(state) == deck_size);
}

TEST_CASE("run_game stress: bluff paths conserve cards (mr_pathological + believer)", "[engine][integration]") {
    // mr_pathological always bluffs when possible; believer never challenges.
    // Unchallenged plays permanently remove cards from hand → terminates.
    auto s0 = composite_strategy{mr_pathological(), parametric_caller{0.0}, std::string{"s0"}};
    auto s1 = composite_strategy{mr_pathological(), parametric_caller{0.0}, std::string{"s1"}};
    std::mt19937_64 rng{9999};

    for (int i = 0; i < 100; ++i) {
        auto state = run_game(s0, s1, rng);
        CHECK(state.is_terminal());
        CHECK(cards_in_play(state) == deck_size);
    }
}

TEST_CASE("run_game with composite_strategy cross-product compiles and runs", "[engine][integration]") {
    auto s0 = composite_strategy{coin_flipper(), with_last_card_tactic(two_face()), std::string{"coin+lastcard"}};
    auto s1 = composite_strategy{dabbler(),      parametric_caller{0.3},            std::string{"dabbler+30%"}};
    std::mt19937_64 rng{2024};

    auto state = run_game(s0, s1, rng);
    CHECK(cards_in_play(state) == deck_size);
    CHECK(state.is_terminal());
}
