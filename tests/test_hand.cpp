#include <catch2/catch_test_macros.hpp>

#include "hand.hpp"
#include "rank.hpp"

#include <numeric>

using namespace bs;

// ---------------------------------------------------------------------------
// rank.hpp
// ---------------------------------------------------------------------------

TEST_CASE("rank_for_turn maps turns to ranks cyclically", "[rank]") {
    CHECK(rank_for_turn(0)  == rank::ace);
    CHECK(rank_for_turn(1)  == rank::two);
    CHECK(rank_for_turn(12) == rank::king);
    CHECK(rank_for_turn(13) == rank::ace);   // wraps
    CHECK(rank_for_turn(25) == rank::king);
    CHECK(rank_for_turn(26) == rank::ace);
}

TEST_CASE("distance_until counts turns until rank reappears", "[rank]") {
    CHECK(distance_until(rank::ace,  rank::ace)  == 0);   // same rank
    CHECK(distance_until(rank::ace,  rank::two)  == 1);
    CHECK(distance_until(rank::ace,  rank::king) == 12);
    CHECK(distance_until(rank::king, rank::ace)  == 1);   // wraps
    CHECK(distance_until(rank::two,  rank::ace)  == 12);  // wraps
    CHECK(distance_until(rank::five, rank::three) == 11); // wraps the long way
}

TEST_CASE("next advances rank and wraps king to ace", "[rank]") {
    CHECK(next(rank::ace)   == rank::two);
    CHECK(next(rank::queen) == rank::king);
    CHECK(next(rank::king)  == rank::ace);
}

TEST_CASE("to_string returns expected strings", "[rank]") {
    CHECK(std::string{to_string(rank::ace)}   == "A");
    CHECK(std::string{to_string(rank::two)}   == "2");
    CHECK(std::string{to_string(rank::ten)}   == "10");
    CHECK(std::string{to_string(rank::jack)}  == "J");
    CHECK(std::string{to_string(rank::queen)} == "Q");
    CHECK(std::string{to_string(rank::king)}  == "K");
}

// ---------------------------------------------------------------------------
// rank_counts / hand.hpp
// ---------------------------------------------------------------------------

TEST_CASE("rank_counts default-constructed is all zeros", "[hand]") {
    rank_counts rc;
    CHECK(rc.total() == 0);
    CHECK(rc.empty());
    for (std::uint8_t i = 0; i < num_ranks; ++i)
        CHECK(rc[static_cast<rank>(i)] == 0);
}

TEST_CASE("rank_counts singleton constructor sets one rank", "[hand]") {
    rank_counts rc{rank::king, 3};
    CHECK(rc[rank::king] == 3);
    CHECK(rc[rank::ace]  == 0);
    CHECK(rc.total()     == 3);
}

TEST_CASE("rank_counts add and remove", "[hand]") {
    rank_counts rc;
    rc.add(rank::ace, 4);
    CHECK(rc[rank::ace] == 4);
    CHECK(rc.total()    == 4);

    rc.remove(rank::ace, 1);
    CHECK(rc[rank::ace] == 3);
    CHECK(rc.total()    == 3);

    rc.add(rank::two);   // default n=1
    CHECK(rc[rank::two] == 1);
    CHECK(rc.total()    == 4);
}

TEST_CASE("rank_counts contains checks sub-multiset", "[hand]") {
    rank_counts a;
    a.add(rank::ace, 3);
    a.add(rank::two, 2);

    rank_counts b;
    b.add(rank::ace, 2);

    rank_counts c;
    c.add(rank::ace, 4);  // more aces than a holds

    rank_counts d;
    d.add(rank::three, 1); // rank a doesn't hold at all

    CHECK(a.contains(b));
    CHECK(!b.contains(a));
    CHECK(!a.contains(c));
    CHECK(!a.contains(d));
    CHECK(a.contains(rank_counts{})); // empty is sub-multiset of everything
}

TEST_CASE("rank_counts operator+= / operator-=", "[hand]") {
    rank_counts a;
    a.add(rank::ace, 4);
    a.add(rank::two, 2);

    rank_counts b;
    b.add(rank::ace, 1);
    b.add(rank::king, 3);

    a += b;
    CHECK(a[rank::ace]  == 5);
    CHECK(a[rank::two]  == 2);
    CHECK(a[rank::king] == 3);
    CHECK(a.total()     == 10);

    a -= b;
    CHECK(a[rank::ace]  == 4);
    CHECK(a[rank::king] == 0);
    CHECK(a.total()     == 6);
}

TEST_CASE("rank_counts free operator+ / operator- are non-mutating", "[hand]") {
    rank_counts a;
    a.add(rank::ace, 2);
    rank_counts b;
    b.add(rank::ace, 1);

    auto c = a + b;
    CHECK(c[rank::ace] == 3);
    CHECK(a[rank::ace] == 2);  // unchanged

    auto d = a - b;
    CHECK(d[rank::ace] == 1);
    CHECK(a[rank::ace] == 2);  // unchanged
}

// ---------------------------------------------------------------------------
// starting_deck / deal_hands
// ---------------------------------------------------------------------------

TEST_CASE("starting_deck has 4 of each rank and 52 total", "[hand]") {
    constexpr auto deck = starting_deck();
    CHECK(deck.total() == deck_size);
    for (std::uint8_t i = 0; i < num_ranks; ++i)
        CHECK(deck[static_cast<rank>(i)] == cards_per_rank);
}

TEST_CASE("deal_hands conserves all 52 cards", "[hand]") {
    std::mt19937_64 rng{0xDEADBEEF};

    SECTION("2 players get 26 each") {
        auto hands = deal_hands(2, rng);
        REQUIRE(hands.size() == 2);
        CHECK(hands[0].total() == 26);
        CHECK(hands[1].total() == 26);
    }

    SECTION("4 players get 13 each") {
        auto hands = deal_hands(4, rng);
        REQUIRE(hands.size() == 4);
        for (auto const& h : hands)
            CHECK(h.total() == 13);
    }

    SECTION("3 players: 52 total, first player gets the extra") {
        auto hands = deal_hands(3, rng);
        REQUIRE(hands.size() == 3);
        std::size_t total = 0;
        for (auto const& h : hands) total += h.total();
        CHECK(total == deck_size);
        // 52 = 18 + 17 + 17
        CHECK(hands[0].total() == 18);
        CHECK(hands[1].total() == 17);
        CHECK(hands[2].total() == 17);
    }
}

TEST_CASE("deal_hands produces different distributions across seeds", "[hand]") {
    std::mt19937_64 rng_a{1}, rng_b{2};
    auto ha = deal_hands(2, rng_a);
    auto hb = deal_hands(2, rng_b);
    // Extremely unlikely to be identical — if this ever fails, the RNG is broken
    CHECK(ha[0] != hb[0]);
}
