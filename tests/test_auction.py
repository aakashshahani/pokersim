"""The auction environment must recover known game theory, that's the real test."""

from __future__ import annotations

from pokersim.envs import LinearBidder, resolve, run_auction
from pokersim.envs.auction import EquilibriumBidder


def test_resolve_prices_are_correct():
    values = [50.0, 80.0, 30.0]
    bids = [40.0, 70.0, 25.0]           # bidder 1 wins with 70
    first = resolve(values, bids, "first")
    second = resolve(values, bids, "second")
    assert first[1] == 80.0 - 70.0      # first-price: pays own bid
    assert second[1] == 80.0 - 40.0     # second-price: pays the 2nd-highest bid (40)
    assert first[0] == 0.0 and first[2] == 0.0  # losers get nothing


def test_second_price_truthful_is_the_best_response():
    # Vickrey: truth-telling is (weakly) dominant. Against the SAME fixed opponents and
    # the same value draws, a player cannot do better by over- or under-bidding.
    opps = [LinearBidder("opp1", 0.7), LinearBidder("opp2", 0.9)]

    def hero_profit(shade):
        return run_auction([LinearBidder("hero", shade), *opps], 8000,
                           mechanism="second", seed=1)["hero"]

    truthful = hero_profit(1.0)
    assert truthful >= hero_profit(1.3) - 1e-6   # overbidding can't beat truth-telling
    assert truthful >= hero_profit(0.6) - 1e-6   # under-bidding can't beat truth-telling


def test_first_price_rewards_shading_not_truth():
    # First-price: bidding your full value nets ~0 (you win but pay everything). Shading
    # below value is what makes money.
    bidders = [LinearBidder("truthful", 1.0),
               LinearBidder("shade60", 0.6),
               EquilibriumBidder("equilibrium")]
    profit = run_auction(bidders, 8000, mechanism="first", seed=2)
    assert profit["shade60"] > profit["truthful"]
    assert profit["equilibrium"] > profit["truthful"]
    assert abs(profit["truthful"]) < 1e-6   # truthful in first-price makes exactly nothing


def test_run_is_reproducible():
    b = [LinearBidder("a", 0.8), LinearBidder("b", 0.6)]
    assert run_auction(b, 500, seed=7) == run_auction(b, 500, seed=7)


def test_adaptive_bidder_learns_to_shade_in_first_price():
    # It starts truthful (0.98, which nets ~0 in a first-price auction) and, with only its
    # own profit as feedback, should learn to shade meaningfully below truthful.
    from pokersim.envs.auction import AdaptiveBidder
    learner = AdaptiveBidder("learner", shade=0.98, step=0.04, window=250)
    field = [learner, LinearBidder("rival1", 0.7), LinearBidder("rival2", 0.6)]
    run_auction(field, 12000, mechanism="first", seed=3)
    assert learner.shade < 0.9   # it discovered shading pays, without any theory told to it


def test_first_price_best_response_is_near_the_equilibrium_shade():
    # Against two rivals playing the equilibrium, the most profitable fixed shade for a
    # third bidder is (n-1)/n = 2/3 of its value; truthful and over-shaded both do worse.
    shades = [0.40, 0.50, 0.60, 2 / 3, 0.75, 0.85, 1.00]
    profit = {}
    for s in shades:
        field = [LinearBidder("me", s), EquilibriumBidder("r1"), EquilibriumBidder("r2")]
        profit[s] = run_auction(field, 20_000, mechanism="first", seed=3)["me"]
    best = max(profit, key=profit.get)
    assert abs(best - 2 / 3) <= 0.09, profit
    assert profit[1.00] < profit[best] and profit[0.40] < profit[best]
