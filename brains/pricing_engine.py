"""Entry-side pricing: anchor a brain's raw probability to the market price.

`market_anchored_shrink()` (driven by config.entry_k, called from
BaseBrain.evaluate()) interpolates between the market price and the brain's
raw probability in logit space.

Design history (past tense): entry pricing first used a flat probit shift,
whose direction flipped at a lambda-dependent crossover point and so pushed
real inputs away from 0.5. A proportional logit shrink toward 0.5 fixed that
but manufactured a spurious YES edge on cheap markets even when the brain
agreed with the market. The market-anchored form replaced both: agreement
yields zero edge, and entry_k is a true "trust the brain vs defer to market"
dial. An exit-side Wang Transform edge-decay check was removed later; exits
are price rules only (trading/risk_manager.py).
"""
import math

_EPS = 1e-6  # clamp probabilities away from 0 and 1 before taking log-odds


def _clamp_prob(p: float) -> float:
    return max(_EPS, min(1.0 - _EPS, p))


def market_anchored_shrink(p_true: float, market_price: float, k: float) -> float:
    """Trust-weighted interpolation between the market price and the brain's
    raw probability, in log-odds (logit) space:

        post = sigmoid( logit(market) + k * (logit(p_true) - logit(market)) )

    This is the entry-side mechanism (BaseBrain.evaluate(), config.entry_k).
    The interpolation IS the market blend:

        k = 0.0  -> post = market_price   (defer fully to the market; the
                                           brain is ignored)
        k = 1.0  -> post = p_true         (trust the brain fully)
        k in between -> trust that fraction of the brain's divergence from
                        the market, in logit space.

    Key property: when the brain AGREES with the market (p_true ==
    market_price), post == market_price for every k, so no edge is
    manufactured. The function is monotonic in p_true and always lands
    between market_price and p_true - see test_pricing_engine.py's property
    sweep.

    k is clamped to [0, 1] defensively (config validates it too).
    """
    k = max(0.0, min(1.0, float(k)))
    if k <= 0.0:
        return _clamp_prob(market_price)
    if k >= 1.0:
        return _clamp_prob(p_true)
    p = _clamp_prob(p_true)
    m = _clamp_prob(market_price)
    logit_p = math.log(p / (1.0 - p))
    logit_m = math.log(m / (1.0 - m))
    blended_logit = logit_m + k * (logit_p - logit_m)
    return float(1.0 / (1.0 + math.exp(-blended_logit)))
