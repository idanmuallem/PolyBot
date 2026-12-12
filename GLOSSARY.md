# PolyBot

An automated trading bot that prices Polymarket prediction markets and places bets where its own probability disagrees with the market's.

## Language

### Trading mode

**Dry run**:
The trading mode in which the bot places simulated bets against a paper balance and no real orders reach Polymarket.
_Avoid_: Paper mode, test mode, simulation

**Live run**:
The trading mode in which the bot places real orders on Polymarket with real money.
_Avoid_: Prod mode, real mode

### Pricing and sizing

**Executable price**:
The price one share of a side costs right now: the best ask for YES, and one minus the best bid of YES for NO. Entries are judged and bounded on it.
_Avoid_: Market price, last price, mid

**Stake**:
The fixed dollar amount every entry spends, the same for every trade.
_Avoid_: Bet size, Kelly size, position size

**Opportunity swap**:
Selling an open position to fund a new entry whose expected value beats the position's sell value by a set margin.
_Avoid_: Cull, free up capital, portfolio optimization

### Environments

**Production**:
The deployed bot whose trades count; it runs in whichever trading mode its operator sets, so Production is not the same thing as Live run.
_Avoid_: Prod (when you mean Live run), live

**Staging**:
A second deployed copy of the bot that every change reaches before Production; it is always in Dry run, holds no wallet key, and its trade history is thrown away on every deploy.
_Avoid_: Test environment, sandbox

**Environment marker**:
The `DEPLOYMENT_ENV` setting (`staging` or `production`) that tells a running bot whether it is Staging or Production; unset means Production, and a Staging marker refuses to start in Live run.
_Avoid_: Stage, env flag
