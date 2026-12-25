# Long-only Solana paper trading favors assets with the largest 30-bar dips.
# Calendar washout dip rotation for deterministic long-only Solana paper trading.
"""bars-replay/v1 deterministic paper-trading strategy."""

import json
import math
import sys
from typing import Any, Dict, List, Optional, Tuple


LOOKBACK = 30
TOP_K = 4
TOTAL_WEIGHT = 0.92
MIN_DIP = 0.025
REBALANCE_EVERY = 10
TRADE_THRESHOLD = 0.01
MAX_ASSET_WEIGHT = 0.24
MAX_BUY_WEIGHT = 0.245
MAX_TOTAL_WEIGHT = 0.95
MAX_SLIPPAGE_BPS = 10000


def decimal_scale(scale: int) -> int:
    """Return the integer multiplier for a validated decimal scale."""
    return 10 ** int(scale)


def integer(value: Any, default: int = 0) -> int:
    """Parse protocol integer values without introducing float rounding."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("boolean is not an integer protocol value")
    return int(value)


def weight_units(weight: float, equity: int) -> int:
    """Convert a strategy weight to quote units, truncating toward zero."""
    return int(weight * equity)


def ratio_to_weight(score_count: int) -> float:
    """Compute an equal allocation while keeping cap logic easy to inspect."""
    return TOTAL_WEIGHT / score_count if score_count else 0.0


def parse_hello(message: Dict[str, Any]) -> Dict[str, Any]:
    symbols: List[Dict[str, Any]] = []
    seen = set()
    for entry in message.get("symbols", []):
        symbol = str(entry["symbol"])
        if symbol in seen:
            raise ValueError("duplicate symbol")
        seen.add(symbol)
        price_scale = integer(entry["price_scale"])
        qty_scale = integer(entry["qty_scale"])
        if price_scale < 0 or qty_scale < 0:
            raise ValueError("negative scale")
        symbols.append({
            "symbol": symbol,
            "price_scale": price_scale,
            "qty_scale": qty_scale,
            "closes": [],
            "latest_raw": None,
        })
    capital = message.get("capital", {})
    caps = message.get("caps", {})
    fees = message.get("fees", {})
    quote_scale = integer(capital.get("quote_scale", 0))
    if quote_scale < 0:
        raise ValueError("negative quote scale")
    return {
        "symbols": symbols,
        "by_symbol": {entry["symbol"]: entry for entry in symbols},
        "quote_scale": quote_scale,
        "max_orders": max(0, integer(caps.get("max_orders_per_bar", 0))),
        "max_weight_bps": max(0, integer(caps.get("max_weight_bps", 0))),
        "min_notional": max(0, integer(fees.get("min_notional_quote_units", 0))),
        "warmup_bars": max(0, integer(message.get("warmup_bars", 0))),
        "next_client_number": 1,
    }


def record_bars(state: Dict[str, Any], bars: Any) -> None:
    """Store each close in arrival order as both raw integer and float."""
    if not isinstance(bars, list):
        raise ValueError("bars must be a list")
    for bar in bars:
        if not isinstance(bar, dict):
            raise ValueError("bar must be an object")
        symbol = str(bar["symbol"])
        meta = state["by_symbol"].get(symbol)
        if meta is None:
            continue
        raw = integer(bar["c"])
        if raw <= 0:
            raise ValueError("close must be positive")
        close = raw / decimal_scale(meta["price_scale"])
        meta["closes"].append({"raw": raw, "close": close})
        meta["latest_raw"] = raw


def ready_to_rebalance(state: Dict[str, Any], seq: int) -> bool:
    if seq < state["warmup_bars"]:
        return False
    if seq % REBALANCE_EVERY != 0:
        return False
    needed = LOOKBACK + 1
    return all(len(meta["closes"]) >= needed for meta in state["symbols"])


def dip_scores(state: Dict[str, Any]) -> List[Tuple[float, int, Dict[str, Any]]]:
    ranked: List[Tuple[float, int, Dict[str, Any]]] = []
    for order, meta in enumerate(state["symbols"]):
        closes = meta["closes"]
        if len(closes) < LOOKBACK + 1:
            continue
        latest = closes[-1]["close"]
        earlier = closes[-(LOOKBACK + 1)]["close"]
        score = -math.log(latest / earlier)
        ranked.append((score, order, meta))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked


def target_weights(state: Dict[str, Any]) -> Dict[str, float]:
    weights = {meta["symbol"]: 0.0 for meta in state["symbols"]}
    selected = [item for item in dip_scores(state)[:TOP_K] if item[0] > MIN_DIP]
    if not selected:
        return weights
    each = min(ratio_to_weight(len(selected)), MAX_ASSET_WEIGHT)
    total = each * len(selected)
    if total > MAX_TOTAL_WEIGHT:
        each *= MAX_TOTAL_WEIGHT / total
    for _, _, meta in selected:
        weights[meta["symbol"]] = each
    return weights


def position_map(account: Dict[str, Any]) -> Dict[str, int]:
    positions: Dict[str, int] = {}
    raw_positions = account.get("positions", [])
    if not isinstance(raw_positions, list):
        raise ValueError("positions must be a list")
    for position in raw_positions:
        symbol = str(position["symbol"])
        positions[symbol] = integer(position.get("qty", "0"))
    return positions


def position_value(meta: Dict[str, Any], qty_raw: int, quote_scale: int) -> int:
    close_raw = meta["latest_raw"]
    if qty_raw <= 0 or close_raw is None:
        return 0
    numerator = qty_raw * close_raw * decimal_scale(quote_scale)
    denominator = decimal_scale(meta["qty_scale"] + meta["price_scale"])
    return numerator // denominator


def floor_qty_for_quote(meta: Dict[str, Any], quote_units: int, quote_scale: int) -> int:
    close_raw = meta["latest_raw"]
    if close_raw is None or close_raw <= 0 or quote_units <= 0:
        return 0
    numerator = quote_units * decimal_scale(meta["qty_scale"] + meta["price_scale"])
    denominator = close_raw * decimal_scale(quote_scale)
    return numerator // denominator


def client_id(state: Dict[str, Any]) -> str:
    number = state["next_client_number"]
    state["next_client_number"] = number + 1
    return "washout-" + str(number)


def make_order(side: str, state: Dict[str, Any], meta: Dict[str, Any], amount: int) -> Dict[str, Any]:
    order: Dict[str, Any] = {
        "side": side,
        "client_id": client_id(state),
        "symbol": meta["symbol"],
        "max_slippage_bps": MAX_SLIPPAGE_BPS,
    }
    if side == "buy":
        order["notional_quote_units"] = str(amount)
    else:
        order["qty"] = str(amount)
    return order


def trade_orders(state: Dict[str, Any], account: Dict[str, Any], weights: Dict[str, float]) -> List[Dict[str, Any]]:
    equity = integer(account.get("equity_quote_units", "0"))
    cash = integer(account.get("cash_quote_units", "0"))
    if equity <= 0:
        return []
    quote_scale = state["quote_scale"]
    positions = position_map(account)
    diffs: Dict[str, int] = {}
    held: Dict[str, int] = {}
    for meta in state["symbols"]:
        qty = max(0, positions.get(meta["symbol"], 0))
        held[meta["symbol"]] = qty
        value = position_value(meta, qty, quote_scale)
        target = weight_units(weights.get(meta["symbol"], 0.0), equity)
        diffs[meta["symbol"]] = target - value

    threshold = TRADE_THRESHOLD * equity
    orders: List[Dict[str, Any]] = []
    for meta in state["symbols"]:
        symbol = meta["symbol"]
        diff = diffs[symbol]
        qty = held[symbol]
        if diff >= -threshold or qty <= 0 or meta["latest_raw"] is None:
            continue
        if weights.get(symbol, 0.0) == 0.0:
            sell_qty = qty
        else:
            sell_qty = min(qty, floor_qty_for_quote(meta, -diff, quote_scale))
        notional = position_value(meta, sell_qty, quote_scale)
        if sell_qty > 0 and notional >= state["min_notional"]:
            orders.append(make_order("sell", state, meta, sell_qty))
            if len(orders) >= state["max_orders"]:
                return orders

    remaining_cash = max(0, cash)
    for meta in state["symbols"]:
        symbol = meta["symbol"]
        diff = diffs[symbol]
        if diff <= threshold or meta["latest_raw"] is None:
            continue
        current_value = position_value(meta, held[symbol], quote_scale)
        cap_value = int(MAX_BUY_WEIGHT * equity)
        notional = min(diff, max(0, cap_value - current_value))
        if notional < state["min_notional"] or notional > remaining_cash:
            continue
        orders.append(make_order("buy", state, meta, notional))
        remaining_cash -= notional
        if len(orders) >= state["max_orders"]:
            break
    return orders


def handle_batch(state: Dict[str, Any], message: Dict[str, Any]) -> Dict[str, Any]:
    seq = integer(message.get("seq"))
    record_bars(state, message.get("bars", []))
    orders: List[Dict[str, Any]] = []
    if ready_to_rebalance(state, seq):
        orders = trade_orders(state, message.get("account", {}), target_weights(state))
    return {"type": "reply", "seq": seq, "orders": orders}


def emit(message: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, separators=(",", ":"), ensure_ascii=True) + "\n")
    sys.stdout.flush()


def main() -> int:
    state: Optional[Dict[str, Any]] = None
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                continue
            message_type = message.get("type")
            if message_type == "hello":
                state = parse_hello(message)
            elif message_type == "batch":
                seq = integer(message.get("seq"))
                try:
                    if state is None:
                        raise ValueError("hello required before batch")
                    reply = handle_batch(state, message)
                except Exception:
                    reply = {"type": "reply", "seq": seq, "orders": []}
                emit(reply)
            elif message_type == "done":
                break
        except Exception:
            # Malformed non-batch lines have no defined reply in bars-replay/v1.
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
