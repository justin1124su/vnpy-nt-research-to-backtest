use std::collections::{BTreeMap, VecDeque};

use nautilus_model::{
    enums::OrderSide,
    types::{Price, Quantity},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn precision(increment: f64) -> PyResult<u8> {
    let precision = format!("{increment:.12}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .split_once('.')
        .map_or(0, |(_, fractional)| fractional.len() as u8);
    if precision > 9 {
        return Err(PyValueError::new_err(
            "tick or lot precision exceeds Nautilus maximum of 9",
        ));
    }
    Ok(precision)
}

fn quantized_price(value: f64, tick: f64) -> PyResult<f64> {
    if !value.is_finite() || !tick.is_finite() {
        return Err(PyValueError::new_err("price and tick must be finite"));
    }
    if tick <= 0.0 {
        return Ok(value);
    }
    let rounded = (value / tick).round() * tick;
    Ok(Price::new(rounded, precision(tick)?).as_f64())
}

fn quantized_quantity(value: f64, lot: f64) -> PyResult<f64> {
    if !value.is_finite() || value < 0.0 || !lot.is_finite() {
        return Err(PyValueError::new_err(
            "quantity must be non-negative and lot must be finite",
        ));
    }
    if lot <= 0.0 {
        return Ok(value);
    }
    let rounded = (value / lot).round() * lot;
    Ok(Quantity::new(rounded, precision(lot)?).as_f64())
}

fn order_side(side: &str) -> PyResult<OrderSide> {
    match side.to_ascii_lowercase().as_str() {
        "buy" | "long" => Ok(OrderSide::Buy),
        "sell" | "short" => Ok(OrderSide::Sell),
        _ => Err(PyValueError::new_err("side must be buy/long or sell/short")),
    }
}

#[pyfunction]
fn round_price(value: f64, tick: f64) -> PyResult<f64> {
    quantized_price(value, tick)
}

#[pyfunction]
fn round_quantity(value: f64, lot: f64) -> PyResult<f64> {
    quantized_quantity(value, lot)
}

#[pyfunction]
fn match_cta_limit(
    side: &str,
    order_price: f64,
    bar_low: f64,
    bar_high: f64,
    bar_open: f64,
    tick: f64,
) -> PyResult<Option<f64>> {
    let is_buy = order_side(side)? == OrderSide::Buy;
    match_cta_limit_side(is_buy, order_price, bar_low, bar_high, bar_open, tick)
}

fn match_cta_limit_side(
    is_buy: bool,
    order_price: f64,
    bar_low: f64,
    bar_high: f64,
    bar_open: f64,
    tick: f64,
) -> PyResult<Option<f64>> {
    let fill = if is_buy {
        if order_price >= bar_low && bar_low > 0.0 {
            Some(order_price.min(bar_open))
        } else {
            None
        }
    } else if order_price <= bar_high && bar_high > 0.0 {
        Some(order_price.max(bar_open))
    } else {
        None
    };
    fill.map(|price| quantized_price(price, tick)).transpose()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn match_cta_limit_batch(
    is_buy: Vec<bool>,
    order_prices: Vec<f64>,
    bar_low: Option<f64>,
    bar_high: Option<f64>,
    bar_open: Option<f64>,
    tick_prices: Option<Vec<f64>>,
    tick: f64,
) -> PyResult<Vec<(usize, f64)>> {
    if is_buy.len() != order_prices.len() {
        return Err(PyValueError::new_err("order and bar input lengths differ"));
    }
    let bar_values = match (bar_low, bar_high, bar_open) {
        (Some(low), Some(high), Some(open)) if tick_prices.is_none() => Some((low, high, open)),
        (None, None, None)
            if tick_prices
                .as_ref()
                .is_some_and(|prices| prices.len() == is_buy.len()) =>
        {
            None
        }
        _ => return Err(PyValueError::new_err("invalid bar or tick matcher inputs")),
    };
    let mut fills = Vec::new();
    for (index, (is_buy, order_price)) in is_buy.iter().zip(&order_prices).enumerate() {
        let (low, high, open) = if let Some((low, high, open)) = bar_values {
            (low, high, open)
        } else {
            let price = tick_prices.as_ref().expect("validated tick prices")[index];
            (price, price, price)
        };
        if let Some(price) = match_cta_limit_side(*is_buy, *order_price, low, high, open, tick)? {
            fills.push((index, price));
        }
    }
    Ok(fills)
}

#[pyfunction]
fn match_cta_stop(
    side: &str,
    stop_price: f64,
    bar_low: f64,
    bar_high: f64,
    bar_open: f64,
    tick: f64,
) -> PyResult<Option<f64>> {
    let is_buy = order_side(side)? == OrderSide::Buy;
    match_cta_stop_side(is_buy, stop_price, bar_low, bar_high, bar_open, tick)
}

fn match_cta_stop_side(
    is_buy: bool,
    stop_price: f64,
    bar_low: f64,
    bar_high: f64,
    bar_open: f64,
    tick: f64,
) -> PyResult<Option<f64>> {
    let fill = if is_buy {
        (stop_price <= bar_high).then_some(stop_price.max(bar_open))
    } else {
        (stop_price >= bar_low).then_some(stop_price.min(bar_open))
    };
    fill.map(|price| quantized_price(price, tick)).transpose()
}

#[pyfunction(signature = (side, order_price, bar_low, bar_high, bar_open, previous_close, tick, price_limit=None))]
#[allow(clippy::too_many_arguments)]
fn match_alpha_limit(
    side: &str,
    order_price: f64,
    bar_low: f64,
    bar_high: f64,
    bar_open: f64,
    previous_close: f64,
    tick: f64,
    price_limit: Option<f64>,
) -> PyResult<Option<f64>> {
    let side = order_side(side)?;
    let (limit_up, limit_down) = if let Some(limit) = price_limit {
        if !limit.is_finite() || !(0.0..1.0).contains(&limit) {
            return Err(PyValueError::new_err(
                "price_limit must be finite and in [0, 1)",
            ));
        }
        (
            Some(quantized_price(previous_close * (1.0 + limit), tick)?),
            Some(quantized_price(previous_close * (1.0 - limit), tick)?),
        )
    } else {
        (None, None)
    };
    let fill = match side {
        OrderSide::Buy
            if order_price >= bar_low
                && bar_low > 0.0
                && limit_up.is_none_or(|limit| bar_low < limit) =>
        {
            Some(order_price.min(bar_open))
        }
        OrderSide::Sell
            if order_price <= bar_high
                && bar_high > 0.0
                && limit_down.is_none_or(|limit| bar_high > limit) =>
        {
            Some(order_price.max(bar_open))
        }
        _ => None,
    };
    fill.map(|price| quantized_price(price, tick)).transpose()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn match_cta_stop_batch(
    is_buy: Vec<bool>,
    stop_prices: Vec<f64>,
    bar_low: Option<f64>,
    bar_high: Option<f64>,
    bar_open: Option<f64>,
    tick_prices: Option<Vec<f64>>,
    tick: f64,
) -> PyResult<Vec<(usize, f64)>> {
    if is_buy.len() != stop_prices.len() {
        return Err(PyValueError::new_err("stop and bar input lengths differ"));
    }
    let bar_values = match (bar_low, bar_high, bar_open) {
        (Some(low), Some(high), Some(open)) if tick_prices.is_none() => Some((low, high, open)),
        (None, None, None)
            if tick_prices
                .as_ref()
                .is_some_and(|prices| prices.len() == is_buy.len()) =>
        {
            None
        }
        _ => return Err(PyValueError::new_err("invalid bar or tick matcher inputs")),
    };
    let mut fills = Vec::new();
    for (index, (is_buy, stop_price)) in is_buy.iter().zip(&stop_prices).enumerate() {
        let (low, high, open) = if let Some((low, high, open)) = bar_values {
            (low, high, open)
        } else {
            let price = tick_prices.as_ref().expect("validated tick prices")[index];
            (price, price, price)
        };
        if let Some(price) = match_cta_stop_side(*is_buy, *stop_price, low, high, open, tick)? {
            fills.push((index, price));
        }
    }
    Ok(fills)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cta_daily_pnl(
    close_price: f64,
    pre_close: f64,
    start_pos: f64,
    sides: Vec<String>,
    prices: Vec<f64>,
    volumes: Vec<f64>,
    size: f64,
    rate: f64,
    slippage: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64)> {
    if sides.len() != prices.len() || prices.len() != volumes.len() {
        return Err(PyValueError::new_err(
            "trade side, price, and volume lengths differ",
        ));
    }
    let previous = if pre_close == 0.0 { 1.0 } else { pre_close };
    let holding = start_pos * (close_price - previous) * size;
    let mut end_pos = start_pos;
    let mut turnover = 0.0;
    let mut commission = 0.0;
    let mut slippage_cost = 0.0;
    let mut trading = 0.0;
    for ((side, price), volume) in sides.iter().zip(&prices).zip(&volumes) {
        let signed_volume = match order_side(side)? {
            OrderSide::Buy => *volume,
            OrderSide::Sell => -*volume,
        };
        end_pos += signed_volume;
        let trade_turnover = volume * size * price;
        trading += signed_volume * (close_price - price) * size;
        slippage_cost += volume * size * slippage;
        turnover += trade_turnover;
        commission += trade_turnover * rate;
    }
    Ok((
        holding,
        trading,
        commission,
        slippage_cost,
        end_pos,
        turnover,
        trading + holding - commission - slippage_cost,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn alpha_contract_pnl(
    close_price: f64,
    pre_close: f64,
    start_pos: f64,
    size: f64,
    long_rate: f64,
    short_rate: f64,
    sides: Vec<String>,
    prices: Vec<f64>,
    volumes: Vec<f64>,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    if sides.len() != prices.len() || prices.len() != volumes.len() {
        return Err(PyValueError::new_err(
            "trade side, price, and volume lengths differ",
        ));
    }
    let holding = start_pos * (close_price - pre_close) * size;
    let mut end_pos = start_pos;
    let mut turnover = 0.0;
    let mut commission = 0.0;
    let mut trading = 0.0;
    for ((side, price), volume) in sides.iter().zip(&prices).zip(&volumes) {
        let (signed_volume, rate) = match order_side(side)? {
            OrderSide::Buy => (*volume, long_rate),
            OrderSide::Sell => (-*volume, short_rate),
        };
        end_pos += signed_volume;
        let trade_turnover = volume * size * price;
        trading += signed_volume * (close_price - price) * size;
        turnover += trade_turnover;
        commission += trade_turnover * rate;
    }
    Ok((
        holding,
        trading,
        commission,
        end_pos,
        turnover,
        trading + holding - commission,
    ))
}

fn average_ranks(values: &[(f64, usize)]) -> Vec<(usize, f64)> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut result = Vec::with_capacity(sorted.len());
    let mut start = 0;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end].0 == sorted[start].0 {
            end += 1;
        }
        let average = (start + 1 + end) as f64 / 2.0;
        for (_, index) in &sorted[start..end] {
            result.push((*index, average));
        }
        start = end;
    }
    result.sort_by_key(|(index, _)| *index);
    result
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    if left.len() < 2 || left.len() != right.len() {
        return f64::NAN;
    }
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    let mut covariance = 0.0;
    let mut left_var = 0.0;
    let mut right_var = 0.0;
    for (x, y) in left.iter().zip(right) {
        let dx = x - left_mean;
        let dy = y - right_mean;
        covariance += dx * dy;
        left_var += dx * dx;
        right_var += dy * dy;
    }
    let denominator = (left_var * right_var).sqrt();
    if denominator == 0.0 {
        f64::NAN
    } else {
        covariance / denominator
    }
}

#[pyfunction]
fn factor_daily_metrics(
    day_ids: Vec<i64>,
    factors: Vec<f64>,
    forward_returns: Vec<f64>,
) -> PyResult<Vec<(i64, f64, f64, usize)>> {
    if day_ids.len() != factors.len() || factors.len() != forward_returns.len() {
        return Err(PyValueError::new_err("factor metric input lengths differ"));
    }
    let mut groups: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    for ((day, factor), ret) in day_ids.iter().zip(&factors).zip(&forward_returns) {
        if factor.is_finite() && ret.is_finite() {
            groups.entry(*day).or_default().push((*factor, *ret));
        }
    }
    Ok(groups
        .into_iter()
        .map(|(day, rows)| {
            let x: Vec<f64> = rows.iter().map(|row| row.0).collect();
            let y: Vec<f64> = rows.iter().map(|row| row.1).collect();
            let x_ranks = average_ranks(
                &x.iter()
                    .copied()
                    .enumerate()
                    .map(|(i, value)| (value, i))
                    .collect::<Vec<_>>(),
            );
            let y_ranks = average_ranks(
                &y.iter()
                    .copied()
                    .enumerate()
                    .map(|(i, value)| (value, i))
                    .collect::<Vec<_>>(),
            );
            let xr: Vec<f64> = x_ranks.iter().map(|row| row.1).collect();
            let yr: Vec<f64> = y_ranks.iter().map(|row| row.1).collect();
            (day, correlation(&x, &y), correlation(&xr, &yr), rows.len())
        })
        .collect())
}

#[pyfunction]
fn factor_quantiles(
    day_ids: Vec<i64>,
    factors: Vec<f64>,
    symbols: Vec<String>,
    one_bar_returns: Vec<f64>,
    n_quantiles: usize,
) -> PyResult<Vec<(i64, usize, f64, usize)>> {
    if day_ids.len() != factors.len()
        || factors.len() != symbols.len()
        || symbols.len() != one_bar_returns.len()
        || n_quantiles == 0
    {
        return Err(PyValueError::new_err(
            "invalid quantile input lengths or n_quantiles",
        ));
    }
    let mut groups: BTreeMap<i64, Vec<(f64, String, f64)>> = BTreeMap::new();
    for (((day, factor), symbol), ret) in day_ids
        .iter()
        .zip(&factors)
        .zip(&symbols)
        .zip(&one_bar_returns)
    {
        if factor.is_finite() && ret.is_finite() {
            groups
                .entry(*day)
                .or_default()
                .push((*factor, symbol.clone(), *ret));
        }
    }
    let mut rows = Vec::new();
    for (day, mut group) in groups {
        group.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        let n = group.len();
        let mut sums = vec![0.0; n_quantiles];
        let mut counts = vec![0usize; n_quantiles];
        for (position, row) in group.iter().enumerate() {
            let quantile = (position * n_quantiles / n).min(n_quantiles - 1);
            sums[quantile] += row.2;
            counts[quantile] += 1;
        }
        for (index, (sum, count)) in sums.into_iter().zip(counts).enumerate() {
            if count > 0 {
                rows.push((day, index + 1, sum / count as f64, count));
            }
        }
    }
    Ok(rows)
}

#[pyfunction]
fn mean_daily_spearman(day_ids: Vec<i64>, left: Vec<f64>, right: Vec<f64>) -> PyResult<f64> {
    if day_ids.len() != left.len() || left.len() != right.len() {
        return Err(PyValueError::new_err("correlation input lengths differ"));
    }
    let mut groups: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    for ((day, x), y) in day_ids.iter().zip(&left).zip(&right) {
        if x.is_finite() && y.is_finite() {
            groups.entry(*day).or_default().push((*x, *y));
        }
    }
    let values: Vec<f64> = groups
        .into_values()
        .filter_map(|rows| {
            let xs = average_ranks(
                &rows
                    .iter()
                    .enumerate()
                    .map(|(i, row)| (row.0, i))
                    .collect::<Vec<_>>(),
            );
            let ys = average_ranks(
                &rows
                    .iter()
                    .enumerate()
                    .map(|(i, row)| (row.1, i))
                    .collect::<Vec<_>>(),
            );
            let xs: Vec<f64> = xs.iter().map(|row| row.1).collect();
            let ys: Vec<f64> = ys.iter().map(|row| row.1).collect();
            let corr = correlation(&xs, &ys);
            corr.is_finite().then_some(corr)
        })
        .collect();
    if values.is_empty() {
        Ok(f64::NAN)
    } else {
        Ok(values.iter().sum::<f64>() / values.len() as f64)
    }
}

#[pyfunction]
fn cs_rank_standardize(day_ids: Vec<i64>, values: Vec<f64>) -> PyResult<Vec<f64>> {
    if day_ids.len() != values.len() {
        return Err(PyValueError::new_err(
            "rank standardization input lengths differ",
        ));
    }
    let mut groups: BTreeMap<i64, Vec<(f64, usize)>> = BTreeMap::new();
    let mut missing: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (index, (day, value)) in day_ids.iter().zip(&values).enumerate() {
        if value.is_finite() {
            groups.entry(*day).or_default().push((*value, index));
        } else {
            missing.entry(*day).or_default().push(index);
        }
    }

    let mut standardized = vec![0.0; values.len()];
    for (day, mut rows) in groups {
        if let Some(missing_indices) = missing.remove(&day) {
            rows.sort_by(|left, right| left.0.total_cmp(&right.0));
            let middle = rows.len() / 2;
            let median = if rows.len() % 2 == 0 {
                rows[middle - 1].0 / 2.0 + rows[middle].0 / 2.0
            } else {
                rows[middle].0
            };
            rows.extend(missing_indices.into_iter().map(|index| (median, index)));
        }
        if rows.len() < 2 {
            continue;
        }
        let ranks = average_ranks(&rows);
        let mean_rank = (rows.len() + 1) as f64 / 2.0;
        let centered: Vec<(usize, f64)> = ranks
            .into_iter()
            .map(|(index, rank)| (index, rank - mean_rank))
            .collect();
        let norm = centered
            .iter()
            .map(|(_, rank)| rank * rank)
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for (index, rank) in centered {
                if values[index].is_finite() {
                    standardized[index] = rank / norm;
                }
            }
        }
    }
    Ok(standardized)
}

type PortfolioRiskOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>, Vec<bool>, Vec<f64>);

type PortfolioReplayOutput = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    PortfolioRiskOutput,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn replay_portfolio(
    trade_days: Vec<usize>,
    trade_timestamps: Vec<i64>,
    trade_symbols: Vec<usize>,
    trade_sleeves: Vec<usize>,
    trade_quantities: Vec<f64>,
    trade_prices: Vec<f64>,
    daily_pnl: Vec<f64>,
    target_weights: Vec<f64>,
    base_capitals: Vec<f64>,
    daily_opens: Vec<f64>,
    daily_open_timestamps: Vec<i64>,
    daily_closes: Vec<f64>,
    n_days: usize,
    n_sleeves: usize,
    n_symbols: usize,
    schedule_rebalance: Vec<bool>,
    drift_threshold: Option<f64>,
    rate: f64,
    slippage: f64,
    size: f64,
    daily_overlay: Vec<f64>,
    risk_enabled: bool,
    risk_base: Vec<f64>,
    max_leverage: f64,
    ladder_thresholds: Vec<f64>,
    ladder_multipliers: Vec<f64>,
    daily_loss_halt: Option<f64>,
    var_trigger_scale: Option<f64>,
    var_level: f64,
    var_lookback: usize,
    var_min_obs: usize,
    rebalance_band: f64,
) -> PyResult<PortfolioReplayOutput> {
    let n_trades = trade_days.len();
    if n_sleeves == 0
        || n_symbols == 0
        || trade_timestamps.len() != n_trades
        || trade_symbols.len() != n_trades
        || trade_sleeves.len() != n_trades
        || trade_quantities.len() != n_trades
        || trade_prices.len() != n_trades
        || daily_pnl.len() != n_days * n_sleeves
        || target_weights.len() != n_days * n_sleeves
        || base_capitals.len() != n_sleeves
        || schedule_rebalance.len() != n_days
        || daily_opens.len() != n_days * n_symbols
        || daily_open_timestamps.len() != n_days * n_symbols
        || daily_closes.len() != n_days * n_symbols
        || daily_overlay.len() != n_days * n_sleeves
        || base_capitals
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        || !rate.is_finite()
        || !slippage.is_finite()
        || !size.is_finite()
        || rate < 0.0
        || slippage < 0.0
        || size <= 0.0
        || drift_threshold.is_some_and(|value| !value.is_finite() || value < 0.0)
        || (risk_enabled
            && (risk_base.len() != n_days
                || ladder_thresholds.len() != ladder_multipliers.len()
                || !max_leverage.is_finite()
                || max_leverage <= 0.0
                || risk_base
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0)
                || ladder_thresholds
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0 || *value >= 1.0)
                || ladder_thresholds.windows(2).any(|pair| pair[0] >= pair[1])
                || ladder_multipliers
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0 || *value > 1.0)
                || ladder_multipliers.windows(2).any(|pair| pair[0] < pair[1])
                || daily_loss_halt
                    .is_some_and(|value| !value.is_finite() || value <= 0.0 || value >= 1.0)
                || var_trigger_scale
                    .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
                || !var_level.is_finite()
                || var_level <= 0.5
                || var_level >= 1.0
                || var_lookback < 2
                || var_min_obs < 2
                || var_min_obs > var_lookback
                || !rebalance_band.is_finite()
                || rebalance_band < 0.0))
    {
        return Err(PyValueError::new_err("invalid sleeve replay dimensions"));
    }
    for index in 0..n_trades {
        if trade_days[index] >= n_days
            || trade_symbols[index] >= n_symbols
            || trade_sleeves[index] >= n_sleeves
            || !trade_quantities[index].is_finite()
            || !trade_prices[index].is_finite()
        {
            return Err(PyValueError::new_err("invalid sleeve trade row"));
        }
        if index > 0 {
            let current = (
                trade_days[index],
                trade_timestamps[index],
                trade_symbols[index],
            );
            let previous = (
                trade_days[index - 1],
                trade_timestamps[index - 1],
                trade_symbols[index - 1],
            );
            if current < previous {
                return Err(PyValueError::new_err(
                    "sleeve trades must be sorted by day, timestamp, and symbol",
                ));
            }
        }
    }
    if target_weights.iter().any(|value| !value.is_finite())
        || daily_pnl.iter().any(|value| !value.is_finite())
        || daily_overlay.iter().any(|value| !value.is_finite())
    {
        return Err(PyValueError::new_err(
            "sleeve daily values, target weights, and overlays must be finite",
        ));
    }

    #[derive(Default)]
    struct NetFill {
        quantity: f64,
        cash_flow: f64,
        gross_quantity: f64,
        gross_notional: f64,
    }

    let mut net_pnl = Vec::with_capacity(n_days);
    let mut costs = Vec::with_capacity(n_days);
    let mut turnover = Vec::with_capacity(n_days);
    let mut equity = Vec::with_capacity(n_days);
    let mut deferred_rebalance_qty = Vec::with_capacity(n_days);
    let mut rebalance = vec![false; n_days];
    let mut scales = vec![0.0; n_days * n_sleeves];
    let mut actual_weights = vec![0.0; n_days * n_sleeves];
    let mut contributions = vec![0.0; n_days * n_sleeves];
    let mut sleeve_assets = base_capitals.clone();
    let mut current_scales = vec![0.0; n_sleeves];
    let mut total_equity: f64 = base_capitals.iter().sum();
    let mut drift_due = true;
    let mut sleeve_positions = vec![0.0; n_sleeves * n_symbols];
    let mut pending_rebalance_qty = vec![0.0; n_sleeves * n_symbols];
    let mut portfolio_positions = vec![0.0; n_symbols];
    let mut previous_closes = vec![f64::NAN; n_symbols];
    let mut trade_cursor = 0;
    let mut risk_multiplier_output = Vec::with_capacity(n_days);
    let mut risk_base_output = Vec::with_capacity(n_days);
    let mut ladder_multiplier_output = Vec::with_capacity(n_days);
    let mut risk_halted_output = Vec::with_capacity(n_days);
    let mut var_breach_output = Vec::with_capacity(n_days);
    let mut drawdown_output = Vec::with_capacity(n_days);
    let mut m_applied = 1.0;
    let mut ladder_step = 0;
    let mut halt_next = false;
    let mut var_breach_next = false;
    let mut peak_equity = total_equity;
    let mut risk_on_history = VecDeque::with_capacity(var_lookback);

    for day in 0..n_days {
        let equity_prev = total_equity;
        let ladder_multiplier_today = if risk_enabled && ladder_step > 0 {
            ladder_multipliers[ladder_step - 1]
        } else {
            1.0
        };
        let risk_halted_today = risk_enabled && halt_next;
        let var_breach_today = risk_enabled && var_trigger_scale.is_some() && var_breach_next;
        let mut multiplier = if risk_enabled {
            risk_base[day]
                * ladder_multiplier_today
                * (if var_breach_today {
                    var_trigger_scale.unwrap_or(1.0)
                } else {
                    1.0
                })
                * (if risk_halted_today { 0.0 } else { 1.0 })
        } else {
            1.0
        };
        if risk_enabled {
            multiplier = multiplier.min(max_leverage);
            if total_equity <= 0.0 {
                multiplier = 0.0;
            }
        }
        let risk_changed = risk_enabled
            && ((m_applied == 0.0) != (multiplier == 0.0)
                || (m_applied > 0.0 && (multiplier / m_applied - 1.0).abs() > rebalance_band));
        let do_rebalance = schedule_rebalance[day] || drift_due || day == 0 || risk_changed;
        rebalance[day] = do_rebalance;
        let mut fills: BTreeMap<(i64, usize), NetFill> = BTreeMap::new();

        if do_rebalance {
            if risk_enabled {
                m_applied = multiplier;
            }
            for sleeve in 0..n_sleeves {
                let index = day * n_sleeves + sleeve;
                let weight = target_weights[index];
                let new_scale = if risk_enabled {
                    weight * m_applied * total_equity / base_capitals[sleeve]
                } else {
                    weight * total_equity / base_capitals[sleeve]
                };
                let delta_scale = new_scale - current_scales[sleeve];
                for symbol in 0..n_symbols {
                    let base_position = sleeve_positions[sleeve * n_symbols + symbol];
                    let quantity = delta_scale * base_position;
                    let position_index = sleeve * n_symbols + symbol;
                    pending_rebalance_qty[position_index] += quantity;
                }
                current_scales[sleeve] = new_scale;
                sleeve_assets[sleeve] = weight * total_equity;
            }
        }

        for sleeve in 0..n_sleeves {
            for symbol in 0..n_symbols {
                let position_index = sleeve * n_symbols + symbol;
                let quantity = pending_rebalance_qty[position_index];
                if quantity == 0.0 {
                    continue;
                }
                let open_index = day * n_symbols + symbol;
                let open_price = daily_opens[open_index];
                let open_timestamp = daily_open_timestamps[open_index];
                if !open_price.is_finite() || open_timestamp < 0 {
                    continue;
                }
                let fill = fills.entry((open_timestamp, symbol)).or_default();
                fill.quantity += quantity;
                fill.cash_flow += quantity * open_price;
                fill.gross_quantity += quantity.abs();
                fill.gross_notional += quantity.abs() * open_price;
                pending_rebalance_qty[position_index] = 0.0;
            }
        }

        for sleeve in 0..n_sleeves {
            let index = day * n_sleeves + sleeve;
            scales[index] = current_scales[sleeve];
            contributions[index] = current_scales[sleeve] * daily_pnl[index];
            sleeve_assets[sleeve] += contributions[index];
        }

        while trade_cursor < n_trades && trade_days[trade_cursor] == day {
            let sleeve = trade_sleeves[trade_cursor];
            let symbol = trade_symbols[trade_cursor];
            let quantity = trade_quantities[trade_cursor];
            let price = trade_prices[trade_cursor];
            sleeve_positions[sleeve * n_symbols + symbol] += quantity;
            let scaled_quantity = quantity * current_scales[sleeve];
            let fill = fills
                .entry((trade_timestamps[trade_cursor], symbol))
                .or_default();
            fill.quantity += scaled_quantity;
            fill.cash_flow += scaled_quantity * price;
            fill.gross_quantity += scaled_quantity.abs();
            fill.gross_notional += scaled_quantity.abs() * price;
            trade_cursor += 1;
        }

        let close_prices: Vec<f64> = (0..n_symbols)
            .map(|symbol| {
                let raw_close = daily_closes[day * n_symbols + symbol];
                if raw_close.is_finite() {
                    raw_close
                } else if previous_closes[symbol].is_finite() {
                    previous_closes[symbol]
                } else {
                    0.0
                }
            })
            .collect();
        let mut daily_holding_pnl = 0.0;
        for symbol in 0..n_symbols {
            let close = close_prices[symbol];
            let previous_close = if previous_closes[symbol].is_finite() {
                previous_closes[symbol]
            } else {
                close
            };
            daily_holding_pnl += portfolio_positions[symbol] * (close - previous_close) * size;
        }

        let mut daily_cost = 0.0;
        let mut daily_turnover = 0.0;
        let mut daily_trading_pnl = 0.0;
        for ((_, symbol), fill) in fills {
            let close = close_prices[symbol];
            let vwap = if fill.gross_quantity > 0.0 {
                fill.gross_notional / fill.gross_quantity
            } else {
                0.0
            };
            let current_turnover = fill.quantity.abs() * vwap * size;
            daily_turnover += current_turnover;
            daily_cost += rate * current_turnover + slippage * fill.quantity.abs() * size;
            daily_trading_pnl += (fill.quantity * close - fill.cash_flow) * size;
            portfolio_positions[symbol] += fill.quantity;
        }

        previous_closes[..n_symbols].copy_from_slice(&close_prices[..n_symbols]);

        let mut day_net_pnl = daily_holding_pnl + daily_trading_pnl - daily_cost;
        for sleeve in 0..n_sleeves {
            let index = day * n_sleeves + sleeve;
            let overlay_pnl = current_scales[sleeve] * daily_overlay[index];
            day_net_pnl += overlay_pnl;
            sleeve_assets[sleeve] += overlay_pnl;
        }
        total_equity += day_net_pnl;
        net_pnl.push(day_net_pnl);
        costs.push(daily_cost);
        turnover.push(daily_turnover);
        equity.push(total_equity);
        deferred_rebalance_qty.push(
            pending_rebalance_qty
                .iter()
                .map(|quantity| quantity.abs())
                .sum(),
        );

        let drawdown_today = if risk_enabled {
            let r_on = if equity_prev > 0.0 {
                day_net_pnl / equity_prev
            } else {
                0.0
            };
            peak_equity = peak_equity.max(total_equity);
            let drawdown = if peak_equity > 0.0 {
                total_equity / peak_equity - 1.0
            } else {
                0.0
            };
            while ladder_step < ladder_thresholds.len()
                && drawdown <= -ladder_thresholds[ladder_step] + 1e-12
            {
                ladder_step += 1;
            }
            if ladder_step > 0 && drawdown > -ladder_thresholds[ladder_step - 1] + 1e-12 {
                ladder_step -= 1;
            }
            halt_next = daily_loss_halt.is_some_and(|limit| r_on <= -limit);

            let mut next_var_breach = false;
            if var_trigger_scale.is_some() && risk_on_history.len() >= var_min_obs {
                let mut ordered_returns: Vec<f64> = risk_on_history.iter().copied().collect();
                ordered_returns.sort_by(f64::total_cmp);
                let quantile_index =
                    ((ordered_returns.len() - 1) as f64 * (1.0 - var_level)).floor() as usize;
                let var = ordered_returns[quantile_index];
                let tail: Vec<f64> = ordered_returns
                    .iter()
                    .copied()
                    .filter(|value| *value <= var)
                    .collect();
                let cvar = tail.iter().sum::<f64>() / tail.len() as f64;
                let mut streak = if r_on < 0.0 { r_on } else { 0.0 };
                if r_on < 0.0 {
                    for previous_return in risk_on_history.iter().rev() {
                        if *previous_return < 0.0 {
                            streak += *previous_return;
                        } else {
                            break;
                        }
                    }
                }
                next_var_breach = (r_on < 0.0 && r_on < var) || (streak < 0.0 && streak < cvar);
            }
            var_breach_next = next_var_breach;
            risk_on_history.push_back(r_on);
            if risk_on_history.len() > var_lookback {
                risk_on_history.pop_front();
            }
            drawdown
        } else {
            0.0
        };
        risk_multiplier_output.push(m_applied);
        risk_base_output.push(risk_base[day]);
        ladder_multiplier_output.push(ladder_multiplier_today);
        risk_halted_output.push(risk_halted_today);
        var_breach_output.push(var_breach_today);
        drawdown_output.push(drawdown_today);

        let gross_assets: f64 = sleeve_assets.iter().sum();
        drift_due = drift_threshold.is_some_and(|threshold| {
            gross_assets != 0.0
                && sleeve_assets.iter().enumerate().any(|(sleeve, assets)| {
                    let index = day * n_sleeves + sleeve;
                    (*assets / gross_assets - target_weights[index]).abs() > threshold
                })
        });
        for (sleeve, assets) in sleeve_assets.iter().enumerate() {
            let index = day * n_sleeves + sleeve;
            actual_weights[index] = if gross_assets == 0.0 {
                0.0
            } else {
                assets / gross_assets
            };
        }
    }
    Ok((
        net_pnl,
        costs,
        turnover,
        equity,
        deferred_rebalance_qty,
        rebalance,
        scales,
        actual_weights,
        contributions,
        (
            risk_multiplier_output,
            risk_base_output,
            ladder_multiplier_output,
            risk_halted_output,
            var_breach_output,
            drawdown_output,
        ),
    ))
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(round_price, module)?)?;
    module.add_function(wrap_pyfunction!(round_quantity, module)?)?;
    module.add_function(wrap_pyfunction!(match_cta_limit, module)?)?;
    module.add_function(wrap_pyfunction!(match_cta_limit_batch, module)?)?;
    module.add_function(wrap_pyfunction!(match_cta_stop, module)?)?;
    module.add_function(wrap_pyfunction!(match_cta_stop_batch, module)?)?;
    module.add_function(wrap_pyfunction!(match_alpha_limit, module)?)?;
    module.add_function(wrap_pyfunction!(cta_daily_pnl, module)?)?;
    module.add_function(wrap_pyfunction!(alpha_contract_pnl, module)?)?;
    module.add_function(wrap_pyfunction!(factor_daily_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(factor_quantiles, module)?)?;
    module.add_function(wrap_pyfunction!(mean_daily_spearman, module)?)?;
    module.add_function(wrap_pyfunction!(cs_rank_standardize, module)?)?;
    module.add_function(wrap_pyfunction!(replay_portfolio, module)?)?;
    Ok(())
}
