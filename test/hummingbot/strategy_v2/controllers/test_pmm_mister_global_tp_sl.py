import asyncio
from decimal import Decimal
from unittest import TestCase
from unittest.mock import AsyncMock, MagicMock

from controllers.generic.pmm_mister import PMMister, PMMisterConfig
from hummingbot.core.data_type.common import TradeType
from hummingbot.data_feed.market_data_provider import MarketDataProvider


class TestPMMisterGlobalCloseCooldown(TestCase):
    """Unit tests for the `_global_close_cooling_down` flag added for issue #8346.

    The flag prevents immediate TP/SL re-triggering right after a successful global
    position close, because `processed_data["position_amount"]` lags the real exchange
    position by one or more ticks.
    """

    def _make_controller(self, **config_overrides) -> PMMister:
        config_kwargs = dict(
            id="test",
            connector_name="binance_perpetual",
            trading_pair="ETH-USDT",
        )
        config_kwargs.update(config_overrides)
        config = PMMisterConfig(**config_kwargs)

        market_data_provider = MagicMock(spec=MarketDataProvider)
        actions_queue = AsyncMock(spec=asyncio.Queue)

        controller = PMMister(
            config=config,
            market_data_provider=market_data_provider,
            actions_queue=actions_queue,
        )
        # Sensible defaults; individual tests override as needed.
        controller.executors_info = []
        controller.positions_held = []
        controller.processed_data = {}
        return controller

    def _make_position(self, side: TradeType = TradeType.BUY,
                       connector_name: str = "binance_perpetual",
                       trading_pair: str = "ETH-USDT"):
        position = MagicMock()
        position.side = side
        position.connector_name = connector_name
        position.trading_pair = trading_pair
        return position

    # ── 1. Close confirms (exchange=0) → cooling down True, phase None ──────

    def test_close_done_sets_cooling_down_and_clears_phase(self):
        controller = self._make_controller()
        controller._global_close_phase = "closing"
        controller._global_close_side = TradeType.BUY
        controller._global_close_retries = 1
        controller._global_close_cooling_down = False
        # No active close executors so the closing branch reads the exchange position.
        controller.executors_info = []
        # Exchange reports the position is fully closed.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("0"), None))

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertTrue(controller._global_close_cooling_down)
        self.assertIsNone(controller._global_close_phase)
        self.assertIsNone(controller._global_close_side)
        self.assertEqual(controller._global_close_retries, 0)

    # ── 2. Core #8346 regression: stale position_amount>0, exchange=0 ───────

    def test_cooling_down_suppresses_retrigger_with_stale_data(self):
        controller = self._make_controller(
            global_tp_enabled=True,
            global_tp_activation_from="always",
            global_take_profit=Decimal("0.01"),
        )
        controller._global_close_phase = None
        controller._global_close_retries = 0
        controller._global_close_cooling_down = True
        # Stale processed_data still shows a position and a PnL that WOULD trigger TP.
        controller.processed_data = {
            "position_amount": Decimal("1"),
            "current_base_pct": Decimal("0.5"),
            "unrealized_pnl_pct": Decimal("0.05"),
        }
        # But the exchange already confirms the position is gone.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("0"), None))

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        # No new close attempt was started.
        self.assertEqual(controller._global_close_retries, 0)
        self.assertIsNone(controller._global_close_phase)
        # Still cooling down until processed_data catches up.
        self.assertTrue(controller._global_close_cooling_down)

    # ── 3. processed_data syncs to 0 → flag clears ─────────────────────────

    def test_cooling_down_clears_when_processed_data_synced(self):
        controller = self._make_controller()
        controller._global_close_phase = None
        controller._global_close_retries = 0
        controller._global_close_cooling_down = True
        controller.processed_data = {"position_amount": Decimal("0")}
        # Exchange position should not even be consulted, but mock it just in case.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("0"), None))

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertFalse(controller._global_close_cooling_down)

    # ── 4. Exchange shows a genuinely new position → flag clears, TP evals ──

    def test_cooling_down_clears_when_new_exchange_position_opens(self):
        controller = self._make_controller(
            global_tp_enabled=True,
            global_tp_activation_from="always",
            global_take_profit=Decimal("0.01"),
        )
        controller._global_close_phase = None
        controller._global_close_retries = 0
        controller._global_close_cooling_down = True
        controller.processed_data = {
            "position_amount": Decimal("1"),
            "current_base_pct": Decimal("0.5"),
            "unrealized_pnl_pct": Decimal("0.05"),  # above take_profit → should trigger
        }
        controller.positions_held = [self._make_position(side=TradeType.BUY)]
        controller.executors_info = []
        # Exchange shows a brand-new non-zero position → cooldown no longer applies.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("2"), TradeType.BUY))

        actions = controller._check_global_tp_sl()

        # Cooldown cleared and TP/SL evaluated → entered the stopping phase.
        self.assertFalse(controller._global_close_cooling_down)
        self.assertEqual(controller._global_close_phase, "stopping")
        self.assertIsInstance(actions, list)

    # ── 5. Abort paths do NOT set the cooling-down flag ────────────────────

    def test_abort_retry_limit_does_not_set_cooling_down(self):
        controller = self._make_controller()
        controller._global_close_phase = "closing"
        controller._global_close_side = TradeType.BUY
        controller._global_close_retries = 3  # at the abort limit
        controller._global_close_cooling_down = False
        controller.executors_info = []

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertIsNone(controller._global_close_phase)
        self.assertEqual(controller._global_close_retries, 0)
        self.assertFalse(controller._global_close_cooling_down)

    def test_abort_side_flip_does_not_set_cooling_down(self):
        controller = self._make_controller()
        controller._global_close_phase = "closing"
        controller._global_close_side = TradeType.BUY
        controller._global_close_retries = 0
        controller._global_close_cooling_down = False
        controller.executors_info = []
        # Exchange position flipped to the opposite side.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("2"), TradeType.SELL))

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertIsNone(controller._global_close_phase)
        self.assertFalse(controller._global_close_cooling_down)

    def test_abort_quantize_to_zero_does_not_set_cooling_down(self):
        controller = self._make_controller()
        controller._global_close_phase = "closing"
        controller._global_close_side = TradeType.BUY
        controller._global_close_retries = 0
        controller._global_close_cooling_down = False
        controller.executors_info = []
        # Non-zero exchange dust that quantizes to zero.
        controller._get_exchange_position = MagicMock(return_value=(Decimal("0.0000001"), TradeType.BUY))
        controller.market_data_provider.quantize_order_amount = MagicMock(return_value=Decimal("0"))

        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertIsNone(controller._global_close_phase)
        self.assertEqual(controller._global_close_retries, 0)
        self.assertFalse(controller._global_close_cooling_down)

    # ── 6. Spot-like connector (no _perpetual_trading) ─────────────────────

    def test_spot_connector_exchange_position_returns_zero(self):
        controller = self._make_controller()
        # spec=[] → hasattr(connector, '_perpetual_trading') is False.
        spot_connector = MagicMock(spec=[])
        controller.market_data_provider.get_connector = MagicMock(return_value=spot_connector)

        amount, side = controller._get_exchange_position()

        self.assertEqual(amount, Decimal("0"))
        self.assertIsNone(side)

    def test_spot_connector_cooling_down_no_infinite_loop(self):
        controller = self._make_controller()
        controller._global_close_phase = None
        controller._global_close_retries = 0
        controller._global_close_cooling_down = True
        controller.processed_data = {
            "position_amount": Decimal("1"),
            "current_base_pct": Decimal("0.5"),
            "unrealized_pnl_pct": Decimal("0.05"),
        }
        spot_connector = MagicMock(spec=[])
        controller.market_data_provider.get_connector = MagicMock(return_value=spot_connector)

        # Should not raise and should suppress (exchange reads 0 for spot).
        actions = controller._check_global_tp_sl()

        self.assertEqual(actions, [])
        self.assertTrue(controller._global_close_cooling_down)
        self.assertEqual(controller._global_close_retries, 0)


class TestPMMisterTakeProfitCostFloor(TestCase):
    """Accumulation-side take profit must never land under the real cost line.

    The floor reads processed_data["breakeven_price"], which carries the adopted
    exchange average after startup takeover.
    """

    def _make_controller(self) -> PMMister:
        config = PMMisterConfig(
            id="test",
            connector_name="binance_perpetual",
            trading_pair="ETH-USDT",
        )
        market_data_provider = MagicMock(spec=MarketDataProvider)
        market_data_provider.time = MagicMock(return_value=1234)
        actions_queue = AsyncMock(spec=asyncio.Queue)
        controller = PMMister(
            config=config,
            market_data_provider=market_data_provider,
            actions_queue=actions_queue,
        )
        controller.executors_info = []
        controller.positions_held = []
        controller.processed_data = {}
        return controller

    def test_take_profit_floored_at_processed_breakeven(self):
        controller = self._make_controller()
        controller.processed_data = {"breakeven_price": Decimal("57967.04")}

        cfg = controller.get_executor_config("buy_0", Decimal("56612"), Decimal("0.001"))

        expected_floor = Decimal("57967.04") / Decimal("56612") - 1
        self.assertGreaterEqual(cfg.triple_barrier_config.take_profit, expected_floor)

    def test_take_profit_unchanged_when_flat(self):
        controller = self._make_controller()
        controller.processed_data = {"breakeven_price": None}

        cfg = controller.get_executor_config("buy_0", Decimal("56612"), Decimal("0.001"))

        self.assertEqual(cfg.triple_barrier_config.take_profit, controller.config.take_profit)


class TestPMMisterMaxInventoryCostFloor(TestCase):
    """Above max inventory must not force a sale below the cost line."""

    def _make_controller(self, protection: bool = True, force_reduce: bool = False) -> PMMister:
        config = PMMisterConfig(
            id="test",
            connector_name="binance_perpetual",
            trading_pair="ETH-USDT",
            min_base_pct=Decimal("0.3"),
            max_base_pct=Decimal("0.7"),
            target_base_pct=Decimal("0.5"),
            sell_spreads=[0.001],
            position_profit_protection=protection,
            force_reduce_below_breakeven=force_reduce,
        )
        market_data_provider = MagicMock(spec=MarketDataProvider)
        actions_queue = AsyncMock(spec=asyncio.Queue)
        controller = PMMister(
            config=config,
            market_data_provider=market_data_provider,
            actions_queue=actions_queue,
        )
        controller.executors_info = []
        controller.positions_held = []
        return controller

    def test_above_max_below_breakeven_does_not_reduce(self):
        controller = self._make_controller()
        controller.processed_data = {
            "current_base_pct": Decimal("0.8"),
            "breakeven_price": Decimal("58000"),
            "reference_price": Decimal("57000"),
        }

        self.assertEqual(controller._get_executable_levels(set()), [])

    def test_above_max_above_breakeven_still_reduces(self):
        controller = self._make_controller()
        controller.processed_data = {
            "current_base_pct": Decimal("0.8"),
            "breakeven_price": Decimal("58000"),
            "reference_price": Decimal("59000"),
        }

        self.assertEqual(controller._get_executable_levels(set()), ["sell_0"])

    def test_above_max_without_protection_still_reduces(self):
        controller = self._make_controller(protection=False)
        controller.processed_data = {
            "current_base_pct": Decimal("0.8"),
            "breakeven_price": Decimal("58000"),
            "reference_price": Decimal("57000"),
        }

        self.assertEqual(controller._get_executable_levels(set()), ["sell_0"])

    def test_above_max_below_breakeven_force_reduces_when_enabled(self):
        controller = self._make_controller(force_reduce=True)
        controller.processed_data = {
            "current_base_pct": Decimal("0.8"),
            "breakeven_price": Decimal("58000"),
            "reference_price": Decimal("57000"),
        }

        self.assertEqual(controller._get_executable_levels(set()), ["sell_0"])


class TestPMMisterBalanceScaledNotional(TestCase):
    """New executors must be sized by the margin actually available."""

    def _make_controller(self, balance, margin_usage_pct: Decimal = Decimal("0.9")) -> PMMister:
        config = PMMisterConfig(
            id="test",
            connector_name="binance_perpetual",
            trading_pair="BTC-USDC",
            total_amount_quote=Decimal("1000"),
            portfolio_allocation=Decimal("0.5"),
            leverage=2,
            margin_usage_pct=margin_usage_pct,
            buy_spreads=[0.004],
            buy_amounts_pct=[0.4],
            sell_spreads=[0.001],
            sell_amounts_pct=[0.6],
        )
        market_data_provider = MagicMock(spec=MarketDataProvider)
        market_data_provider.time = MagicMock(return_value=1234)
        market_data_provider.quantize_order_amount.side_effect = lambda c, p, a: a
        connector = MagicMock()
        connector.get_available_balance.return_value = balance
        market_data_provider.get_connector.return_value = connector
        actions_queue = AsyncMock(spec=asyncio.Queue)
        controller = PMMister(
            config=config,
            market_data_provider=market_data_provider,
            actions_queue=actions_queue,
        )
        controller.executors_info = []
        controller.positions_held = []
        return controller

    def test_available_notional_uses_leverage_and_usage(self):
        controller = self._make_controller(Decimal("300"))

        self.assertEqual(controller._get_available_notional(), Decimal("540"))

    def test_unreadable_balance_pauses_new_executors(self):
        controller = self._make_controller(None)
        controller.processed_data = {"levels_to_execute": ["buy_0"]}

        self.assertEqual(controller.create_actions_proposal(), [])

    def test_notional_is_scaled_down_to_available_margin(self):
        controller = self._make_controller(Decimal("300"))
        controller.processed_data = {
            "levels_to_execute": ["buy_0"],
            "reference_price": Decimal("100"),
            "spread_multiplier": Decimal("1"),
            "buy_skew": Decimal("1"),
            "sell_skew": Decimal("1"),
        }

        actions = controller.create_actions_proposal()

        self.assertEqual(len(actions), 1)
        # 0.4 * 1000 * 0.5 = 200 configured notional, scaled by 540 / 1000
        expected_amount = (Decimal("200") * Decimal("0.54")) / (Decimal("100") * (Decimal("1") - Decimal("0.004")))
        self.assertAlmostEqual(float(actions[0].executor_config.amount), float(expected_amount), places=9)
