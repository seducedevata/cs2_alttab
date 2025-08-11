"""
Tests for Alt+Tab controller components.
"""

import pytest
import time
import asyncio
from unittest.mock import Mock, patch, MagicMock
import ctypes

from src.cs2_alttab.alttab_controller import (
    ActionThrottler,
    KeystrokeSimulator,
    AltTabController,
    TriggerResult,
    TriggerAttempt,
    INPUT,
    KEYBDINPUT
)
from src.cs2_alttab.fallback_controller import FallbackMethod, FallbackResult


class TestActionThrottler:
    """Test ActionThrottler functionality."""
    
    def test_init(self):
        """Test throttler initialization."""
        throttler = ActionThrottler(1000)
        assert throttler.throttle_delay_ms == 1000
        assert throttler.last_action_time == 0.0
    
    def test_can_trigger_initially(self):
        """Test that throttler allows trigger initially."""
        throttler = ActionThrottler(1000)
        assert throttler.can_trigger() is True
    
    def test_throttling_after_action(self):
        """Test that throttler prevents rapid actions."""
        throttler = ActionThrottler(1000)  # 1 second delay
        
        # First action should be allowed
        assert throttler.can_trigger() is True
        throttler.record_action()
        
        # Immediate second action should be throttled
        assert throttler.can_trigger() is False
    
    def test_throttling_expires(self):
        """Test that throttling expires after delay."""
        throttler = ActionThrottler(100)  # 100ms delay
        
        # Record action
        throttler.record_action()
        assert throttler.can_trigger() is False
        
        # Wait for throttle to expire
        time.sleep(0.15)  # 150ms > 100ms
        assert throttler.can_trigger() is True
    
    def test_set_throttle_delay(self):
        """Test setting new throttle delay."""
        throttler = ActionThrottler(1000)
        throttler.set_throttle_delay(500)
        assert throttler.throttle_delay_ms == 500
        
        # Test minimum value
        throttler.set_throttle_delay(-100)
        assert throttler.throttle_delay_ms == 0
    
    def test_get_remaining_delay(self):
        """Test getting remaining delay."""
        throttler = ActionThrottler(1000)
        
        # No delay initially
        assert throttler.get_remaining_delay() == 0.0
        
        # Record action and check remaining delay
        throttler.record_action()
        remaining = throttler.get_remaining_delay()
        assert 900 <= remaining <= 1000  # Should be close to 1000ms
        
        # Wait and check again
        time.sleep(0.1)
        remaining = throttler.get_remaining_delay()
        assert 800 <= remaining <= 900  # Should be ~100ms less


class TestKeystrokeSimulator:
    """Test KeystrokeSimulator functionality."""
    
    def test_init(self):
        """Test simulator initialization."""
        simulator = KeystrokeSimulator(200)
        assert simulator.timeout_ms == 200
    
    def test_set_timeout(self):
        """Test setting timeout."""
        simulator = KeystrokeSimulator(200)
        simulator.set_timeout(300)
        assert simulator.timeout_ms == 300
        
        # Test minimum value
        simulator.set_timeout(10)
        assert simulator.timeout_ms == 50  # Minimum 50ms
    
    @patch('src.cs2_alttab.alttab_controller.user32')
    def test_simulate_alt_tab_success(self, mock_user32):
        """Test successful Alt+Tab simulation."""
        # Mock SendInput to return success (4 events sent)
        mock_user32.SendInput.return_value = 4
        
        simulator = KeystrokeSimulator(200)
        result = simulator.simulate_alt_tab()
        
        assert result.result == TriggerResult.SUCCESS
        assert result.duration_ms < 200  # Should be fast
        assert result.error_message is None
        
        # Verify SendInput was called with correct parameters
        mock_user32.SendInput.assert_called_once()
        args = mock_user32.SendInput.call_args[0]
        assert args[0] == 4  # 4 input events
        assert args[2] == ctypes.sizeof(INPUT)  # Size of INPUT structure
    
    @patch('src.cs2_alttab.alttab_controller.user32')
    def test_simulate_alt_tab_partial_failure(self, mock_user32):
        """Test Alt+Tab simulation with partial failure."""
        # Mock SendInput to return partial success (2 out of 4 events sent)
        mock_user32.SendInput.return_value = 2
        
        simulator = KeystrokeSimulator(200)
        result = simulator.simulate_alt_tab()
        
        assert result.result == TriggerResult.FAILED
        assert "sent 2/4 events" in result.error_message
    
    @patch('src.cs2_alttab.alttab_controller.user32')
    def test_simulate_alt_tab_timeout(self, mock_user32):
        """Test Alt+Tab simulation timeout."""
        # Mock SendInput to be slow
        def slow_send_input(*args):
            time.sleep(0.25)  # 250ms delay
            return 4
        
        mock_user32.SendInput.side_effect = slow_send_input
        
        simulator = KeystrokeSimulator(200)  # 200ms timeout
        result = simulator.simulate_alt_tab()
        
        assert result.result == TriggerResult.TIMEOUT
        assert result.duration_ms > 200
        assert "exceeds 200ms timeout" in result.error_message
    
    @patch('src.cs2_alttab.alttab_controller.user32')
    def test_simulate_alt_tab_exception(self, mock_user32):
        """Test Alt+Tab simulation with exception."""
        # Mock SendInput to raise exception
        mock_user32.SendInput.side_effect = Exception("SendInput failed")
        
        simulator = KeystrokeSimulator(200)
        result = simulator.simulate_alt_tab()
        
        assert result.result == TriggerResult.FAILED
        assert "SendInput failed" in result.error_message
    
    def test_create_alt_tab_inputs(self):
        """Test creation of Alt+Tab input structures."""
        simulator = KeystrokeSimulator(200)
        inputs = simulator._create_alt_tab_inputs()
        
        assert len(inputs) == 4
        
        # Check Alt key down
        assert inputs[0].type == 1  # INPUT_KEYBOARD
        assert inputs[0].ki.wVk == 0x12  # VK_MENU (Alt)
        assert inputs[0].ki.dwFlags == 0  # Key down
        
        # Check Tab key down
        assert inputs[1].type == 1  # INPUT_KEYBOARD
        assert inputs[1].ki.wVk == 0x09  # VK_TAB
        assert inputs[1].ki.dwFlags == 0  # Key down
        
        # Check Tab key up
        assert inputs[2].type == 1  # INPUT_KEYBOARD
        assert inputs[2].ki.wVk == 0x09  # VK_TAB
        assert inputs[2].ki.dwFlags == 0x0002  # KEYEVENTF_KEYUP
        
        # Check Alt key up
        assert inputs[3].type == 1  # INPUT_KEYBOARD
        assert inputs[3].ki.wVk == 0x12  # VK_MENU (Alt)
        assert inputs[3].ki.dwFlags == 0x0002  # KEYEVENTF_KEYUP


class TestAltTabController:
    """Test AltTabController functionality."""
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_init(self, mock_window_manager):
        """Test controller initialization."""
        controller = AltTabController(1000, 200)
        
        assert controller.throttler.throttle_delay_ms == 1000
        assert controller.simulator.timeout_ms == 200
        assert controller.total_attempts == 0
        assert controller.successful_attempts == 0
        assert controller.on_trigger_callback is None
        assert controller.enable_fallback is True
        assert controller.fallback_controller is not None
        assert controller.fallback_attempts == 0
        assert controller.fallback_successes == 0
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_init_fallback_disabled(self, mock_window_manager):
        """Test controller initialization with fallback disabled."""
        controller = AltTabController(1000, 200, enable_fallback=False)
        
        assert controller.enable_fallback is False
        assert controller.fallback_controller is None
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_success(self, mock_user32, mock_window_manager):
        """Test successful Alt+Tab trigger."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 4
        
        controller = AltTabController(100, 200)  # Short throttle for testing
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.SUCCESS
        assert controller.total_attempts == 1
        assert controller.successful_attempts == 1
        assert controller.failed_attempts == 0
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_cs2_not_active(self, mock_window_manager):
        """Test Alt+Tab trigger when CS2 is not active."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = False
        
        controller = AltTabController(100, 200)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.CS2_NOT_ACTIVE
        assert controller.total_attempts == 1
        assert controller.successful_attempts == 0
        assert "CS2 is not the active window" in result.error_message
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_throttled(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger throttling."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 4
        
        controller = AltTabController(1000, 200)  # 1 second throttle
        
        # First trigger should succeed
        result1 = await controller.trigger_alt_tab()
        assert result1.result == TriggerResult.SUCCESS
        
        # Second immediate trigger should be throttled
        result2 = await controller.trigger_alt_tab()
        assert result2.result == TriggerResult.THROTTLED
        assert controller.throttled_attempts == 1
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_failed(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger failure."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 0  # Simulate failure
        
        controller = AltTabController(100, 200)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.FAILED
        assert controller.failed_attempts == 1
        assert "sent 0/4 events" in result.error_message
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_set_throttle_delay(self, mock_window_manager):
        """Test setting throttle delay."""
        controller = AltTabController(1000, 200)
        controller.set_throttle_delay(500)
        assert controller.throttler.throttle_delay_ms == 500
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_set_timeout(self, mock_window_manager):
        """Test setting timeout."""
        controller = AltTabController(1000, 200)
        controller.set_timeout(300)
        assert controller.simulator.timeout_ms == 300
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_register_trigger_callback(self, mock_window_manager):
        """Test registering trigger callback."""
        controller = AltTabController(1000, 200)
        callback = Mock()
        
        controller.register_trigger_callback(callback)
        assert controller.on_trigger_callback == callback
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_callback_called(self, mock_user32, mock_window_manager):
        """Test that trigger callback is called."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 4
        
        controller = AltTabController(100, 200)
        callback = Mock()
        controller.register_trigger_callback(callback)
        
        result = await controller.trigger_alt_tab()
        
        callback.assert_called_once_with(result)
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_get_statistics(self, mock_window_manager):
        """Test getting statistics."""
        mock_window_manager.return_value.is_cs2_active.return_value = True
        
        controller = AltTabController(1000, 200)
        controller.total_attempts = 10
        controller.successful_attempts = 8
        controller.failed_attempts = 1
        controller.throttled_attempts = 1
        
        stats = controller.get_statistics()
        
        assert stats['total_attempts'] == 10
        assert stats['successful_attempts'] == 8
        assert stats['failed_attempts'] == 1
        assert stats['throttled_attempts'] == 1
        assert stats['success_rate'] == 80.0
        assert stats['throttle_delay_ms'] == 1000
        assert stats['timeout_ms'] == 200
        assert stats['cs2_is_active'] is True
        assert 'recent_attempts' in stats
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_reset_statistics(self, mock_window_manager):
        """Test resetting statistics."""
        controller = AltTabController(1000, 200)
        controller.total_attempts = 10
        controller.successful_attempts = 8
        controller.failed_attempts = 1
        controller.throttled_attempts = 1
        
        controller.reset_statistics()
        
        assert controller.total_attempts == 0
        assert controller.successful_attempts == 0
        assert controller.failed_attempts == 0
        assert controller.throttled_attempts == 0
        assert len(controller.recent_attempts) == 0
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_can_trigger_now(self, mock_window_manager):
        """Test can_trigger_now method."""
        mock_window_manager.return_value.is_cs2_active.return_value = True
        
        controller = AltTabController(100, 200)
        
        # Should be able to trigger initially
        assert controller.can_trigger_now() is True
        
        # After recording action, should be throttled
        controller.throttler.record_action()
        assert controller.can_trigger_now() is False
        
        # When CS2 is not active, should not be able to trigger
        mock_window_manager.return_value.is_cs2_active.return_value = False
        time.sleep(0.15)  # Wait for throttle to expire
        assert controller.can_trigger_now() is False
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_fallback_success(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger with successful fallback."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 0  # Primary method fails
        
        controller = AltTabController(100, 200)
        
        # Mock fallback controller
        mock_fallback_result = FallbackResult(
            method=FallbackMethod.SET_FOREGROUND_WINDOW,
            success=True,
            duration_ms=30.0,
            target_window="Test Window"
        )
        controller.fallback_controller.trigger_fallback = Mock(return_value=mock_fallback_result)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.FALLBACK_SUCCESS
        assert result.fallback_method == "set_foreground_window"
        assert result.fallback_target == "Test Window"
        assert controller.fallback_attempts == 1
        assert controller.fallback_successes == 1
        assert controller.successful_attempts == 1
        
        controller.fallback_controller.trigger_fallback.assert_called_once_with(None)
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_fallback_failed(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger with failed fallback."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 0  # Primary method fails
        
        controller = AltTabController(100, 200)
        
        # Mock fallback controller
        mock_fallback_result = FallbackResult(
            method=FallbackMethod.SET_FOREGROUND_WINDOW,
            success=False,
            duration_ms=20.0,
            error_message="SetForegroundWindow failed"
        )
        controller.fallback_controller.trigger_fallback = Mock(return_value=mock_fallback_result)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.FALLBACK_FAILED
        assert result.fallback_method == "set_foreground_window"
        assert "Primary and fallback failed" in result.error_message
        assert controller.fallback_attempts == 1
        assert controller.fallback_successes == 0
        assert controller.failed_attempts == 1
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_fallback_disabled(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger with fallback disabled."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 0  # Primary method fails
        
        controller = AltTabController(100, 200, enable_fallback=False)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.FAILED
        assert result.fallback_method is None
        assert controller.fallback_attempts == 0
        assert controller.failed_attempts == 1
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    @patch('src.cs2_alttab.alttab_controller.user32')
    @pytest.mark.asyncio
    async def test_trigger_alt_tab_preferred_fallback_method(self, mock_user32, mock_window_manager):
        """Test Alt+Tab trigger with preferred fallback method."""
        # Setup mocks
        mock_window_manager.return_value.is_cs2_active.return_value = True
        mock_user32.SendInput.return_value = 0  # Primary method fails
        
        controller = AltTabController(100, 200)
        controller.set_preferred_fallback_method(FallbackMethod.SHOW_WINDOW_SET_ACTIVE)
        
        # Mock fallback controller
        mock_fallback_result = FallbackResult(
            method=FallbackMethod.SHOW_WINDOW_SET_ACTIVE,
            success=True,
            duration_ms=25.0,
            target_window="Test Window"
        )
        controller.fallback_controller.trigger_fallback = Mock(return_value=mock_fallback_result)
        
        result = await controller.trigger_alt_tab()
        
        assert result.result == TriggerResult.FALLBACK_SUCCESS
        assert result.fallback_method == "show_window_set_active"
        
        controller.fallback_controller.trigger_fallback.assert_called_once_with(FallbackMethod.SHOW_WINDOW_SET_ACTIVE)
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_set_fallback_enabled(self, mock_window_manager):
        """Test enabling/disabling fallback methods."""
        controller = AltTabController(1000, 200, enable_fallback=False)
        assert controller.enable_fallback is False
        assert controller.fallback_controller is None
        
        # Enable fallback
        controller.set_fallback_enabled(True)
        assert controller.enable_fallback is True
        assert controller.fallback_controller is not None
        
        # Disable fallback
        controller.set_fallback_enabled(False)
        assert controller.enable_fallback is False
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_set_preferred_fallback_method(self, mock_window_manager):
        """Test setting preferred fallback method."""
        controller = AltTabController(1000, 200)
        
        controller.set_preferred_fallback_method(FallbackMethod.POST_MESSAGE_KEYDOWN)
        assert controller.preferred_fallback_method == FallbackMethod.POST_MESSAGE_KEYDOWN
        
        controller.set_preferred_fallback_method(None)
        assert controller.preferred_fallback_method is None
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_test_trigger_methods(self, mock_window_manager):
        """Test testing all trigger methods."""
        controller = AltTabController(1000, 200)
        
        # Mock fallback controller test results
        mock_test_results = {
            FallbackMethod.SET_FOREGROUND_WINDOW: True,
            FallbackMethod.SHOW_WINDOW_SET_ACTIVE: False,
            FallbackMethod.POST_MESSAGE_KEYDOWN: True
        }
        controller.fallback_controller.test_fallback_methods = Mock(return_value=mock_test_results)
        controller.fallback_controller.get_best_method = Mock(return_value=FallbackMethod.SET_FOREGROUND_WINDOW)
        
        results = controller.test_trigger_methods()
        
        assert 'primary_method' in results
        assert 'fallback_methods' in results
        assert 'recommendations' in results
        
        assert results['primary_method']['name'] == 'SendInput Alt+Tab'
        assert len(results['fallback_methods']) == 3
        assert results['fallback_methods']['set_foreground_window']['working'] is True
        assert results['fallback_methods']['show_window_set_active']['working'] is False
        assert results['fallback_methods']['post_message_keydown']['working'] is True
        
        assert "Best fallback method: set_foreground_window" in results['recommendations']
        assert "Working fallback methods: 2/3" in results['recommendations']
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_test_trigger_methods_fallback_disabled(self, mock_window_manager):
        """Test testing trigger methods with fallback disabled."""
        controller = AltTabController(1000, 200, enable_fallback=False)
        
        results = controller.test_trigger_methods()
        
        assert 'primary_method' in results
        assert 'fallback_methods' in results
        assert results['fallback_methods'] == {}
        assert "Fallback methods are disabled" in results['recommendations']
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_get_statistics_with_fallback(self, mock_window_manager):
        """Test getting statistics with fallback data."""
        mock_window_manager.return_value.is_cs2_active.return_value = True
        
        controller = AltTabController(1000, 200)
        controller.total_attempts = 10
        controller.successful_attempts = 7
        controller.failed_attempts = 3
        controller.fallback_attempts = 5
        controller.fallback_successes = 3
        controller.preferred_fallback_method = FallbackMethod.SET_FOREGROUND_WINDOW
        
        # Mock fallback controller status
        mock_status = {
            'available_methods': ['set_foreground_window', 'show_window_set_active', 'post_message_keydown'],
            'working_methods': ['set_foreground_window', 'post_message_keydown'],
            'best_method': 'set_foreground_window'
        }
        controller.fallback_controller.get_method_status = Mock(return_value=mock_status)
        
        stats = controller.get_statistics()
        
        assert stats['fallback_enabled'] is True
        assert stats['fallback_attempts'] == 5
        assert stats['fallback_successes'] == 3
        assert stats['fallback_success_rate'] == 60.0
        assert stats['preferred_fallback_method'] == 'set_foreground_window'
        assert stats['fallback_status'] == mock_status
    
    @patch('src.cs2_alttab.alttab_controller.WindowManager')
    def test_reset_statistics_with_fallback(self, mock_window_manager):
        """Test resetting statistics including fallback counters."""
        controller = AltTabController(1000, 200)
        controller.total_attempts = 10
        controller.successful_attempts = 8
        controller.failed_attempts = 1
        controller.throttled_attempts = 1
        controller.fallback_attempts = 5
        controller.fallback_successes = 3
        
        controller.reset_statistics()
        
        assert controller.total_attempts == 0
        assert controller.successful_attempts == 0
        assert controller.failed_attempts == 0
        assert controller.throttled_attempts == 0
        assert controller.fallback_attempts == 0
        assert controller.fallback_successes == 0
        assert len(controller.recent_attempts) == 0


class TestTriggerAttempt:
    """Test TriggerAttempt data class."""
    
    def test_trigger_attempt_creation(self):
        """Test creating TriggerAttempt."""
        timestamp = time.time()
        attempt = TriggerAttempt(
            timestamp=timestamp,
            result=TriggerResult.SUCCESS,
            duration_ms=150.5,
            error_message=None
        )
        
        assert attempt.timestamp == timestamp
        assert attempt.result == TriggerResult.SUCCESS
        assert attempt.duration_ms == 150.5
        assert attempt.error_message is None
        assert attempt.fallback_method is None
        assert attempt.fallback_target is None
    
    def test_trigger_attempt_with_error(self):
        """Test creating TriggerAttempt with error."""
        timestamp = time.time()
        attempt = TriggerAttempt(
            timestamp=timestamp,
            result=TriggerResult.FAILED,
            duration_ms=50.0,
            error_message="SendInput failed"
        )
        
        assert attempt.timestamp == timestamp
        assert attempt.result == TriggerResult.FAILED
        assert attempt.duration_ms == 50.0
        assert attempt.error_message == "SendInput failed"
        assert attempt.fallback_method is None
        assert attempt.fallback_target is None
    
    def test_trigger_attempt_with_fallback(self):
        """Test creating TriggerAttempt with fallback information."""
        timestamp = time.time()
        attempt = TriggerAttempt(
            timestamp=timestamp,
            result=TriggerResult.FALLBACK_SUCCESS,
            duration_ms=75.0,
            error_message="Primary failed, fallback succeeded",
            fallback_method="set_foreground_window",
            fallback_target="Target Window"
        )
        
        assert attempt.timestamp == timestamp
        assert attempt.result == TriggerResult.FALLBACK_SUCCESS
        assert attempt.duration_ms == 75.0
        assert attempt.error_message == "Primary failed, fallback succeeded"
        assert attempt.fallback_method == "set_foreground_window"
        assert attempt.fallback_target == "Target Window"


if __name__ == '__main__':
    pytest.main([__file__])