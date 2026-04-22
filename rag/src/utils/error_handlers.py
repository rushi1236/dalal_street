#!/usr/bin/env python3
"""
Error Handlers - Custom exceptions and error handling utilities

Provides:
- Custom exception classes
- Error recovery strategies
- Graceful degradation helpers
"""

from typing import Optional, Callable, Any
from functools import wraps
import logging


# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================

class DalalStreetError(Exception):
    """Base exception for all Dalal Street errors"""
    pass


class FileNotFoundError(DalalStreetError):
    """File or directory not found"""
    pass


class ValidationError(DalalStreetError):
    """Data validation failed"""
    pass


class ExtractionError(DalalStreetError):
    """Data extraction failed"""
    pass


class MetricCalculationError(DalalStreetError):
    """Metric calculation failed"""
    pass


class TierClassificationError(DalalStreetError):
    """Tier classification failed"""
    pass


class InsufficientDataError(DalalStreetError):
    """Not enough data to perform operation"""
    pass


# ============================================================================
# ERROR HANDLING DECORATORS
# ============================================================================

def handle_errors(
    default_return: Any = None,
    reraise: bool = False,
    log_error: bool = True
):
    """
    Decorator to handle errors in functions
    
    Args:
        default_return: Value to return on error
        reraise: If True, re-raise exception after logging
        log_error: If True, log the error
    
    Usage:
        @handle_errors(default_return=[], log_error=True)
        def risky_function():
            # Do something that might fail
            pass
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if log_error:
                    logger = logging.getLogger("dalal_street")
                    logger.error(f"Error in {func.__name__}: {str(e)}")
                
                if reraise:
                    raise
                
                return default_return
        
        return wrapper
    return decorator


def retry_on_error(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0
):
    """
    Decorator to retry function on error
    
    Args:
        max_retries: Maximum number of retry attempts
        delay: Initial delay between retries (seconds)
        backoff: Multiplier for delay on each retry
    
    Usage:
        @retry_on_error(max_retries=3, delay=1.0)
        def unstable_function():
            # Do something that might fail temporarily
            pass
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            import time
            
            current_delay = delay
            last_error = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    
                    if attempt < max_retries:
                        logger = logging.getLogger("dalal_street")
                        logger.warning(
                            f"{func.__name__} failed (attempt {attempt + 1}/{max_retries + 1}), "
                            f"retrying in {current_delay:.1f}s: {str(e)}"
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        # Final attempt failed
                        raise last_error
            
            # Should never reach here
            raise last_error
        
        return wrapper
    return decorator


# ============================================================================
# ERROR RECOVERY STRATEGIES
# ============================================================================

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, return default on error
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Value to return if division fails
    
    Returns:
        Result or default
    """
    try:
        if denominator == 0 or denominator is None:
            return default
        return numerator / denominator
    except:
        return default


def safe_percentage(
    value: float,
    total: float,
    default: float = 0.0,
    multiply_by_100: bool = True
) -> float:
    """
    Safely calculate percentage
    
    Args:
        value: Value to convert
        total: Total value
        default: Value to return if calculation fails
        multiply_by_100: If True, return as percentage (0-100)
    
    Returns:
        Percentage or default
    """
    result = safe_divide(value, total, default)
    
    if multiply_by_100:
        result *= 100
    
    return result


def coalesce(*values):
    """
    Return first non-None value
    
    Args:
        *values: Values to check
    
    Returns:
        First non-None value or None if all are None
    """
    for value in values:
        if value is not None:
            return value
    return None


def validate_range(
    value: float,
    min_value: float,
    max_value: float,
    value_name: str = "Value"
) -> float:
    """
    Validate value is in range, raise error if not
    
    Args:
        value: Value to validate
        min_value: Minimum allowed value
        max_value: Maximum allowed value
        value_name: Name for error message
    
    Returns:
        Value if valid
    
    Raises:
        ValidationError if out of range
    """
    if value is None:
        raise ValidationError(f"{value_name} is None")
    
    if value < min_value or value > max_value:
        raise ValidationError(
            f"{value_name} ({value}) outside valid range [{min_value}, {max_value}]"
        )
    
    return value


def validate_not_none(value: Any, value_name: str = "Value") -> Any:
    """
    Validate value is not None
    
    Args:
        value: Value to check
        value_name: Name for error message
    
    Returns:
        Value if not None
    
    Raises:
        ValidationError if None
    """
    if value is None:
        raise ValidationError(f"{value_name} is None")
    
    return value


# ============================================================================
# GRACEFUL DEGRADATION
# ============================================================================

class GracefulDegrader:
    """
    Helper for graceful degradation when data is incomplete
    
    Usage:
        degrader = GracefulDegrader()
        
        # Try primary method
        result = degrader.try_extract(primary_function, "Primary method")
        
        # Fallback to secondary
        if result is None:
            result = degrader.try_extract(secondary_function, "Fallback method")
        
        # Get degradation report
        print(degrader.get_report())
    """
    
    def __init__(self):
        self.attempts = []
        self.successes = []
        self.failures = []
    
    def try_extract(
        self,
        func: Callable,
        description: str,
        *args,
        **kwargs
    ) -> Optional[Any]:
        """
        Try to execute function, log result
        
        Args:
            func: Function to call
            description: Description for logging
            *args, **kwargs: Arguments to pass to function
        
        Returns:
            Function result or None if failed
        """
        self.attempts.append(description)
        
        try:
            result = func(*args, **kwargs)
            
            if result is not None:
                self.successes.append(description)
                return result
            else:
                self.failures.append(f"{description} - returned None")
                return None
        
        except Exception as e:
            self.failures.append(f"{description} - {str(e)}")
            return None
    
    def get_report(self) -> dict:
        """Get degradation report"""
        return {
            "total_attempts": len(self.attempts),
            "successes": len(self.successes),
            "failures": len(self.failures),
            "success_rate": len(self.successes) / len(self.attempts) if self.attempts else 0,
            "degradation_log": {
                "attempts": self.attempts,
                "successes": self.successes,
                "failures": self.failures
            }
        }
    
    def has_failures(self) -> bool:
        """Check if any attempts failed"""
        return len(self.failures) > 0


# ============================================================================
# ERROR CONTEXT MANAGER
# ============================================================================

class ErrorContext:
    """
    Context manager for tracking errors in a block
    
    Usage:
        with ErrorContext("Processing company") as ctx:
            # Do work that might fail
            risky_operation()
        
        if ctx.has_error:
            print(f"Failed: {ctx.error_message}")
    """
    
    def __init__(self, operation: str, suppress: bool = True):
        self.operation = operation
        self.suppress = suppress
        self.has_error = False
        self.error_message = None
        self.error_type = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.has_error = True
            self.error_message = str(exc_val)
            self.error_type = exc_type.__name__
            
            logger = logging.getLogger("dalal_street")
            logger.error(f"Error in {self.operation}: {exc_type.__name__}: {exc_val}")
            
            return self.suppress  # Suppress exception if configured
        
        return False


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Error Handlers - Testing")
    print("=" * 70)
    
    # Example 1: Safe division
    print("\n1. Safe division:")
    print(f"  10 / 2 = {safe_divide(10, 2)}")
    print(f"  10 / 0 = {safe_divide(10, 0, default=0)}")
    
    # Example 2: Coalesce
    print("\n2. Coalesce:")
    print(f"  coalesce(None, None, 42, 100) = {coalesce(None, None, 42, 100)}")
    
    # Example 3: Graceful degrader
    print("\n3. Graceful degradation:")
    
    def primary_extract():
        raise Exception("Primary failed")
    
    def secondary_extract():
        return 42
    
    degrader = GracefulDegrader()
    result = degrader.try_extract(primary_extract, "Primary extraction")
    
    if result is None:
        result = degrader.try_extract(secondary_extract, "Fallback extraction")
    
    print(f"  Result: {result}")
    print(f"  Success rate: {degrader.get_report()['success_rate']:.0%}")
    
    # Example 4: Error context
    print("\n4. Error context:")
    
    with ErrorContext("Risky operation", suppress=True) as ctx:
        raise ValueError("Something went wrong")
    
    if ctx.has_error:
        print(f"  Caught error: {ctx.error_type} - {ctx.error_message}")
    
    print("\n✓ All examples completed")
