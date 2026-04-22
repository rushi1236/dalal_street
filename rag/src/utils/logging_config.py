#!/usr/bin/env python3
"""
Logging Configuration

Provides structured logging for the entire pipeline:
- Console output (INFO level)
- File logging (DEBUG level)
- Structured logs for analysis
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'       # Reset
    }
    
    def format(self, record):
        # Add color to level name
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
        
        return super().format(record)


def setup_logging(
    name: str = "dalal_street",
    log_dir: Optional[Path] = None,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    enable_colors: bool = True
) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        name: Logger name
        log_dir: Directory for log files (default: data/logs)
        console_level: Console logging level
        file_level: File logging level
        enable_colors: Enable colored console output
    
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)  # Capture everything, handlers will filter
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    
    if enable_colors:
        console_format = ColoredFormatter(
            '%(levelname)-8s | %(message)s'
        )
    else:
        console_format = logging.Formatter(
            '%(levelname)-8s | %(message)s'
        )
    
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"{name}_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(file_level)
        
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
        
        logger.debug(f"Logging to file: {log_file}")
    
    return logger


def get_logger(name: str = "dalal_street") -> logging.Logger:
    """
    Get existing logger or create default one
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If no handlers, setup default
    if not logger.handlers:
        setup_logging(name)
    
    return logger


class LogProgress:
    """Context manager for logging progress of operations"""
    
    def __init__(self, logger: logging.Logger, operation: str):
        self.logger = logger
        self.operation = operation
        self.start_time = None
    
    def __enter__(self):
        self.logger.info(f"Starting: {self.operation}")
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = (datetime.now() - self.start_time).total_seconds()
        
        if exc_type is None:
            self.logger.info(f"Completed: {self.operation} (took {duration:.2f}s)")
        else:
            self.logger.error(f"Failed: {self.operation} (after {duration:.2f}s) - {exc_val}")
        
        return False  # Don't suppress exceptions


def log_dict(logger: logging.Logger, data: dict, prefix: str = ""):
    """
    Log dictionary in readable format
    
    Args:
        logger: Logger instance
        data: Dictionary to log
        prefix: Prefix for log messages
    """
    if prefix:
        logger.info(f"{prefix}:")
    
    for key, value in data.items():
        if isinstance(value, dict):
            logger.info(f"  {key}:")
            for k, v in value.items():
                logger.info(f"    {k}: {v}")
        else:
            logger.info(f"  {key}: {value}")


def log_separator(logger: logging.Logger, char: str = "=", length: int = 70):
    """
    Log a separator line
    
    Args:
        logger: Logger instance
        char: Character to use
        length: Length of separator
    """
    logger.info(char * length)


# ============================================================================
# DEFAULT LOGGER CONFIGURATION
# ============================================================================

# Create default logger on import
default_logger = setup_logging(
    name="dalal_street",
    log_dir=None,  # No file logging by default
    console_level=logging.INFO,
    enable_colors=True
)


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Example 1: Basic logging
    logger = get_logger()
    
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    
    print()
    
    # Example 2: Progress logging
    logger = get_logger()
    
    with LogProgress(logger, "Processing companies"):
        import time
        time.sleep(1)
    
    print()
    
    # Example 3: Dict logging
    data = {
        "company": "Asian Paints",
        "metrics": {
            "revenue": 36182.69,
            "pat": 5557.69
        },
        "tier": 1
    }
    
    log_dict(logger, data, "Company Analysis")
    
    print()
    
    # Example 4: File logging
    import tempfile
    temp_dir = Path(tempfile.mkdtemp())
    
    file_logger = setup_logging(
        name="test_logger",
        log_dir=temp_dir,
        console_level=logging.INFO,
        file_level=logging.DEBUG
    )
    
    file_logger.debug("This goes to file only")
    file_logger.info("This goes to both console and file")
    
    # Show log files created
    log_files = list(temp_dir.glob("*.log"))
    print(f"\n✓ Created log file: {log_files[0] if log_files else 'None'}")
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir)
