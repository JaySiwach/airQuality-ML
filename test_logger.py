# test_logger.py
#-------------------
from src.logger_1 import get_logger

logger = get_logger(__name__)

logger.info("This is an info message")
