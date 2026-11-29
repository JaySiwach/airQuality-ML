# test_expection.py
#-------------------
from src.custom_exception_2 import CustomException
from src.logger_1 import get_logger
import sys

logger = get_logger(__name__)

def divide_numbers(a, b):
    try:
        result = a / b
        logger.info(f"Division successful: {a} / {b} = {result}")
        return result
    except Exception as e:
        logger.error(f"Error in divide_numbers: {e}")
        raise CustomException("Custom error occurred during division", sys)

if __name__ == "__main__":
    try:
        logger.info("Starting division operation")
        divide_numbers(10, 0)
    except CustomException as e:
        logger.error(str(e))
